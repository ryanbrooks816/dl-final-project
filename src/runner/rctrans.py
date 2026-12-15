"""Train RCTrans on a frozen subset with released masks and directions."""

import json
import os
import random
import shutil
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from config import ROOT
from nbv.selection_helpers import file_hash
from PIL import Image
from pyhocon import ConfigFactory, HOCONConverter
from scipy.ndimage import maximum_filter, minimum_filter
from silhouettes import project_silhouette

from .run_files import load_run, write_json
from .surface import measure_meshes

UPSTREAM = ROOT / "rabbit-rctrans-v1/TransRecon"


def stage_inputs(source, run, selected):
    """RCTrans expects contiguous file names. Keep the original camera order in the manifest."""
    for folder in (
        "data/image",
        "export_mask/mask",
        "export_mask/margin",
        "pred_correspondence",
        "render_background",
    ):
        (run / folder).mkdir(parents=True)
    shutil.copy2(source / "object_sphere.npz", run / "data/object_sphere.npz")
    with np.load(source / "cameras_sphere.npz") as cameras:
        matrices = {
            f"{key}_{slot}": cameras[f"{key}_{index}"]
            for slot, index in enumerate(selected)
            for key in ("world_mat", "scale_mat")
        }
    np.savez(run / "data/cameras_sphere.npz", **matrices)
    for slot, index in enumerate(selected):
        original, assigned = f"{index:02d}.png", f"{slot:03d}.png"
        image = source / "image" / original
        with Image.open(image) as sample:
            assert sample.size == (512, 512)
        (run / "data/image" / assigned).symlink_to(image)
        with Image.open(source / "mask" / original) as sample:
            mask = (np.asarray(sample.convert("L")) > 127).astype(np.uint8) * 255
        assert mask.shape == (512, 512) and mask.any()
        margin = maximum_filter(mask, size=5) - minimum_filter(mask, size=5)
        Image.fromarray(mask).save(run / "export_mask/mask" / assigned)
        Image.fromarray(margin).save(run / "export_mask/margin" / assigned)
    directions = np.load(source / "out_dir.npy", mmap_mode="r")[selected]
    validity = np.load(source / "valid_mask.npy", mmap_mode="r")[selected].astype(np.float32)
    assert directions.shape == (len(selected), 512, 512, 3) and validity.shape == directions.shape[:-1]
    valid = validity == 1
    assert np.isin(validity, [0, 1]).all() and valid.any(axis=(1, 2)).all()
    assert np.allclose(np.linalg.norm(directions[valid], axis=-1), 1, atol=0.02)
    np.save(run / "pred_correspondence/out_dir.npy", directions)
    np.save(run / "pred_correspondence/valid_mask.npy", validity)
    Image.new("RGB", (256, 128), (127, 127, 127)).save(run / "render_background/envmap.png")


def score(source, run, manifest):
    """Measure both surfaces and project the refined mesh onto the held-out views."""
    import trimesh

    truth = source / "gt.ply"
    mesh_path = run / "optim_trans/meshes" / f"{manifest['refine_steps']:08d}.ply"
    meshes = {"initial": run / "init_shape/meshes/final.ply", "final": mesh_path}
    result = {key: measure_meshes(mesh, truth) for key, mesh in meshes.items()}
    final = trimesh.load(mesh_path, force="mesh", process=False)
    silhouettes = []
    with np.load(source / "cameras_sphere.npz") as cameras:
        for index in manifest["held_out"]:
            projection = (cameras[f"world_mat_{index}"] @ cameras[f"scale_mat_{index}"])[:3]
            with Image.open(source / "mask" / f"{index:02d}.png") as image:
                predicted = project_silhouette(final, projection, image.size)
                reference = np.asarray(image.convert("L")) > 127
            silhouettes.append(
                dict(index=index, iou=float((predicted & reference).sum() / (predicted | reference).sum()))
            )
    result["held_out"] = silhouettes
    write_json(run / "metrics.json", result)


def config(run, filename, prefix, extra):
    """Write a 5,000-step RCTrans config for initialization or refinement."""
    conf = ConfigFactory.parse_file(str(UPSTREAM / "confs" / filename))
    for k, v in {
        "general.base_exp_dir": str(run),
        "dataset.data_dir": str(run / "data"),
        f"{prefix}.end_iter": 5000,
        f"{prefix}.save_freq": 5000,
        f"{prefix}.val_mesh_freq": 5000,
        f"{prefix}.val_freq": 5001,
        f"{prefix}.report_freq": 100,
        **extra,
    }.items():
        conf.put(k, v)
    path = run / filename
    path.write_text(HOCONConverter.to_hocon(conf) + "\n")
    return str(path)


def train(root, spec, phase):
    """Initialize once, then refine from that checkpoint with the requested ray weight."""
    case = spec["case"]
    source = ROOT / spec["data"]
    selected = spec["selected"]
    weight = spec["backend_settings"].get("ray_weight", 1)
    initial = root / "initial"
    manifest = dict(
        case=case,
        selected=selected,
        held_out=spec["held_out"],
        training_seed=0,
        init_steps=5000,
        refine_steps=5000,
    )

    import torch

    os.chdir(UPSTREAM)
    sys.path.insert(0, str(UPSTREAM))
    import init_shape
    import optim_transparent

    torch.cuda.set_device(0)
    torch.set_default_tensor_type("torch.cuda.FloatTensor")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    np.random.seed(0)
    random.seed(0)

    def verify_order(runner):
        loaded = [int(Path(image).resolve().stem) for image in runner.dataset.images_lis]
        assert loaded == selected, loaded

    if phase == "init":
        initial.mkdir(parents=True, exist_ok=False)
        stage_inputs(source, initial, selected)
        write_json(initial / "manifest.json", manifest)
        conf = config(
            initial, "init_shape.conf", "train", {"train.warm_up_end": 250, "train.anneal_end": 5000}
        )
        runner = init_shape.Runner(conf, case)
        verify_order(runner)
        runner.train()
        assert (initial / "init_shape/checkpoints/ckpt_005000.pth").is_file()
        assert (initial / "init_shape/meshes/final.ply").is_file()
        return

    run = root / f"ray-weight-{weight}"
    if json.loads((initial / "manifest.json").read_text()) != manifest:
        raise ValueError("Initialization used a different camera selection")
    checkpoint = initial / "init_shape/checkpoints/ckpt_005000.pth"
    if (
        list(checkpoint.parent.glob("*.pth")) != [checkpoint]
        or not (initial / "init_shape/meshes/final.ply").is_file()
    ):
        raise RuntimeError("Expected a completed initialization with one 5,000-step checkpoint")
    run.mkdir()
    for name in ("data", "init_shape", "export_mask", "pred_correspondence", "render_background"):
        (run / name).symlink_to(initial / name, target_is_directory=True)
    manifest.update(ray_weight=weight, init_checkpoint_sha=file_hash(checkpoint))
    write_json(run / "manifest.json", manifest)
    conf = config(
        run,
        "optim_trans.conf",
        "optim_transparent",
        {"optim_transparent.color_weight": 0.0, "optim_transparent.corres_weight": 1.0},
    )
    refine = optim_transparent.Exper(conf, case, "optim_trans", False)
    verify_order(refine)
    assert refine.use_corres and refine.iter_step == 0
    # Keep the same correspondence inputs in the ray-on and ray-off comparison.
    refine.corres_weight = float(weight)
    refine.validate_image = lambda: None
    mesh = refine.validate_mesh
    refine.validate_mesh = lambda: mesh(resolution=256)
    print(f"Refine {case} with ray weight {weight}", flush=True)
    refine.optim_transparent()
    score(source, run, manifest)


def run(manifest):
    """Give each training phase a fresh CUDA process and the same random seed."""
    root, spec = load_run(manifest, "RCTrans")
    if spec["iterations"] != {"initialization": 5000, "refinement": 5000}:
        raise ValueError("Expected 5,000 initialization and refinement steps")
    if spec["backend_settings"].get("ray_weight", 1) not in (0, 1):
        raise ValueError("Expected ray weight 0 or 1")

    context = get_context("spawn")
    for phase in ("init", "refine"):
        if phase == "init" and (root / "initial").exists():
            # Refinement validates the saved selection and checkpoint before reuse.
            continue
        process = context.Process(target=train, args=(root, spec, phase))
        process.start()
        process.join()
        if process.exitcode:
            raise RuntimeError(f"RCTrans {phase} exited with code {process.exitcode}")


if __name__ == "__main__":
    (manifest,) = sys.argv[1:]
    run(manifest)
