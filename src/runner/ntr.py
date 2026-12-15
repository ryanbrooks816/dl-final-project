"""Run NaturalTransRecon on a synthetic scene with estimated masks."""

import json
import os
import subprocess
import sys
import time

from config import ROOT
from nbv.selection_helpers import file_hash

from .run_files import load_run, write_json
from .surface import measure_meshes

UPSTREAM = ROOT / "reconstruction/NaturalTransRecon"

# Upstream stage name, Python script and configuration file.
STAGES = (
    ("stage1", "exp_runner.py", "stage1"),
    ("export_mask", "export_mask.py", "export_mask"),
    ("export_texture", "export_texture.py", "stage1"),
    ("init_shape", "init_shape.py", "init_shape"),
    ("optim_trans", "optim_transparent.py", "optim_trans"),
)
BUDGETS = {"stage1": "scene_appearance", "init_shape": "initialization", "optim_trans": "refinement"}


def write_configs(run_dir, spec):
    """Append the selected views, output paths and training budgets to the upstream defaults."""
    configs = run_dir / "configs"
    configs.mkdir(exist_ok=True)
    for name in ("stage1", "export_mask", "init_shape", "optim_trans"):
        base = run_dir / "artifacts"
        if name == "stage1":
            base = base / "stage1"
        text = (UPSTREAM / "confs" / f"{name}.conf").read_text()
        text += f"\ngeneral.base_exp_dir = {json.dumps(str(base))}\n"
        text += f"dataset.data_dir = {json.dumps(str(ROOT / spec['data']))}\n"
        text += f"dataset.img_idx = {json.dumps(spec['selected'])}\n"

        if name in BUDGETS:
            steps = spec["iterations"][BUDGETS[name]]
            section = "optim_transparent" if name == "optim_trans" else "train"
            end = steps
            if name == "stage1":
                end = spec["backend_settings"].get("stage1_schedule_iterations", steps)
            text += f"{section}.end_iter = {end}\n"
            text += f"{section}.save_freq = {min(steps, 10000)}\n"
            # The short shape stages need a mesh at step 5,000 and no validation images.
            if steps == 5000:
                text += f"{section}.val_mesh_freq = 5000\n{section}.val_freq = 5001\n"
                if name == "init_shape":
                    text += "train.warm_up_end = 20\n"
        (configs / f"{name}.conf").write_text(text)


def stage_command(stage, script, config, run_dir, spec):
    """Run each upstream script in its own GPU process."""
    path = str(run_dir / "configs" / f"{config}.conf")
    case = spec["case"]
    if stage == "stage1" and "stage1_schedule_iterations" in spec["backend_settings"]:
        wrapper = ROOT / "src/runner/train_appearance.py"
        return [sys.executable, "-u", str(wrapper), path, case, str(spec["iterations"]["scene_appearance"])]
    return [sys.executable, "-u", str(UPSTREAM / script), "--conf", path, "--case", case]


def check_artifacts(stage, run_dir, spec):
    """Check each stage before its outputs are used by the next one."""
    base = run_dir / "artifacts"
    if stage in BUDGETS:
        budget = spec["iterations"][BUDGETS[stage]]
        checkpoint = base / stage / "checkpoints" / f"ckpt_{budget:06d}.pth"
        if not checkpoint.is_file():
            raise RuntimeError(f"Missing final checkpoint: {checkpoint}")
    if stage == "export_mask":
        import cv2
        import numpy as np

        for kind in ("mask", "margin"):
            folder = base / "export_mask" / kind
            if {p.name for p in folder.glob("*.png")} != {f"{i:03d}.png" for i in range(spec["budget"])}:
                raise RuntimeError(f"Expected exactly K generated {kind} images in {folder}")
            for path in sorted(folder.glob("*.png")):
                mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if mask is None or not np.any(mask == 255) or not np.any(mask == 0):
                    raise RuntimeError(f"Empty/unusable {kind}: {path}; stage 1 may need more training.")
    if stage == "export_texture" and not (base / "stage1/export_texture/texture.png").is_file():
        raise RuntimeError("Missing exported background texture")
    if stage == "init_shape" and not (base / "init_shape/bounding_box.npy").is_file():
        raise RuntimeError("Missing initialized bounding box")
    if stage in ("init_shape", "optim_trans"):
        import trimesh

        mesh_path = (
            base / "init_shape/meshes/final.ply"
            if stage == "init_shape"
            else base / "optim_trans/meshes" / f"{spec['iterations']['refinement']:08d}.ply"
        )
        mesh = trimesh.load(mesh_path, force="mesh", process=False)
        if not len(mesh.vertices) or not len(mesh.faces):
            raise RuntimeError(f"Empty reconstructed mesh: {mesh_path}")


def run(manifest):
    """Resume at the first unfinished stage and score the refined mesh."""
    run_dir, spec = load_run(manifest, "NaturalTransRecon")
    if spec["experiment_type"] in ("real_transfer", "shared_masks", "projected_masks", "mask_reliability"):
        raise ValueError("This worker requires synthetic scenes with estimated masks")
    lock = run_dir / ".running"
    # Exclusive creation prevents concurrent jobs from sharing a condition's artifacts.
    with lock.open("x") as stream:
        stream.write(f"pid={os.getpid()} slurm={os.environ.get('SLURM_JOB_ID', 'local')}\n")
    try:
        # Reuse completed stages only when the inputs and upstream code still match.
        data = ROOT / spec["data"]
        inputs = [data / name for name in ("cameras_sphere.npz", "object_sphere.npz", "gt.ply")]
        inputs.extend(sorted((data / "image").glob("*.png")))
        inputs.extend(UPSTREAM.glob("*.py"))
        inputs.extend((UPSTREAM / "models").glob("*.py"))
        inputs.extend((UPSTREAM / "confs").glob("*.conf"))
        hashes = {str(path.relative_to(ROOT)): file_hash(path) for path in inputs}
        hashes["run.json"] = file_hash(run_dir / "run.json")
        state_path = run_dir / "state.json"
        state = {"inputs": hashes, "completed": [], "attempts": []}
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state["inputs"] != hashes:
                raise ValueError("Inputs changed. Prepare a fresh run.")
        write_configs(run_dir, spec)
        (run_dir / "logs").mkdir(exist_ok=True)
        for stage, script, config in STAGES:
            if stage in state["completed"]:
                check_artifacts(stage, run_dir, spec)
                print(f"Skipping completed stage: {stage}", flush=True)
                continue
            stage_dir = (
                run_dir / "artifacts" / ("stage1/export_texture" if stage == "export_texture" else stage)
            )
            if stage_dir.exists() and any(stage_dir.iterdir()):
                raise RuntimeError(
                    f"Incomplete artifacts exist in {stage_dir}. Preserve this run and prepare a new run directory. "
                    "Checkpoint-level resume is not implemented."
                )
            command = stage_command(stage, script, config, run_dir, spec)
            log = run_dir / "logs" / f"{stage}-{time.time_ns()}.log"
            attempt = {
                "stage": stage,
                "started": time.time(),
                "log": str(log.relative_to(run_dir)),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "status": "running",
            }
            state["attempts"].append(attempt)
            write_json(state_path, state)
            print(f"Running {stage}; log: {log}", flush=True)
            try:
                with log.open("w", encoding="utf-8") as stream:
                    subprocess.run(command, cwd=UPSTREAM, stdout=stream, stderr=subprocess.STDOUT, check=True)
                check_artifacts(stage, run_dir, spec)
                state["completed"].append(stage)
                attempt["status"] = "complete"
            except BaseException as error:
                attempt["status"] = "failed"
                attempt["error"] = str(error)
                raise
            finally:
                attempt["elapsed_seconds"] = time.time() - attempt["started"]
                write_json(state_path, state)
        mesh = run_dir / "artifacts/optim_trans/meshes" / f"{spec['iterations']['refinement']:08d}.ply"
        metrics = measure_meshes(mesh, ROOT / spec["data"] / "gt.ply")
        write_json(run_dir / "metrics.json", metrics)
    finally:
        lock.unlink()


if __name__ == "__main__":
    (manifest,) = sys.argv[1:]
    run(manifest)
