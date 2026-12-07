"""Download the calibrated TransparentShapeDataset render cohort."""

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from config import TRANSPARENT_SHAPES_ROOT

SOURCE = "https://cseweb.ucsd.edu/~viscomp/projects/CVPR20Transparent/dataset/"
COHORT = (
    [("train", i, "train") for i in range(100, 116)]
    + [("train", i, "validation") for i in range(116, 120)]
    + [("test", i, "test") for i in range(4, 12)]
)


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def calibration(camera, xml):
    lines = camera.decode().splitlines()
    count = int(lines[0])
    centers, targets, up = np.loadtxt(lines[1:]).reshape(count, 3, 3).transpose(1, 0, 2)
    if count != 20 or not np.allclose(targets, targets[0], atol=1e-4):
        raise ValueError("Expected 20 calibrated views of one object.")
    sensor = ET.fromstring(xml).find("sensor")
    if sensor.find("string[@name='fovAxis']").get("value") != "x":
        raise ValueError("Expected horizontal field of view.")
    width, height = [int(sensor.find(f"film/integer[@name='{key}']").get("value")) for key in ("width", "height")]
    fov = float(sensor.find("float[@name='fov']").get("value"))
    focal = width / (2 * np.tan(np.deg2rad(fov) / 2))
    forward = unit(targets - centers)
    right = unit(np.cross(forward, up))
    down = unit(np.cross(forward, right))
    rotations = np.stack([right, down, forward], axis=1)
    intrinsics = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])
    projections = intrinsics @ np.concatenate([rotations, -rotations @ centers[..., None]], axis=2)
    return targets[0], projections, (width, height)


def download(group):
    import cv2
    from remotezip import RemoteZip

    with (
        RemoteZip(SOURCE + "Shapes.zip", timeout=50) as shapes,
        RemoteZip(SOURCE + "Images20.zip", timeout=50) as images,
    ):
        for upstream_split, shape_id, split in group:
            name = f"tsd_{upstream_split}_{shape_id:03d}"
            destination = TRANSPARENT_SHAPES_ROOT / name
            if (destination / "scene.json").is_file():
                continue
            shape = f"{upstream_split}/Shape__{shape_id}"
            geometry_path, image_path = f"Shapes/{shape}", f"Images20/{shape}"
            read = lambda name: shapes.read(f"{geometry_path}/{name}")
            camera, xml = read("cam20.txt"), read("im.xml")
            target, projections, (width, height) = calibration(camera, xml)
            with TemporaryDirectory(dir=TRANSPARENT_SHAPES_ROOT, prefix=".download-") as directory:
                folder = Path(directory) / name
                folder.mkdir()
                (folder / "gt.ply").write_bytes(read("poissonSubd.ply"))
                matrices = {}
                for i, projection in enumerate(projections):
                    matrix = np.eye(4)
                    matrix[:3] = projection
                    matrices[f"world_mat_{i}"] = matrix
                    matrices[f"scale_mat_{i}"] = np.eye(4)
                np.savez(folder / "cameras_sphere.npz", **matrices)
                (folder / "image").mkdir()
                # Decode camera i from the release's one-based render index.
                for i in range(len(projections)):
                    raw = images.read(f"{image_path}/im_{i + 1}.rgbe")
                    bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                    # OpenCV builds that recognize .hdr by extension can still read RGBE bytes.
                    if bgr is None or bgr.shape != (height, width, 3):
                        raise ValueError(f"Unexpected RGBE image size for {shape}, camera {i}")
                    linear = np.maximum(bgr[..., ::-1], 0)
                    mapped = np.power(linear / (1 + linear), 1 / 2.2)
                    Image.fromarray(np.rint(255 * mapped).astype(np.uint8)).save(folder / "image" / f"{i:03}.png")
                (folder / "scene.json").write_text(
                    json.dumps(
                        dict(
                            family=f"TransparentShapeDataset/{shape}",
                            split=split,
                            target=target.tolist(),
                            held_out=[4, 9, 14, 19],
                            geometry=geometry_path,
                            renders=image_path,
                            color_transform="linear RGB, x/(1+x), gamma 2.2",
                        ),
                        indent=2,
                    )
                    + "\n"
                )
                folder.rename(destination)
            print(f"Recovered {name} ({split}), 20 calibrated renders", flush=True)


def download_scenes():
    """Download all missing TransparentShapeDataset scenes."""
    TRANSPARENT_SHAPES_ROOT.mkdir(parents=True, exist_ok=True)
    remaining = [
        row for row in COHORT
        if not (TRANSPARENT_SHAPES_ROOT / f"tsd_{row[0]}_{row[1]:03d}" / "scene.json").is_file()
    ]
    if remaining:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(download, [remaining[i::4] for i in range(min(len(remaining), 4))]))
    print(f"TransparentShapeDataset ready ({len(COHORT)} scenes checked).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.parse_args()
    download_scenes()
