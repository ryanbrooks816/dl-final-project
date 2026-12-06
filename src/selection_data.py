from collections import defaultdict
from typing import TypedDict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zlib import crc32
import json

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from camera_geometry import camera_projections
from config import NTR_SYN_ROOT, RCTRANS_ROOT, ROOT, TARGET, TRANSPARENT_SHAPES_ROOT
from silhouettes import project_silhouette

class HullSettings(TypedDict):
    resolution: int
    samples: int
    threshold: float
    seed: int

HULL_SETTINGS: HullSettings = {"resolution": 64, "samples": 8192, "threshold": 0.02, "seed": 0}

RECONSTRUCTION_SPLITS = {
    "train": ["cat", "cloud", "dog", "pig"],
    "validation": ["hand", "monkey"],
    "test": ["bowl", "rabbit", "squirrel"],
}


@dataclass
class Scene:
    """Represent an object and its calibrated photographs."""
    folder: Path
    target_point: tuple
    image_paths: dict # Camera index to mapped image path
    camera_projections: np.ndarray # (N, 3, 4) projection matrices
    camera_centers: np.ndarray
    camera_poses: np.ndarray # (N, 4) feature vector for the network
    held_out: tuple

    @property
    def available(self):
        return sorted(set(self.image_paths) - set(self.held_out))

    def to_rgb(self, size=56, *, indices=None):
        rgb = np.zeros((len(self.camera_poses), 3, size, size), dtype=np.uint8)
        for index in self.available if indices is None else indices:
            with Image.open(self.image_paths[index]) as image:
                pixels = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
                rgb[index] = np.asarray(pixels).transpose(2, 0, 1)
        return rgb


def load_scenes(registry):
    exclusions = defaultdict(set)
    for run in registry["runs"]:
        exclusions[run["case"]].update(run["held_out"])

    folders = {
        path.name: (path, TARGET, False) for path in sorted(NTR_SYN_ROOT.glob("*")) if (path / "gt.ply").is_file()
    }

    # Data loading of the three datasets. 
    
    # The TransparentShapeDataset is the only one with held-out cameras, so we use 
    # that to define the held-out cameras for the other two datasets.

    for path in sorted(RCTRANS_ROOT.glob("*")):
        if (path / "gt.ply").is_file():
            folders[path.name] = (path, (0., 0., 0.), False)

    for metadata in sorted(TRANSPARENT_SHAPES_ROOT.glob("*/scene.json")):
        scene = json.loads(metadata.read_text())
        path = metadata.parent
        exclusions[path.name].update(scene["held_out"])
        folders[path.name] = (path, tuple(scene["target"]), True)

    scenes = {}
    for name, (folder, target, y_up) in folders.items():
        archive = folder / "cameras_sphere.npz"
        with np.load(archive, allow_pickle=False) as cameras:
            count = sum(key.startswith("scale_mat_") for key in cameras.files)
        
        projections = np.stack(list(camera_projections(archive, range(count)))).astype(np.float64)
        centers = np.linalg.solve(projections[:, :, :3], -projections[:, :, 3:])[..., 0]
        
        # Relative to the object
        offsets = centers - target
        radius = np.linalg.norm(offsets, axis=1, keepdims=True)
        # The TransparentShapeDataset uses a Y-up coordinate system, but the other two datasets use Z-up. 
        # We flip the Y-axis to match the other two datasets.
        if y_up:
            offsets = offsets[:, [0, 2, 1]] * [1, -1, 1]
        
        # Represent the camera's location relative to the object (not K, R, t)
        # offset unit dirs from object to camera
        # normalze against median radius so distances to be relative to scene scale
        poses = np.concatenate([offsets / radius, np.log(radius / np.median(radius))], axis=1)
        images = {int(path.stem): path for path in (folder / "image").glob("*.png")}
        
        if not set(images) <= set(range(count)):
            raise ValueError(f"Image indices do not match calibration in {folder}")
        
        scenes[name] = Scene(
            folder=folder,
            target_point=target,
            image_paths=images,
            camera_projections=projections,
            camera_centers=centers,
            camera_poses=poses.astype(np.float32),
            held_out=tuple(sorted(exclusions[name])),
        )

    return scenes


def reconstruction_states(registry, *, include_ray_off=False):
    """Resolve matched one-camera additions from canonical runs without copying F-scores."""
    runs = {row["run_id"]: row for row in registry["runs"]}
    grouped = defaultdict(list)
    for child in runs.values():
        if child.get("added_camera") is None or child["status"] != "measured":
            continue
        if not include_ray_off and child["supervision"].get("directions") == "disabled in refinement":
            continue
        parent = runs[child["parent_run"]]
        key = child["added_camera"]
        acquired, held_out = set(parent["selected"]), set(parent["held_out"])
        fields = ("backend", "dataset", "case", "training_seed", "iterations", "supervision", "backend_settings")
        if (key in acquired | held_out or set(child["selected"]) != acquired | {key}
                or set(child["held_out"]) != held_out or any(child[k] != parent[k] for k in fields)):
            raise ValueError(f"Unmatched candidate {child['run_id']}")

        before, after = (row["measurements"]["final"] for row in (parent, child))
        if before["surface_protocol"] != "standard" or after["surface_protocol"] != "standard":
            raise ValueError(f"Unexpected scoring protocol in {child['run_id']}")
        grouped[parent["run_id"]].append((key, after["surface"]["f_score"] - before["surface"]["f_score"],
                                          child["run_id"]))

    states = []
    for parent_id, options in sorted(grouped.items()):
        parent = runs[parent_id]
        candidates, gains, children = map(list, zip(*sorted(options)))
        if len(set(candidates)) != len(candidates):
            raise ValueError(f"Duplicate candidate in {parent_id}")
        states.append(dict(case=parent["case"], backend=parent["backend"], parent=parent_id,
                           acquired=parent["selected"], held_out=parent["held_out"], candidates=candidates,
                           gains=gains, children=children))
    return states


class HullTeacher:
    """Measure visual-hull surface gain from reference silhouettes in a scene."""

    def __init__(self, scene, *, resolution=64, samples=8192, threshold=0.02, seed=0):
        self.scene, self.samples, self.seed = scene, samples, seed
        self.resolution = resolution
        axis = np.linspace(-1., 1., resolution)
        self.pitch = float(axis[1] - axis[0])
        self.origin = np.asarray(scene.target_point) - 1.
        # Grid constructed around the object's target point
        self.points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        self.points += scene.target_point
        # Load the masks
        self.reference = trimesh.load(scene.folder / "gt.ply", force="mesh", process=False)
        self.truth = trimesh.sample.sample_surface(self.reference, samples, seed=seed)[0]
        self.threshold = threshold * np.linalg.norm(self.reference.extents)
        self.truth_tree = cKDTree(self.truth)
        # Caching
        self.camera_index = {}
        self.scores = {}

    def support(self, index):
        """
        Reuse the projected silhouette if already computed, otherwise project 
        the reference mesh into the camera and cache the result.
        """
        if index in self.camera_index:
            return self.camera_index[index]
        projection = self.scene.camera_projections[index].copy()
        with Image.open(self.scene.image_paths[index]) as image:
            width, height = image.size
        # Apply the same raster scale to the mesh and the grid projection
        size = (256, round(256 * height / width))
        projection[:2] *= np.array([size[0] / width, size[1] / height])[:, None]
        mask = project_silhouette(self.reference, projection, size)
        if not mask.any():
            raise ValueError(f"Reference silhouette is empty in {self.scene.folder}, camera {index}")
        self.camera_index[index] = self.mask_support(index, mask, projection=projection)
        return self.camera_index[index]

    def mask_support(self, index, mask, *, projection=None):
        """Project the fixed grid into one binary silhouette."""
        pixels = self.pixels(index, mask.shape, projection=projection)
        support = np.zeros(len(self.points), dtype=bool)
        valid = pixels >= 0
        support[valid] = mask.ravel()[pixels[valid]]
        return support

    def pixels(self, index, shape, *, projection=None):
        height, width = shape
        projection = self.scene.camera_projections[index] if projection is None else projection
        pixels = self.points @ projection[:, :3].T + projection[:, 3]
        front = pixels[:, 2] > 1e-8
        x, y = np.rint(pixels[:, :2] / np.where(front, pixels[:, 2], 1)[:, None]).astype(int).T
        valid = front & (x >= 0) & (x < width) & (y >= 0) & (y < height)
        return np.where(valid, y * width + x, -1)

    def mesh_from_volume(self, volume):
        if not volume.any():
            return None
        # Close a hull at the grid faces and keep those faces in surface precision.
        padded = np.pad(volume.reshape((self.resolution,) * 3), 1)
        vertices, faces, _, _ = marching_cubes(padded, .5, spacing=(self.pitch,) * 3)
        return trimesh.Trimesh(vertices + self.origin - self.pitch, faces, process=False)

    def surface_metrics(self, volume):
        mesh = self.mesh_from_volume(volume)
        if mesh is None:
            return dict(precision=0., recall=0., f_score=0.)
        points = trimesh.sample.sample_surface(mesh, self.samples, seed=self.seed)[0]
        precision = (self.truth_tree.query(points)[0] <= self.threshold).mean()
        recall = (cKDTree(points).query(self.truth)[0] <= self.threshold).mean()
        f_score = 2 * precision * recall / (precision + recall) if precision + recall else 0.
        return dict(precision=float(precision), recall=float(recall), f_score=float(f_score))

    def score(self, indices):
        """Compute the F-score of the visual hull from a set of camera indices."""
        key = tuple(sorted(indices))
        if key not in self.scores:
            volume = np.logical_and.reduce([self.support(index) for index in key])
            self.scores[key] = self.surface_metrics(volume)["f_score"]
        return self.scores[key]


def load_registry():
    return json.loads((ROOT / "results/experiments.json").read_text())


def label_input_hashes(scene):
    hashes = {}
    for name in ("cameras_sphere.npz", "gt.ply", "scene.json"):
        path = scene.folder / name
        if path.is_file():
            hashes[name] = sha256(path.read_bytes()).hexdigest()
    return hashes


def make_labels(case, scene, *, count):
    teacher = HullTeacher(scene, **HULL_SETTINGS)
    seed = crc32(case.encode()) + 31
    rng = np.random.default_rng(seed)
    benchmark = _benchmark_hulls(teacher, rng.choice(scene.available, 8, replace=False).tolist())
    rows = _sample_hull_states(case, teacher, count=count, seed=seed)
    return dict(eligible=scene.available, settings=HULL_SETTINGS, seed=seed, benchmark=benchmark,
                input_hashes=label_input_hashes(scene), states=rows)


def _sample_hull_states(case, teacher, *, count, seed):
    rng = np.random.default_rng(seed)
    available = teacher.scene.available
    if len(available) < 9:
        raise ValueError(f"{case} needs at least nine calibrated, eligible images.")
    
    states = []
    seen = set()
    
    for i in range(count):
        acquired_count = min(3 + i % 5, len(available) - 4)
        # Randomly select the photos, randomly permute the remaining candidates, 
        # and ensure we don't repeat a state.
        while True:
            order = rng.permutation(available)
            acquired = sorted(order[:acquired_count].tolist())
            key = tuple(acquired)
            if key not in seen:
                seen.add(key)
                break
        candidates = sorted(order[acquired_count:acquired_count + 6].tolist())
        # Generate the labels
        start = teacher.score(acquired)
        scores = [teacher.score([*acquired, candidate]) for candidate in candidates]
        states.append(dict(
            case=case, 
            acquired=acquired, 
            candidates=candidates, 
            start_f=start,
            gains=[score - start for score in scores]
        ))
    return states


def _benchmark_hulls(teacher, indices):
    """Time projection preparation and one reconstruction per distinct view subset."""
    start = perf_counter()
    for index in indices:
        teacher.support(index)
    preparation = perf_counter() - start
    start = perf_counter()
    scores = [teacher.score(indices[:count]) for count in range(3, len(indices) + 1)]
    return dict(preparation_seconds=preparation, 
                seconds_per_hull=(perf_counter() - start) / len(scores),
                f_scores=scores)
