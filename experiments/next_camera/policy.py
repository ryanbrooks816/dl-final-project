"""Next-view inference from calibrated poses and silhouettes acquired so far."""

from pathlib import Path

import numpy as np
from PIL import Image

from features import POSE_NAMES, SHAPE_NAMES
from team_views import camera_geometry, camera_projections


SCENES = ("pig", "dog", "cloud", "monkey")
METHODS = ("uniform", "pose_mlp", "shape_mlp")
TARGET = (0.0, 0.0, 0.5)


def load_calibration(scene):
    camera_file = scene / "cameras_sphere.npz"
    with np.load(camera_file, allow_pickle=False) as calibration:
        camera_count = sum(key.startswith("world_mat_") for key in calibration)
    _, directions = camera_geometry(camera_file, camera_count, TARGET)
    projections = np.asarray(list(camera_projections(camera_file, range(camera_count))))
    target_depth = projections[:, 2] @ np.array([*TARGET, 1.0])
    projections[target_depth < 0] *= -1.0
    reserved_views = np.sort(np.random.default_rng(0).choice(camera_count, 4, replace=False))
    eligible_views = np.setdiff1d(np.arange(camera_count), reserved_views)
    return projections, directions, reserved_views, eligible_views


def load_mask(scene, camera_id):
    with Image.open(scene / "mask" / f"{camera_id:03d}.png") as image:
        return np.asarray(image.convert("L")) >= 128


def best(candidates, candidate_scores):
    """Candidates are in increasing ID order; resolve numerical ties by ID."""
    candidate_scores = np.asarray(candidate_scores)
    if not np.isfinite(candidate_scores).all():
        raise ValueError("Nonfinite candidate score")
    return int(candidates[np.flatnonzero(candidate_scores >= candidate_scores.max() - 1e-12)[0]])


def farthest(directions, observed, candidates):
    nearest_similarity = (directions[candidates] @ directions[observed].T).max(axis=1)
    return best(candidates, -nearest_similarity)


def starting_triplet(directions, eligible, anchor):
    starting_views = [int(anchor)]
    for _ in range(2):
        candidates = np.setdiff1d(eligible, starting_views)
        starting_views.append(farthest(directions, starting_views, candidates))
    return starting_views


class ViewModel:
    """Load plain NumPy model weights without loading a pickled estimator."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as checkpoint:
            self.method = str(checkpoint["method"])
            self.held_out_scene = str(checkpoint["held_out_scene"])
            self.train_scenes = tuple(checkpoint["train_scenes"].tolist())
            feature_order = POSE_NAMES if self.method == "pose_mlp" else POSE_NAMES + SHAPE_NAMES
            if tuple(checkpoint["feature_names"].tolist()) != tuple(feature_order):
                raise ValueError("Feature order does not match model weights")
            self.mean = checkpoint["mean"].copy()
            self.scale = checkpoint["scale"].copy()
            self.layers = [
                (checkpoint[f"w{layer_index}"].copy(), checkpoint[f"b{layer_index}"].copy())
                for layer_index in range(3)
            ]

    def scores(self, features):
        activations = (features - self.mean) / self.scale
        for weights, bias in self.layers[:-1]:
            activations = np.maximum(activations @ weights + bias, 0.0)
        weights, bias = self.layers[-1]
        return (activations @ weights + bias).ravel()


def next_camera(grid, observed, occupied, eligible, method, model=None):
    """Choose before acquisition. No candidate image reader is accepted."""
    if not observed or len(set(observed)) != len(observed) or not set(observed).issubset(eligible):
        raise ValueError("Expected distinct acquired cameras from the eligible pool")
    candidates = np.setdiff1d(eligible, observed)
    if not candidates.size:
        raise ValueError("No eligible cameras left")
    if method == "uniform":
        return farthest(grid.directions, observed, candidates)
    if model is None or model.method != method:
        raise ValueError("Load the model for the requested method")
    if method == "pose_mlp":
        candidate_features = grid.pose_features(observed, candidates)
    elif method == "shape_mlp":
        candidate_features = grid.features(occupied, observed, candidates)
    else:
        raise ValueError(f"Unknown policy {method}")
    return best(candidates, model.scores(candidate_features))


class BudgetedObservations:
    """The only test-time image reader. Trace every mask opened for one rollout."""

    def __init__(self, scene, eligible, budget):
        self.scene = Path(scene)
        self.eligible = set(map(int, eligible))
        self.budget = budget
        self.ids = []
        self.trace = []

    def acquire(self, camera_id):
        camera_id = int(camera_id)
        if camera_id not in self.eligible or camera_id in self.ids or len(self.ids) >= self.budget:
            raise ValueError(f"Unavailable or over-budget view {camera_id}")
        prior_ids = " ".join(map(str, self.ids))
        acquired_mask = load_mask(self.scene, camera_id)
        self.ids.append(camera_id)
        self.trace.append(
            {"step": len(self.ids), "previous_ids": prior_ids, "selected_id": camera_id}
        )
        return acquired_mask
