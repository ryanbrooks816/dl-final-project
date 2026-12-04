"""Camera calibration and selection rules adapted from the team's commit c976a46."""

from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def camera_projections(camera_archive: Path, indices: Iterable[int]) -> Iterator[np.ndarray]:
    """Yield a calibrated 3 × 4 world-to-image matrix for each camera ID."""
    with np.load(camera_archive, allow_pickle=False) as calibration:
        for camera_id in indices:
            try:
                world_to_image = calibration[f"world_mat_{camera_id}"]
                scene_to_world = calibration[f"scale_mat_{camera_id}"]
            except KeyError as error:
                raise ValueError(f"Missing calibrated camera {camera_id}") from error
            yield (world_to_image @ scene_to_world)[:3, :4]


def camera_geometry(
    camera_archive: Path, count: int, target: tuple[float, float, float]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return world-space camera centers and unit vectors from the target to them."""
    camera_centers = []
    for camera_id, projection in enumerate(camera_projections(camera_archive, range(count))):
        _, _, right_singular_vectors = np.linalg.svd(projection)
        homogeneous_center = right_singular_vectors[-1]
        weight = homogeneous_center[3]
        if abs(weight) < 1e-10:
            raise ValueError(f"Camera {camera_id} has no finite center")
        camera_centers.append(homogeneous_center[:3] / weight)

    camera_centers = np.asarray(camera_centers, dtype=float)
    offsets = camera_centers - np.asarray(target, dtype=float)
    distances = np.linalg.norm(offsets, axis=1)
    if np.any(distances < 1e-9):
        raise ValueError("Camera lies at the requested object center")
    return camera_centers, offsets / distances[:, None]


def angular_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return pairwise angles in degrees between two arrays of unit directions."""
    direction_cosines = a @ b.T
    return np.degrees(np.arccos(np.clip(direction_cosines, -1, 1)))


def nearest_selected_views(
    directions: np.ndarray, eligible: np.ndarray, selected: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the closest selected camera and angular gap for every eligible camera."""
    eligible = np.asarray(eligible)
    selected = np.asarray(selected)
    candidate_angles = angular_distances(directions[eligible], directions[selected])
    closest_ids = selected[candidate_angles.argmin(axis=1)]
    closest_angles = candidate_angles.min(axis=1)

    # An acquired view must match itself even when two camera directions coincide.
    already_selected = np.isin(eligible, selected)
    closest_ids[already_selected] = eligible[already_selected]
    closest_angles[already_selected] = 0.0
    return closest_ids, closest_angles


def choose_views(
    directions: NDArray[np.float64], pool: NDArray[np.int_], k: int, strategy: str, seed: int
) -> NDArray[np.int_]:
    """Choose k distinct cameras from the eligible pool and return their IDs sorted."""
    candidate_directions = directions[pool]
    random = np.random.default_rng(seed)
    if strategy == "random":
        chosen = random.choice(len(pool), k, replace=False)
    elif strategy == "clustered":
        anchor = int(random.integers(len(pool)))
        anchor_similarity = candidate_directions @ candidate_directions[anchor]
        chosen = np.argsort(-anchor_similarity, kind="stable")[:k]
    elif strategy == "uniform":
        chosen = [int(random.integers(len(pool)))]
        closest_similarity = candidate_directions @ candidate_directions[chosen[0]]
        while len(chosen) < k:
            closest_similarity[chosen[-1]] = np.inf
            farthest_camera = int(np.argmin(closest_similarity))
            chosen.append(farthest_camera)
            new_similarity = candidate_directions @ candidate_directions[farthest_camera]
            closest_similarity = np.maximum(closest_similarity, new_similarity)
    elif strategy == "elevation":
        elevations = np.arcsin(np.clip(candidate_directions[:, 2], -1, 1))
        median_distance = abs(elevations - np.median(elevations))
        chosen = [int(np.argmin(median_distance))]
        while len(chosen) < k:
            elevation_gaps = abs(elevations[:, None] - elevations[chosen]).min(axis=1)
            angular_gaps = np.deg2rad(angular_distances(candidate_directions, candidate_directions[chosen]))
            scores = elevation_gaps + 0.1 * angular_gaps.min(axis=1)
            scores[chosen] = -np.inf
            chosen.append(int(np.argmax(scores)))
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    return np.sort(pool[chosen])
