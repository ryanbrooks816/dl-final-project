"""Camera calibration adapted from the team repository at c976a46.

The standalone experiment can run without executing main.ipynb.
"""

from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def camera_projections(camera_archive: Path, indices: Iterable[int]) -> Iterator[np.ndarray]:
    """Read the 3 x 4 projection for each requested camera."""
    with np.load(camera_archive, allow_pickle=False) as arrays:
        for camera_id in indices:
            try:
                projection = (arrays[f"world_mat_{camera_id}"] @ arrays[f"scale_mat_{camera_id}"])[
                    :3, :4
                ]
            except KeyError as error:
                raise ValueError(f"Missing calibrated camera {camera_id}") from error
            yield projection


def camera_geometry(
    camera_archive: Path, count: int, target: tuple[float, float, float]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the world-space camera centers and unit directions from the target."""
    centers = []
    for camera_id, projection in enumerate(camera_projections(camera_archive, range(count))):
        _, _, right_singular_vectors = np.linalg.svd(projection)
        homogeneous_center = right_singular_vectors[-1]

        if abs(homogeneous_center[3]) < 1e-10:
            raise ValueError(f"Camera {camera_id} has no finite center")

        centers.append(homogeneous_center[:3] / homogeneous_center[3])

    centers = np.asarray(centers, dtype=float)
    directions = centers - np.asarray(target, dtype=float)
    camera_distances = np.linalg.norm(directions, axis=1)
    if np.any(camera_distances < 1e-9):
        raise ValueError("Camera lies at the requested object center")
    return centers, directions / camera_distances[:, None]
