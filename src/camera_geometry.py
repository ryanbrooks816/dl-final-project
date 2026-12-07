"""Image indexing and geometry for the calibrated camera views."""

from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def load_images(scene: Path) -> list[Path]:
    """Load all images for a given case."""
    image_dir = scene / "image"
    image_paths = sorted(image_dir.glob("*.png"))

    # Ensure both images and camera calibration exist
    if not image_paths or not (scene / "cameras_sphere.npz").is_file():
        raise FileNotFoundError(f"Expected image/*.png and cameras_sphere.npz in {scene}")

    # Camera matrix i must correspond to image i in the sorted image list.
    expected_names = [f"{i:03d}.png" for i in range(len(image_paths))]
    if [image.name for image in image_paths] != expected_names:
        raise ValueError("Expected sequential image names: 000.png, 001.png, ...")

    return image_paths


def camera_geometry(
    camera_archive: Path, count: int, target: tuple[float, float, float]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Load camera matrices from a .npz archive and compute camera centers and directions from a target point.
    Returns to tuples of size (N, 3) where N is the number of cameras.
        - centers: 3D coordinates of each camera center in world space.
        - directions: normalized direction vectors pointing from each target to the camera.
    """
    centers = []
    for i, P in enumerate(camera_projections(camera_archive, range(count))):
        # Recover the camera center using SVD
        # P @ C = 0, where C is the camera center in homogeneous coordinates
        # Last row of V^T from SVD of P gives the null space, which corresponds to the camera center
        _, _, vh = np.linalg.svd(P)
        homogeneous = vh[-1]

        if abs(homogeneous[3]) < 1e-10:
            raise ValueError(f"Camera {i} has no finite center")

        # Convert from homogeneous to 3D coordinates
        centers.append(homogeneous[:3] / homogeneous[3])

    # Calculate each direction from the target to the camera center and normalize
    centers = np.asarray(centers, dtype=float)
    directions = centers - np.asarray(target, dtype=float)
    lengths = np.linalg.norm(directions, axis=1)
    if np.any(lengths < 1e-9):
        raise ValueError("Camera lies at the requested object center")
    return centers, directions / lengths[:, None]


def camera_projections(
    camera_archive: Path, indices: Iterable[int] | None = None
) -> Iterator[np.ndarray]:
    """Read the 3 x 4 projection for each requested camera, or all cameras."""
    with np.load(camera_archive, allow_pickle=False) as arrays:
        if indices is None:
            indices = range(sum(key.startswith("scale_mat_") for key in arrays.files))

        for i in indices:
            try:
                # Load the projection matrix P = K[R | t] = world_mat @ scale_mat
                P = (arrays[f"world_mat_{i}"] @ arrays[f"scale_mat_{i}"])[:3, :4]
            except KeyError as error:
                raise ValueError(f"Missing calibrated camera {i}") from error
            yield P


def nearest_selected_views(directions: np.ndarray, eligible: np.ndarray, selected: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the nearest selected camera and their angle for every eligible camera."""
    eligible = np.asarray(eligible)
    selected = np.asarray(selected)    
    
    angles = angular_distances(directions[eligible], directions[selected])
    
    nearest = angles.argmin(axis=1)
    nearest_cameras = selected[nearest]
    nearest_angles = angles[np.arange(len(eligible)), nearest]

    selected_mask = np.isin(eligible, selected)
    nearest_cameras[selected_mask] = eligible[selected_mask]
    nearest_angles[selected_mask] = 0.0

    return nearest_cameras, nearest_angles

    
def angular_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Compute pairwise angular distances in degrees.

    a: (M, 3) unit vectors
    b: (N, 3) unit vectors

    Returns an (M, N) matrix of angles.
    """
    cosine = a @ b.T
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def camera_coverage(directions: np.ndarray, eligible: np.ndarray, selected: np.ndarray) -> pd.DataFrame:
    """
    Find the nearest selected camera for every eligible camera.
    Return a DataFrame showing the eligible camera, its nearest selected camera, 
    and the angular distance between them in degrees.
    """
    nearest, angles = nearest_selected_views(directions, eligible, selected)

    return pd.DataFrame({
        "camera": eligible,
        "nearest_camera": nearest,
        "angle": angles
    })
