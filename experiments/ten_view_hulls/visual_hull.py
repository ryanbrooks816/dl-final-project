"""Carve a visual hull from silhouettes and measure its surface against a reference mesh."""

from collections.abc import Iterable
from numbers import Integral

import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes


class VoxelGrid:
    """A regular XYZ grid. The lower and upper bounds are outer cell edges."""

    def __init__(self, lower, upper, resolution: int):
        self.lower = np.array(lower, dtype=float)
        self.upper = np.array(upper, dtype=float)
        if self.lower.shape != (3,) or self.upper.shape != (3,):
            raise ValueError("Grid bounds must have three coordinates")
        if not np.isfinite([self.lower, self.upper]).all() or np.any(self.upper <= self.lower):
            raise ValueError("Grid bounds must be finite and increasing on every axis")
        if not isinstance(resolution, Integral) or resolution < 2:
            raise ValueError("resolution must be an integer of at least two")

        self.shape = (int(resolution),) * 3
        self.spacing = (self.upper - self.lower) / resolution
        cell_centers = np.arange(resolution) + 0.5
        self.axes = tuple(
            lower_edge + cell_centers * cell_width
            for lower_edge, cell_width in zip(self.lower, self.spacing)
        )


class SilhouetteCarver:
    """Project a grid into each mask once, then intersect the selected silhouette cones."""

    def __init__(self, grid: VoxelGrid):
        self.grid = grid
        self._cones = {}

    def add_view(self, camera_id: int, projection, mask):
        """Record which voxels are in front of this camera and project onto its foreground."""
        if camera_id in self._cones:
            raise ValueError(f"Camera {camera_id} has already been added")
        projection = np.asarray(projection, dtype=float)
        if projection.shape != (3, 4) or not np.isfinite(projection).all():
            raise ValueError("Expected a finite 3 x 4 projection matrix")
        mask = np.asarray(mask)
        if mask.ndim != 2 or not mask.size:
            raise ValueError("Expected a nonempty 2D foreground mask")
        if mask.dtype != np.bool_:
            if not np.issubdtype(mask.dtype, np.number) or not np.isfinite(mask).all():
                raise ValueError("Expected a finite numeric or Boolean mask")
            mask = mask != 0

        x_axis, y_axis, z_axis = self.grid.axes
        y = y_axis[None, :, None]
        z = z_axis[None, None, :]
        image_height, image_width = mask.shape
        silhouette_cone = np.empty(self.grid.shape, dtype=bool)
        # Limit the number of coordinates projected at once for fine voxel grids.
        planes_per_chunk = max(1, 262144 // (len(y_axis) * len(z_axis)))
        for first_plane in range(0, len(x_axis), planes_per_chunk):
            planes = slice(first_plane, first_plane + planes_per_chunk)
            x = x_axis[planes, None, None]
            column, row, depth = (
                weights[0] * x + weights[1] * y + weights[2] * z + weights[3]
                for weights in projection
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                column /= depth
                row /= depth
            # Integer coordinates are pixel centers; each pixel extends half a pixel either way.
            in_frame = (
                (depth > 0)
                & (column >= -0.5) & (column < image_width - 0.5)
                & (row >= -0.5) & (row < image_height - 0.5)
            )
            pixel_columns = np.floor(column[in_frame] + 0.5).astype(np.intp)
            pixel_rows = np.floor(row[in_frame] + 0.5).astype(np.intp)
            foreground = np.zeros_like(in_frame)
            foreground[in_frame] = mask[pixel_rows, pixel_columns]
            silhouette_cone[planes] = foreground
        self._cones[camera_id] = np.packbits(silhouette_cone)

    def carve(self, selected_ids: Iterable[int]) -> np.ndarray:
        """Keep the voxels seen as foreground in every selected camera."""
        selected = iter(selected_ids)
        try:
            first_camera = next(selected)
        except StopIteration as error:
            raise ValueError("Select at least one camera") from error
        intersection = self._cones[first_camera].copy()
        for camera_id in selected:
            intersection &= self._cones[camera_id]
        voxel_count = int(np.prod(self.grid.shape))
        return np.unpackbits(intersection, count=voxel_count).view(bool).reshape(self.grid.shape)


def touches_boundary(occupancy) -> bool:
    """Return whether the grid boundary could truncate this hull."""
    occupied = np.asarray(occupancy, dtype=bool)
    if occupied.ndim != 3 or 0 in occupied.shape:
        raise ValueError("Expected a nonempty XYZ lattice")
    return any(
        occupied.take(face_index, axis=axis).any()
        for axis in range(3)
        for face_index in (0, -1)
    )


def mesh_from_occupancy(grid: VoxelGrid, occupancy):
    """Extract all occupied components as a triangular surface in world coordinates."""
    occupied = np.asarray(occupancy, dtype=bool)
    if occupied.shape != grid.shape:
        raise ValueError("Occupancy and grid shapes differ")
    if not occupied.any():
        return np.empty((0, 3), dtype=float), np.empty((0, 3), dtype=np.intp)
    padded = np.pad(occupied, 1, constant_values=False)
    vertices, faces, _, _ = marching_cubes(
        padded, level=0.5, spacing=tuple(grid.spacing), allow_degenerate=False
    )
    vertices = vertices.astype(float) + grid.lower - 0.5 * grid.spacing
    corner_a, corner_b, corner_c = (vertices[faces[:, corner]] - grid.lower for corner in range(3))
    signed_volume_times_six = np.einsum("ij,ij->", corner_a, np.cross(corner_b, corner_c))
    if signed_volume_times_six < 0:
        faces = faces[:, ::-1].copy()
    return vertices, faces


def _sample_surface(vertices, faces, count, rng):
    """Draw points uniformly over mesh area, including meshes with unequal triangle sizes."""
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Expected finite 3D vertices")
    if faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer):
        raise ValueError("Expected triangular integer faces")
    if not faces.size:
        return np.empty((0, 3), dtype=float)
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Face indices exceed mesh vertex bounds")

    corner_a, corner_b, corner_c = (vertices[faces[:, corner]] for corner in range(3))
    double_areas = np.linalg.norm(np.cross(corner_b - corner_a, corner_c - corner_a), axis=1)
    if not double_areas.any():
        return np.empty((0, 3), dtype=float)
    face_ids = rng.choice(len(faces), size=count, p=double_areas / double_areas.sum())
    distance_from_a = np.sqrt(rng.random((count, 1)))
    position_along_bc = rng.random((count, 1))
    points_on_bc = (1 - position_along_bc) * corner_b[face_ids] + position_along_bc * corner_c[face_ids]
    return (1 - distance_from_a) * corner_a[face_ids] + distance_from_a * points_on_bc


class SurfaceReference:
    """Reuse one reference surface sample and nearest-neighbor tree across trials."""

    def __init__(self, gt_vertices, gt_faces, sample_count: int = 20000, seed: int = 0):
        if not isinstance(sample_count, Integral) or sample_count < 1:
            raise ValueError("sample_count must be a positive integer")
        self.sample_count = int(sample_count)
        self.seed = seed
        self.points = _sample_surface(
            gt_vertices, gt_faces, self.sample_count, np.random.default_rng([seed, 0])
        )
        if not len(self.points):
            raise ValueError("Ground truth must have positive surface area")
        self.diagonal = float(np.linalg.norm(np.ptp(gt_vertices, axis=0)))
        self._tree = cKDTree(self.points)

    def compare(self, vertices, faces) -> dict[str, float]:
        """Average the two directional surface distances and normalize by reference diagonal."""
        predicted_points = _sample_surface(
            vertices, faces, self.sample_count, np.random.default_rng([self.seed, 1])
        )
        if not len(predicted_points):
            return dict.fromkeys(("pred_to_gt", "gt_to_pred", "chamfer", "chamfer_normalized"), np.nan)
        distances_to_reference, _ = self._tree.query(predicted_points)
        distances_to_prediction, _ = cKDTree(predicted_points).query(self.points)
        pred_to_gt = float(distances_to_reference.mean())
        gt_to_pred = float(distances_to_prediction.mean())
        symmetric_distance = (pred_to_gt + gt_to_pred) / 2
        return {
            "pred_to_gt": pred_to_gt,
            "gt_to_pred": gt_to_pred,
            "chamfer": symmetric_distance,
            "chamfer_normalized": symmetric_distance / self.diagonal,
        }
