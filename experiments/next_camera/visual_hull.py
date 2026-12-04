"""CPU silhouette carving and sampled mesh-surface evaluation."""

from collections.abc import Iterable
from numbers import Integral

import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes


class VoxelGrid:
    """A fixed XYZ lattice. Bounds are outer cell edges in camera world units."""

    def __init__(self, lower, upper, resolution: int):
        self.lower = np.array(lower, dtype=float)
        self.upper = np.array(upper, dtype=float)
        if self.lower.shape != (3,) or self.upper.shape != (3,):
            raise ValueError("Grid bounds must have three coordinates")
        if not np.all(np.isfinite([self.lower, self.upper])) or np.any(self.upper <= self.lower):
            raise ValueError("Grid bounds must be finite and increasing on every axis")
        if not isinstance(resolution, Integral) or resolution < 2:
            raise ValueError("resolution must be an integer of at least two")
        self.shape = (int(resolution),) * 3
        self.spacing = (self.upper - self.lower) / resolution
        self.axes = tuple(
            lower_edge + (np.arange(resolution) + 0.5) * cell_width
            for lower_edge, cell_width in zip(self.lower, self.spacing)
        )


class SilhouetteCarver:
    """Cache one packed silhouette cone per view and intersect selected cones."""

    def __init__(self, grid: VoxelGrid):
        self.grid = grid
        self._cones = {}

    def add_view(self, camera_id: int, projection, mask):
        """Project voxel centers with P, using a positive-forward camera convention.

        Integer image coordinates are pixel centers. Nearest-pixel sampling uses
        a half-pixel image footprint. Outside-image and behind-camera voxels are
        empty. Pass a 2D foreground mask with zero background.
        """
        if camera_id in self._cones:
            raise ValueError(f"Camera {camera_id} has already been added")
        projection = np.asarray(projection, dtype=float)
        if projection.shape != (3, 4) or not np.isfinite(projection).all():
            raise ValueError("Expected a finite 3 x 4 projection matrix")
        mask = np.asarray(mask)
        if mask.ndim != 2 or not mask.size:
            raise ValueError("Expected a nonempty 2D foreground mask")
        if not np.issubdtype(mask.dtype, np.bool_):
            if not np.issubdtype(mask.dtype, np.number) or not np.isfinite(mask).all():
                raise ValueError("Expected a finite numeric or Boolean mask")
            mask = mask != 0

        x_axis, y_axis, z_axis = self.grid.axes
        centers_y = y_axis[None, :, None]
        centers_z = z_axis[None, None, :]
        height, width = mask.shape
        cone = np.empty(self.grid.shape, dtype=bool)
        # Bound temporary arrays even when experimenting with finer grids.
        slab_size = max(1, 262144 // (len(y_axis) * len(z_axis)))
        for start in range(0, len(x_axis), slab_size):
            slab_slice = slice(start, start + slab_size)
            slab_x = x_axis[slab_slice, None, None]
            pixel_x, pixel_y, depth = (
                x_weight * slab_x + y_weight * centers_y + z_weight * centers_z + translation
                for x_weight, y_weight, z_weight, translation in projection
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                pixel_x /= depth
                pixel_y /= depth
            inside_image = (
                (depth > 0)
                & (pixel_x >= -0.5)
                & (pixel_x < width - 0.5)
                & (pixel_y >= -0.5)
                & (pixel_y < height - 0.5)
            )
            columns = np.floor(pixel_x[inside_image] + 0.5).astype(np.intp)
            rows = np.floor(pixel_y[inside_image] + 0.5).astype(np.intp)
            slab_occupancy = np.zeros_like(inside_image)
            slab_occupancy[inside_image] = mask[rows, columns]
            cone[slab_slice] = slab_occupancy
        self._cones[camera_id] = np.packbits(cone)

    def carve(self, selected_ids: Iterable[int]) -> np.ndarray:
        """Return XYZ Boolean occupancy for a nonempty selection of cached cameras."""
        camera_ids = iter(selected_ids)
        try:
            first_camera = next(camera_ids)
        except StopIteration as exc:
            raise ValueError("Select at least one camera") from exc
        intersecting_bits = self._cones[first_camera].copy()
        for camera_id in camera_ids:
            np.bitwise_and(intersecting_bits, self._cones[camera_id], out=intersecting_bits)
        voxel_count = int(np.prod(self.grid.shape))
        return (
            np.unpackbits(intersecting_bits, count=voxel_count).view(bool).reshape(self.grid.shape)
        )


def touches_boundary(occupancy) -> bool:
    """True if the grid may truncate the hull. Keep this flag with its scores."""
    filled_cells = np.asarray(occupancy, dtype=bool)
    if filled_cells.ndim != 3 or 0 in filled_cells.shape:
        raise ValueError("Expected a nonempty XYZ lattice")
    return any(
        np.any(filled_cells.take(index, axis=axis)) for axis in range(3) for index in (0, -1)
    )


def mesh_from_occupancy(grid: VoxelGrid, occupancy):
    """Marching-cubes vertices/faces in world units, with empty exterior padding.

    The padding closes even a clipped hull at the outer grid bounds. Call
    touches_boundary to identify these finite-box surfaces. Preserve all
    components. An empty intersection returns an empty mesh.
    """
    filled_cells = np.asarray(occupancy, dtype=bool)
    if filled_cells.shape != grid.shape:
        raise ValueError("Occupancy and grid shapes differ")
    if not filled_cells.any():
        return np.empty((0, 3), dtype=float), np.empty((0, 3), dtype=np.intp)
    padded_grid = np.pad(filled_cells, 1, constant_values=False)
    vertices, faces, _, _ = marching_cubes(
        padded_grid, level=0.5, spacing=tuple(grid.spacing), allow_degenerate=False
    )
    vertices = vertices.astype(float) + grid.lower - 0.5 * grid.spacing
    # A negative signed volume means the extracted faces point inward.
    corners_a, corners_b, corners_c = (
        vertices[faces[:, corner]] - grid.lower for corner in range(3)
    )
    if np.einsum("ij,ij->", corners_a, np.cross(corners_b, corners_c)) < 0:
        faces = faces[:, ::-1].copy()
    return vertices, faces


def _sample_surface(vertices, faces, count, rng):
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Expected finite 3D vertices")
    if faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer):
        raise ValueError("Expected triangular integer faces")
    if faces.size == 0:
        return np.empty((0, 3), dtype=float)
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Face indices exceed mesh vertex bounds")
    corner_a, corner_b, corner_c = (vertices[faces[:, corner]] for corner in range(3))
    area_weights = np.linalg.norm(np.cross(corner_b - corner_a, corner_c - corner_a), axis=1)
    if not area_weights.any():
        return np.empty((0, 3), dtype=float)
    sampled_faces = rng.choice(len(faces), size=count, p=area_weights / area_weights.sum())
    barycentric_radius = np.sqrt(rng.random((count, 1)))
    edge_fraction = rng.random((count, 1))
    return (1 - barycentric_radius) * corner_a[sampled_faces] + barycentric_radius * (
        (1 - edge_fraction) * corner_b[sampled_faces] + edge_fraction * corner_c[sampled_faces]
    )


class SurfaceReference:
    """A fixed ground-truth surface sample and KD-tree shared across trials."""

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
        """Bidirectional mean unsquared nearest-sample distances; lower is better.

        'chamfer' is half the sum of the two directional means in scene units.
        'chamfer_normalized' divides this by the ground-truth bounding-box
        diagonal. Independent fixed random streams give a sampling floor even
        for identical geometry. Empty or zero-area predictions yield NaNs.
        """
        sample_points = _sample_surface(
            vertices, faces, self.sample_count, np.random.default_rng([self.seed, 1])
        )
        if not len(sample_points):
            return dict.fromkeys(
                ("pred_to_gt", "gt_to_pred", "chamfer", "chamfer_normalized"), np.nan
            )
        pred_to_gt = float(self._tree.query(sample_points)[0].mean())
        gt_to_pred = float(cKDTree(sample_points).query(self.points)[0].mean())
        chamfer = (pred_to_gt + gt_to_pred) / 2
        return {
            "pred_to_gt": pred_to_gt,
            "gt_to_pred": gt_to_pred,
            "chamfer": chamfer,
            "chamfer_normalized": chamfer / self.diagonal,
        }
