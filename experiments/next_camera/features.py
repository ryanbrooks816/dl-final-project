"""Candidate features for sequential silhouette acquisition, using only the current hull."""

import numpy as np
from scipy.ndimage import binary_erosion


POSE_NAMES = (
    "selected_count",
    "elevation_rad",
    "nearest_angle_rad",
    "mean_angle_rad",
    "nearest_axis_angle_rad",
    "mean_axis_angle_rad",
    "nearest_elevation_gap_rad",
)
SHAPE_NAMES = (
    "hull_domain_fraction",
    "in_frame_fraction",
    "footprint_image_fraction",
    "erosion_one_carve_fraction",
    "erosion_two_carve_fraction",
    "mean_bin_voxels",
    "bin_voxel_count_cv",
    "footprint_axis_ratio",
    "depth_std",
    "axial_variance_fraction",
)


class FeatureGrid:
    """Index half-ball voxel centers in each camera image and its coarse outline grid."""

    def __init__(self, projections, directions, image_shape, resolution=48):
        projections = np.asarray(projections, dtype=np.float64)
        directions = np.asarray(directions, dtype=np.float64)
        if projections.ndim != 3 or projections.shape[1:] != (3, 4):
            raise ValueError("projections must have shape (N, 3, 4)")
        if directions.shape != (len(projections), 3):
            raise ValueError("directions must have shape (N, 3)")
        direction_lengths = np.linalg.norm(directions, axis=1, keepdims=True)
        if (
            not np.isfinite(projections).all()
            or not np.isfinite(direction_lengths).all()
            or np.any(direction_lengths == 0)
        ):
            raise ValueError("Cameras must have finite projections and nonzero finite directions")
        self.directions = directions / direction_lengths
        self.elevations = np.arcsin(np.clip(self.directions[:, 2], -1, 1))
        self.image_shape = tuple(image_shape)
        height, width = self.image_shape
        if not all(
            isinstance(extent, (int, np.integer)) and extent > 0 for extent in (height, width)
        ):
            raise ValueError("Image shape must have two positive integer dimensions")
        if not isinstance(resolution, (int, np.integer)) or resolution < 4:
            raise ValueError("Resolution must be an integer of at least four")

        grid_centers = (np.arange(resolution) + 0.5) * (2.0 / resolution) - 1
        lattice_points = np.stack(
            np.meshgrid(
                grid_centers, grid_centers, grid_centers[grid_centers >= 0], indexing="ij"
            ),
            axis=-1,
        )
        self._domain = (lattice_points * lattice_points).sum(axis=-1) <= 1
        self.points = lattice_points[self._domain]

        self._index_camera_projections(projections)

    def _index_camera_projections(self, projections):
        height, width = self.image_shape
        longest_bin_count = min(32, max(height, width))
        bin_rows = max(1, round(longest_bin_count * height / max(height, width)))
        bin_columns = max(1, round(longest_bin_count * width / max(height, width)))
        self._bin_count = bin_rows * bin_columns
        row_indices, column_indices = np.indices((bin_rows, bin_columns))
        self._bin_centers = np.stack(
            ((column_indices + 0.5) / bin_columns, (row_indices + 0.5) / bin_rows), -1
        ).reshape(-1, 2)
        self._pixel_by_camera = np.full((len(projections), len(self.points)), -1, dtype=np.int32)
        self._bin_by_camera = np.full(self._pixel_by_camera.shape, self._bin_count, dtype=np.int16)
        for camera_id, projection in enumerate(projections):
            image_homogeneous = self.points @ projection[:, :3].T + projection[:, 3]
            camera_depth = image_homogeneous[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                image_xy = image_homogeneous[:, :2] / camera_depth[:, None]
            inside_image = (
                (camera_depth > 0)
                & (image_xy[:, 0] >= -0.5)
                & (image_xy[:, 0] < width - 0.5)
                & (image_xy[:, 1] >= -0.5)
                & (image_xy[:, 1] < height - 0.5)
            )
            pixel_x, pixel_y = np.floor(image_xy[inside_image] + 0.5).astype(np.int32).T
            self._pixel_by_camera[camera_id, inside_image] = pixel_y * width + pixel_x
            self._bin_by_camera[camera_id, inside_image] = (
                pixel_y * bin_rows // height
            ) * bin_columns + (pixel_x * bin_columns // width)

    def mask_cone(self, view_id, mask):
        """Backproject a supplied 2D mask; behind-camera and off-image cells are empty."""
        mask = np.asarray(mask)
        if mask.shape != self.image_shape:
            raise ValueError(f"Expected mask shape {self.image_shape}, got {mask.shape}")
        if mask.dtype != np.bool_:
            if not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 255:
                raise ValueError("Use Boolean, [0, 1] or [0, 255] masks")
            mask = mask >= (0.5 if mask.max() <= 1 else 128)
        flat_pixel_ids = self._pixel_by_camera[view_id]
        inside_image = flat_pixel_ids >= 0
        foreground_cone = np.zeros(len(self.points), dtype=bool)
        foreground_cone[inside_image] = mask.reshape(-1)[flat_pixel_ids[inside_image]]
        return foreground_cone

    def pose_features(self, selected, candidates):
        """Compute pose-only columns without reading the occupancy or a mask."""
        selected = np.asarray(list(selected), dtype=np.intp)
        candidates = np.asarray(list(candidates), dtype=np.intp)
        selected_count = np.full(len(candidates), len(selected))
        candidate_elevations = self.elevations[candidates]
        if not len(selected):
            empty_distances = np.zeros((len(candidates), 5))
            return np.column_stack((selected_count, candidate_elevations, empty_distances)).astype(
                np.float32
            )

        view_cosines = np.clip(self.directions[candidates] @ self.directions[selected].T, -1, 1)
        view_angles = np.arccos(view_cosines)
        unsigned_axis_angles = np.arccos(abs(view_cosines))
        elevation_gaps = abs(candidate_elevations[:, None] - self.elevations[selected])
        return np.column_stack(
            (
                selected_count,
                candidate_elevations,
                view_angles.min(axis=1),
                view_angles.mean(axis=1),
                unsigned_axis_angles.min(axis=1),
                unsigned_axis_angles.mean(axis=1),
                elevation_gaps.min(axis=1),
            )
        ).astype(np.float32)

    def _visible_bin_counts(self, camera_bins, voxel_indices):
        # Out-of-frame projections land in one extra bin at the end of the array.
        counts = np.bincount(camera_bins[voxel_indices], minlength=self._bin_count + 1)
        return counts[: self._bin_count]

    def features(self, occupied, selected, candidates):
        """One row per candidate, with pose columns followed by current-hull columns.

        Erosion fractions give the proportion of current voxels in visible bins
        where the eroded hull has no projection. These describe sensitivity to
        hypothetical erosions. They use no candidate silhouettes or ground truth.
        """
        occupied = np.asarray(occupied)
        if occupied.dtype != np.bool_ or occupied.shape != (len(self.points),):
            raise ValueError("occupied must be a Boolean vector matching grid.points")
        candidates = np.asarray(list(candidates), dtype=np.intp)
        pose_columns = self.pose_features(selected, candidates)
        shape_columns = {name: np.zeros(len(candidates), dtype=np.float32) for name in SHAPE_NAMES}
        hull_indices = np.flatnonzero(occupied)
        if len(candidates) == 0 or len(hull_indices) == 0:
            return np.column_stack((pose_columns, *(shape_columns[name] for name in SHAPE_NAMES)))

        hull_grid = np.zeros(self._domain.shape, dtype=bool)
        hull_grid[self._domain] = occupied
        eroded_once = binary_erosion(hull_grid)
        eroded_twice = binary_erosion(eroded_once)
        inner_once_indices = np.flatnonzero(eroded_once[self._domain])
        inner_twice_indices = np.flatnonzero(eroded_twice[self._domain])
        hull_points = self.points[hull_indices]
        centered_points = hull_points - hull_points.mean(axis=0)
        hull_covariance = centered_points.T @ centered_points / len(hull_points)
        total_variance = max(np.trace(hull_covariance), 1e-12)
        axis_variance = np.maximum(
            0,
            np.einsum(
                "ij,jk,ik->i",
                self.directions[candidates],
                hull_covariance,
                self.directions[candidates],
            ),
        )
        shape_columns["hull_domain_fraction"][:] = len(hull_indices) / len(occupied)
        shape_columns["depth_std"][:] = np.sqrt(axis_variance)
        shape_columns["axial_variance_fraction"][:] = axis_variance / total_variance
        for candidate_row, camera_id in enumerate(candidates):
            projected_bins = self._bin_by_camera[camera_id]
            voxels_per_bin = self._visible_bin_counts(projected_bins, hull_indices)
            footprint_bins = voxels_per_bin > 0
            occupied_bin_counts = voxels_per_bin[footprint_bins]
            if len(occupied_bin_counts) == 0:
                continue
            inside_once_counts = self._visible_bin_counts(projected_bins, inner_once_indices)
            inside_twice_counts = self._visible_bin_counts(projected_bins, inner_twice_indices)
            shape_columns["in_frame_fraction"][candidate_row] = occupied_bin_counts.sum() / len(
                hull_indices
            )
            shape_columns["footprint_image_fraction"][candidate_row] = (
                len(occupied_bin_counts) / self._bin_count
            )
            shape_columns["erosion_one_carve_fraction"][candidate_row] = voxels_per_bin[
                inside_once_counts == 0
            ].sum() / len(hull_indices)
            shape_columns["erosion_two_carve_fraction"][candidate_row] = voxels_per_bin[
                inside_twice_counts == 0
            ].sum() / len(hull_indices)
            shape_columns["mean_bin_voxels"][candidate_row] = occupied_bin_counts.mean()
            shape_columns["bin_voxel_count_cv"][candidate_row] = (
                occupied_bin_counts.std() / occupied_bin_counts.mean()
            )
            outline_bin_centers = self._bin_centers[footprint_bins]
            outline_bin_centers = outline_bin_centers - outline_bin_centers.mean(axis=0)
            footprint_eigenvalues = np.maximum(
                np.linalg.eigvalsh(outline_bin_centers.T @ outline_bin_centers), 0
            )
            if footprint_eigenvalues[1] > 0:
                shape_columns["footprint_axis_ratio"][candidate_row] = np.sqrt(
                    footprint_eigenvalues[0] / footprint_eigenvalues[1]
                )
        return np.column_stack((pose_columns, *(shape_columns[name] for name in SHAPE_NAMES)))
