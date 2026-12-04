"""Smoke test for the acquisition boundary, runnable with python test_features.py."""

import numpy as np

from features import FeatureGrid, POSE_NAMES


def test_unacquired_masks_cannot_change_candidate_features():
    height, width = 48, 64
    directions = np.eye(3)
    projections = []
    for direction in directions:
        forward = -direction
        right = np.roll(direction, 1)
        down = np.cross(forward, right)
        rotation = np.stack([right, down, forward])
        center = direction * 3
        intrinsics = np.array([[46, 0, 32], [0, 46, 24], [0, 0, 1]])
        projections.append(intrinsics @ np.column_stack((rotation, -rotation @ center)))
    grid = FeatureGrid(projections, directions, (height, width), resolution=20)
    pixel_y, pixel_x = np.ogrid[:height, :width]
    acquired_mask = (pixel_x - 32) ** 2 + (pixel_y - 20) ** 2 < 9**2
    occupied = grid.mask_cone(0, acquired_mask)
    assert occupied.any() and not occupied.all()
    features_before = grid.features(occupied, [0], [1, 2])
    np.testing.assert_array_equal(
        grid.pose_features([0], np.array([1, 2])), features_before[:, : len(POSE_NAMES)]
    )
    # Candidate masks may differ while the acquired observations stay identical.
    full_mask = np.ones_like(acquired_mask)
    for view, first_mask, second_mask in [(1, full_mask, ~full_mask), (2, ~full_mask, full_mask)]:
        assert not np.array_equal(
            grid.mask_cone(view, first_mask), grid.mask_cone(view, second_mask)
        )
    features_after = grid.features(occupied, [0], [1, 2])
    np.testing.assert_array_equal(features_before, features_after)
    full_hull_features = grid.features(grid.mask_cone(0, full_mask), [0], [1, 2])
    np.testing.assert_array_equal(
        features_before[:, : len(POSE_NAMES)], full_hull_features[:, : len(POSE_NAMES)]
    )
    assert not np.array_equal(
        features_before[:, len(POSE_NAMES) :], full_hull_features[:, len(POSE_NAMES) :]
    )
    assert np.isfinite(features_after).all()


if __name__ == "__main__":
    test_unacquired_masks_cannot_change_candidate_features()
    print("No-leakage smoke test passed.")
