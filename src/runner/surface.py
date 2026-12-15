"""Surface scores for meshes in the same coordinate system."""


def measure_meshes(pred_path, gt_path, samples=100000, threshold_fraction=0.01, seed=0):
    """Load two mesh files and apply the notebook surface metrics."""
    import trimesh

    predicted = trimesh.load(pred_path, force="mesh", process=False)
    reference = trimesh.load(gt_path, force="mesh", process=False)
    return measure_surfaces(
        predicted, reference, samples=samples, threshold_fraction=threshold_fraction, seed=seed
    )


def measure_surfaces(predicted, reference, *, samples, threshold_fraction, seed):
    """Score the two meshes using sampled nearest neighbors."""
    import numpy as np
    import trimesh
    from scipy.spatial import cKDTree

    if samples < 100 or threshold_fraction <= 0:
        raise ValueError("Use >=100 samples and a positive threshold fraction")
    meshes = (predicted, reference)
    if any(not len(m.faces) or not np.isfinite(m.vertices).all() for m in meshes):
        raise ValueError("Invalid predicted or ground-truth mesh")
    points, normals = [], []
    for mesh in meshes:
        p, face_ids = trimesh.sample.sample_surface(mesh, samples, seed=seed)
        points.append(p)
        normals.append(mesh.face_normals[face_ids])
    d_pred, i_pred = cKDTree(points[1]).query(points[0])
    d_gt, i_gt = cKDTree(points[0]).query(points[1])
    diagonal = float(np.linalg.norm(reference.extents))
    if diagonal <= 0:
        raise ValueError("Ground truth must have nonzero extent")
    threshold = threshold_fraction * diagonal
    precision, recall = float((d_pred <= threshold).mean()), float((d_gt <= threshold).mean())
    return {
        "chamfer_l1": float((d_pred.mean() + d_gt.mean()) / 2),
        "chamfer_l1_over_gt_diagonal": float((d_pred.mean() + d_gt.mean()) / (2 * diagonal)),
        "chamfer_l2_squared": float(((d_pred**2).mean() + (d_gt**2).mean()) / 2),
        "precision": precision,
        "recall": recall,
        "f_score": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "normal_consistency": float(
            (
                np.abs((normals[0] * normals[1][i_pred]).sum(axis=1)).mean()
                + np.abs((normals[1] * normals[0][i_gt]).sum(axis=1)).mean()
            )
            / 2
        ),
        "samples": samples,
        "seed": seed,
        "threshold_fraction": threshold_fraction,
        "threshold": threshold,
        "pred_bounds": predicted.bounds.tolist(),
        "gt_bounds": reference.bounds.tolist(),
        "watertight": bool(predicted.is_watertight),
        "alignment": "none; assumes identical coordinates and scale",
    }
