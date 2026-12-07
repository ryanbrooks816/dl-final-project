"""Reconstruct NaturalTransRecon synthetic scenes from ten annotated silhouettes."""

import argparse
import csv
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from config import NTR_SYN_ROOT

from team_views import camera_geometry, camera_projections, choose_views, nearest_selected_views
from visual_hull import SilhouetteCarver, SurfaceReference, VoxelGrid, mesh_from_occupancy, touches_boundary


STRATEGIES = ("uniform", "elevation", "random", "clustered")
TARGET = (0.0, 0.0, 0.5)
GRID_LOW = (-1.05, -1.05, -1.05)
GRID_HIGH = (1.05, 1.05, 1.05)
CAMERAS_PER_TRIAL = 10
HOLDOUT_COUNT = 4


def read_mask(path):
    with Image.open(path) as image:
        mask = np.asarray(image.convert("L")) >= 128
    if not mask.any() or mask.all():
        raise ValueError(f"Expected a nonempty foreground and background in {path}")
    return mask


def project_mesh(vertices, faces, projection, mask_shape, max_side=384):
    """Rasterize a mesh silhouette in the given camera for a held-out comparison."""
    image_height, image_width = mask_shape
    resize_factor = min(1.0, max_side / max(image_height, image_width))
    output_size = (round(image_width * resize_factor), round(image_height * resize_factor))
    projected_vertices = vertices @ projection[:, :3].T + projection[:, 3]
    depths = projected_vertices[:, 2]
    if np.any(depths <= 0):
        raise ValueError("Diagnostic camera does not see the entire mesh in front of it")
    pixel_centers = projected_vertices[:, :2] / depths[:, None]
    scale_xy = np.array(output_size) / [image_width, image_height]
    resized_centers = np.rint((pixel_centers + 0.5) * scale_xy - 0.5).astype(int)
    silhouette = Image.new("1", output_size)
    brush = ImageDraw.Draw(silhouette)
    for triangle in resized_centers[faces].reshape(-1, 6).tolist():
        brush.polygon(triangle, fill=1)
    return np.asarray(silhouette, dtype=bool)


def resized_mask(mask, shape):
    image = Image.fromarray(mask)
    height, width = shape
    resized = image.resize((width, height), Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=bool)


def write_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def scene_sha256(paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def above_ground_unit_sphere(grid):
    x, y, z = grid.axes
    radius_squared = x[:, None, None] ** 2 + y[None, :, None] ** 2 + z[None, None, :] ** 2
    return (radius_squared <= 1.0) & (z >= 0)


def prepare_silhouettes(grid, mask_paths, projections, held_out, vertices, faces):
    """Reserve the holdout masks for alignment checks, and carve with the rest."""
    silhouette_carver = SilhouetteCarver(grid)
    alignment_by_camera = {}
    example_camera = held_out[0]
    for camera_id, (mask_path, projection) in enumerate(zip(mask_paths, projections)):
        mask = read_mask(mask_path)
        if camera_id not in held_out:
            silhouette_carver.add_view(camera_id, projection, mask)
            continue

        reference_silhouette = project_mesh(vertices, faces, projection, mask.shape)
        annotation = resized_mask(mask, reference_silhouette.shape)
        overlap = (annotation & reference_silhouette).sum()
        union = (annotation | reference_silhouette).sum()
        alignment_by_camera[camera_id] = float(overlap / union)
        if camera_id == example_camera:
            example_annotation = annotation
            example_shape = mask.shape

    return silhouette_carver, alignment_by_camera, example_annotation, example_shape


def measure_selection(occupancy, vertices, faces, prior_active, reference, directions, eligible, chosen):
    surface_errors = reference.compare(vertices, faces)
    _, angular_gaps = nearest_selected_views(directions, eligible, chosen)
    return {
        "coverage_gap_deg": float(angular_gaps.max()),
        **surface_errors,
        "error_pct_diagonal": 100 * surface_errors["chamfer_normalized"],
        "scene_prior_active": prior_active,
        "touches_grid_boundary": touches_boundary(occupancy),
    }


def evaluate_scene(scene, grid, samples, seeds, out, subsets):
    camera_path = scene / "cameras_sphere.npz"
    mesh_path = scene / "gt.ply"
    with np.load(camera_path, allow_pickle=False) as calibration:
        camera_count = sum(key.startswith("world_mat_") for key in calibration.files)
    if camera_count < CAMERAS_PER_TRIAL + HOLDOUT_COUNT:
        raise ValueError("At least 14 calibrated images are needed for this protocol")

    mask_paths = [scene / "mask" / f"{camera:03d}.png" for camera in range(camera_count)]
    reference_mesh = trimesh.load(mesh_path, force="mesh", process=False)
    reference_vertices = np.asarray(reference_mesh.vertices)
    reference_faces = np.asarray(reference_mesh.faces)
    surface_reference = SurfaceReference(reference_vertices, reference_faces, sample_count=samples, seed=0)

    holdout_random = np.random.default_rng(0)
    held_out = sorted(holdout_random.choice(camera_count, HOLDOUT_COUNT, replace=False).tolist())
    eligible = np.setdiff1d(np.arange(camera_count), held_out)
    _, directions = camera_geometry(camera_path, camera_count, TARGET)
    projections = list(camera_projections(camera_path, range(camera_count)))
    # Both signs give the same pixel coordinates. Carving expects positive depth.
    for camera_id, projection in enumerate(projections):
        if (projection @ [*TARGET, 1.0])[2] < 0:
            projections[camera_id] = -projection

    carver, alignment, example_annotation, example_shape = prepare_silhouettes(
        grid, mask_paths, projections, held_out, reference_vertices, reference_faces
    )
    if min(alignment.values()) < 0.85:
        raise ValueError(f"Verify camera, mask and mesh alignment in {scene}: {alignment}")
    print(
        f"{scene.name}: {camera_count} views, reference reprojection IoU "
        f"{min(alignment.values()):.3f}–{max(alignment.values()):.3f}",
        flush=True,
    )

    scene_domain = above_ground_unit_sphere(grid)
    example_projection = projections[held_out[0]]
    example_profiles = {"annotation": example_annotation}
    measurements_by_selection = {}
    trials = []
    for strategy in STRATEGIES:
        for seed in range(seeds):
            if subsets is None:
                selection = choose_views(directions, eligible, CAMERAS_PER_TRIAL, strategy, seed)
            else:
                selection = np.array(subsets[scene.name, strategy, seed], dtype=int)
            camera_ids = tuple(map(int, selection))
            distinct_ids = set(camera_ids)
            if len(camera_ids) != CAMERAS_PER_TRIAL or len(distinct_ids) != CAMERAS_PER_TRIAL:
                raise ValueError(f"Expected ten distinct cameras, got {camera_ids}")
            if not distinct_ids.issubset(eligible):
                raise ValueError(f"Selection includes an ineligible camera: {camera_ids}")

            needs_measurement = camera_ids not in measurements_by_selection
            if needs_measurement or seed == 0:
                occupancy = carver.carve(camera_ids)
                prior_active = bool(np.any(occupancy & ~scene_domain))
                occupancy &= scene_domain
                hull_vertices, hull_faces = mesh_from_occupancy(grid, occupancy)
                if not len(hull_faces):
                    raise ValueError(f"Empty hull for {scene.name}, {camera_ids}")
                if needs_measurement:
                    measurements_by_selection[camera_ids] = measure_selection(
                        occupancy, hull_vertices, hull_faces, prior_active, surface_reference,
                        directions, eligible, selection,
                    )
                if seed == 0:
                    example_profiles[strategy] = project_mesh(
                        hull_vertices, hull_faces, example_projection, example_shape
                    )

            trials.append({
                "scene": scene.name,
                "strategy": strategy,
                "seed": seed,
                "selected_ids": " ".join(map(str, camera_ids)),
                **measurements_by_selection[camera_ids],
            })
        print(f"  {strategy} complete", flush=True)

    np.savez_compressed(out / f"{scene.name}_profiles.npz", **example_profiles)
    reference_self_score = surface_reference.compare(reference_vertices, reference_faces)
    metadata = {
        "scene": scene.name,
        "camera_count": camera_count,
        "held_out": held_out,
        "example_camera": held_out[0],
        "gt_projection_iou": alignment,
        "self_sample_error_pct": 100 * reference_self_score["chamfer_normalized"],
        "input_sha256": scene_sha256([camera_path, mesh_path, *mask_paths]),
    }
    return trials, metadata


def read_subsets(manifest_path):
    subsets = {}
    with manifest_path.open(newline="") as manifest:
        for row in csv.DictReader(manifest):
            trial_key = (row["scene"], row["strategy"], int(row["seed"]))
            if trial_key in subsets:
                raise ValueError(f"Duplicate manifest key {trial_key}")
            subsets[trial_key] = [int(camera_id) for camera_id in row["selected_ids"].split()]
    return subsets


def summarize_trials(trials, scene_records):
    summaries = []
    for scene in scene_records:
        for strategy in STRATEGIES:
            group = [
                trial for trial in trials
                if trial["scene"] == scene["scene"] and trial["strategy"] == strategy
            ]
            errors = [trial["error_pct_diagonal"] for trial in group]
            summaries.append({
                "scene": scene["scene"],
                "strategy": strategy,
                "seeds": len(group),
                "unique_subsets": len({trial["selected_ids"] for trial in group}),
                "mean_gap_deg": np.mean([trial["coverage_gap_deg"] for trial in group]),
                "mean_error_pct": np.mean(errors),
                "min_error_pct": min(errors),
                "max_error_pct": max(errors),
                "prior_active_trials": sum(trial["scene_prior_active"] for trial in group),
                "boundary_trials": sum(trial["touches_grid_boundary"] for trial in group),
            })
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scenes", nargs="*", type=Path, default=[NTR_SYN_ROOT / "pig", NTR_SYN_ROOT / "dog"],
        help="Official synthetic scene folders",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=160)
    parser.add_argument("--samples", type=int, default=50000)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--subsets", type=Path, help="Replay exact camera IDs from a trials or manifest CSV")
    args = parser.parse_args()
    if min(args.resolution, args.samples, args.seeds) < 1:
        parser.error("resolution, samples and seeds must be positive")

    subsets = read_subsets(args.subsets) if args.subsets else None
    args.out.mkdir(parents=True, exist_ok=True)
    grid = VoxelGrid(GRID_LOW, GRID_HIGH, args.resolution)
    trials = []
    scene_records = []
    for scene_path in args.scenes:
        scene_trials, scene_record = evaluate_scene(
            scene_path, grid, args.samples, args.seeds, args.out, subsets
        )
        trials.extend(scene_trials)
        scene_records.append(scene_record)
    write_rows(args.out / "trials.csv", trials)
    write_rows(args.out / "summary.csv", summarize_trials(trials, scene_records))

    packages = ["numpy", "scipy", "scikit-image", "trimesh", "Pillow", "matplotlib"]
    settings = {
        "resolution": args.resolution,
        "surface_samples_per_mesh": args.samples,
        "selection_seeds": list(range(args.seeds)),
        "grid_lower": GRID_LOW,
        "grid_upper": GRID_HIGH,
        "domain": "unit sphere, z >= 0",
        "subsets_source": args.subsets.name if args.subsets else "team selection code",
        "python": platform.python_version(),
        "packages": {package: version(package) for package in packages},
        "scenes": scene_records,
    }
    (args.out / "protocol.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
