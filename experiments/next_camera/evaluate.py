"""Score frozen next-view sequences against reference mesh surfaces."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from PIL import Image

from config import NTR_SYN_ROOT

from team_views import camera_projections
from visual_hull import (
    SilhouetteCarver,
    SurfaceReference,
    VoxelGrid,
    mesh_from_occupancy,
    touches_boundary,
)


METHODS = ("uniform", "pose_mlp", "shape_mlp")
BUDGETS = (5, 10)
LABELS = {"uniform": "Uniform", "pose_mlp": "Pose MLP", "shape_mlp": "Shape MLP"}
RESOLUTION = 160
SAMPLE_COUNT = 50000
INK, MUTED_INK, GRID_LINE = "#18313F", "#47616B", "#CCD9DC"
METHOD_COLORS = {"pose_mlp": "#3178A5", "shape_mlp": "#B05B22"}
TARGET = [0.0, 0.0, 0.5, 1.0]


def read_selections(path):
    """Require a complete three-method comparison at every distinct starting camera."""
    selections = defaultdict(dict)
    with path.open(newline="") as stream:
        for record in csv.DictReader(stream):
            scene, seed, method = record["scene"], int(record["seed"]), record["method"]
            if Path(scene).name != scene or scene in ("", ".", ".."):
                raise ValueError(f"Invalid scene name {scene!r}")
            scene_runs = selections[scene]
            view_sequence = tuple(int(view_id) for view_id in record["ordered_ids"].split())
            if method not in METHODS or (seed, method) in scene_runs:
                raise ValueError(f"Unknown or duplicate method in {scene}, seed {seed}: {method}")
            if len(view_sequence) != max(BUDGETS) or len(set(view_sequence)) != len(view_sequence):
                raise ValueError(f"Expected ten distinct cameras in {scene}, {seed}, {method}")
            scene_runs[seed, method] = view_sequence
    if not selections:
        raise ValueError("The selections CSV is empty")
    for scene, scene_runs in selections.items():
        anchors = set()
        for seed in {seed for seed, _ in scene_runs}:
            if any((seed, method) not in scene_runs for method in METHODS):
                raise ValueError(f"Incomplete method triplet in {scene}, seed {seed}")
            matched_starts = {scene_runs[seed, method][:3] for method in METHODS}
            if len(matched_starts) != 1:
                raise ValueError(f"Methods have different starts in {scene}, seed {seed}")
            anchor = scene_runs[seed, "uniform"][0]
            if anchor in anchors:
                raise ValueError(f"Duplicate anchor in {scene}: camera {anchor}")
            anchors.add(anchor)
    return selections


def evaluate_scene(path, runs):
    camera_path = path / "cameras_sphere.npz"
    with np.load(camera_path, allow_pickle=False) as archive:
        camera_ids = {
            int(field.removeprefix("world_mat_"))
            for field in archive.files
            if field.startswith("world_mat_")
        }
    if camera_ids != set(range(len(camera_ids))):
        raise ValueError(f"Nonsequential camera IDs in {path.name}")
    held_out = set(np.random.default_rng(0).choice(len(camera_ids), 4, replace=False).tolist())
    chosen_cameras = sorted({camera for sequence in runs.values() for camera in sequence})
    if not set(chosen_cameras).issubset(camera_ids - held_out):
        raise ValueError(f"Invalid or held-out selection in {path.name}")

    grid = VoxelGrid((-1.05,) * 3, (1.05,) * 3, RESOLUTION)
    x, y, z = grid.axes
    scene_half_ball = (
        x[:, None, None] ** 2 + y[None, :, None] ** 2 + z[None, None, :] ** 2 <= 1
    ) & (z >= 0)
    silhouette_carver = SilhouetteCarver(grid)
    for camera, projection in zip(chosen_cameras, camera_projections(camera_path, chosen_cameras)):
        if (projection @ TARGET)[2] < 0:
            projection = -projection
        with Image.open(path / "mask" / f"{camera:03d}.png") as mask_file:
            mask = np.asarray(mask_file.convert("L")) >= 128
        if not mask.any() or mask.all():
            raise ValueError(f"Invalid silhouette in {path.name}, view {camera}")
        silhouette_carver.add_view(camera, projection, mask)

    truth_mesh = trimesh.load(path / "gt.ply", force="mesh", process=False)
    reference = SurfaceReference(
        truth_mesh.vertices, truth_mesh.faces, sample_count=SAMPLE_COUNT, seed=0
    )
    subset_scores = {}
    trials = []
    for (seed, method), ordered_views in sorted(runs.items()):
        for budget in BUDGETS:
            budget_views = ordered_views[:budget]
            subset_key = tuple(sorted(budget_views))
            if subset_key not in subset_scores:
                occupied_voxels = silhouette_carver.carve(subset_key)
                clipped_to_prior = bool(np.any(occupied_voxels & ~scene_half_ball))
                occupied_voxels &= scene_half_ball
                vertices, faces = mesh_from_occupancy(grid, occupied_voxels)
                surface_distances = reference.compare(vertices, faces)
                if not np.isfinite(surface_distances["chamfer_normalized"]):
                    raise ValueError(
                        f"Empty or invalid surface in {path.name}, cameras {subset_key}"
                    )
                subset_scores[subset_key] = {
                    **surface_distances,
                    "error_pct_diagonal": 100 * surface_distances["chamfer_normalized"],
                    "scene_prior_active": clipped_to_prior,
                    "touches_grid_boundary": touches_boundary(occupied_voxels),
                }
            trials.append(
                {
                    "scene": path.name,
                    "seed": seed,
                    "anchor": ordered_views[0],
                    "method": method,
                    "budget": budget,
                    "start_ids": " ".join(map(str, ordered_views[:3])),
                    "ordered_ids": " ".join(map(str, budget_views)),
                    "subset_ids": " ".join(map(str, subset_key)),
                    **subset_scores[subset_key],
                }
            )
    print(
        f"{path.name}: scored {len(trials)} trials, {len(subset_scores)} unique subsets",
        flush=True,
    )
    return trials, {
        "scene": path.name,
        "camera_count": len(camera_ids),
        "held_out": sorted(held_out),
        "unique_sets_across_methods_and_budgets": len(subset_scores),
        "gt_bbox_diagonal": reference.diagonal,
        "gt_self_sample_error_pct": 100
        * reference.compare(truth_mesh.vertices, truth_mesh.faces)["chamfer_normalized"],
    }


def make_summaries(trials):
    baseline_errors = {
        (trial["scene"], trial["seed"], trial["budget"]): trial["error_pct_diagonal"]
        for trial in trials
        if trial["method"] == "uniform"
    }
    scene_groups = defaultdict(list)
    paired_rows = []
    for trial in trials:
        matched_start = (trial["scene"], trial["seed"], trial["budget"])
        gain_pp = baseline_errors[matched_start] - trial["error_pct_diagonal"]
        scene_groups[trial["scene"], trial["budget"], trial["method"]].append((trial, gain_pp))
        if trial["method"] != "uniform":
            paired_rows.append(
                {
                    **{
                        field: trial[field]
                        for field in (
                            "scene",
                            "seed",
                            "anchor",
                            "start_ids",
                            "budget",
                            "method",
                        )
                    },
                    "uniform_error_pct": baseline_errors[matched_start],
                    "method_error_pct": trial["error_pct_diagonal"],
                    "improvement_pp": gain_pp,
                }
            )
    summary = []
    for (scene, budget, method), group in sorted(scene_groups.items()):
        rows = [trial for trial, _ in group]
        paired_gains = np.array([gain_pp for _, gain_pp in group])
        surface_errors = [trial["error_pct_diagonal"] for trial in rows]
        summary.append(
            {
                "scene": scene,
                "budget": budget,
                "method": method,
                "anchors": len(rows),
                "unique_subsets": len({trial["subset_ids"] for trial in rows}),
                "mean_error_pct": np.mean(surface_errors),
                "min_error_pct": min(surface_errors),
                "max_error_pct": max(surface_errors),
                "mean_improvement_pp": paired_gains.mean(),
                "median_improvement_pp": np.median(paired_gains),
                "wins_vs_uniform": int(sum(paired_gains > 0)),
                "ties_vs_uniform": int(sum(paired_gains == 0)),
                "losses_vs_uniform": int(sum(paired_gains < 0)),
                "prior_active_trials": sum(trial["scene_prior_active"] for trial in rows),
                "boundary_trials": sum(trial["touches_grid_boundary"] for trial in rows),
            }
        )
    return summary, paired_rows


def draw_paired_differences(figure, scenes, paired, mean_by_group, gain_limits):
    for budget_index, budget in enumerate(BUDGETS):
        panel_left = 0.05 + budget_index * 0.47
        figure.text(
            panel_left,
            0.678,
            f"{budget} selected views",
            va="top",
            fontsize=17,
            color=INK,
            weight="bold",
        )
        axes = figure.add_axes([panel_left + 0.072, 0.352, 0.343, 0.267])
        axes.grid(axis="x", color="#E0E8EA", linewidth=0.8)
        axes.axvline(0, color="#6E8790", linewidth=1.5, zorder=1)
        labels = []
        for scene_index, scene in enumerate(scenes):
            start_count = mean_by_group[scene, budget, "uniform"]["anchors"]
            labels.append(f"{scene.title()}\n{start_count} starts")
            for method, method_offset in zip(METHODS[1:], (-0.17, 0.17)):
                matched_rows = sorted(
                    (
                        comparison
                        for comparison in paired
                        if (comparison["scene"], comparison["budget"], comparison["method"])
                        == (scene, budget, method)
                    ),
                    key=lambda comparison: comparison["seed"],
                )
                gain_values = [comparison["improvement_pp"] for comparison in matched_rows]
                offsets = (
                    np.linspace(-0.08, 0.08, len(gain_values))
                    if len(gain_values) > 1
                    else np.zeros(1)
                )
                axes.scatter(
                    gain_values,
                    scene_index + method_offset + offsets,
                    color=METHOD_COLORS[method],
                    alpha=0.70,
                    s=35,
                    edgecolors="none",
                    zorder=2,
                )
                axes.scatter(
                    np.mean(gain_values),
                    scene_index + method_offset,
                    color=INK,
                    marker="D",
                    s=59,
                    edgecolor="white",
                    linewidth=0.75,
                    zorder=3,
                )
        axes.set_yticks(range(len(scenes)), labels)
        axes.set_ylim(len(scenes) - 0.48, -0.48)
        axes.set_xlim(*gain_limits)
        axes.xaxis.set_major_locator(MaxNLocator(nbins=5))
        axes.tick_params(axis="y", length=0, pad=9, labelsize=13, colors=INK)
        axes.tick_params(axis="x", length=0, pad=5, labelsize=12, colors=MUTED_INK)
        for side in ("left", "right", "top"):
            axes.spines[side].set_visible(False)
        axes.spines["bottom"].set_color(GRID_LINE)


def draw_mean_errors(figure, scenes, mean_by_group):
    table_left = 0.235
    scene_column_width = (0.94 - table_left) / len(scenes)
    for scene_index, scene in enumerate(scenes):
        panel_left = table_left + scene_index * scene_column_width
        for budget_index, budget in enumerate(BUDGETS):
            x = panel_left + (budget_index + 0.5) * scene_column_width / 2
            figure.text(
                x,
                0.238,
                f"{scene.title()} · {budget}",
                ha="center",
                va="top",
                fontsize=14,
                color=MUTED_INK,
                weight="bold",
            )
            for method_index, method in enumerate(METHODS):
                error = mean_by_group[scene, budget, method]["mean_error_pct"]
                figure.text(
                    x,
                    0.181 - method_index * 0.042,
                    f"{error:.3f}%",
                    ha="center",
                    va="top",
                    fontsize=15,
                    color=INK,
                )
    for method_index, method in enumerate(METHODS):
        figure.text(
            table_left - 0.02,
            0.181 - method_index * 0.042,
            LABELS[method],
            ha="right",
            va="top",
            fontsize=14,
            color=INK,
        )


def make_figure(path, summary, paired):
    scenes = sorted(
        {row["scene"] for row in summary}, key=lambda scene_name: (scene_name != "pig", scene_name)
    )
    mean_by_group = {(row["scene"], row["budget"], row["method"]): row for row in summary}
    min_gain = min(0.0, min(row["improvement_pp"] for row in paired))
    max_gain = max(0.0, max(row["improvement_pp"] for row in paired))
    axis_padding = max((max_gain - min_gain) * 0.08, 0.002)
    plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.facecolor": "white"})
    figure = plt.figure(figsize=(16, 9), facecolor="white")
    figure.text(
        0.05,
        0.95,
        "Selecting the next camera view",
        va="top",
        fontsize=32,
        weight="bold",
        color=INK,
    )
    figure.text(
        0.05,
        0.875,
        "Each point compares reconstructions from the same three starting views. Diamonds mark the mean across starts.",
        va="top",
        fontsize=17,
        color=MUTED_INK,
    )
    figure.add_artist(
        Line2D([0.05, 0.95], [0.815, 0.815], transform=figure.transFigure, color=GRID_LINE)
    )
    figure.text(
        0.05,
        0.786,
        "Surface error reduction relative to uniform selection",
        va="top",
        fontsize=19,
        color=INK,
        weight="bold",
    )
    figure.text(
        0.05,
        0.740,
        "Percentage points of the ground-truth bounding-box diagonal. Positive values favor the learned policy.",
        va="top",
        fontsize=14,
        color=MUTED_INK,
    )
    legend_markers = [
        Line2D([], [], linestyle="", marker="o", color=METHOD_COLORS[method_index], markersize=7)
        for method_index in METHODS[1:]
    ] + [Line2D([], [], linestyle="", marker="D", color=INK, markersize=6)]
    figure.legend(
        legend_markers,
        ["Pose MLP", "Shape MLP", "Mean"],
        loc="upper right",
        bbox_to_anchor=(0.956, 0.798),
        ncol=3,
        frameon=False,
        fontsize=13,
        labelcolor=MUTED_INK,
        columnspacing=0.9,
        handletextpad=0.25,
    )
    draw_paired_differences(
        figure, scenes, paired, mean_by_group, (min_gain - axis_padding, max_gain + axis_padding)
    )
    figure.add_artist(
        Line2D([0.05, 0.95], [0.294, 0.294], transform=figure.transFigure, color=GRID_LINE)
    )
    figure.text(
        0.05,
        0.268,
        "Mean surface error",
        va="top",
        fontsize=18,
        color=INK,
        weight="bold",
    )
    figure.text(0.05, 0.224, "Percent of mesh diagonal", va="top", fontsize=14, color=MUTED_INK)
    draw_mean_errors(figure, scenes, mean_by_group)
    figure.text(
        0.05,
        0.025,
        "Surface error is symmetric mean nearest-sample distance, normalized by the ground-truth mesh’s bounding-box diagonal.",
        va="bottom",
        fontsize=12,
        color=MUTED_INK,
    )
    figure.savefig(path, dpi=144)
    plt.close(figure)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", default=NTR_SYN_ROOT, type=Path, help="Parent directory of the scene folders"
    )
    parser.add_argument(
        "--selections",
        required=True,
        type=Path,
        help="Frozen sequences from the selection stage",
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    selections = read_selections(args.selections)
    trials, scenes = [], []
    for scene, scene_sequences in selections.items():
        trial_rows, scene_protocol = evaluate_scene(args.data / scene, scene_sequences)
        trials.extend(trial_rows)
        scenes.append(scene_protocol)
    summary, paired = make_summaries(trials)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "trials.csv", trials)
    write_csv(args.out / "summary.csv", summary)
    write_csv(args.out / "paired.csv", paired)
    make_figure(args.out / "next_view_results.png", summary, paired)
    protocol = {
        "resolution": RESOLUTION,
        "bounds_per_axis": [-1.05, 1.05],
        "domain": "unit sphere, z >= 0",
        "sample_count_per_surface": SAMPLE_COUNT,
        "surface_seed": 0,
        "holdout_seed": 0,
        "budgets": list(BUDGETS),
        "scenes": scenes,
        "improvement_pp": "uniform minus learned error, both in percent of the ground-truth bbox diagonal",
        "selections_sha256": hashlib.sha256(args.selections.read_bytes()).hexdigest(),
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    main()
