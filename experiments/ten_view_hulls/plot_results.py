"""Plot surface error and held-out silhouettes for the ten-view experiment."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator


STRATEGIES = ("uniform", "elevation", "random", "clustered")
COLORS = ("#0072B2", "#00866D", "#A55A8E", "#CB5216")
INK = "#172C3A"
MUTED = "#445B65"
OVERLAP, EXCESS, MISSING = "#4C6471", "#EAA64B", "#58BACA"


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def set_error_axis(axes, minimum_error, maximum_error):
    if minimum_error > 0:
        lower_limit = minimum_error / 1.13
        upper_limit = maximum_error * 1.13
        axes.set_xscale("log")
        first_decade = int(np.floor(np.log10(lower_limit)))
        last_decade = int(np.ceil(np.log10(upper_limit)))
        ticks = []
        for exponent in range(first_decade, last_decade + 1):
            for multiplier in (1, 2, 5):
                tick = multiplier * 10.0 ** exponent
                if lower_limit <= tick <= upper_limit:
                    ticks.append(tick)
        axes.set_xticks(ticks)
        axes.xaxis.set_minor_locator(NullLocator())
        axes.set_xlim(lower_limit, upper_limit)
    else:
        axes.set_xlim(0, max(0.01, maximum_error * 1.035))
        axes.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))


def error_panel(fig, panel, rows, summaries, xmin, xmax):
    axes = fig.add_axes(panel)
    axes.set_axisbelow(True)
    axes.grid(axis="x", color="#DCE3E5", linewidth=0.8)
    for strategy_row, (strategy, color) in enumerate(zip(STRATEGIES, COLORS)):
        strategy_trials = sorted(
            (trial for trial in rows if trial["strategy"] == strategy),
            key=lambda trial: int(trial["seed"]),
        )
        errors = [float(trial["error_pct_diagonal"]) for trial in strategy_trials]
        summary = summaries[strategy]
        mean_error = float(summary["mean_error_pct"])
        if len(errors) != int(summary["seeds"]) or not np.isclose(np.mean(errors), mean_error):
            raise ValueError(f"Trial rows do not match the summary for {strategy}")

        # Separate coincident points vertically while retaining their exact error coordinate.
        offsets = np.linspace(-0.20, 0.20, len(errors)) if len(errors) > 1 else np.array([0])
        axes.scatter(errors, strategy_row + offsets, s=25, color=color, alpha=0.68, linewidths=0, zorder=2)
        axes.scatter(mean_error, strategy_row, marker="D", color=INK, edgecolor="white",
                     linewidth=0.8, s=64, zorder=3)
        axes.text(1.035, strategy_row, f"{mean_error:.2f}%", transform=axes.get_yaxis_transform(),
                  ha="left", va="center", color=INK, fontsize=13, weight="semibold")
    axes.text(1.035, 1.02, "Mean", transform=axes.transAxes, color=MUTED,
              fontsize=11, ha="left", va="bottom")
    axes.set_yticks(range(len(STRATEGIES)), [strategy.capitalize() for strategy in STRATEGIES])
    axes.set_ylim(3.55, -0.55)
    set_error_axis(axes, xmin, xmax)
    axes.tick_params(axis="y", length=0, pad=8, labelsize=14, colors=INK)
    axes.tick_params(axis="x", length=0, pad=5, labelsize=12, colors=MUTED)
    for side in ("top", "left", "right"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color("#CDD6D9")


def profile_panels(fig, panel, profiles_path, camera):
    with np.load(profiles_path, allow_pickle=False) as profiles:
        annotation = profiles["annotation"].astype(bool)
        uniform_hull = profiles["uniform"].astype(bool)
        clustered_hull = profiles["clustered"].astype(bool)
    if annotation.ndim != 2 or annotation.shape != uniform_hull.shape or annotation.shape != clustered_hull.shape:
        raise ValueError(f"Inconsistent silhouettes in {profiles_path}")

    occupied_rows, occupied_columns = np.where(annotation | uniform_hull | clustered_hull)
    longest_span = max(np.ptp(occupied_columns) + 1, np.ptp(occupied_rows) + 1)
    margin = max(4, round(0.06 * longest_span))
    common_crop = (
        slice(max(0, occupied_rows.min() - margin), occupied_rows.max() + 1 + margin),
        slice(max(0, occupied_columns.min() - margin), occupied_columns.max() + 1 + margin),
    )
    left, bottom, width, height = panel
    comparison_colors = ListedColormap(["white", OVERLAP, EXCESS, MISSING])
    hulls = [("Uniform", uniform_hull), ("Clustered", clustered_hull)]
    for column_index, (label, hull) in enumerate(hulls):
        comparison = np.zeros_like(annotation, dtype=np.uint8)
        comparison[annotation & hull] = 1
        comparison[hull & ~annotation] = 2
        comparison[annotation & ~hull] = 3
        panel_left = left + column_index * width / 2
        axes = fig.add_axes([panel_left, bottom, width / 2, height])
        axes.imshow(comparison[common_crop], cmap=comparison_colors, vmin=0, vmax=3, interpolation="nearest")
        axes.axis("off")
        fig.text(panel_left + width / 4, bottom - 0.010, label, ha="center",
                 va="top", color=INK, fontsize=14, weight="semibold")
    fig.text(left + width / 2, bottom - 0.043, f"Held-out camera {camera}",
             ha="center", va="top", color=MUTED, fontsize=12)


def draw_error_heading(figure, seed_label, logarithmic):
    figure.text(0.05, 0.959, "Ten-view visual hull reconstruction", color=INK,
                fontsize=32, weight="bold", va="top")
    figure.text(0.05, 0.895,
                "NaturalTransRecon synthetic scenes reconstructed from ten annotated silhouettes per object.",
                color=MUTED, fontsize=18, va="top")
    figure.add_artist(Line2D([0.05, 0.95], [0.849, 0.849], transform=figure.transFigure,
                             color="#CED8DB", linewidth=1))
    figure.text(0.05, 0.823, "3D surface error", color=INK, fontsize=19, weight="bold", va="top")
    scale_description = "Log scale. " if logarithmic else ""
    figure.text(0.05, 0.780,
                "Symmetric mean nearest-sample distance as a percentage of the ground-truth mesh’s "
                "bounding-box diagonal. " + scale_description + "Lower is better.",
                color=MUTED, fontsize=13.5, va="top")
    seed_marker = Line2D([], [], color="#788B94", linestyle="", marker="o", markersize=6)
    mean_marker = Line2D([], [], color=INK, linestyle="", marker="D", markersize=6)
    figure.legend([seed_marker, mean_marker], ["Individual seed", f"Mean over {seed_label}"],
                  loc="upper right", bbox_to_anchor=(0.956, 0.831), ncol=2, frameon=False,
                  fontsize=13, labelcolor=MUTED, columnspacing=1.2, handletextpad=0.3)


def draw_silhouette_heading(figure, summaries):
    figure.add_artist(Line2D([0.05, 0.95], [0.378, 0.378], transform=figure.transFigure,
                             color="#CED8DB", linewidth=1))
    figure.text(0.05, 0.353, "Held-out silhouettes", color=INK, fontsize=19, weight="bold", va="top")
    figure.text(0.05, 0.310, "Seed 0 hulls projected onto one reserved view per object.",
                color=MUTED, fontsize=13.5, va="top")
    swatches = [Patch(facecolor=color) for color in (OVERLAP, EXCESS, MISSING)]
    figure.legend(swatches, ["Mask–hull overlap", "Hull only", "Mask only"],
                  frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(0.956, 0.360),
                  fontsize=13, labelcolor=MUTED, columnspacing=1.2, handlelength=1.05,
                  handletextpad=0.4)
    boundary_hits = [
        f'{row["boundary_trials"]}/{row["seeds"]} {row["scene"]} {row["strategy"]} trials'
        for row in summaries if int(row["boundary_trials"]) > 0
    ]
    if boundary_hits:
        note = "The hull reached the reconstruction grid boundary in " + ", ".join(boundary_hits) + "."
        note_height = 0.014
    else:
        note = "The reconstruction volume is the part of the unit sphere above the ground plane."
        note_height = 0.012
    figure.text(0.05, note_height, note, fontsize=11.5, color=MUTED, va="bottom")


def plot_results(results_dir: Path, output_png: Path):
    trials = read_csv(results_dir / "trials.csv")
    summaries = read_csv(results_dir / "summary.csv")
    protocol = json.loads((results_dir / "protocol.json").read_text())
    scenes = protocol["scenes"]
    if not 1 <= len(scenes) <= 2:
        raise ValueError("This slide layout supports one or two scenes")
    if not trials:
        raise ValueError("The trials table is empty")
    errors = [float(trial["error_pct_diagonal"]) for trial in trials]
    minimum_error, maximum_error = min(errors), max(errors)
    seed_count = len(protocol["selection_seeds"])
    seed_label = f"{seed_count} seed" + ("s" if seed_count != 1 else "")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })
    figure = plt.figure(figsize=(16, 9), layout=None)
    draw_error_heading(figure, seed_label, logarithmic=minimum_error > 0)
    total_width, gutter = 0.90, 0.07
    column_width = (total_width - gutter * (len(scenes) - 1)) / len(scenes)
    for column_index, scene_record in enumerate(scenes):
        scene_name = scene_record["scene"]
        left = 0.05 + column_index * (column_width + gutter)
        figure.text(left, 0.727, scene_name.replace("_", " ").title(),
                    fontsize=18, weight="bold", color=INK, va="top")
        scene_trials = [row for row in trials if row["scene"] == scene_name]
        scene_summaries = {row["strategy"]: row for row in summaries if row["scene"] == scene_name}
        error_panel(figure, (left + 0.069, 0.434, column_width - 0.117, 0.244),
                    scene_trials, scene_summaries, minimum_error, maximum_error)
        profile_panels(figure, (left, 0.095, column_width, 0.196),
                       results_dir / f"{scene_name}_profiles.npz", scene_record["example_camera"])
    draw_silhouette_heading(figure, summaries)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_png, dpi=144, metadata={"Description": f"Seed values and mean over {seed_label}"})
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("output_png", type=Path)
    args = parser.parse_args()
    plot_results(args.results_dir, args.output_png)
