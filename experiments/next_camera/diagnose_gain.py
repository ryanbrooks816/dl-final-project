"""Post-hoc comparison of voxel-removal gains on frozen uniform trajectories."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from config import NTR_SYN_ROOT

from features import FeatureGrid
from policy import (
    METHODS,
    SCENES,
    BudgetedObservations,
    ViewModel,
    load_calibration,
    load_mask,
    next_camera,
)


def read_uniform_sequences(path):
    sequences = defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["method"] != "uniform":
                continue
            scene, seed = row["scene"], int(row["seed"])
            ordered_cameras = tuple(map(int, row["ordered_ids"].split()))
            if scene not in SCENES or seed in sequences[scene]:
                raise ValueError(f"Unexpected scene or duplicate seed for {scene}, {seed}")
            if len(ordered_cameras) != 10 or len(set(ordered_cameras)) != 10:
                raise ValueError(f"Expected 10 distinct cameras for {scene}, {seed}")
            sequences[scene][seed] = ordered_cameras
    if set(sequences) != set(SCENES):
        raise ValueError("Expected a uniform-selection manifest for every test scene")
    return sequences


def freeze_choices(scene, sequences, model_dir):
    """Only read acquired prefix masks. No candidate-gain data enters this phase."""
    projections, directions, _, eligible = load_calibration(scene)
    models = {
        method: ViewModel(model_dir / f"{scene.name}_{method}.npz") for method in METHODS[1:]
    }
    for method, model in models.items():
        if (
            model.held_out_scene != scene.name
            or model.method != method
            or set(model.train_scenes) != set(SCENES) - {scene.name}
        ):
            raise ValueError(f"Unexpected checkpoint for {scene.name}, {method}")
    grid = None
    frozen_states = []
    for seed, sequence in sorted(sequences.items()):
        observations = BudgetedObservations(scene, eligible, budget=10)
        if not set(sequence).issubset(eligible):
            raise ValueError(f"Ineligible manifest camera for {scene.name}, seed {seed}")
        for prefix_size, camera_id in enumerate(sequence[:9], start=1):
            mask = observations.acquire(camera_id)
            if grid is None:
                grid = FeatureGrid(projections, directions, mask.shape, resolution=48)
            if prefix_size == 1:
                observed_hull = np.ones(len(grid.points), dtype=bool)
            observed_hull &= grid.mask_cone(camera_id, mask)
            if prefix_size < 3:
                continue
            if not observed_hull.any():
                raise ValueError(f"Empty prefix hull for {scene.name}, {seed}, {prefix_size}")
            camera_choices = {
                method: next_camera(
                    grid, observations.ids, observed_hull, eligible, method, models.get(method)
                )
                for method in METHODS
            }
            if camera_choices["uniform"] != sequence[prefix_size]:
                raise ValueError(
                    f"Uniform action differs from frozen manifest for {scene.name}, {seed}, {prefix_size}"
                )
            frozen_states.append((seed, tuple(observations.ids), camera_choices))
    return frozen_states


def measure_choices(scene, states):
    """Open eligible masks for scoring only, after every action has been fixed."""
    projections, directions, _, eligible = load_calibration(scene)
    first_camera = int(eligible[0])
    first_mask = load_mask(scene, first_camera)
    grid = FeatureGrid(projections, directions, first_mask.shape, resolution=48)
    silhouette_cones = np.zeros((len(projections), len(grid.points)), dtype=bool)
    for camera in eligible:
        mask = first_mask if camera == first_camera else load_mask(scene, camera)
        silhouette_cones[camera] = grid.mask_cone(camera, mask)

    rows = []
    for seed, sequence, actions in states:
        candidates = np.setdiff1d(eligible, sequence)
        remaining_voxels = np.flatnonzero(silhouette_cones[list(sequence)].all(axis=0))
        candidate_gains = len(remaining_voxels) - silhouette_cones[
            np.ix_(candidates, remaining_voxels)
        ].sum(axis=1)
        oracle_removal = int(candidate_gains.max())
        gain_by_camera = dict(zip(candidates, candidate_gains))
        for method, camera in actions.items():
            chosen_removal = int(gain_by_camera[camera])
            rows.append(
                {
                    "scene": scene.name,
                    "seed": seed,
                    "prefix_size": len(sequence),
                    "uniform_prefix_ids": " ".join(map(str, sequence)),
                    "method": method,
                    "chosen_camera": camera,
                    "eligible_candidates": len(candidates),
                    "occupied_voxels": len(remaining_voxels),
                    "removed_voxels": chosen_removal,
                    "best_available_removed_voxels": oracle_removal,
                    "fraction_of_hull_removed": chosen_removal / len(remaining_voxels),
                    "best_gain_fraction": chosen_removal / oracle_removal
                    if oracle_removal
                    else None,
                }
            )
    return rows


def summarize(rows):
    summary = []
    for scene in (*SCENES, "ALL"):
        for method in METHODS:
            scene_decisions = [
                decision
                for decision in rows
                if decision["method"] == method and (scene == "ALL" or decision["scene"] == scene)
            ]
            gain_ratios = [
                decision["best_gain_fraction"]
                for decision in scene_decisions
                if decision["best_gain_fraction"] is not None
            ]
            summary.append(
                {
                    "scene": scene,
                    "method": method,
                    "total_states": len(scene_decisions),
                    "scored_states": len(gain_ratios),
                    "skipped_zero_available_gain": len(scene_decisions) - len(gain_ratios),
                    "mean_best_gain_fraction": float(np.mean(gain_ratios))
                    if gain_ratios
                    else None,
                    "oracle_ties": sum(gain_ratio == 1.0 for gain_ratio in gain_ratios),
                }
            )
    return summary


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=NTR_SYN_ROOT)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    sequences = read_uniform_sequences(args.results / "selections.csv")
    frozen_choices = {
        scene_name: freeze_choices(
            args.data / scene_name, sequences[scene_name], args.results / "models"
        )
        for scene_name in SCENES
    }
    print(
        f"Fixed choices on {sum(map(len, frozen_choices.values()))} common states before scoring.",
        flush=True,
    )
    rows = []
    for scene, states in frozen_choices.items():
        rows.extend(measure_choices(args.data / scene, states))
    summary = summarize(rows)
    write_csv(args.results / "gain_diagnostic.csv", rows)
    write_csv(args.results / "gain_summary.csv", summary)
    for summary_row in summary:
        if summary_row["scene"] == "ALL":
            print(summary_row, flush=True)


if __name__ == "__main__":
    main()
