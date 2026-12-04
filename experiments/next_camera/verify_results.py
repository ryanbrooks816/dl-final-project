"""Audit the four-fold next-view experiment from its saved metadata and read logs."""

import argparse
import csv
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np


METHODS = ("uniform", "pose_mlp", "shape_mlp")
CAMERAS = {
    "cloud": (108, {29, 54, 67, 89}),
    "dog": (108, {29, 54, 67, 89}),
    "monkey": (48, {12, 24, 29, 38}),
    "pig": (45, {12, 22, 27, 35}),
}
DOG_CLOUD_RIG = "7ff9c49d6600b336a4a24c8c209151d5c6c22ff3054dced122043fdad59a37f4"
RIG_HASHES = {
    "cloud": DOG_CLOUD_RIG,
    "dog": DOG_CLOUD_RIG,
    "monkey": "0b6682478a7ccb04c4e6d0ae689d3b17322b6bf3f1a94cd9e5981cb2b36e10c9",
    "pig": "453a9ab354904c2545ab1b5c5721cd2b51600c29e2664eea72f4d6d5566b3277",
}
POSE = (
    "selected_count",
    "elevation_rad",
    "nearest_angle_rad",
    "mean_angle_rad",
    "nearest_axis_angle_rad",
    "mean_axis_angle_rad",
    "nearest_elevation_gap_rad",
)
SHAPE = (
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


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_models(results):
    for scene in CAMERAS:
        for method, expected_features in (("pose_mlp", POSE), ("shape_mlp", POSE + SHAPE)):
            path = results / "models" / f"{scene}_{method}.npz"
            with np.load(path, allow_pickle=False) as archive:
                training_scenes = tuple(archive["train_scenes"].tolist())
                feature_order = tuple(archive["feature_names"].tolist())
                require(
                    str(archive["held_out_scene"]) == scene and str(archive["method"]) == method,
                    f"{path.name}: checkpoint identity differs from its filename",
                )
            require(
                sorted(training_scenes) == sorted(CAMERAS.keys() - {scene}),
                f"{path.name}: expected exactly the other three training objects, got {training_scenes}",
            )
            require(
                feature_order == expected_features,
                f"{path.name}: unexpected feature names or order: {feature_order}",
            )


def check_scene_protocol(results):
    scenes = json.loads((results / "policy_protocol.json").read_text())["scenes"]
    require(
        set(scenes) == set(CAMERAS), "Expected exactly four named objects in policy_protocol.json"
    )
    for scene, (camera_count, reserved_views) in CAMERAS.items():
        scene_protocol = scenes[scene]
        require(
            scene_protocol["count"] == camera_count
            and sorted(scene_protocol["held_out"]) == sorted(reserved_views),
            f"Unexpected camera count or reserved IDs for {scene}",
        )
        require(
            scene_protocol["rig_sha256"] == RIG_HASHES[scene],
            f"Camera calibration hash differs for {scene}",
        )
        require(len(scene_protocol["anchors"]) == 10, f"{scene}: expected ten anchor IDs")
    return scenes


def check_acquisitions(results, scenes):
    histories = defaultdict(list)
    with (results / "acquisitions.csv").open(newline="") as stream:
        for row_number, row in enumerate(csv.DictReader(stream), 2):
            scene, seed, method = row["scene"], int(row["seed"]), row["method"]
            row_label = f"acquisitions.csv row {row_number} ({scene}, {seed}, {method})"
            require(
                scene in CAMERAS and seed in range(10) and method in METHODS,
                f"{row_label}: unknown run",
            )
            acquired_ids = histories[scene, seed, method]
            step, camera = int(row["step"]), int(row["selected_id"])
            require(
                1 <= step <= 10 and step == len(acquired_ids) + 1,
                f"{row_label}: missing or out-of-order step",
            )
            recorded_prefix = [int(camera_id) for camera_id in row["previous_ids"].split()]
            require(
                recorded_prefix == acquired_ids,
                f"{row_label}: prior mask reads differ from the acquisition prefix",
            )
            camera_count, reserved_views = CAMERAS[scene]
            require(
                0 <= camera < camera_count
                and camera not in reserved_views
                and camera not in acquired_ids,
                f"{row_label}: invalid, reserved or repeated camera {camera}",
            )
            acquired_ids.append(camera)
    for scene in CAMERAS:
        anchors = set()
        for seed in range(10):
            method_histories = [histories[scene, seed, method] for method in METHODS]
            require(
                all(len(acquired_views) == 10 for acquired_views in method_histories),
                f"{scene}, seed {seed}: incomplete histories",
            )
            starts = {tuple(acquired_views[:3]) for acquired_views in method_histories}
            require(len(starts) == 1, f"{scene}, seed {seed}: mismatched three-camera starts")
            anchor = method_histories[0][0]
            require(
                anchor not in anchors and anchor == scenes[scene]["anchors"][seed],
                f"{scene}, seed {seed}: repeated or inconsistent starting camera",
            )
            anchors.add(anchor)
    verified_trials = set()
    with (results / "selections.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            trial_key = row["scene"], int(row["seed"]), row["method"]
            require(
                trial_key in histories and trial_key not in verified_trials,
                f"selections.csv: unknown or repeated key {trial_key}",
            )
            require(
                [int(camera_id) for camera_id in row["ordered_ids"].split()]
                == histories[trial_key],
                f"selections.csv: frozen evaluation sequence differs from the read trace for {trial_key}",
            )
            verified_trials.add(trial_key)
    require(
        verified_trials == histories.keys(),
        "selections.csv: some acquisition histories were omitted",
    )
    return histories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    args = parser.parse_args()
    try:
        scenes = check_scene_protocol(args.result_directory)
        check_models(args.result_directory)
        histories = check_acquisitions(args.result_directory, scenes)
    except (OSError, ValueError, KeyError, TypeError, SyntaxError, zipfile.BadZipFile) as error:
        print(f"Verification failed: {error}")
        return 1
    print(
        "Each of the 8 checkpoints names exactly the three other objects as training data "
        "and has the expected feature columns."
    )
    print("The rig hashes identify three distinct calibrations. Dog and cloud share one.")
    print(
        f"Verified {len(histories)} complete runs and {sum(map(len, histories.values()))} acquisitions. "
        "Each object's 10 starts use distinct anchors, matched across all three methods. "
        "Every logged pre-choice mask-read history equals the exact prior acquisition sequence. "
        "All frozen evaluation sequences match the logs."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
