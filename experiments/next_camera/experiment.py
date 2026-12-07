"""Train on other objects and simulate sequential acquisition on a held-out object."""

import argparse
import csv
import hashlib
import json
import platform
import shutil
from importlib.metadata import version
from pathlib import Path

import numpy as np

from config import NTR_SYN_ROOT

from features import FeatureGrid, POSE_NAMES, SHAPE_NAMES
from policy import (
    SCENES,
    METHODS,
    BudgetedObservations,
    ViewModel,
    best,
    farthest,
    load_calibration,
    load_mask,
    next_camera,
    starting_triplet,
)


TRAJECTORIES = 36
CANDIDATES_PER_STATE = 24
EPOCHS = 60


def train_examples(scene):
    """Offline labels may inspect candidate masks on a training object."""
    projections, camera_directions, _, eligible_views = load_calibration(scene)
    image_shape = load_mask(scene, eligible_views[0]).shape
    grid = FeatureGrid(projections, camera_directions, image_shape)
    silhouette_cones = np.zeros((len(projections), len(grid.points)), dtype=bool)
    for camera_id in eligible_views:
        silhouette_cones[camera_id] = grid.mask_cone(camera_id, load_mask(scene, camera_id))
    sampler = np.random.default_rng(1701 + SCENES.index(scene.name))
    feature_batches, target_batches = [], []
    for trajectory in range(TRAJECTORIES):
        acquired_views = starting_triplet(
            camera_directions, eligible_views, sampler.choice(eligible_views)
        )
        current_hull = silhouette_cones[acquired_views].all(axis=0)
        for acquired_count in range(3, 10):
            unvisited_views = np.setdiff1d(eligible_views, acquired_views)
            remaining_voxels = np.flatnonzero(current_hull)
            if not remaining_voxels.size:
                raise ValueError(f"Empty training hull for {scene.name}, {acquired_views}")
            voxels_removed = remaining_voxels.size - silhouette_cones[
                np.ix_(unvisited_views, remaining_voxels)
            ].sum(axis=1)
            sampled_positions = np.sort(
                sampler.choice(len(unvisited_views), size=CANDIDATES_PER_STATE, replace=False)
            )
            training_candidates = unvisited_views[sampled_positions]
            feature_batches.append(
                grid.features(current_hull, acquired_views, training_candidates)
            )
            target_batches.append(voxels_removed[sampled_positions] / max(1, voxels_removed.max()))
            if acquired_count == 9:
                break
            continuation = ("uniform", "random", "oracle")[trajectory % 3]
            if continuation == "uniform":
                next_view = farthest(camera_directions, acquired_views, unvisited_views)
            elif continuation == "random":
                next_view = int(sampler.choice(unvisited_views))
            else:
                next_view = best(unvisited_views, voxels_removed)
            acquired_views.append(next_view)
            current_hull &= silhouette_cones[next_view]
    return np.concatenate(feature_batches), np.concatenate(target_batches)


def fit_model(training_examples, feature_names, method, train_scenes, held_out_scene, path):
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    training_features = np.concatenate(
        [training_examples[scene_name][0][:, : len(feature_names)] for scene_name in train_scenes]
    )
    gain_targets = np.concatenate(
        [training_examples[scene_name][1] for scene_name in train_scenes]
    )
    standardizer = StandardScaler().fit(training_features)
    training_features = standardizer.transform(training_features).astype(np.float64)
    regressor = MLPRegressor(
        hidden_layer_sizes=(48, 24),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        alpha=0.0001,
        batch_size=256,
        random_state=2470,
    )
    with threadpool_limits(limits=1):
        for _ in range(EPOCHS):
            regressor.partial_fit(training_features, gain_targets)
    checkpoint = {
        f"w{layer_index}": coefficients
        for layer_index, coefficients in enumerate(regressor.coefs_)
    }
    checkpoint.update(
        {f"b{layer_index}": bias for layer_index, bias in enumerate(regressor.intercepts_)}
    )
    np.savez_compressed(
        path,
        **checkpoint,
        mean=standardizer.mean_,
        scale=standardizer.scale_,
        feature_names=feature_names,
        method=method,
        train_scenes=train_scenes,
        held_out_scene=held_out_scene,
        training_rows=len(training_features),
        epochs=EPOCHS,
    )
    raw_probe = training_examples[train_scenes[0]][0][:32, : len(feature_names)]
    exported_predictions = ViewModel(path).scores(raw_probe)
    estimator_predictions = regressor.predict(standardizer.transform(raw_probe).astype(np.float64))
    np.testing.assert_allclose(exported_predictions, estimator_predictions, rtol=1e-4, atol=1e-5)


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def rollout(scene, weights_dir):
    projections, camera_directions, reserved_views, eligible_views = load_calibration(scene)
    models = {
        method: ViewModel(weights_dir / f"{scene.name}_{method}.npz") for method in METHODS[1:]
    }
    for method, model in models.items():
        if (
            model.held_out_scene != scene.name
            or set(model.train_scenes) != set(SCENES) - {scene.name}
            or model.method != method
        ):
            raise ValueError(f"Mismatched checkpoint for {scene.name} and {method}")
    anchors = np.random.default_rng(2470).choice(eligible_views, size=10, replace=False)
    selection_rows, acquisition_events = [], []
    feature_grid = None
    for seed, anchor in enumerate(anchors):
        starting_views = starting_triplet(camera_directions, eligible_views, anchor)
        for method in METHODS:
            observations = BudgetedObservations(scene, eligible_views, budget=10)
            trial_key = {"scene": scene.name, "seed": seed, "method": method}
            first_view, *remaining_starts = starting_views
            first_mask = observations.acquire(first_view)
            if feature_grid is None:
                feature_grid = FeatureGrid(projections, camera_directions, first_mask.shape)
            current_hull = feature_grid.mask_cone(first_view, first_mask)
            for camera_id in remaining_starts:
                current_hull &= feature_grid.mask_cone(camera_id, observations.acquire(camera_id))

            while len(observations.ids) < observations.budget:
                camera_id = next_camera(
                    feature_grid,
                    observations.ids,
                    current_hull,
                    eligible_views,
                    method,
                    models.get(method),
                )
                current_hull &= feature_grid.mask_cone(camera_id, observations.acquire(camera_id))
            selection_rows.append(
                {**trial_key, "ordered_ids": " ".join(map(str, observations.ids))}
            )
            acquisition_events.extend({**trial_key, **event} for event in observations.trace)
    scene_protocol = {
        "count": len(projections),
        "held_out": reserved_views.tolist(),
        "anchors": anchors.tolist(),
        "training_states": TRAJECTORIES * 7,
        "rig_sha256": hashlib.sha256(projections.astype("<f8").tobytes()).hexdigest(),
    }
    return selection_rows, acquisition_events, scene_protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=NTR_SYN_ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="Replay using an existing models directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    models_dir = args.out / "models"
    models_dir.mkdir(exist_ok=True)
    if args.weights is not None:
        for scene in SCENES:
            for method in METHODS[1:]:
                checkpoint_name = f"{scene}_{method}.npz"
                if (args.weights / checkpoint_name).resolve() != (
                    models_dir / checkpoint_name
                ).resolve():
                    shutil.copyfile(args.weights / checkpoint_name, models_dir / checkpoint_name)
    else:
        training_examples = {}
        for scene in SCENES:
            training_examples[scene] = train_examples(args.data / scene)
            print(
                f"Offline supervision for {scene}: {len(training_examples[scene][1])} candidate examples",
                flush=True,
            )
        for test_scene in SCENES:
            training_scenes = [scene_name for scene_name in SCENES if scene_name != test_scene]
            for method, feature_names in [
                ("pose_mlp", POSE_NAMES),
                ("shape_mlp", POSE_NAMES + SHAPE_NAMES),
            ]:
                fit_model(
                    training_examples,
                    feature_names,
                    method,
                    training_scenes,
                    test_scene,
                    models_dir / f"{test_scene}_{method}.npz",
                )
            print(f"Trained both models holding out {test_scene}", flush=True)
    selections, read_events = [], []
    protocol = {
        "scenes": {},
        "epochs": EPOCHS,
        "hidden_widths": [48, 24],
        "training_trajectories_per_scene": TRAJECTORIES,
        "candidates_per_state": CANDIDATES_PER_STATE,
        "selection_grid": 48,
        "python": platform.python_version(),
        "packages": {
            package: version(package)
            for package in ["numpy", "scipy", "scikit-learn", "scikit-image", "trimesh", "Pillow"]
        },
    }
    for scene in SCENES:
        selection_rows, acquisition_events, scene_protocol = rollout(args.data / scene, models_dir)
        selections.extend(selection_rows)
        read_events.extend(acquisition_events)
        protocol["scenes"][scene] = scene_protocol
        print(
            f"Acquired {len(selection_rows)} ten-view trajectories on held-out {scene}", flush=True
        )
    write_csv(args.out / "selections.csv", selections)
    write_csv(args.out / "acquisitions.csv", read_events)
    (args.out / "policy_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    main()
