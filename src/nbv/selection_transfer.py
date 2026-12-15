from collections import Counter

import numpy as np
import torch

from .view_selection import view_inputs, geometric_scores, decision_metrics
from .selection_helpers import fingerprint, file_hash, data_fingerprint


"""Model correction to measured reconstruction gains"""

DEPLOYMENT_TRAIN = ("cat", "hand")  # used by evaluate_adaptation to fit a correction for NTR
RIDGE = 0.5

@torch.inference_mode()
def frozen_features(model, scene, rgb, row, *, gain_scale=20):
    """
    Extract the learned features preceding the selector's final
    prediction layer and its original predicted gains.

    Returns:
        features: Array of shape (num_candidates, hidden_size).
                  The default model has 24 hidden features.
        base: Array of shape (num_candidates,) containing
              predicted visual-hull gains in F-score units.
    """
    x, q, images = view_inputs(
        scene.camera_poses, 
        rgb if model.image is not None else None, 
        row["acquired"], 
        row["candidates"]
    )
    device = next(model.parameters()).device
    valid = torch.ones(1, len(x), dtype=torch.bool, device=device)
    acquired_rgb = images[None].to(device) if images is not None else None
    fused = model.representation(x[None].to(device), q[None].to(device), valid, acquired_rgb)
    hidden = model.head[:-1](fused)[0]
    base = model.head[-1](hidden).squeeze(-1).cpu().numpy() / gain_scale
    return hidden.cpu().numpy().astype(float), base.astype(float)


def candidate_weights(rows):
    """Balance the contribution of training objects and starting states."""
    cases = Counter(row["case"] for row in rows)
    num_cases = len(cases)

    weights = []
    for row in rows:
        num_states = cases[row["case"]]
        num_candidates = len(row["gains"])
        weight = 1 / (num_cases * num_states * num_candidates)
        weights.append(np.full(num_candidates, weight))

    return np.concatenate(weights)



def fit_correction(rows, features, predictions):
    """
    Fit a regularized linear correction to the difference between measured 
    reconstruction gains and the original selector's predictions.

    Center the features and residuals within each starting state to emphasize 
    differences between candidate views. Estimate the intercept separately to calibrate 
    absolutegain predictions.
    """
    # Weight each object equally
    sample_weights = candidate_weights(rows)

    # Standardize features using weighted training statistics
    raw = np.concatenate(features)
    mean = np.average(raw, axis=0, weights=sample_weights)
    variance = np.average((raw - mean)**2, axis=0, weights=sample_weights)
    scale = np.maximum(np.sqrt(variance), 1e-4)
    standardized = [(x - mean) / scale for x in features]

    # Compute the residuals of the original model predictions
    residuals = [np.asarray(row["gains"]) - base for row, base in zip(rows, predictions)]

    # Center within each starting state to emphasize
    # differences in utility between candidate viewpoints
    x = np.concatenate([z - z.mean(axis=0) for z in standardized])
    y = np.concatenate([e - e.mean() for e in residuals])

    # Solve the weighted ridge regression
    ridge = RIDGE * np.eye(x.shape[1])
    coefficients = np.linalg.solve(
        x.T @ (sample_weights[:, None] * x) + ridge,
        x.T @ (sample_weights * y)
    )

    # Fit the intercept using the uncentered residuals
    intercept = np.average(
        np.concatenate(residuals) - np.concatenate(standardized) @ coefficients, weights=sample_weights
    )

    return {
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weights": coefficients.tolist(),
        "intercept": float(intercept),
        "ridge": RIDGE,
    }


def corrected(head, features, base):
    """Apply the learned correction to a new candidate."""
    x = (features - head["mean"]) / head["scale"]
    return base + head["intercept"] + np.clip(x, -5., 5.) @ head["weights"]


"""Optical diagnostics for adaptation to measured reconstruction gains"""

def released_optics(scene, acquired):
    """
    Extract three optical descriptors for each acquired view:
        1. Fraction of sampled pixels with usable directions.
        2. Concentration of the valid refracted directions.
        3. Mean variation between horizontally adjacent valid direction samples.

    Released directions and validity masks contain referencd information, so these 
    features are for oracle diagnostics.
    """
    direction = np.load(scene.folder / "out_dir.npy", mmap_mode="r")
    valid = np.load(scene.folder / "valid_mask.npy", mmap_mode="r")
    
    features = []
    for camera in acquired:
        # Exclude invalid, non-finite and near-zero directions
        sampled = np.asarray(direction[camera, ::8, ::8], dtype=float)
        mask = valid[camera, ::8, ::8] > 0
        
        # Exclude invalid, non-finite and near-zero directions
        mask &= np.isfinite(sampled).all(axis=-1) & (np.linalg.norm(sampled, axis=-1) > 0.5)
        vectors = sampled[mask]
        if not len(vectors):
            raise ValueError(f"No usable released directions for {scene.folder.name}/{camera}")
        
        # Concentration of refracted directions
        concentration = np.linalg.norm(vectors.mean(axis=0))
        
        # Variation between adjacent valid directions
        adjacent = mask[:, 1:] & mask[:, :-1]
        local_change = np.linalg.norm(sampled[:, 1:] - sampled[:, :-1], axis=-1)[adjacent]
        features.append([mask.mean(), concentration, local_change.mean() if adjacent.any() else 0.])
    
    return np.asarray(features)


def oracle_features(scene, row):
    """
    Aggregate acquired optical descriptors for each candidate,
    weighting acquired views by their cosine similarity to
    the candidate's camera direction.

    Returns an array of shape (num_candidates, 3).
    """
    acquired, candidates = row["acquired"], row["candidates"]
    descriptors = released_optics(scene, acquired)
    cosine = scene.camera_poses[candidates, :3] @ scene.camera_poses[acquired, :3].T
    weights = np.exp(4 * (cosine - cosine.max(axis=1, keepdims=True)))
    return weights @ descriptors / weights.sum(axis=1, keepdims=True)


def evaluate_adaptation(rows, scenes, models, *, gain_scale=20):
    """
    Evaluate frozen-feature corrections using measured reconstruction gains.

    Perform leave-one-object-out cross-validation on RCTrans. Fit a separate correction 
    on RCTrans cat and hand for evaluation on NaturalTransRecon and subsequent acquisition
    experiments.

    Return acquisition decisions, fitted correction metadata, and fingerprints of experimental inputs.
    """
    rc = [row for row in rows if row["backend"] == "RCTrans"]
    ntr = [row for row in rows if row["backend"] == "NaturalTransRecon"]
    families = sorted({row["case"] for row in rc})
    assert set(DEPLOYMENT_TRAIN) < set(families)
    assert set(families).isdisjoint(row["case"] for row in ntr)

    image_banks = {case: scenes[case].to_rgb() for case in {row["case"] for row in rows}}
    high_res = {case: scenes[case].to_rgb(size=112) for case in families}
    preds, features_by_run, optical_features = {}, {}, {}
    for row in rows:
        case, key = row["case"], row["parent"]
        scene = scenes[case]
        preds[key] = {"Angular": geometric_scores(scene.camera_poses, row["acquired"], row["candidates"])["Angular"]}
        features_by_run[key] = {}
        # Compute the frozen features for each model and store them along with the base scores
        for name, model in models.items():
            features, base = frozen_features(model, scene, image_banks[case], row, gain_scale=gain_scale)
            preds[key][name] = base
            features_by_run[key][name] = features
        if row["backend"] == "RCTrans":
            frozen = models["RGB attention"]
            hi, base = frozen_features(frozen, scene, high_res[case], row, gain_scale=gain_scale)
            preds[key]["RGB attention 112 px"] = base
            features_by_run[key]["RGB attention 112 px"] = hi
            optical_features[key] = oracle_features(scene, row)

    # Bools for whether to append optical features or not
    variants = {
        "Adapted pose attention": ("Pose attention", False),
        "Adapted RGB attention": ("RGB attention", False),
        "Adapted RGB attention 112 px": ("RGB attention 112 px", False),
        "Adapted RGB + released optics (oracle)": ("RGB attention", True),
    }

    # Helpers

    def inputs(row, variant):
        key = row["parent"]
        base_name, optical = variants[variant]
        x = features_by_run[key][base_name]
        if optical:
            x = np.column_stack((x, optical_features[key]))
        return x, preds[key][base_name]

    def fit_head(train, variant):
        features, predictions = zip(*(inputs(row, variant) for row in train))
        return fit_correction(train, features, predictions)

    decisions = []

    def calibration_offset(train):
        residuals = np.concatenate([
            np.asarray(row["gains"]) - preds[row["parent"]]["RGB attention"] for row in train
        ])
        return float(np.average(residuals, weights=candidate_weights(train)))

    def record(test, fitted, offset):
        for row in test:
            methods = dict(preds[row["parent"]])
            methods["RGB attention + intercept"] = methods["RGB attention"] + offset
            for variant, head in fitted.items():
                x, base = inputs(row, variant)
                methods[variant] = corrected(head, x, base)
            for method, predicted in methods.items():
                metrics = decision_metrics(row["gains"], predicted)
                if method != "Angular":
                    metrics["gain_mae"] = float(np.abs(predicted - row["gains"]).mean())
                if not np.isfinite(metrics["pair"]):
                    metrics["pair"] = None
                chosen = row["candidates"][int(np.argmax(predicted))]
                decisions.append(dict(backend=row["backend"], case=row["case"], parent=row["parent"],
                                      method=method, chosen=chosen, **metrics))

    splits = {}
    optical_sources = {
        case: {
            name: file_hash(scenes[case].folder / name) for name in ("out_dir.npy", "valid_mask.npy")
        } for case in families
    }

    # Hold out each RCTrans object and fit on the remaining objects
    for family in families:
        train = [row for row in rc if row["case"] != family]
        heads = {name: fit_head(train, name) for name in variants}
        offset = calibration_offset(train)
        splits[family] = {
            "train": sorted({row["case"] for row in train}),
            "training_fingerprint": data_fingerprint(train, scenes),
            "head_hashes": {name: fingerprint(head) for name, head in heads.items()},
            "intercept_only": offset,
            "oracle_training_fingerprint": fingerprint({row["case"]: optical_sources[row["case"]] for row in train}),
        }
        record([row for row in rc if row["case"] == family], heads, offset)

    # Preemtively fit a correction for deployment on NaturalTransRecon using the 
    # RCTrans cat and hand objects
    train = [row for row in rc if row["case"] in DEPLOYMENT_TRAIN]
    head = fit_head(train, "Adapted RGB attention")
    offset = calibration_offset(train)
    record(ntr, {"Adapted RGB attention": head}, offset)
    return {
        "folds": splits, 
        "decisions": decisions, 
        "optical_source_hashes": optical_sources,
        "evaluation_data_fingerprint": data_fingerprint(rows, scenes),
        "deployment": {
            "train": list(DEPLOYMENT_TRAIN),
            "head": head, 
            "head_sha256": fingerprint(head),
            "intercept_only": offset, 
            "training_fingerprint": data_fingerprint(train, scenes)
        },
    }

