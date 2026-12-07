from hashlib import sha256
import json
import numpy as np

from view_selection import DEPLOYMENT_TRAIN, decision_metrics, geometric_scores, frozen_features, candidate_weights, fit_correction, corrected

def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    digest = sha256()
    for chunk in iter(lambda: stream.read(2**20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def image_fingerprints(rows, scenes):
    acquired = sorted({(row["case"], i) for row in rows for i in row["acquired"]})
    return {f"{case}/{i}": file_hash(scenes[case].image_paths[i]) for case, i in acquired}


def data_fingerprint(rows, scenes):
    cases = sorted({row["case"] for row in rows})
    calibrations = {case: file_hash(scenes[case].folder / "cameras_sphere.npz") for case in cases}
    return fingerprint([rows, image_fingerprints(rows, scenes), calibrations])


"""Optical diagnostics for adaptation to measured reconstruction gains"""

def released_optics(scene, acquired):
    """Use acquired released directions and validity for an oracle-only diagnostic."""
    direction = np.load(scene.folder / "out_dir.npy", mmap_mode="r")
    valid = np.load(scene.folder / "valid_mask.npy", mmap_mode="r")
    features = []
    for camera in acquired:
        draws = np.asarray(direction[camera, ::8, ::8], dtype=float)
        mask = valid[camera, ::8, ::8] > 0
        mask &= np.isfinite(draws).all(axis=-1) & (np.linalg.norm(draws, axis=-1) > 0.5)
        vectors = draws[mask]
        if not len(vectors):
            raise ValueError(f"No usable released directions for {scene.folder.name}/{camera}")
        concentration = np.linalg.norm(vectors.mean(axis=0))
        adjacent = mask[:, 1:] & mask[:, :-1]
        local_change = np.linalg.norm(draws[:, 1:] - draws[:, :-1], axis=-1)[adjacent]
        features.append([mask.mean(), concentration, local_change.mean() if adjacent.any() else 0.])
    return np.asarray(features)


def oracle_features(scene, row):
    acquired, candidates = row["acquired"], row["candidates"]
    descriptors = released_optics(scene, acquired)
    cosine = scene.camera_poses[candidates, :3] @ scene.camera_poses[acquired, :3].T
    weights = np.exp(4 * (cosine - cosine.max(axis=1, keepdims=True)))
    return weights @ descriptors / weights.sum(axis=1, keepdims=True)


"""Experiment orchestration"""

def evaluate_adaptation(rows, scenes, models, *, gain_scale=20):
    """Test corrections on one RCTrans object at a time, fitting on the other four. For NaturalTransRecon, use the correction fitted on RCTrans cat and hand."""
    rc = [row for row in rows if row["backend"] == "RCTrans"] # Used to fit the corrections
    ntr = [row for row in rows if row["backend"] == "NaturalTransRecon"] # Used to testing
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

    # Fit a correction for each RCTrans object using LOOCV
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
