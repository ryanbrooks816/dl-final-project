import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import ROOT


def load_registry(path: Path = ROOT / "results/experiments.json"):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_records(registry):
    records = {run["run_id"]: run for run in registry["runs"]}
    assert len(records) == len(registry["runs"]), "Duplicate reconstruction run IDs"
    return records


def _status_label(run, measurements):
    if run.get("measurements_from_parent"):
        return "Completed, reused matching run"
    if run["status"] == "measured":
        return ("Completed" if "surface" in measurements["final"]
                else "Completed, silhouette only")
    return {
        "failed": "Failed", "cancelled": "Cancelled",
        "completed_unmeasured": "Completed, scores unavailable",
        "planned": "Planned", "unknown": "No score collected",
        "outstanding": run.get("job", {}).get("state", "Outstanding"),
    }[run["status"]]


def load_results(path: Path):
    """Load the registry and flatten the fields used in the reconstruction comparisons."""
    registry = load_registry(path)
    records = run_records(registry)

    assert registry["schema_version"] == 1
    assert registry["surface_protocol"] == {"samples": 100_000, "threshold_fraction": 0.01, "seed": 0}

    fields = (
        "run_id", "backend", "case", "experiment_type", "budget", "strategy",
        "selection_seed", "selected", "held_out", "iterations", "parent_run", "validation"
    )
    rows = []
    for run_id, run in records.items():
        selected, held_out = run["selected"], run["held_out"]
        assert len(set(selected)) == len(selected) == run["budget"], run_id
        assert len(set(held_out)) == len(held_out), run_id
        assert set(selected).isdisjoint(held_out), run_id
        assert run["parent_run"] is None or run["parent_run"] in records, run_id
        for stage in ("initial", "final"):
            result = run["measurements"].get(stage, {})
            if "surface" in result:
                assert result["surface_protocol"] == "standard", (run_id, stage)

        # Read reused scores from the run that produced them.
        source = records[run["parent_run"]] if run.get("measurements_from_parent") else run
        measurements = source["measurements"]
        row = {field: run[field] for field in fields}
        row["status"] = _status_label(run, measurements)

        masks = measurements.get("training_masks", [])
        row["training_mask_iou"] = np.mean([view["iou"] for view in masks]) if masks else None

        initial = measurements.get("initial", {}).get("surface", {})
        final = measurements.get("final", {})
        surface = final.get("surface", {})
        ious = [view["iou"] for view in final.get("silhouettes", []) if "iou" in view]
        row.update(
            initial_f_score=initial.get("f_score"),
            final_f_score=surface.get("f_score"),
            final_precision=surface.get("precision"),
            final_recall=surface.get("recall"),
            final_normal_consistency=surface.get("normal_consistency"),
            final_normalized_chamfer=surface.get("chamfer_l1_over_gt_diagonal"),
            final_held_out_iou=np.mean(ious) if ious else None,
        )

        rows.append(row)

    run_table = pd.DataFrame(rows).set_index("run_id", drop=False)
    run_table["selection_seed"] = run_table.selection_seed.astype("Int64")
    return registry, records, run_table


def validate_ntr_baselines(baseline_results, records):
    """
    Confirm that the baseline results from NaturalTransRecon are consistent with 
    the expected settings and relationships reported in the reconstruction notebook.
    """
    assert not baseline_results.duplicated(["case", "budget", "strategy", "selection_seed"]).any()

    EXPECTED_ITERATIONS = {
        "scene_appearance": 60_000,
        "initialization": 5_000,
        "refinement": 5_000
    }

    for run_id in baseline_results.run_id:
        child = records[run_id]
        assert child["training_seed"] == 0
        assert child["iterations"] == EXPECTED_ITERATIONS
        assert len(child["held_out"]) == 4

        if "imported_checkpoint" not in child.get("hashes", {}):
            assert child["backend_settings"]["stage1_schedule_iterations"] == 300_000

        if child["experiment_type"] == "nested_budget":
            parent = records[child["parent_run"]]

            assert set(child["selected"]) < set(parent["selected"])
            assert child["held_out"] == parent["held_out"]

            for field in (
                "backend",
                "dataset",
                "case",
                "strategy",
                "training_seed",
                "iterations",
                "supervision",
                "hashes"
            ):
                assert child[field] == parent[field], (run_id, field)

    # Ensure comparisons use the same evaluation cameras within each object
    for case, scene in baseline_results.groupby("case"):
        assert len({
            frozenset(indices)
            for indices in scene.held_out
        }) == 1, case

    assert (baseline_results.validation == "verified").all()
