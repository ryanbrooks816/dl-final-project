import json
import numpy as np
import pandas as pd
from pathlib import Path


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
    registry = json.loads(Path(path).read_text(encoding="utf-8"))
    SURFACE = registry["surface_protocol"]
    records = {run["run_id"]: run for run in registry["runs"]}

    assert registry["schema_version"] == 1
    assert len(records) == len(registry["runs"])
    assert SURFACE == {"samples": 100_000, "threshold_fraction": 0.01, "seed": 0}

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

    rows = []

    for run in records.values():
        # Read reused scores from the run that produced them.
        measured_run = records[run["parent_run"]] if run.get("measurements_from_parent") else run
        measurements = measured_run["measurements"]

        row = run.copy()
        row.update(
            measurement_run=measured_run["run_id"],
            stage1_schedule_iterations=run.get("backend_settings", {}).get("stage1_schedule_iterations"),
            job_id=run.get("job", {}).get("id"),
            job_state=run.get("job", {}).get("state"),
            status=_status_label(run, measurements),
            failure_reason=run.get("failure_reason"),
            manifest=", ".join(measured_run["provenance"].get("manifest", [])),
            metric_source=", ".join(measured_run["provenance"].get("evaluation", [])),
        )

        masks = measurements.get("training_masks", [])
        row["training_mask_iou"] = np.mean([view["iou"] for view in masks]) if masks else None

        for stage in ("initial", "final"):
            result = measurements.get(stage, {})
            surface = result.get("surface", {})

            ious = [
                view["iou"]
                for view in result.get("silhouettes", [])
                if "iou" in view
            ]

            metrics = {
                "f_score": surface.get("f_score"),
                "precision": surface.get("precision"),
                "recall": surface.get("recall"),
                "normal_consistency": surface.get("normal_consistency"),
                "normalized_chamfer": surface.get("chamfer_l1_over_gt_diagonal"),
                "held_out_iou": np.mean(ious) if ious else None,
                "rescored_mesh": result.get("rescored_mesh")
            }

            row.update({
                f"{stage}_{key}": value
                for key, value in metrics.items()
            })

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

    for run in baseline_results.itertuples():
        assert run.training_seed == 0
        assert run.iterations == EXPECTED_ITERATIONS
        assert len(run.held_out) == 4

        child = records[run.run_id]

        if "imported_checkpoint" not in child.get("hashes", {}):
            assert run.stage1_schedule_iterations == 300_000

        if run.experiment_type == "nested_budget":
            parent = records[run.parent_run]

            assert set(run.selected) < set(parent["selected"])
            assert run.held_out == parent["held_out"]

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
                assert child[field] == parent[field], (run.run_id, field)

    # Ensure comparisons use the same evaluation cameras within each object
    for case, scene in baseline_results.groupby("case"):
        assert len({
            frozenset(indices)
            for indices in scene.held_out
        }) == 1, case

    assert (baseline_results.validation == "verified").all()
