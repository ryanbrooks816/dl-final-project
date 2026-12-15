"""Prepare reconstruction inputs from the saved camera selections and load one Slurm task."""

import json
import os
from pathlib import Path

from config import ROOT
from reconstruction_results import load_registry, run_records


def write_json(path, data):
    """Replace a complete file so an interrupted job leaves the previous state readable."""
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def prepare_runs(output, run_ids):
    """Write one run.json per selection and a plan for a single backend."""
    records = run_records(load_registry())
    runs = [records[name] for name in run_ids]
    if len({r["backend"] for r in runs}) != 1 or len(set(run_ids)) != len(runs):
        raise ValueError("Choose distinct runs from one backend")

    output = ROOT / output
    output.mkdir(parents=True)
    paths = []
    for index, record in enumerate(runs):
        path = output / str(index) / "run.json"
        path.parent.mkdir()
        # Keep the inputs separate from the original scores and job metadata.
        spec = {
            key: record[key]
            for key in (
                "run_id",
                "backend",
                "case",
                "budget",
                "selected",
                "held_out",
                "training_seed",
                "iterations",
                "backend_settings",
                "experiment_type",
            )
        }
        spec["data"] = record["paths"]["data"]
        write_json(path, spec)
        paths.append(str(path.relative_to(output)))
    write_json(output / "plan.json", {"runs": paths})


def load_run(path, backend):
    """Read a single manifest or select a zero-based array entry from a plan."""
    path = Path(path).resolve()
    spec = json.loads(path.read_text())
    if "runs" in spec:
        index = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
        if not 0 <= index < len(spec["runs"]):
            raise ValueError(f"Array task {index} is outside {path}")
        path = path.parent / spec["runs"][index]
        spec = json.loads(path.read_text())

    if spec["backend"] != backend or spec["training_seed"] != 0:
        raise ValueError(f"Expected a {backend} run with training seed 0")
    selected = spec["selected"]
    held_out = spec["held_out"]
    if not selected or selected != sorted(set(selected)) or len(selected) != spec["budget"]:
        raise ValueError("Expected sorted, distinct training cameras matching the budget")
    if len(set(held_out)) != 4 or len(held_out) != 4:
        raise ValueError("Expected four distinct held-out cameras")
    count = len(list((ROOT / spec["data"] / "image").glob("*.png")))
    if set(selected).intersection(held_out) or not set(selected + held_out) <= set(range(count)):
        raise ValueError("Training and held-out cameras must be disjoint and in range")
    return path.parent, spec
