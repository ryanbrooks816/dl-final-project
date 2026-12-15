"""Utilities for verifying experimental inputs and saved results."""

from hashlib import sha256
import json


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

