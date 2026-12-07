"""Download and checksum the NaturalTransRecon inputs for the pig and dog scenes."""

import argparse
import csv
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlencode

from config import NTR_SYN_ROOT


def matches(path, row):
    """Check both the byte count and the SHA-256 digest from the manifest."""
    if not path.is_file() or path.stat().st_size != int(row["bytes"]):
        return False
    return hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]


def fetch(data_dir, row):
    destination = data_dir / row["path"]
    if matches(destination, row):
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    query = urlencode({"id": row["drive_id"], "export": "download", "confirm": "t"})
    url = "https://drive.usercontent.google.com/download?" + query

    # A failed or interrupted transfer must never replace a complete dataset file.
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as staging_file:
        staging_path = Path(staging_file.name)
    try:
        download = subprocess.run(
            [
                "curl", "--fail", "--location", "--silent", "--show-error",
                "--connect-timeout", "15", "--max-time", "90", "--retry", "2",
                "--output", str(staging_path), "--write-out", "%{http_code}", url,
            ],
            capture_output=True,
            text=True,
        )
        if download.returncode:
            if download.stdout.strip() in {"403", "429"}:
                raise RuntimeError("Google Drive denied or rate-limited the download. Retry later.")
            raise RuntimeError(download.stderr.strip() or "Could not reach Google Drive.")
        if not matches(staging_path, row):
            raise RuntimeError(
                "Download failed size or SHA-256 verification. Drive may have returned an "
                "access or quota page, or the upstream file may have changed."
            )
        staging_path.replace(destination)
    finally:
        staging_path.unlink(missing_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data_dir", nargs="?", default=NTR_SYN_ROOT, type=Path, help="Parent directory for the pig and dog folders"
    )
    args = parser.parse_args()
    manifest_path = Path(__file__).with_name("inputs.csv")
    with manifest_path.open(newline="") as manifest:
        inputs = list(csv.DictReader(manifest))

    downloaded_count = 0
    for verified_count, row in enumerate(inputs, start=1):
        try:
            downloaded_count += fetch(args.data_dir, row)
        except (OSError, RuntimeError) as error:
            sys.exit(
                f"{row['path']}: {error}\nInstall curl if it is missing. "
                "Rerun this command to resume from verified files."
            )
        if verified_count % 25 == 0:
            print(f"Verified {verified_count}/{len(inputs)} files", flush=True)
    existing_count = len(inputs) - downloaded_count
    print(
        f"Verified all {len(inputs)} files in {args.data_dir} "
        f"({downloaded_count} downloaded, {existing_count} already present)."
    )


if __name__ == "__main__":
    main()
