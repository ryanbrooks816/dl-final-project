"""Download the public NaturalTransRecon camera, mesh and mask files for the four synthetic scenes."""

import argparse
import csv
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlencode

from config import NTR_SYN_ROOT


def matches(path, manifest_entry):
    if not path.is_file() or path.stat().st_size != int(manifest_entry["bytes"]):
        return False
    return hashlib.sha256(path.read_bytes()).hexdigest() == manifest_entry["sha256"]


def fetch(data_dir, manifest_entry):
    destination = data_dir / manifest_entry["path"]
    if matches(destination, manifest_entry):
        return False

    destination.parent.mkdir(parents=True, exist_ok=True)
    query = urlencode({"id": manifest_entry["drive_id"], "export": "download", "confirm": "t"})
    url = "https://drive.usercontent.google.com/download?" + query
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        partial_download = Path(handle.name)
    try:
        curl_result = subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--connect-timeout",
                "15",
                "--max-time",
                "90",
                "--retry",
                "2",
                "--output",
                str(partial_download),
                "--write-out",
                "%{http_code}",
                url,
            ],
            capture_output=True,
            text=True,
        )
        if curl_result.returncode:
            if curl_result.stdout.strip() in {"403", "429"}:
                raise RuntimeError(
                    "Google Drive denied or rate-limited the download. Retry later."
                )
            raise RuntimeError(curl_result.stderr.strip() or "Could not reach Google Drive.")
        if not matches(partial_download, manifest_entry):
            raise RuntimeError(
                "Download failed size or SHA-256 verification. "
                "Drive may have returned an access or quota page, "
                "or the upstream file may have changed."
            )
        partial_download.replace(destination)
    finally:
        partial_download.unlink(missing_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data_dir", nargs="?", default=NTR_SYN_ROOT, type=Path, help="Parent directory for the four scene folders"
    )
    args = parser.parse_args()
    download_count = 0
    with Path(__file__).with_name("inputs.csv").open(newline="") as manifest:
        manifest_entries = list(csv.DictReader(manifest))
    for verified_count, manifest_entry in enumerate(manifest_entries, start=1):
        try:
            download_count += fetch(args.data_dir, manifest_entry)
        except (OSError, RuntimeError) as error:
            sys.exit(
                f"{manifest_entry['path']}: {error}\nInstall curl if it is missing. "
                "Rerun this command to resume from verified files."
            )
        if verified_count % 25 == 0:
            print(f"Verified {verified_count}/{len(manifest_entries)} files", flush=True)
    print(
        f"Verified all {len(manifest_entries)} files in {args.data_dir} "
        f"({download_count} downloaded, {len(manifest_entries) - download_count} already present)."
    )


if __name__ == "__main__":
    main()
