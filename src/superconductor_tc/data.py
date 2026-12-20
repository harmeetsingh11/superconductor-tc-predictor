"""Download and validate the UCI Superconductivity dataset.

The dataset is committed to this repository under data/raw/, so you normally do not
need to run this. It is kept as a fallback and to document exactly where the data
comes from.

Source:  UCI Machine Learning Repository, dataset 464 ("Superconductivty Data")
         https://archive.ics.uci.edu/dataset/464/superconductivty+data
License: CC BY 4.0. Donated by K. Hamidieh (2018). The underlying records come from
         the public SuperCon database of the National Institute for Materials Science (Japan).

Usage:
    uv run python -m superconductor_tc.data           # download only if files are missing
    uv run python -m superconductor_tc.data --force   # re-download and overwrite
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from superconductor_tc.config import CHECKSUM_FILE, RAW_DIR

# "superconductivty" (missing "i") is how UCI spells the dataset name in its URL.
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip"
DATASET_PAGE = "https://archive.ics.uci.edu/dataset/464/superconductivty+data"

# Files expected inside the zip, with the number of data rows (header excluded).
EXPECTED_ROWS = {
    "train.csv": 21263,
    "unique_m.csv": 21263,
}


def count_data_rows(path: Path) -> int:
    """Count lines in a CSV file, excluding the header."""
    with path.open("rb") as f:
        return sum(1 for _ in f) - 1


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checksums(checksum_file: Path = CHECKSUM_FILE) -> dict[str, str]:
    """Read a sha256sum-style file ('<sha256>  <filename>'), if it exists."""
    if not checksum_file.exists():
        return {}
    checksums = {}
    for line in checksum_file.read_text().splitlines():
        if line.strip():
            digest, name = line.split()
            checksums[Path(name).name] = digest
    return checksums


def files_are_valid(raw_dir: Path = RAW_DIR, checksum_file: Path = CHECKSUM_FILE) -> bool:
    """True if every expected file exists, has the right row count and a matching checksum."""
    checksums = load_checksums(checksum_file)
    for name, rows in EXPECTED_ROWS.items():
        path = raw_dir / name
        if not path.exists():
            return False
        if count_data_rows(path) != rows:
            print(f"  {name}: unexpected row count")
            return False
        if name in checksums and sha256_of(path) != checksums[name]:
            print(f"  {name}: checksum mismatch")
            return False
    return True


def download(url: str, retries: int = 3, timeout: int = 60) -> bytes:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            print(f"Downloading {url} (attempt {attempt}/{retries}) ...")
            request = urllib.request.Request(url, headers={"User-Agent": "superconductor-tc"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except Exception as error:
            last_error = error
            time.sleep(2 * attempt)
    raise RuntimeError(f"Download failed after {retries} attempts: {last_error}")


def extract_expected_files(archive: bytes, raw_dir: Path = RAW_DIR) -> None:
    """Extract only the expected CSV files, matched by base name.

    Matching on the base name and writing to a fixed directory means a malicious
    archive entry such as '../../etc/passwd' can never be written outside raw_dir.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        members = {Path(m).name: m for m in zf.namelist() if not m.endswith("/")}
        missing = [name for name in EXPECTED_ROWS if name not in members]
        if missing:
            raise RuntimeError(f"Zip archive is missing expected files: {missing}")
        for name in EXPECTED_ROWS:
            (raw_dir / name).write_bytes(zf.read(members[name]))
            print(f"  extracted {name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the UCI Superconductivity dataset.")
    parser.add_argument("--force", action="store_true", help="re-download even if files exist")
    args = parser.parse_args(argv)

    if not args.force and files_are_valid():
        print(f"Data already present and valid in {RAW_DIR}")
        return 0

    try:
        extract_expected_files(download(UCI_ZIP_URL))
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        print(
            f"Download the zip manually from {DATASET_PAGE} and unzip train.csv and "
            f"unique_m.csv into {RAW_DIR}",
            file=sys.stderr,
        )
        return 1

    if not files_are_valid():
        print("ERROR: downloaded files failed validation", file=sys.stderr)
        return 1

    for name, rows in EXPECTED_ROWS.items():
        print(f"OK  {name:14s} {rows} rows  sha256={sha256_of(RAW_DIR / name)[:16]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
