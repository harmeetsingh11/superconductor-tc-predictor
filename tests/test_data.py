"""Tests for dataset download and validation logic (no network access needed)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from superconductor_tc import data


def make_zip(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buffer.getvalue()


def csv_with_rows(n: int) -> str:
    return "a,b\n" + "".join(f"{i},{i}\n" for i in range(n))


@pytest.fixture
def small_expected(monkeypatch):
    """Shrink the expected row counts so tests use tiny files."""
    monkeypatch.setattr(data, "EXPECTED_ROWS", {"train.csv": 3, "unique_m.csv": 2})


def test_count_data_rows_excludes_header(tmp_path: Path):
    path = tmp_path / "x.csv"
    path.write_text(csv_with_rows(5))
    assert data.count_data_rows(path) == 5


def test_extract_and_validate(tmp_path: Path, small_expected):
    archive = make_zip({"train.csv": csv_with_rows(3), "unique_m.csv": csv_with_rows(2)})
    data.extract_expected_files(archive, raw_dir=tmp_path)
    assert data.files_are_valid(raw_dir=tmp_path, checksum_file=tmp_path / "none.sha256")


def test_wrong_row_count_is_rejected(tmp_path: Path, small_expected):
    archive = make_zip({"train.csv": csv_with_rows(1), "unique_m.csv": csv_with_rows(2)})
    data.extract_expected_files(archive, raw_dir=tmp_path)
    assert not data.files_are_valid(raw_dir=tmp_path, checksum_file=tmp_path / "none.sha256")


def test_checksum_mismatch_is_rejected(tmp_path: Path, small_expected):
    archive = make_zip({"train.csv": csv_with_rows(3), "unique_m.csv": csv_with_rows(2)})
    data.extract_expected_files(archive, raw_dir=tmp_path)
    checksums = tmp_path / "checksums.sha256"
    checksums.write_text("0" * 64 + "  train.csv\n")
    assert not data.files_are_valid(raw_dir=tmp_path, checksum_file=checksums)


def test_missing_file_in_archive_raises(tmp_path: Path, small_expected):
    archive = make_zip({"train.csv": csv_with_rows(3)})
    with pytest.raises(RuntimeError, match="missing expected files"):
        data.extract_expected_files(archive, raw_dir=tmp_path)


def test_path_traversal_entries_stay_inside_raw_dir(tmp_path: Path, small_expected):
    raw_dir = tmp_path / "raw"
    archive = make_zip(
        {
            "../../train.csv": csv_with_rows(3),
            "nested/dir/unique_m.csv": csv_with_rows(2),
        }
    )
    data.extract_expected_files(archive, raw_dir=raw_dir)
    assert sorted(p.name for p in raw_dir.iterdir()) == ["train.csv", "unique_m.csv"]
    assert not (tmp_path.parent / "train.csv").exists()
