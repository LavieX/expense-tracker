"""Tests for recurring-merchant auto-detection."""

from __future__ import annotations

import csv
from pathlib import Path

from expense_tracker.recurring import detect_recurring


def _write_month(output_dir: Path, name: str, month: str, merchant: str, amount: str) -> None:
    with (output_dir / name).open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["date", "merchant", "amount"])
        writer.writeheader()
        writer.writerow({"date": f"{month}-05", "merchant": merchant, "amount": amount})


class TestDetectRecurring:
    def test_three_similar_months_is_recurring(self, tmp_path: Path) -> None:
        for m in ("2026-07", "2026-08", "2026-09"):
            _write_month(tmp_path, f"{m}.csv", m, "NETFLIX", "-15.49")
        assert detect_recurring([], tmp_path) == ["NETFLIX"]

    def test_two_months_is_not_recurring(self, tmp_path: Path) -> None:
        for m in ("2026-08", "2026-09"):
            _write_month(tmp_path, f"{m}.csv", m, "NETFLIX", "-15.49")
        assert detect_recurring([], tmp_path) == []

    def test_dissimilar_amounts_not_recurring(self, tmp_path: Path) -> None:
        for m, amt in (("2026-07", "-10.00"), ("2026-08", "-50.00"), ("2026-09", "-10.00")):
            _write_month(tmp_path, f"{m}.csv", m, "SHOP", amt)
        assert detect_recurring([], tmp_path) == []

    def test_target_month_file_is_excluded(self, tmp_path: Path) -> None:
        """Re-processing a month must not count its own earlier output."""
        for m in ("2026-08", "2026-09", "2026-10"):
            _write_month(tmp_path, f"{m}.csv", m, "NETFLIX", "-15.49")
        assert detect_recurring([], tmp_path, exclude_month="2026-10") == []
        assert detect_recurring([], tmp_path) == ["NETFLIX"]

    def test_non_month_csvs_are_ignored(self, tmp_path: Path) -> None:
        """A corrected copy must not double-count its month."""
        _write_month(tmp_path, "2026-08.csv", "2026-08", "GYM", "-50.00")
        _write_month(tmp_path, "2026-09.csv", "2026-09", "GYM", "-50.00")
        _write_month(tmp_path, "2026-07-corrected.csv", "2026-07", "GYM", "-50.00")
        assert detect_recurring([], tmp_path) == []
