"""Tests for the Google Sheets row-level update helpers.

These tests never touch the network.  ``FakeWorksheet`` mimics just enough of
the gspread API (``get_all_values`` and ``batch_update``) to exercise
``update_sheet_rows`` end to end.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from expense_tracker.models import Transaction
from expense_tracker.sheets import (
    COLUMNS,
    _month_matches,
    _upsert_month,
    compute_patch,
    resolve_row_indexes,
    row_to_dict,
    update_sheet_rows,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _row(
    transaction_id: str,
    *,
    month: str = "2026-06",
    merchant: str = "AMAZON MKTPLACE",
    description: str = "AMZN order",
    category: str = "Uncategorized",
    subcategory: str = "",
    source: str = "Amazon",
) -> list[str]:
    """Build a sheet row in COLUMNS order with sensible defaults."""
    values = {
        "transaction_id": transaction_id,
        "date": f"{month}-15",
        "month": month,
        "merchant": merchant,
        "description": description,
        "amount": "-42.00",
        "institution": "chase",
        "account": "Chase Credit Card",
        "category": category,
        "subcategory": subcategory,
        "is_return": "FALSE",
        "is_recurring": "FALSE",
        "split_from": "",
        "source": source,
    }
    return [values[column] for column in COLUMNS]


def _sheet(*rows: list[str]) -> list[list[str]]:
    return [list(COLUMNS)] + [list(row) for row in rows]


class FakeWorksheet:
    """Minimal stand-in for ``gspread.Worksheet``."""

    def __init__(self, values: list[list[str]]) -> None:
        self.values = [list(r) for r in values]
        self.calls: list[list[dict]] = []

    def get_all_values(self) -> list[list[str]]:
        return [list(r) for r in self.values]

    def clear(self) -> None:
        self.values = []

    def update(self, values, value_input_option=None) -> None:
        self.values = [list(r) for r in values]

    def batch_update(self, data, value_input_option=None) -> dict:
        self.calls.append(data)
        for item in data:
            a1 = item["range"]
            letters = "".join(ch for ch in a1 if ch.isalpha())
            row_number = int("".join(ch for ch in a1 if ch.isdigit()))
            column = 0
            for ch in letters.upper():
                column = column * 26 + (ord(ch) - ord("A") + 1)
            self.values[row_number - 1][column - 1] = item["values"][0][0]
        return {"responses": []}


def _column(values: list[list[str]], name: str) -> list[str]:
    index = COLUMNS.index(name)
    return [row[index] for row in values[1:]]


# ---------------------------------------------------------------------------
# row_to_dict
# ---------------------------------------------------------------------------


class TestRowToDict:
    def test_maps_header_to_values(self) -> None:
        header = ["a", "b"]
        assert row_to_dict(header, ["1", "2"]) == {"a": "1", "b": "2"}

    def test_ragged_row_pads_with_empty_string(self) -> None:
        assert row_to_dict(["a", "b", "c"], ["1"]) == {"a": "1", "b": "", "c": ""}


# ---------------------------------------------------------------------------
# resolve_row_indexes
# ---------------------------------------------------------------------------


class TestResolveRowIndexes:
    def test_by_transaction_id(self) -> None:
        rows = [_row("aaa"), _row("bbb")]
        indexes, missing, invalid = resolve_row_indexes(
            list(COLUMNS), rows, transaction_ids=["bbb"]
        )
        assert indexes == [1]
        assert missing == []
        assert invalid == []

    def test_by_row_number_is_absolute(self) -> None:
        rows = [_row("aaa"), _row("bbb")]
        # Sheet row 3 is the second data row -> index 1.
        indexes, _, _ = resolve_row_indexes(list(COLUMNS), rows, row_numbers=[3])
        assert indexes == [1]

    def test_duplicate_selectors_are_deduped(self) -> None:
        rows = [_row("aaa"), _row("bbb")]
        indexes, _, _ = resolve_row_indexes(
            list(COLUMNS), rows, transaction_ids=["bbb"], row_numbers=[3]
        )
        assert indexes == [1]

    def test_missing_and_invalid_are_reported(self) -> None:
        rows = [_row("aaa")]
        indexes, missing, invalid = resolve_row_indexes(
            list(COLUMNS), rows, transaction_ids=["zzz"], row_numbers=[1, 99]
        )
        assert indexes == []
        assert missing == ["zzz"]
        assert invalid == [1, 99]


# ---------------------------------------------------------------------------
# compute_patch
# ---------------------------------------------------------------------------


class TestComputePatch:
    def test_only_changed_columns_are_reported(self) -> None:
        row = _row("aaa")
        changes = compute_patch(
            list(COLUMNS),
            row,
            {"category": "Personal Care", "subcategory": "Cosmetics"},
        )
        assert changes == {
            "category": ("Uncategorized", "Personal Care"),
            "subcategory": ("", "Cosmetics"),
        }

    def test_no_op_patch_is_empty(self) -> None:
        row = _row("aaa", category="Personal Care")
        assert compute_patch(list(COLUMNS), row, {"category": "Personal Care"}) == {}

    def test_boolean_rendering(self) -> None:
        changes = compute_patch(list(COLUMNS), _row("aaa"), {"is_recurring": True})
        assert changes == {"is_recurring": ("FALSE", "TRUE")}

    def test_unknown_column_raises(self) -> None:
        with pytest.raises(ValueError, match="not present in sheet"):
            compute_patch(list(COLUMNS), _row("aaa"), {"nope": "x"})


# ---------------------------------------------------------------------------
# _month_matches
# ---------------------------------------------------------------------------


class TestMonthMatches:
    def test_exact_match(self) -> None:
        assert _month_matches("2026-06", "2026-06")

    def test_unpadded_google_sheets_date_rendering(self) -> None:
        assert _month_matches("2025-1", "2025-01")

    def test_different_month(self) -> None:
        assert not _month_matches("2026-07", "2026-06")

    def test_serial_number_is_not_a_match(self) -> None:
        assert not _month_matches("46174", "2026-06")


# ---------------------------------------------------------------------------
# update_sheet_rows
# ---------------------------------------------------------------------------


class TestUpdateSheetRows:
    def test_dry_run_writes_nothing(self) -> None:
        worksheet = FakeWorksheet(_sheet(_row("aaa")))
        records = update_sheet_rows(
            worksheet,
            patch={"category": "Personal Care", "subcategory": "Cosmetics"},
            month="2026-06",
            transaction_ids=["aaa"],
            dry_run=True,
        )
        assert worksheet.calls == []
        assert records[0]["sheet_row"] == 2
        assert records[0]["changes"]["category"] == ("Uncategorized", "Personal Care")

    def test_write_updates_only_target_cells(self) -> None:
        worksheet = FakeWorksheet(_sheet(_row("aaa"), _row("bbb", category="Food & Dining")))
        update_sheet_rows(
            worksheet,
            patch={"category": "Personal Care", "subcategory": "Cosmetics"},
            month="2026-06",
            transaction_ids=["aaa"],
        )
        assert _column(worksheet.values, "category") == ["Personal Care", "Food & Dining"]
        assert _column(worksheet.values, "subcategory") == ["Cosmetics", ""]
        # Untouched columns keep their values.
        assert _column(worksheet.values, "merchant") == [
            "AMAZON MKTPLACE",
            "AMAZON MKTPLACE",
        ]

    def test_update_by_row_number(self) -> None:
        worksheet = FakeWorksheet(_sheet(_row("aaa"), _row("bbb")))
        update_sheet_rows(
            worksheet,
            patch={"source": "Target"},
            month="2026-06",
            row_numbers=[3],
        )
        assert _column(worksheet.values, "source") == ["Amazon", "Target"]

    def test_no_op_patch_does_not_call_api(self) -> None:
        worksheet = FakeWorksheet(_sheet(_row("aaa", category="Personal Care")))
        records = update_sheet_rows(
            worksheet,
            patch={"category": "Personal Care"},
            month="2026-06",
            transaction_ids=["aaa"],
        )
        assert worksheet.calls == []
        assert records[0]["changes"] == {}

    def test_missing_transaction_id_raises_keyerror(self) -> None:
        worksheet = FakeWorksheet(_sheet(_row("aaa")))
        with pytest.raises(KeyError, match="zzz"):
            update_sheet_rows(
                worksheet,
                patch={"category": "Personal Care"},
                month="2026-06",
                transaction_ids=["zzz"],
            )
        assert worksheet.calls == []

    def test_out_of_range_row_raises_indexerror(self) -> None:
        worksheet = FakeWorksheet(_sheet(_row("aaa")))
        with pytest.raises(IndexError):
            update_sheet_rows(
                worksheet,
                patch={"category": "Personal Care"},
                month="2026-06",
                row_numbers=[50],
            )

    def test_month_mismatch_raises(self) -> None:
        worksheet = FakeWorksheet(_sheet(_row("aaa", month="2026-07")))
        with pytest.raises(ValueError, match="belongs to"):
            update_sheet_rows(
                worksheet,
                patch={"category": "Personal Care"},
                month="2026-06",
                transaction_ids=["aaa"],
            )
        assert worksheet.calls == []

    def test_unpadded_month_cell_still_matches(self) -> None:
        worksheet = FakeWorksheet(_sheet(_row("aaa", month="2026-6")))
        update_sheet_rows(
            worksheet,
            patch={"category": "Personal Care"},
            month="2026-06",
            transaction_ids=["aaa"],
        )
        assert _column(worksheet.values, "category") == ["Personal Care"]

    def test_non_patchable_column_raises(self) -> None:
        worksheet = FakeWorksheet(_sheet(_row("aaa")))
        with pytest.raises(ValueError, match="not patchable"):
            update_sheet_rows(
                worksheet,
                patch={"transaction_id": "hacked"},
                month="2026-06",
                transaction_ids=["aaa"],
            )

    def test_empty_worksheet_raises(self) -> None:
        worksheet = FakeWorksheet([])
        with pytest.raises(ValueError, match="empty"):
            update_sheet_rows(
                worksheet,
                patch={"category": "Personal Care"},
                transaction_ids=["aaa"],
            )


# ---------------------------------------------------------------------------
# _upsert_month (exp-bto)
# ---------------------------------------------------------------------------


def _txn(transaction_id: str, day: date) -> Transaction:
    return Transaction(
        transaction_id=transaction_id,
        date=day,
        merchant="KING SOOPERS",
        description="KING SOOPERS #123",
        amount=Decimal("-10.00"),
        institution="chase",
        account="Chase Credit Card",
    )


class TestUpsertMonth:
    def test_replaces_rows_rendered_as_unpadded_dates(self) -> None:
        # Google Sheets renders a USER_ENTERED "2025-01" as "2025-1".
        worksheet = FakeWorksheet(
            _sheet(_row("old1", month="2025-1"), _row("keep", month="2025-2"))
        )
        written = _upsert_month(worksheet, [_txn("new1", date(2025, 1, 15))], "2025-01")
        assert written == 1
        ids = _column(worksheet.values, "transaction_id")
        assert sorted(ids) == ["keep", "new1"]

    def test_replaces_mixed_padded_and_unpadded_rows(self) -> None:
        worksheet = FakeWorksheet(_sheet(_row("a", month="2025-03"), _row("b", month="2025-3")))
        _upsert_month(worksheet, [_txn("c", date(2025, 3, 1))], "2025-03")
        assert _column(worksheet.values, "transaction_id") == ["c"]

    def test_ragged_row_without_month_cell_is_kept(self) -> None:
        ragged = ["zzz", "2025-01-01"]
        worksheet = FakeWorksheet(_sheet(ragged))
        _upsert_month(worksheet, [_txn("n", date(2025, 1, 2))], "2025-01")
        assert worksheet.values[1][0] == "zzz"
