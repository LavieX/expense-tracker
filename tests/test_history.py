"""Tests for the one-time history import into the Budget database."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from expense_tracker import db
from expense_tracker.config import load_config
from expense_tracker.export import CSV_COLUMNS
from expense_tracker.history import import_history
from expense_tracker.parsers import get_parser
from expense_tracker.sheets import normalize_sheet_amount, rows_by_month_from_values

FIXTURES = Path(__file__).parent / "fixtures"


def _write_output(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})


def _row(txn, category: str = "Food & Dining", **extra: str) -> dict[str, str]:
    row = {
        "transaction_id": txn.transaction_id,
        "date": txn.date.isoformat(),
        "month": txn.date.strftime("%Y-%m"),
        "merchant": txn.merchant,
        "description": txn.description,
        "amount": str(txn.amount),
        "institution": txn.institution,
        "account": txn.account,
        "category": category,
        "subcategory": "",
        "is_return": "False",
        "is_recurring": "False",
        "split_from": "",
        "source": "",
    }
    row.update(extra)
    return row


@pytest.fixture
def project(tmp_project_dir: Path) -> Path:
    """Project whose Chase dir holds a clean export plus one overlapping its first rows."""
    chase_dir = tmp_project_dir / "input" / "chase"
    valid = (FIXTURES / "chase_valid.csv").read_text()
    (chase_dir / "Activity2026.csv").write_text(valid)
    lines = valid.splitlines()
    # The overlapping export starts with an extra charge, so the shared rows sit at
    # different positions and get different legacy (position-based) ids.
    filler = "01/02/2026,01/03/2026,FILLER SHOP,Shopping,Sale,-1.00,"
    partial = [lines[0], filler, *lines[1:3]]
    (chase_dir / "Activity2026_partial.csv").write_text("\n".join(partial) + "\n")
    return tmp_project_dir


def _parse(project: Path, name: str):
    parser = get_parser("chase")
    return parser(project / "input" / "chase" / name, "chase", "Chase Credit Card").transactions


def test_overlapping_exports_store_each_bank_row_once(project: Path) -> None:
    conn = db.connect(project / "data" / "budget.db")
    report = import_history(conn, load_config(project), project, [])

    full = _parse(project, "Activity2026.csv")
    partial = _parse(project, "Activity2026_partial.csv")
    chase_rows = conn.execute(
        "SELECT COUNT(*) FROM bank_transactions WHERE institution = 'chase'"
    ).fetchone()[0]
    assert chase_rows == len(full) + 1  # + the filler row only the partial export has
    assert report.bank_rows_parsed > report.bank_rows_stored
    # every legacy id from both files resolves to a bank row
    for txn in full + partial:
        assert db.bank_txn_for_legacy(conn, txn.transaction_id) is not None


def test_legacy_double_counts_are_skipped_and_months_reconcile(project: Path) -> None:
    full = _parse(project, "Activity2026.csv")
    partial = _parse(project, "Activity2026_partial.csv")
    month = full[0].date.strftime("%Y-%m")
    in_month = [t for t in full if t.date.strftime("%Y-%m") == month]
    dupes = [
        t for t in partial if t.date.strftime("%Y-%m") == month and t.merchant != "FILLER SHOP"
    ]
    _write_output(project / "output" / f"{month}.csv", [_row(t) for t in in_month + dupes])

    conn = db.connect(project / "data" / "budget.db")
    report = import_history(conn, load_config(project), project, [])

    assert report.duplicate_rows == len(dupes)
    check = next(m for m in report.months if m.month == month)
    assert check.unexplained_cents == 0
    assert check.db_cents == sum(int(t.amount * 100) for t in in_month)


def test_split_rows_become_line_items_on_parent(project: Path) -> None:
    full = _parse(project, "Activity2026.csv")
    parent = full[0]
    month = parent.date.strftime("%Y-%m")
    half = parent.amount / 2
    items = [
        _row(
            parent,
            "Food & Dining",
            transaction_id=f"{parent.transaction_id}-{i}",
            split_from=parent.transaction_id,
            amount=str(half),
            source="Amazon",
            merchant="Amazon",
            description=f"item {i}",
        )
        for i in (1, 2)
    ]
    _write_output(project / "output" / f"{month}.csv", items)

    conn = db.connect(project / "data" / "budget.db")
    import_history(conn, load_config(project), project, [])

    bank_id = db.bank_txn_for_legacy(conn, parent.transaction_id)
    seqs = [
        r[0]
        for r in conn.execute(
            "SELECT seq FROM line_items WHERE bank_txn_id = ? ORDER BY seq", (bank_id,)
        )
    ]
    assert seqs == [1, 2]
    status = conn.execute(
        "SELECT status FROM bank_transactions WHERE id = ?", (bank_id,)
    ).fetchone()[0]
    assert status == "active"


def test_unclaimed_rows_are_classified(project: Path) -> None:
    full = _parse(project, "Activity2026.csv")
    first, excluded = full[0], full[1]
    month = first.date.strftime("%Y-%m")
    _write_output(project / "output" / f"{month}.csv", [_row(first)])

    conn = db.connect(project / "data" / "budget.db")
    import_history(conn, load_config(project), project, [excluded.merchant[:8]])

    def status(txn) -> str:
        bank_id = db.bank_txn_for_legacy(conn, txn.transaction_id)
        return conn.execute(
            "SELECT status FROM bank_transactions WHERE id = ?", (bank_id,)
        ).fetchone()[0]

    assert status(first) == "active"
    assert status(excluded) == "excluded"
    other = next(
        t
        for t in full[2:]
        if t.date.strftime("%Y-%m") == month and t.merchant[:8] not in excluded.merchant
    )
    assert status(other) == "dropped"


def test_orphan_output_rows_get_synthetic_bank_rows(project: Path) -> None:
    full = _parse(project, "Activity2026.csv")
    ghost = _row(full[0], transaction_id="deadbeef0000", merchant="GONE MERCHANT")
    month = ghost["month"]
    _write_output(project / "output" / f"{month}.csv", [ghost])

    conn = db.connect(project / "data" / "budget.db")
    report = import_history(conn, load_config(project), project, [])
    assert report.orphan_rows == 1
    assert db.bank_txn_for_legacy(conn, "deadbeef0000") is not None


def test_import_refuses_non_empty_database(project: Path) -> None:
    conn = db.connect(project / "data" / "budget.db")
    import_history(conn, load_config(project), project, [])
    with pytest.raises(ValueError):
        import_history(conn, load_config(project), project, [])


def test_migrate_is_idempotent(tmp_path: Path) -> None:
    conn = db.connect(tmp_path / "x.db")
    version = db.schema_version(conn)
    assert db.migrate(conn) == version >= 1


def test_sheet_values_normalize_dates_and_amounts() -> None:
    header = ["transaction_id", "date", "amount", "category"]
    values = [
        header,
        ["a1", "11/3/2026", "$1,234.50", "Shopping"],
        ["a2", "2026-10-31", "(12.00)", "Pets"],
        ["", "", "", ""],
        ["a3", "not a date", "1", "X"],
    ]
    by_month, warnings = rows_by_month_from_values(values)
    assert by_month["2026-11"][0]["date"] == "2026-11-03"
    assert by_month["2026-11"][0]["amount"] == "1234.50"
    assert by_month["2026-10"][0]["amount"] == "-12.00"
    assert len(warnings) == 1
    assert normalize_sheet_amount("") == "0"
