"""One-time load of existing history into the Budget database.

Two passes:

1. **Bank rows** -- every CSV under each account's ``input_dir`` is parsed
   with the normal parsers, keyed with :mod:`expense_tracker.identity`, and
   reconciled into ``bank_transactions``. Overlapping exports collapse onto
   one row; every legacy position-based ``transaction_id`` is recorded in
   ``legacy_ids``.
2. **Categorized rows** -- the Google Sheet (or the local
   ``output/YYYY-MM.csv`` files) becomes
   ``line_items`` on the bank row its ``transaction_id`` / ``split_from``
   points at. When two output rows resolve to the **same** bank row (the
   legacy pipeline double-counted overlapping input files), only the first
   is kept and the duplicate is reported.

Bank rows that no output row claimed are marked ``excluded`` (matches an
``[exclude]`` pattern), ``dropped`` (in a processed month, but filtered out,
e.g. a detected transfer) or left ``unprocessed`` (month never closed).
"""

from __future__ import annotations

import csv
import hashlib
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

from expense_tracker import db
from expense_tracker.identity import (
    KeyedTransaction,
    amount_to_cents,
    assign_occurrences,
    identity_key,
    reconcile,
)
from expense_tracker.models import AppConfig, Transaction
from expense_tracker.parsers import get_parser
from expense_tracker.pipeline import _discover_csv_files

_TRUE = {"true", "1", "yes", "y"}


@dataclass
class MonthCheck:
    """Per-month reconciliation of output CSV totals vs the database.

    Attributes:
        month: ``YYYY-MM``.
        csv_cents: Sum of all rows in ``output/<month>.csv``.
        db_cents: Sum of active line items stored for the month.
        duplicate_cents: Sum of output rows skipped as legacy double counts.
    """

    month: str
    csv_cents: int
    db_cents: int
    duplicate_cents: int

    @property
    def unexplained_cents(self) -> int:
        """Difference not accounted for by skipped duplicates (should be 0)."""
        return self.csv_cents - self.duplicate_cents - self.db_cents


@dataclass
class HistoryReport:
    """Summary of a history import.

    Attributes:
        input_files: Bank CSV files read.
        bank_rows_parsed: Rows parsed across all files (overlaps included).
        bank_rows_stored: Distinct bank rows stored.
        output_files: Monthly output CSVs read.
        output_rows: Rows read across output CSVs.
        line_items: Line items stored.
        duplicate_rows: Output rows skipped as double counts.
        orphan_rows: Output rows whose bank row could not be found in the
            input CSVs (a synthetic bank row was created for them).
        status_counts: Bank rows per final status.
        months: Per-month checks, oldest first.
        warnings: Parser and import warnings.
    """

    input_files: int = 0
    bank_rows_parsed: int = 0
    bank_rows_stored: int = 0
    output_files: int = 0
    output_rows: int = 0
    line_items: int = 0
    duplicate_rows: int = 0
    orphan_rows: int = 0
    status_counts: dict[str, int] = field(default_factory=dict)
    months: list[MonthCheck] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_true(value: str | None) -> bool:
    return (value or "").strip().lower() in _TRUE


def import_bank_files(
    conn: sqlite3.Connection,
    config: AppConfig,
    root: Path,
    report: HistoryReport,
    source: str = "history",
) -> None:
    """Parse every configured account's CSVs and reconcile them into the DB.

    Args:
        conn: Open, migrated connection.
        config: Loaded app config (accounts, input dirs, parsers).
        root: Project root the account ``input_dir`` paths are relative to.
        report: Report to accumulate counts and warnings into.
        source: Value for ``imports.source``.
    """
    for acct in config.accounts:
        try:
            parser_fn = get_parser(acct.parser)
        except KeyError:
            report.warnings.append(f"Unknown parser {acct.parser!r} for account {acct.name!r}")
            continue

        for csv_path in _discover_csv_files(root / acct.input_dir):
            result = parser_fn(csv_path, acct.institution, acct.name)
            report.warnings.extend(result.warnings)
            report.warnings.extend(result.errors)
            keyed = assign_occurrences(result.transactions)
            outcome = reconcile(keyed, db.existing_counts(conn, {k.key for k in keyed}))

            import_id = db.create_import(
                conn, source, filename=csv_path.name, sha256=_sha256(csv_path)
            )
            for row in outcome.new:
                bank_id = db.insert_bank_transaction(conn, row, import_id)
                db.add_legacy_id(conn, row.transaction.transaction_id, bank_id)
            for row in outcome.existing:
                bank_id = db.bank_txn_id_for(conn, row.key, row.occurrence)
                if bank_id is not None:
                    db.add_legacy_id(conn, row.transaction.transaction_id, bank_id)
            db.finish_import(conn, import_id, len(outcome.new), len(outcome.existing))

            report.input_files += 1
            report.bank_rows_parsed += len(keyed)
            report.bank_rows_stored += len(outcome.new)


def _read_output_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _row_cents(row: dict[str, str]) -> int:
    try:
        return amount_to_cents(Decimal(row["amount"]))
    except (InvalidOperation, KeyError):
        return 0


def _synthesize_bank_row(
    conn: sqlite3.Connection,
    parent_id: str,
    items: list[dict[str, str]],
    import_id: int,
) -> int:
    """Create a bank row for output rows whose source CSV row is gone."""
    first = items[0]
    amount = sum((Decimal(i["amount"]) for i in items), Decimal("0"))
    merchant = f"LEGACY {parent_id}" if first.get("split_from") else first["merchant"]
    txn = Transaction(
        transaction_id=parent_id,
        date=date.fromisoformat(first["date"]),
        merchant=merchant,
        description=first.get("description", ""),
        amount=amount,
        institution=first.get("institution", ""),
        account=first.get("account", ""),
    )
    key = identity_key(txn.institution, txn.account, txn.date, txn.merchant, txn.amount)
    occurrence = db.existing_counts(conn, {key}).get(key, 0) + 1
    bank_id = db.insert_bank_transaction(conn, KeyedTransaction(txn, key, occurrence), import_id)
    db.add_legacy_id(conn, parent_id, bank_id)
    return bank_id


def load_output_csvs(output_dir: Path) -> dict[str, list[dict[str, str]]]:
    """Read categorized monthly ``output/YYYY-MM.csv`` files.

    Args:
        output_dir: Directory holding the monthly CSVs.

    Returns:
        Rows keyed by month, oldest month first.
    """
    return {
        path.stem: _read_output_csv(path)
        for path in sorted(output_dir.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9].csv"))
    }


def import_categorized_rows(
    conn: sqlite3.Connection,
    rows_by_month: dict[str, list[dict[str, str]]],
    report: HistoryReport,
) -> tuple[dict[str, int], dict[str, int]]:
    """Load categorized rows (output CSVs or the Google Sheet) as line items.

    Args:
        conn: Open connection with bank rows already imported.
        rows_by_month: Rows in the export column layout, keyed by
            ``YYYY-MM``; dates must be ISO ``YYYY-MM-DD``.
        report: Report to accumulate into.

    Returns:
        ``(source_cents_by_month, duplicate_cents_by_month)``.
    """
    csv_cents: dict[str, int] = defaultdict(int)
    dup_cents: dict[str, int] = defaultdict(int)
    orphan_import: int | None = None
    claimed: set[int] = set()

    for month in sorted(rows_by_month):
        rows = rows_by_month[month]
        report.output_files += 1
        report.output_rows += len(rows)

        groups: dict[str, list[dict[str, str]]] = {}
        for row in rows:
            csv_cents[month] += _row_cents(row)
            parent = row.get("split_from") or row["transaction_id"]
            groups.setdefault(parent, []).append(row)

        for parent_id, items in groups.items():
            bank_id = db.bank_txn_for_legacy(conn, parent_id)
            if bank_id is None:
                if orphan_import is None:
                    orphan_import = db.create_import(conn, "history-output")
                bank_id = _synthesize_bank_row(conn, parent_id, items, orphan_import)
                report.orphan_rows += len(items)

            if bank_id in claimed:
                report.duplicate_rows += len(items)
                dup_cents[month] += sum(_row_cents(i) for i in items)
                continue
            claimed.add(bank_id)

            seen_ids: set[str] = set()
            for item in items:
                tid = item["transaction_id"]
                if tid in seen_ids:  # same row twice in the source: count once
                    report.duplicate_rows += 1
                    dup_cents[month] += _row_cents(item)
                    continue
                seen_ids.add(tid)
                seq = int(tid.rsplit("-", 1)[1]) if item.get("split_from") and "-" in tid else 0
                conn.execute(
                    "INSERT INTO line_items (bank_txn_id, seq, merchant, description, "
                    "amount_cents, category, subcategory, is_return, is_recurring, source) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        bank_id,
                        seq,
                        item.get("merchant", ""),
                        item.get("description", ""),
                        _row_cents(item),
                        item.get("category") or "Uncategorized",
                        item.get("subcategory") or "",
                        int(_is_true(item.get("is_return"))),
                        int(_is_true(item.get("is_recurring"))),
                        item.get("source") or "",
                    ),
                )
                report.line_items += 1
            conn.execute("UPDATE bank_transactions SET status = 'active' WHERE id = ?", (bank_id,))

    if orphan_import is not None:
        db.finish_import(conn, orphan_import, report.orphan_rows, 0)
    return dict(csv_cents), dict(dup_cents)


def classify_unclaimed(
    conn: sqlite3.Connection,
    processed_months: set[str],
    exclude_patterns: list[str],
) -> None:
    """Set the status of bank rows that no output row claimed.

    Args:
        conn: Open connection.
        processed_months: Months that have an output CSV.
        exclude_patterns: ``[exclude]`` patterns from ``rules.toml``.
    """
    patterns = [p.upper() for p in exclude_patterns]
    rows = conn.execute(
        "SELECT id, txn_date, merchant FROM bank_transactions WHERE status = 'unprocessed'"
    ).fetchall()
    for row in rows:
        if any(p in row["merchant"].upper() for p in patterns):
            status = "excluded"
        elif row["txn_date"][:7] in processed_months:
            status = "dropped"
        else:
            continue
        conn.execute("UPDATE bank_transactions SET status = ? WHERE id = ?", (status, row["id"]))


def import_history(
    conn: sqlite3.Connection,
    config: AppConfig,
    root: Path,
    exclude_patterns: list[str],
    categorized_rows: dict[str, list[dict[str, str]]] | None = None,
) -> HistoryReport:
    """Run the full history import into an empty database.

    Args:
        conn: Open, migrated connection to an **empty** database.
        config: Loaded app config.
        root: Project root.
        exclude_patterns: ``[exclude]`` patterns from ``rules.toml``.
        categorized_rows: Categorized rows by month (e.g. from the Google
            Sheet). Defaults to the local ``output/*.csv`` files.

    Returns:
        A :class:`HistoryReport` including per-month reconciliation.

    Raises:
        ValueError: If the database already holds bank transactions.
    """
    if conn.execute("SELECT COUNT(*) FROM bank_transactions").fetchone()[0]:
        raise ValueError("database is not empty; import history into a fresh database")

    report = HistoryReport()
    with conn:
        import_bank_files(conn, config, root, report)
        if categorized_rows is None:
            categorized_rows = load_output_csvs(root / config.output_dir)
        csv_cents, dup_cents = import_categorized_rows(conn, categorized_rows, report)
        classify_unclaimed(conn, set(csv_cents), exclude_patterns)

    db_cents = db.monthly_totals(conn)
    report.months = [
        MonthCheck(m, csv_cents[m], db_cents.get(m, 0), dup_cents.get(m, 0))
        for m in sorted(csv_cents)
    ]
    report.status_counts = {
        status: n
        for status, n in conn.execute(
            "SELECT status, COUNT(*) FROM bank_transactions GROUP BY status ORDER BY status"
        )
    }
    return report
