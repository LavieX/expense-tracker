"""Google Sheets integration for pushing processed transaction data.

Supports month-level upsert: when pushing a specific month, only that
month's rows are replaced in the sheet.  Other months are untouched.

When pushing all months (--all), the sheet is cleared and rewritten.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from expense_tracker.models import SheetsConfig, Transaction

logger = logging.getLogger(__name__)

# Column order matches the CSV export.
COLUMNS = [
    "transaction_id",
    "date",
    "month",
    "merchant",
    "description",
    "amount",
    "institution",
    "account",
    "category",
    "subcategory",
    "is_return",
    "is_recurring",
    "split_from",
    "source",
]


def _txn_to_row(txn: Transaction) -> list:
    """Convert a Transaction to a list of cell values."""
    return [
        txn.transaction_id,
        txn.date.isoformat(),
        txn.date.strftime("%Y-%m"),
        txn.merchant,
        txn.description,
        float(txn.amount),
        txn.institution,
        txn.account,
        txn.category,
        txn.subcategory,
        "TRUE" if txn.is_return else "FALSE",
        "TRUE" if txn.is_recurring else "FALSE",
        txn.split_from,
        txn.source,
    ]


def _get_worksheet(client, config: SheetsConfig):
    """Open (or create) the target worksheet."""
    import gspread

    spreadsheet = client.open_by_key(config.spreadsheet_id)
    try:
        return spreadsheet.worksheet(config.worksheet_name)
    except gspread.exceptions.WorksheetNotFound:
        return spreadsheet.add_worksheet(
            title=config.worksheet_name,
            rows=5000,
            cols=len(COLUMNS),
        )


def _authenticate(config: SheetsConfig, root: Path):
    """Authenticate and return a gspread client."""
    import gspread
    from google.oauth2.service_account import Credentials

    creds_path = Path(config.credentials_file).expanduser()
    if not creds_path.is_absolute():
        creds_path = root / creds_path

    if not creds_path.exists():
        raise FileNotFoundError(f"Google service account credentials not found: {creds_path}")

    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    credentials = Credentials.from_service_account_file(str(creds_path), scopes=scopes)
    return gspread.authorize(credentials)


def push_to_sheets(
    transactions: list[Transaction],
    config: SheetsConfig,
    root: Path,
    month: str | None = None,
) -> int:
    """Push transactions to Google Sheets with month-level upsert.

    When *month* is provided (e.g. ``"2026-02"``), only rows matching
    that month are deleted and replaced.  Other months in the sheet are
    untouched.

    When *month* is ``None``, the entire sheet is cleared and rewritten
    with all provided transactions.

    Args:
        transactions: Transaction objects to push.
        config: Sheets config (credentials, spreadsheet ID, worksheet).
        root: Project root for resolving relative credential paths.
        month: If set, only replace this month's data (upsert mode).

    Returns:
        Number of data rows written.
    """
    try:
        import gspread  # noqa: F401  -- availability check before authenticating
    except ImportError as exc:
        raise ImportError(
            "Google Sheets integration requires gspread and google-auth. "
            "Install them with: pip install 'expense-tracker[sheets]'"
        ) from exc

    client = _authenticate(config, root)
    worksheet = _get_worksheet(client, config)

    if month is not None:
        return _upsert_month(worksheet, transactions, month)
    else:
        return _replace_all(worksheet, transactions)


def _replace_all(worksheet, transactions: list[Transaction]) -> int:
    """Clear the sheet and write all transactions."""
    rows = [COLUMNS]  # header
    for txn in transactions:
        rows.append(_txn_to_row(txn))

    worksheet.clear()
    worksheet.update(rows, value_input_option="USER_ENTERED")
    logger.info("Replaced all data: %d rows", len(transactions))
    return len(transactions)


def _upsert_month(
    worksheet,
    transactions: list[Transaction],
    month: str,
) -> int:
    """Replace only the specified month's rows, preserving everything else.

    1. Read existing data from the sheet.
    2. Remove rows where the ``month`` column matches.
    3. Append the new transactions for that month.
    4. Sort by date and write back.
    """
    # Read current sheet data
    existing = worksheet.get_all_values()

    if not existing:
        # Empty sheet — write header + data
        rows = [COLUMNS]
        for txn in transactions:
            rows.append(_txn_to_row(txn))
        worksheet.update(rows, value_input_option="USER_ENTERED")
        logger.info("Sheet was empty, wrote %d rows for %s", len(transactions), month)
        return len(transactions)

    header = existing[0]
    data_rows = existing[1:]

    # Find the month column index
    try:
        month_col = header.index("month")
    except ValueError:
        # No month column — fall back to full replace
        logger.warning("No 'month' column in sheet header. Doing full replace.")
        return _replace_all(worksheet, transactions)

    # Filter out rows for the target month.  Sheets renders month cells
    # written with USER_ENTERED as dates ("2025-1"), so compare via
    # _month_matches rather than string equality -- otherwise re-pushing an
    # older month leaves its old rows in place and duplicates them.
    kept_rows = [
        row
        for row in data_rows
        if not (len(row) > month_col and _month_matches(row[month_col], month))
    ]
    removed_count = len(data_rows) - len(kept_rows)

    # Build new rows for the target month
    new_rows = [_txn_to_row(txn) for txn in transactions]

    # Combine: kept rows + new rows
    all_data = kept_rows + new_rows

    # Sort by date (column index 1 = "date")
    date_col = header.index("date") if "date" in header else 1
    all_data.sort(key=lambda r: r[date_col] if len(r) > date_col else "")

    # Write back: header + sorted data
    output = [header] + all_data
    worksheet.clear()
    worksheet.update(output, value_input_option="USER_ENTERED")

    logger.info(
        "Upserted %s: removed %d old rows, wrote %d new rows (%d total)",
        month,
        removed_count,
        len(new_rows),
        len(all_data),
    )
    return len(new_rows)


# ---------------------------------------------------------------------------
# Row-level updates
# ---------------------------------------------------------------------------

# Columns ``expense update`` is allowed to patch.  ``transaction_id``,
# ``date``, ``month``, and ``amount`` are intentionally excluded: changing
# them would break the identity of the row.
PATCHABLE_COLUMNS: tuple[str, ...] = (
    "merchant",
    "description",
    "category",
    "subcategory",
    "is_return",
    "is_recurring",
    "source",
)


def row_to_dict(header: list[str], row: list[str]) -> dict[str, str]:
    """Map a sheet row to a ``{column: value}`` dict.

    Missing trailing cells are reported as empty strings so callers never
    have to bounds-check the (ragged) rows returned by the Sheets API.
    """
    return {col: (row[i] if i < len(row) else "") for i, col in enumerate(header)}


def _format_patch_value(column: str, value: object) -> str:
    """Render a patched value the way the sheet stores it."""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    return str(value)


def _month_matches(cell: str, month: str) -> bool:
    """Return True if a sheet month cell refers to *month* (``YYYY-MM``).

    Google Sheets stores ``month`` values as dates when written with
    ``USER_ENTERED``, so a cell may render as ``2025-1`` instead of
    ``2025-01``.  Both forms are accepted.
    """
    cell = cell.strip()
    if cell == month:
        return True
    match = re.fullmatch(r"(\d{4})-(\d{1,2})", cell)
    if match is None:
        return False
    return f"{match.group(1)}-{int(match.group(2)):02d}" == month


def resolve_row_indexes(
    header: list[str],
    rows: list[list[str]],
    *,
    transaction_ids: Sequence[str] = (),
    row_numbers: Sequence[int] = (),
) -> tuple[list[int], list[str], list[int]]:
    """Resolve selectors to 0-based indexes into *rows*.

    Args:
        header: Sheet header row.
        rows: Data rows (header excluded).
        transaction_ids: Transaction IDs to locate.
        row_numbers: Absolute spreadsheet row numbers (header is row 1).

    Returns:
        A ``(indexes, missing_transaction_ids, invalid_row_numbers)`` tuple.
        ``indexes`` preserves selector order and never contains duplicates.
    """
    tid_col = header.index("transaction_id") if "transaction_id" in header else None

    indexes: list[int] = []
    seen: set[int] = set()
    missing: list[str] = []

    for tid in transaction_ids:
        found = None
        if tid_col is not None:
            for i, row in enumerate(rows):
                if len(row) > tid_col and row[tid_col] == tid:
                    found = i
                    break
        if found is None:
            missing.append(tid)
        elif found not in seen:
            indexes.append(found)
            seen.add(found)

    invalid: list[int] = []
    for row_number in row_numbers:
        index = row_number - 2  # header occupies sheet row 1
        if index < 0 or index >= len(rows):
            invalid.append(row_number)
        elif index not in seen:
            indexes.append(index)
            seen.add(index)

    return indexes, missing, invalid


def compute_patch(
    header: list[str],
    row: list[str],
    patch: Mapping[str, object],
) -> dict[str, tuple[str, str]]:
    """Return ``{column: (old, new)}`` for columns whose value actually changes.

    Raises:
        ValueError: If *patch* contains a column not present in *header*.
    """
    current = row_to_dict(header, row)
    changes: dict[str, tuple[str, str]] = {}
    for column, new_value in patch.items():
        if column not in header:
            raise ValueError(f"Column not present in sheet: {column!r}")
        new_display = _format_patch_value(column, new_value)
        old_display = current.get(column, "")
        if old_display != new_display:
            changes[column] = (old_display, new_display)
    return changes


def update_sheet_rows(
    worksheet,
    *,
    patch: Mapping[str, object],
    month: str | None = None,
    transaction_ids: Sequence[str] = (),
    row_numbers: Sequence[int] = (),
    dry_run: bool = False,
) -> list[dict]:
    """Patch specific rows in place, leaving every other row untouched.

    Validation happens before any write, so a bad selector never results in
    a partially-applied update.

    Args:
        worksheet: A gspread worksheet.
        patch: ``{column: new_value}`` fields to apply.
        month: When set, targeted rows must belong to this ``YYYY-MM``.
        transaction_ids: Rows to update, selected by transaction ID.
        row_numbers: Rows to update, selected by absolute sheet row number.
        dry_run: When True, compute changes without writing.

    Returns:
        One record per targeted row: ``{"sheet_row", "transaction_id",
        "changes"}`` where ``changes`` maps column to ``(old, new)``.

    Raises:
        ValueError: For an empty sheet, an unknown patch column, or a row
            whose month does not match *month*.
        KeyError: If a transaction ID cannot be found in the sheet.
        IndexError: If a row number is out of range.
    """
    from gspread.utils import rowcol_to_a1

    values = worksheet.get_all_values()
    if not values:
        raise ValueError("Worksheet is empty; nothing to update.")

    header = values[0]
    rows = values[1:]
    for column in patch:
        if column not in PATCHABLE_COLUMNS:
            raise ValueError(f"Column is not patchable: {column!r}")
        if column not in header:
            raise ValueError(f"Column not present in sheet: {column!r}")

    indexes, missing, invalid = resolve_row_indexes(
        header,
        rows,
        transaction_ids=transaction_ids,
        row_numbers=row_numbers,
    )
    if missing:
        raise KeyError(f"Transaction ID(s) not found in sheet: {', '.join(missing)}")
    if invalid:
        raise IndexError(f"Row number(s) out of range: {', '.join(str(r) for r in invalid)}")

    tid_col = header.index("transaction_id") if "transaction_id" in header else None
    month_col = header.index("month") if "month" in header else None

    records: list[dict] = []
    cell_updates: list[tuple[int, int, str]] = []
    for index in indexes:
        row = rows[index]
        if month is not None and month_col is not None:
            cell_month = row[month_col] if len(row) > month_col else ""
            if cell_month and not _month_matches(cell_month, month):
                raise ValueError(f"Sheet row {index + 2} belongs to {cell_month!r}, not {month!r}")
        changes = compute_patch(header, row, patch)
        transaction_id = ""
        if tid_col is not None and len(row) > tid_col:
            transaction_id = row[tid_col]
        records.append(
            {
                "sheet_row": index + 2,
                "transaction_id": transaction_id,
                "changes": changes,
            }
        )
        for column, (_old, new) in changes.items():
            cell_updates.append((index + 2, header.index(column) + 1, new))

    if not dry_run and cell_updates:
        body = [{"range": rowcol_to_a1(r, c), "values": [[v]]} for r, c, v in cell_updates]
        worksheet.batch_update(body, value_input_option="RAW")

    return records


# ---------------------------------------------------------------------------
# Reading the sheet back (Budget app history import)
# ---------------------------------------------------------------------------

_SHEET_DATE_FORMATS = ("%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d", "%m/%d/%y")


def normalize_sheet_date(cell: str) -> str:
    """Normalize a sheet date cell to ISO ``YYYY-MM-DD``.

    ``USER_ENTERED`` writes let Sheets reformat dates by locale, so a cell
    may read ``2026-11-03`` or ``11/3/2026``.

    Args:
        cell: Raw cell text.

    Returns:
        The ISO date string.

    Raises:
        ValueError: If the cell is not a recognizable date.
    """
    from datetime import datetime

    text = cell.strip()
    for fmt in _SHEET_DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    raise ValueError(f"unrecognized date {cell!r}")


def normalize_sheet_amount(cell: str) -> str:
    """Normalize a sheet amount cell (``$1,234.50``, ``(12.00)``) to a plain decimal string.

    Args:
        cell: Raw cell text.

    Returns:
        A string ``Decimal`` accepts, e.g. ``-1234.50``.
    """
    text = cell.strip().replace("$", "").replace(",", "")
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    return text or "0"


def rows_by_month_from_values(values: list[list[str]]) -> tuple[dict[str, list[dict]], list[str]]:
    """Convert raw sheet values (header + rows) into export-shaped rows by month.

    Args:
        values: ``worksheet.get_all_values()`` output.

    Returns:
        ``(rows_by_month, warnings)`` -- dates ISO-normalized, amounts
        plain decimals, month derived from the date.
    """
    if not values:
        return {}, []
    header = values[0]
    by_month: dict[str, list[dict]] = {}
    warnings: list[str] = []
    for index, raw in enumerate(values[1:], start=2):
        row = row_to_dict(header, raw)
        if not row.get("transaction_id"):
            continue
        try:
            row["date"] = normalize_sheet_date(row.get("date", ""))
        except ValueError as exc:
            warnings.append(f"sheet row {index}: skipped ({exc})")
            continue
        row["amount"] = normalize_sheet_amount(row.get("amount", ""))
        row["month"] = row["date"][:7]
        by_month.setdefault(row["month"], []).append(row)
    return by_month, warnings


def fetch_rows_by_month(
    config: SheetsConfig, root: Path
) -> tuple[dict[str, list[dict]], list[str]]:
    """Read every row of the configured worksheet, grouped by month.

    Args:
        config: Sheets config (credentials, spreadsheet, worksheet).
        root: Project root for resolving a relative credentials path.

    Returns:
        ``(rows_by_month, warnings)``; see :func:`rows_by_month_from_values`.
    """
    worksheet = _get_worksheet(_authenticate(config, root), config)
    return rows_by_month_from_values(worksheet.get_all_values())
