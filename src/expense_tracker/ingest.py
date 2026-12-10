"""Ingest bank CSV uploads into the Budget database (preview -> commit -> undo).

Any time-window of export works -- a week of Chase charges, a full month, or
an overlapping re-download. Rows are reconciled by position-independent
identity (:mod:`expense_tracker.identity`), so only genuinely new bank rows
are inserted; re-uploading a file changes nothing.

New rows are categorized with, in order: app-made rules (``app_rules``,
created from the web UI), ``rules.toml`` rules, and finally the LLM adapter
for anything still uncategorized (optional, run after commit because the
``claude`` CLI can take minutes).
"""

from __future__ import annotations

import hashlib
import sqlite3
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from expense_tracker import db
from expense_tracker.categorizer import match_rules
from expense_tracker.identity import (
    KeyedTransaction,
    amount_to_cents,
    assign_occurrences,
    reconcile,
)
from expense_tracker.models import AccountConfig, AppConfig, MerchantRule, StageResult, Transaction
from expense_tracker.parsers import get_parser
from expense_tracker.plaid import adopt_csv_identity, find_plaid_row_for_csv

UNCATEGORIZED = "Uncategorized"


@dataclass
class PreviewRow:
    """One parsed row as it would be imported.

    Attributes:
        txn_date: Transaction date.
        merchant: Merchant string.
        amount_cents: Signed amount.
        state: ``new``, ``existing`` or ``excluded`` (new but matches an
            ``[exclude]`` pattern, stored as excluded).
        category: Proposed category for new rows.
        subcategory: Proposed subcategory.
    """

    txn_date: date
    merchant: str
    amount_cents: int
    state: str
    category: str = UNCATEGORIZED
    subcategory: str = ""


@dataclass
class Preview:
    """Result of parsing and reconciling an upload without writing it.

    Attributes:
        account: Account the file was parsed as.
        filename: Uploaded file name.
        sha256: Hex digest of the file.
        rows: Every parsed row, in file order.
        warnings: Parser warnings.
        errors: Parser errors (non-empty means nothing can be imported).
        plaid_matches: Row index -> bank row created earlier by the Plaid
            feed that this CSV row duplicates (shown as already imported;
            commit re-keys the bank row to the CSV identity).
    """

    account: AccountConfig
    filename: str
    sha256: str
    rows: list[PreviewRow] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    plaid_matches: dict[int, int] = field(default_factory=dict)

    def count(self, state: str) -> int:
        """Number of rows in *state*."""
        return sum(1 for r in self.rows if r.state == state)

    @property
    def date_range(self) -> tuple[date, date] | None:
        """(earliest, latest) transaction date, or None for an empty file."""
        if not self.rows:
            return None
        dates = [r.txn_date for r in self.rows]
        return min(dates), max(dates)


def _parse_bytes(account: AccountConfig, filename: str, content: bytes) -> StageResult:
    suffix = Path(filename).suffix or ".csv"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(content)
        result = get_parser(account.parser)(path, account.institution, account.name)
    # Parsers embed the temp path in messages; show the user's file name instead.
    result.warnings = [w.replace(str(path), filename) for w in result.warnings]
    result.errors = [e.replace(str(path), filename) for e in result.errors]
    return result


def detect_account(config: AppConfig, filename: str, content: bytes) -> AccountConfig | None:
    """Guess which configured account an uploaded CSV belongs to.

    Tries every account's parser; an account qualifies when its parser
    reads at least one row without errors. When several qualify (e.g. two
    cards at one bank), a file name mentioning the account or institution
    breaks the tie; otherwise the first qualifying account wins.

    Args:
        config: App config with accounts.
        filename: Uploaded file name.
        content: File bytes.

    Returns:
        The detected account, or None if no parser accepts the file.
    """
    candidates: list[AccountConfig] = []
    for account in config.accounts:
        try:
            result = _parse_bytes(account, filename, content)
        except Exception:  # noqa: BLE001 -- a foreign format may crash a parser
            continue
        if result.transactions and not result.errors:
            candidates.append(account)
    if not candidates:
        return None
    lowered = filename.lower().replace("-", "").replace("_", "").replace(" ", "")
    for account in candidates:
        tokens = {account.name.lower().replace(" ", ""), account.institution.replace("_", "")}
        if any(token and token in lowered for token in tokens):
            return account
    return candidates[0]


def load_app_rules(conn: sqlite3.Connection) -> list[MerchantRule]:
    """Load rules created in the web UI (they take precedence over rules.toml).

    Args:
        conn: Open connection.

    Returns:
        Rules as :class:`MerchantRule` with ``source="app"``.
    """
    return [
        MerchantRule(
            pattern=row["pattern"],
            category=row["category"],
            subcategory=row["subcategory"],
            source="app",
        )
        for row in conn.execute("SELECT pattern, category, subcategory FROM app_rules")
    ]


def categorize_by_rules(
    merchant: str,
    description: str,
    app_rules: list[MerchantRule],
    rules: list[MerchantRule],
) -> tuple[str, str]:
    """Apply app rules, then rules.toml rules.

    Args:
        merchant: Merchant string.
        description: Description string.
        app_rules: Rules created in the web UI.
        rules: Rules from rules.toml (``config.load_rules`` order).

    Returns:
        ``(category, subcategory)``; ``Uncategorized`` when nothing matches.
    """
    for ruleset in (app_rules, rules):
        match = match_rules(merchant, ruleset, description)
        if match is not None:
            return match.category, match.subcategory
    return UNCATEGORIZED, ""


def _excluded(merchant: str, patterns: list[str]) -> bool:
    upper = merchant.upper()
    return any(p.upper() in upper for p in patterns)


def _keyed(preview_rows: list[KeyedTransaction]) -> set[str]:
    return {r.key for r in preview_rows}


def build_preview(
    conn: sqlite3.Connection,
    account: AccountConfig,
    filename: str,
    content: bytes,
    rules: list[MerchantRule],
    exclude_patterns: list[str],
) -> tuple[Preview, list[KeyedTransaction], set[int]]:
    """Parse and reconcile an upload without writing anything.

    Args:
        conn: Open connection.
        account: Account to parse as.
        filename: Uploaded file name.
        content: File bytes.
        rules: rules.toml rules.
        exclude_patterns: ``[exclude]`` patterns.

    Returns:
        ``(preview, keyed_rows, new_indexes)`` -- the keyed rows and the
        indexes of the new ones are what :func:`commit_upload` needs.
    """
    result = _parse_bytes(account, filename, content)
    preview = Preview(
        account=account,
        filename=filename,
        sha256=hashlib.sha256(content).hexdigest(),
        warnings=result.warnings,
        errors=result.errors,
    )
    keyed = assign_occurrences(result.transactions)
    outcome = reconcile(keyed, db.existing_counts(conn, _keyed(keyed)))
    new_ids = {id(row) for row in outcome.new}
    app_rules = load_app_rules(conn)
    new_indexes: set[int] = set()
    claimed: set[int] = set()
    for index, row in enumerate(keyed):
        txn = row.transaction
        is_new = id(row) in new_ids
        if is_new:
            plaid_row = find_plaid_row_for_csv(
                conn, txn.institution, txn.account, txn.date, amount_to_cents(txn.amount), claimed
            )
            if plaid_row is not None:
                claimed.add(plaid_row)
                preview.plaid_matches[index] = plaid_row
                is_new = False
        state = "existing"
        category, subcategory = UNCATEGORIZED, ""
        if is_new:
            new_indexes.add(index)
            state = "excluded" if _excluded(txn.merchant, exclude_patterns) else "new"
            if state == "new":
                category, subcategory = categorize_by_rules(
                    txn.merchant, txn.description, app_rules, rules
                )
        preview.rows.append(
            PreviewRow(
                txn_date=txn.date,
                merchant=txn.merchant,
                amount_cents=amount_to_cents(txn.amount),
                state=state,
                category=category,
                subcategory=subcategory,
            )
        )
    return preview, keyed, new_indexes


def commit_upload(
    conn: sqlite3.Connection,
    account: AccountConfig,
    filename: str,
    content: bytes,
    rules: list[MerchantRule],
    exclude_patterns: list[str],
    username: str | None,
    source: str = "web",
) -> tuple[int, Preview]:
    """Import an upload: insert new bank rows and their categorized line items.

    Args:
        conn: Open connection.
        account: Account to parse as.
        filename: Uploaded file name.
        content: File bytes.
        rules: rules.toml rules.
        exclude_patterns: ``[exclude]`` patterns.
        username: Importing user.
        source: ``imports.source`` value.

    Returns:
        ``(import_id, preview)``.

    Raises:
        ValueError: If the file could not be parsed.
    """
    preview, keyed, new_indexes = build_preview(
        conn, account, filename, content, rules, exclude_patterns
    )
    if preview.errors:
        raise ValueError("; ".join(preview.errors))

    with conn:
        import_id = db.create_import(conn, source, filename, preview.sha256, username)
        for index in sorted(new_indexes):
            row, shown = keyed[index], preview.rows[index]
            status = "excluded" if shown.state == "excluded" else "active"
            bank_id = db.insert_bank_transaction(conn, row, import_id, status=status)
            db.add_legacy_id(conn, row.transaction.transaction_id, bank_id)
            if status == "active":
                _insert_whole_item(conn, bank_id, row.transaction, shown)
        for index, bank_id in preview.plaid_matches.items():
            adopt_csv_identity(conn, bank_id, keyed[index], import_id)
        for index, row in enumerate(keyed):
            if index not in new_indexes and index not in preview.plaid_matches:
                bank_id = db.bank_txn_id_for(conn, row.key, row.occurrence)
                if bank_id is not None:
                    db.add_legacy_id(conn, row.transaction.transaction_id, bank_id)
        db.finish_import(conn, import_id, len(new_indexes), len(keyed) - len(new_indexes))
        db.audit(
            conn,
            username,
            "import",
            f"{filename}: {len(new_indexes)} new, {len(keyed) - len(new_indexes)} existing",
        )
    return import_id, preview


def _insert_whole_item(
    conn: sqlite3.Connection, bank_id: int, txn: Transaction, shown: PreviewRow
) -> None:
    conn.execute(
        "INSERT INTO line_items (bank_txn_id, seq, merchant, description, amount_cents, "
        "category, subcategory, is_return, categorized_by, updated_at) "
        "VALUES (?, 0, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            bank_id,
            txn.merchant,
            txn.description,
            shown.amount_cents,
            shown.category,
            shown.subcategory,
            int(shown.amount_cents > 0),
            "rule" if shown.category != UNCATEGORIZED else "import",
            db.now_iso(),
        ),
    )


def undo_import(conn: sqlite3.Connection, import_id: int, username: str | None) -> int:
    """Remove every bank row an import introduced (and their line items).

    Args:
        conn: Open connection.
        import_id: Import to undo.
        username: Acting user.

    Returns:
        Number of bank rows removed.
    """
    with conn:
        conn.execute(
            "DELETE FROM legacy_ids WHERE bank_txn_id IN "
            "(SELECT id FROM bank_transactions WHERE import_id = ?)",
            (import_id,),
        )
        removed = conn.execute(
            "DELETE FROM bank_transactions WHERE import_id = ?", (import_id,)
        ).rowcount
        conn.execute("UPDATE imports SET undone_at = ? WHERE id = ?", (db.now_iso(), import_id))
        db.audit(conn, username, "undo-import", f"import {import_id}: {removed} rows removed")
    return removed


def categorize_pending_with_llm(
    conn: sqlite3.Connection,
    categorize_batch: Callable[[list[dict], list[dict]], list[dict]],
    categories: list[dict],
    valid: Callable[[str, str], tuple[str, str]],
    limit: int = 400,
) -> int:
    """Send uncategorized active line items to the LLM and store its answers.

    Args:
        conn: Open connection.
        categorize_batch: An adapter's ``categorize_batch``.
        categories: Taxonomy as ``[{"name", "subcategories"}]``.
        valid: Maps an LLM ``(category, subcategory)`` to a taxonomy-valid
            pair, returning ``("Uncategorized", "")`` when invalid.
        limit: Maximum items per call.

    Returns:
        Number of line items categorized.
    """
    rows = conn.execute(
        "SELECT li.id, li.merchant, li.description, li.amount_cents, b.txn_date "
        "FROM line_items li JOIN bank_transactions b ON b.id = li.bank_txn_id "
        "WHERE b.status = 'active' AND li.category = ? LIMIT ?",
        (UNCATEGORIZED, limit),
    ).fetchall()
    if not rows:
        return 0
    batch = [
        {
            "id": str(row["id"]),
            "merchant": row["merchant"],
            "description": row["description"],
            "amount": str(row["amount_cents"] / 100),
            "date": row["txn_date"],
        }
        for row in rows
    ]
    answers = categorize_batch(batch, categories)
    done = 0
    with conn:
        for answer in answers:
            item_id = answer.get("id")
            if not item_id or not str(item_id).isdigit():
                continue
            category, subcategory = valid(answer.get("category", ""), answer.get("subcategory", ""))
            if category == UNCATEGORIZED:
                continue
            conn.execute(
                "UPDATE line_items SET category = ?, subcategory = ?, categorized_by = 'llm', "
                "updated_at = ? WHERE id = ? AND category = ?",
                (category, subcategory, db.now_iso(), int(item_id), UNCATEGORIZED),
            )
            done += 1
    return done
