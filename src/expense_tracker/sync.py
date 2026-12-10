"""Push a locally processed month (with enrichment splits) into the Budget app.

The monthly close still runs on the workstation because Amazon/Target/Venmo
enrichment needs a real browser and human 2FA. ``expense process`` produces
``output/YYYY-MM.csv`` with item-level splits and LLM categories; this module
turns that file into a payload keyed by **position-independent identity**, so
the server can attach the categorized line items to the bank rows it already
has (from web uploads) or create them if it does not.

Client side: :func:`build_payload`. Server side: :func:`apply_payload`.
"""

from __future__ import annotations

import csv
import sqlite3
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path

from expense_tracker import db
from expense_tracker.identity import KeyedTransaction, amount_to_cents, assign_occurrences
from expense_tracker.models import AppConfig, Transaction
from expense_tracker.parsers import get_parser
from expense_tracker.pipeline import _discover_csv_files
from expense_tracker.plaid import adopt_csv_identity, find_plaid_row_for_csv

_TRUE = {"true", "1", "yes"}


def _legacy_index(config: AppConfig, root: Path) -> dict[str, KeyedTransaction]:
    """Map every legacy transaction id in the local input CSVs to its keyed row."""
    index: dict[str, KeyedTransaction] = {}
    for acct in config.accounts:
        try:
            parser_fn = get_parser(acct.parser)
        except KeyError:
            continue
        for csv_path in _discover_csv_files(root / acct.input_dir):
            result = parser_fn(csv_path, acct.institution, acct.name)
            for row in assign_occurrences(result.transactions):
                index.setdefault(row.transaction.transaction_id, row)
    return index


def build_payload(config: AppConfig, root: Path, month: str) -> tuple[dict, list[str]]:
    """Build the sync payload for one processed month.

    Args:
        config: Loaded app config.
        root: Project root (input dirs and ``output/`` live here).
        month: ``YYYY-MM``; ``output/<month>.csv`` must exist.

    Returns:
        ``(payload, warnings)``. The payload is JSON-serializable:
        ``{"month": ..., "groups": [{"bank": {...}, "items": [...]}]}``.

    Raises:
        FileNotFoundError: If the month's output CSV is missing.
    """
    path = root / config.output_dir / f"{month}.csv"
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    index = _legacy_index(config, root)
    warnings: list[str] = []
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(row.get("split_from") or row["transaction_id"], []).append(row)

    payload_groups = []
    for parent_id, items in groups.items():
        keyed = index.get(parent_id)
        if keyed is None:
            warnings.append(f"{parent_id}: no matching row in local input CSVs; skipped")
            continue
        txn = keyed.transaction
        payload_groups.append(
            {
                "bank": {
                    "identity_key": keyed.key,
                    "occurrence": keyed.occurrence,
                    "institution": txn.institution,
                    "account": txn.account,
                    "txn_date": txn.date.isoformat(),
                    "merchant": txn.merchant,
                    "description": txn.description,
                    "amount_cents": amount_to_cents(txn.amount),
                    "legacy_id": parent_id,
                },
                "items": [
                    {
                        "seq": int(i["transaction_id"].rsplit("-", 1)[1])
                        if i.get("split_from")
                        else 0,
                        "merchant": i.get("merchant", ""),
                        "description": i.get("description", ""),
                        "amount_cents": amount_to_cents(Decimal(i["amount"])),
                        "category": i.get("category") or "Uncategorized",
                        "subcategory": i.get("subcategory") or "",
                        "is_return": (i.get("is_return") or "").lower() in _TRUE,
                        "is_recurring": (i.get("is_recurring") or "").lower() in _TRUE,
                        "source": i.get("source") or "",
                    }
                    for i in items
                ],
            }
        )
    return {"month": month, "groups": payload_groups}, warnings


@dataclass
class SyncResult:
    """Outcome of applying a sync payload on the server.

    Attributes:
        updated: Bank rows whose line items were replaced.
        created: Bank rows created (not yet uploaded to the app).
        kept_user_edits: Bank rows left alone because someone edited them
            in the app.
        adopted: Bank-feed rows recognized as this month's rows and re-keyed
            to their CSV identity (also counted in ``updated`` or
            ``kept_user_edits``).
        warnings: Problems with individual groups.
    """

    updated: int = 0
    created: int = 0
    adopted: int = 0
    kept_user_edits: int = 0
    warnings: list[str] = field(default_factory=list)


def _keyed(bank: dict) -> KeyedTransaction:
    """Rebuild the keyed bank transaction a payload group describes."""
    txn = Transaction(
        transaction_id=bank.get("legacy_id", ""),
        date=date.fromisoformat(bank["txn_date"]),
        merchant=bank["merchant"],
        description=bank.get("description", ""),
        amount=Decimal(bank["amount_cents"]) / 100,
        institution=bank["institution"],
        account=bank["account"],
    )
    return KeyedTransaction(txn, bank["identity_key"], int(bank["occurrence"]))


def apply_payload(conn: sqlite3.Connection, payload: dict, username: str | None) -> SyncResult:
    """Attach categorized line items from a sync payload to bank rows.

    Line items edited by a user in the app (``categorized_by = 'user'``) are
    never overwritten; that bank row is skipped and counted.

    Args:
        conn: Open connection.
        payload: Output of :func:`build_payload`.
        username: User performing the sync.

    Returns:
        A :class:`SyncResult`.
    """
    result = SyncResult()
    claimed: set[int] = set()
    with conn:
        import_id = db.create_import(
            conn, "cli", f"sync {payload.get('month', '')}", None, username
        )
        for group in payload.get("groups", []):
            bank = group["bank"]
            items = group.get("items", [])
            bank_id = db.bank_txn_id_for(conn, bank["identity_key"], int(bank["occurrence"]))
            if bank_id is None:
                bank_id = db.bank_txn_for_legacy(conn, bank.get("legacy_id", ""))
            keyed = _keyed(bank)
            if bank_id is None:
                # A bank feed may already have created this row under its own text.
                bank_id = find_plaid_row_for_csv(
                    conn,
                    bank["institution"],
                    bank["account"],
                    keyed.transaction.date,
                    int(bank["amount_cents"]),
                    claimed,
                )
                if bank_id is not None:
                    claimed.add(bank_id)
                    adopt_csv_identity(conn, bank_id, keyed, import_id)
                    result.adopted += 1
            if bank_id is None:
                bank_id = db.insert_bank_transaction(conn, keyed, import_id, status="active")
                result.created += 1
            else:
                edited = conn.execute(
                    "SELECT COUNT(*) FROM line_items WHERE bank_txn_id = ? "
                    "AND categorized_by = 'user'",
                    (bank_id,),
                ).fetchone()[0]
                if edited:
                    result.kept_user_edits += 1
                    continue
                conn.execute("DELETE FROM line_items WHERE bank_txn_id = ?", (bank_id,))
                result.updated += 1
            if bank.get("legacy_id"):
                db.add_legacy_id(conn, bank["legacy_id"], bank_id)
            for item in items:
                conn.execute(
                    "INSERT INTO line_items (bank_txn_id, seq, merchant, description, "
                    "amount_cents, category, subcategory, is_return, is_recurring, source, "
                    "categorized_by, updated_by, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'import', ?, ?)",
                    (
                        bank_id,
                        int(item["seq"]),
                        item.get("merchant", ""),
                        item.get("description", ""),
                        int(item["amount_cents"]),
                        item.get("category") or "Uncategorized",
                        item.get("subcategory") or "",
                        int(bool(item.get("is_return"))),
                        int(bool(item.get("is_recurring"))),
                        item.get("source") or "",
                        username,
                        db.now_iso(),
                    ),
                )
            conn.execute("UPDATE bank_transactions SET status = 'active' WHERE id = ?", (bank_id,))
        db.finish_import(conn, import_id, result.created, result.updated + result.kept_user_edits)
        db.audit(
            conn,
            username,
            "sync",
            f"{payload.get('month')}: {result.updated} updated, {result.created} created, "
            f"{result.kept_user_edits} kept (edited in app)",
        )
    return result
