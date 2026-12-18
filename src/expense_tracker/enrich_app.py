"""Enrich the Budget app's bank rows to date (no CSV files, no monthly close).

The browser scrapers (Amazon, Target, Venmo) still run on the workstation,
because they need a real Chrome and a human for 2FA. Instead of matching
against a month of local bank CSVs, they now match against the app's own
bank rows (from Plaid or uploads), and the item splits go straight back to
the app:

1. Client: ``GET /api/enrich/candidates?since=...`` returns active bank rows
   from ``since`` to today (:func:`candidates`).
2. Client: :func:`months_to_scrape` picks the months that still hold
   un-split rows for the chosen retailer; each month is scraped with the
   existing provider, using :func:`enrichment_id` as the transaction id, so
   cache files land in ``enrichment-cache/app-<identity>.json``.
3. Client: :func:`collect_groups` turns those cache files into item lists
   and ``POST /api/enrich`` sends them.
4. Server: :func:`apply_enrichment` replaces each bank row's line items with
   the items, categorized by rules; anything left uncategorized goes to the
   AI categorizer.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

from expense_tracker import db
from expense_tracker.categorizer import _is_generic_category, match_rules
from expense_tracker.enrichment.cache import ADJUSTMENT_DESCRIPTIONS, spread_adjustments
from expense_tracker.models import MerchantRule

UNCATEGORIZED = "Uncategorized"

# Retailer label -> merchant substrings that identify its bank rows.
RETAILERS: dict[str, tuple[str, ...]] = {
    "Amazon": ("AMAZON", "AMZN", "AMZ"),
    "Target": ("TARGET",),
    "Venmo": ("VENMO",),
}


def retailer_for(merchant: str) -> str:
    """Return ``Amazon``, ``Target`` or ``Venmo`` for a bank merchant, else ``""``."""
    upper = merchant.upper()
    for label, needles in RETAILERS.items():
        if any(n in upper for n in needles):
            return label
    return ""


def enrichment_id(candidate: dict) -> str:
    """Stable transaction id used for a candidate's enrichment cache file.

    Built from the identity key, so it survives database rebuilds and never
    collides with the CSV pipeline's legacy ids.
    """
    return f"app-{candidate['identity_key']}-{candidate['occurrence']}"


def candidates(conn: sqlite3.Connection, since: date, until: date) -> list[dict]:
    """Active, posted bank rows in ``[since, until]`` that enrichment can match.

    Pending card authorizations are left out (their amount can still change).
    Rows categorized as transfers are left out, as the CSV pipeline did, unless
    only the AI called them transfers: it labels any Venmo bank charge a
    transfer, since the bank row doesn't name who was paid, and enrichment is
    what finds that out.

    Args:
        conn: Open connection.
        since: First date (inclusive).
        until: Last date (inclusive).

    Returns:
        Dicts with ``id``, ``identity_key``, ``occurrence``, ``txn_date``,
        ``merchant``, ``amount_cents``, ``account``, ``retailer``, ``split``
        (already has item lines) and ``edited`` (someone changed it in the app).
    """
    rows = conn.execute(
        "SELECT b.id, b.identity_key, b.occurrence, b.txn_date, b.merchant, b.amount_cents, "
        "b.account, "
        "EXISTS (SELECT 1 FROM line_items li WHERE li.bank_txn_id = b.id AND li.seq > 0) "
        "  AS split, "
        "EXISTS (SELECT 1 FROM line_items li WHERE li.bank_txn_id = b.id "
        "  AND li.categorized_by = 'user') AS edited "
        "FROM bank_transactions b "
        "WHERE b.status = 'active' AND b.txn_date BETWEEN ? AND ? "
        "AND NOT EXISTS (SELECT 1 FROM plaid_transactions p WHERE p.bank_txn_id = b.id "
        "  AND p.pending = 1 AND p.removed = 0) "
        "AND NOT EXISTS (SELECT 1 FROM line_items li WHERE li.bank_txn_id = b.id "
        "  AND li.category = 'Miscellaneous' AND li.subcategory = 'Transfers' "
        "  AND li.categorized_by != 'llm') "
        "ORDER BY b.txn_date, b.id",
        (since.isoformat(), until.isoformat()),
    ).fetchall()
    return [
        {
            "id": r["id"],
            "identity_key": r["identity_key"],
            "occurrence": r["occurrence"],
            "txn_date": r["txn_date"],
            "merchant": r["merchant"],
            "amount_cents": r["amount_cents"],
            "account": r["account"],
            "retailer": retailer_for(r["merchant"]),
            "split": bool(r["split"]),
            "edited": bool(r["edited"]),
        }
        for r in rows
    ]


def months_to_scrape(cands: list[dict], retailer: str) -> list[str]:
    """Months (``YYYY-MM``) holding rows of *retailer* that still need items."""
    return sorted(
        {
            c["txn_date"][:7]
            for c in cands
            if c["retailer"] == retailer and not c["split"] and not c["edited"]
        }
    )


def provider_transactions(cands: list[dict], month: str) -> list[dict]:
    """A month's candidates in the dict shape the enrichment providers expect."""
    return [
        {
            "transaction_id": enrichment_id(c),
            "date": c["txn_date"],
            "amount": str((Decimal(c["amount_cents"]) / 100).quantize(Decimal("0.01"))),
            "merchant": c["merchant"],
        }
        for c in cands
        if c["txn_date"][:7] == month
    ]


def _missing_prices(items: list[dict]) -> bool:
    """Whether a cached order has unpriced items next to a tax/adjustment line.

    That's what a failed order-detail scrape leaves: item names at $0 and the
    whole total on the adjustment line.  Splitting it would put the entire
    charge on one line, so it's skipped until re-scraped.
    """
    adjusted = any(
        str(i.get("description", "")).strip().lower() in ADJUSTMENT_DESCRIPTIONS for i in items
    )
    return adjusted and any(
        Decimal(str(i.get("amount", "0") or "0")) == 0
        for i in items
        if str(i.get("description", "")).strip().lower() not in ADJUSTMENT_DESCRIPTIONS
    )


def collect_groups(cands: list[dict], cache_dir: Path) -> tuple[list[dict], list[str]]:
    """Read the enrichment cache for candidates that still need items.

    Args:
        cands: Output of :func:`candidates`.
        cache_dir: The project's enrichment cache directory.

    Returns:
        ``(groups, warnings)``. Each group is ``{"bank_txn_id", "identity_key",
        "occurrence", "retailer", "items": [{"description", "amount_cents"}]}``.
        Item amounts must add up to the bank amount; groups that don't are
        dropped with a warning.
    """
    groups: list[dict] = []
    warnings: list[str] = []
    for c in cands:
        if c["split"] or c["edited"]:
            continue
        path = cache_dir / f"{enrichment_id(c)}.json"
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if _missing_prices(list(data.get("items", []))):
                warnings.append(
                    f"{c['txn_date']} {c['merchant']}: item prices are missing "
                    "(the order page didn't load); skipped until it's scraped again"
                )
                continue
            items = [
                {
                    "description": str(i.get("description", "")),
                    "amount_cents": int(
                        (Decimal(str(i.get("amount", "0"))) * 100).to_integral_value()
                    ),
                }
                for i in spread_adjustments(list(data.get("items", [])))
            ]
        except (OSError, ValueError, InvalidOperation) as exc:
            warnings.append(f"{c['txn_date']} {c['merchant']}: unreadable cache ({exc})")
            continue
        if not items:
            continue
        total = sum(i["amount_cents"] for i in items)
        if abs(total - c["amount_cents"]) > 1:
            warnings.append(
                f"{c['txn_date']} {c['merchant']}: items add up to {total / 100:.2f}, "
                f"bank amount is {c['amount_cents'] / 100:.2f}; skipped"
            )
            continue
        groups.append(
            {
                "bank_txn_id": c["id"],
                "identity_key": c["identity_key"],
                "occurrence": c["occurrence"],
                "retailer": c["retailer"] or retailer_for(str(data.get("retailer", ""))),
                "items": items,
            }
        )
    return groups, warnings


@dataclass
class EnrichApplyResult:
    """Outcome of :func:`apply_enrichment`.

    Attributes:
        split: Bank rows whose single line was replaced by item lines.
        items: Item lines written.
        categorized: Item lines a rule categorized.
        skipped: Bank rows left alone (gone, edited in the app, or already split).
        warnings: Per-row problems.
    """

    split: int = 0
    items: int = 0
    categorized: int = 0
    skipped: int = 0
    warnings: list[str] = field(default_factory=list)


def _categorize_item(
    retailer: str, description: str, rulesets: tuple[list[MerchantRule], ...]
) -> tuple[str, str]:
    """Rules for one item; a generic (no-subcategory) match is left for the AI."""
    for ruleset in rulesets:
        match = match_rules(retailer, ruleset, description)
        if match is not None:
            if _is_generic_category(match):
                return UNCATEGORIZED, ""
            return match.category, match.subcategory
    return UNCATEGORIZED, ""


def apply_enrichment(
    conn: sqlite3.Connection,
    groups: list[dict],
    app_rules: list[MerchantRule],
    rules: list[MerchantRule],
    username: str | None,
) -> EnrichApplyResult:
    """Replace bank rows' line items with enrichment item lines.

    A row is found by ``identity_key``/``occurrence`` (ids can't be trusted
    across a database restore). Rows edited by a user, already split, or
    whose items don't add up to the bank amount are left alone.

    Args:
        conn: Open connection.
        groups: ``groups`` from :func:`collect_groups`.
        app_rules: Rules created in the web UI.
        rules: rules.toml rules.
        username: Acting user.

    Returns:
        An :class:`EnrichApplyResult`.
    """
    result = EnrichApplyResult()
    with conn:
        for group in groups:
            bank_id = db.bank_txn_id_for(conn, group["identity_key"], int(group["occurrence"]))
            bank = (
                conn.execute(
                    "SELECT id, amount_cents, merchant, status FROM bank_transactions WHERE id = ?",
                    (bank_id,),
                ).fetchone()
                if bank_id is not None
                else None
            )
            if bank is None or bank["status"] != "active":
                result.skipped += 1
                continue
            busy = conn.execute(
                "SELECT COUNT(*) FROM line_items WHERE bank_txn_id = ? "
                "AND (seq > 0 OR categorized_by = 'user')",
                (bank_id,),
            ).fetchone()[0]
            items = group.get("items", [])
            total = sum(int(i["amount_cents"]) for i in items)
            if busy or not items:
                result.skipped += 1
                continue
            if abs(total - bank["amount_cents"]) > 1:
                result.skipped += 1
                result.warnings.append(f"{bank['merchant']}: item total does not match")
                continue
            retailer = group.get("retailer") or retailer_for(bank["merchant"]) or bank["merchant"]
            conn.execute("DELETE FROM line_items WHERE bank_txn_id = ?", (bank_id,))
            # Absorb a 1-cent rounding difference into the last item.
            items = [dict(i) for i in items]
            items[-1]["amount_cents"] = int(items[-1]["amount_cents"]) + (
                bank["amount_cents"] - total
            )
            for seq, item in enumerate(items, start=1):
                category, subcategory = _categorize_item(
                    retailer, item.get("description", ""), (app_rules, rules)
                )
                if category != UNCATEGORIZED:
                    result.categorized += 1
                amount = int(item["amount_cents"])
                conn.execute(
                    "INSERT INTO line_items (bank_txn_id, seq, merchant, description, "
                    "amount_cents, category, subcategory, is_return, source, categorized_by, "
                    "updated_by, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        bank_id,
                        seq,
                        retailer,
                        item.get("description", ""),
                        amount,
                        category,
                        subcategory,
                        int(amount > 0),
                        retailer,
                        "rule" if category != UNCATEGORIZED else "import",
                        username,
                        db.now_iso(),
                    ),
                )
                result.items += 1
            result.split += 1
        db.audit(
            conn,
            username,
            "enrich",
            f"{result.split} rows split into {result.items} items; {result.skipped} skipped",
        )
    return result


def _linked_or_edited(conn: sqlite3.Connection, bank_id: int) -> bool:
    """Whether a bank row's items carry user edits or credit links (hands off)."""
    return (
        conn.execute(
            "SELECT 1 FROM line_items li WHERE li.bank_txn_id = ? AND ("
            "li.categorized_by = 'user' OR li.reimbursable = 1 OR EXISTS "
            "(SELECT 1 FROM credit_links cl WHERE cl.expense_item_id = li.id)) "
            "UNION SELECT 1 FROM credit_links WHERE credit_bank_id = ?",
            (bank_id, bank_id),
        ).fetchone()
        is not None
    )


def respread_tax_lines(conn: sqlite3.Connection, username: str | None) -> int:
    """Fold existing "Sales tax and adjustments" item lines into their siblings.

    Splits made before :func:`~expense_tracker.enrichment.cache.spread_adjustments`
    existed kept the receipt's tax as its own item.  Rows with user edits or
    credit links are left alone, as are rows whose other items have no price
    to spread over (see :func:`broken_splits`).  The caller commits.

    Returns:
        Bank rows changed.
    """
    bank_ids = [
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT bank_txn_id FROM line_items WHERE seq > 0 "
            "AND lower(trim(description)) IN ('sales tax and adjustments', 'tax/adjustments')"
        )
    ]
    changed = 0
    for bank_id in bank_ids:
        if _linked_or_edited(conn, bank_id):
            continue
        rows = conn.execute(
            "SELECT id, description, amount_cents FROM line_items "
            "WHERE bank_txn_id = ? AND seq > 0 ORDER BY seq",
            (bank_id,),
        ).fetchall()
        items = [
            {
                "id": r["id"],
                "description": r["description"],
                "amount": str(Decimal(r["amount_cents"]) / 100),
            }
            for r in rows
        ]
        spread = spread_adjustments(items)
        if spread is items:
            continue
        kept = {i["id"] for i in spread}
        for item in spread:
            conn.execute(
                "UPDATE line_items SET amount_cents = ?, updated_at = ? WHERE id = ?",
                (int(Decimal(item["amount"]) * 100), db.now_iso(), item["id"]),
            )
        conn.executemany(
            "DELETE FROM line_items WHERE id = ?",
            [(r["id"],) for r in rows if r["id"] not in kept],
        )
        changed += 1
    if changed:
        db.audit(conn, username, "respread-tax", f"{changed} split rows")
    return changed


def broken_splits(conn: sqlite3.Connection) -> list[int]:
    """Bank rows split into items with no prices ($0 items; the price scrape failed)."""
    return [
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT bank_txn_id FROM line_items WHERE seq > 0 AND amount_cents = 0 "
            "ORDER BY bank_txn_id"
        )
    ]


def unsplit(conn: sqlite3.Connection, bank_id: int, username: str | None) -> int:
    """Put a split bank row back to one whole, uncategorized line (caller commits).

    The next ``expense enrich`` covering its month will split it again.

    Returns:
        The new whole line item's id.

    Raises:
        ValueError: If the row isn't split, or has user edits or credit links.
    """
    bank = conn.execute(
        "SELECT id, merchant, description, amount_cents FROM bank_transactions WHERE id = ?",
        (bank_id,),
    ).fetchone()
    if bank is None:
        raise ValueError("unknown transaction")
    if not conn.execute(
        "SELECT 1 FROM line_items WHERE bank_txn_id = ? AND seq > 0", (bank_id,)
    ).fetchone():
        raise ValueError("that transaction isn't split")
    if _linked_or_edited(conn, bank_id):
        raise ValueError("it has edits or a linked refund; undo those first")
    conn.execute("DELETE FROM line_items WHERE bank_txn_id = ?", (bank_id,))
    cur = conn.execute(
        "INSERT INTO line_items (bank_txn_id, seq, merchant, description, amount_cents, "
        "category, subcategory, is_return, categorized_by, updated_by, updated_at) "
        "VALUES (?, 0, ?, ?, ?, ?, '', ?, 'import', ?, ?)",
        (
            bank_id,
            bank["merchant"],
            bank["description"],
            bank["amount_cents"],
            UNCATEGORIZED,
            int(bank["amount_cents"] > 0),
            username,
            db.now_iso(),
        ),
    )
    db.audit(conn, username, "unsplit", f"bank {bank_id}")
    return int(cur.lastrowid)
