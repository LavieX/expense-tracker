"""Returns and reimbursements: link a credit to the purchase it pays back.

A *credit* is a bank row with a positive amount (a refund, a reimbursement
deposit, a Venmo payback). Linking it to a purchased line item (an Amazon item,
a whole check) makes the credit take that item's category, so the purchase and
its refund net out in the same budget line, and lets the app show the item as
"returned" or "reimbursed".

Separately, an expense can be flagged *reimbursable*: it stops counting toward
budgets straight away, and so does any credit later linked to it.

Amazon/Target refunds are matched automatically by :func:`match_returns`
(same retailer, same amount as one purchased item, bought up to
:data:`RETURN_WINDOW_DAYS` earlier). Anything else is linked by hand from the
purchase's edit form, choosing from :func:`credit_candidates`.
"""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta

from expense_tracker import db
from expense_tracker.enrich_app import retailer_for

RETURN_WINDOW_DAYS = 120
"""How far back a refund may be from the purchase it matches."""

CANDIDATE_DAYS_BEFORE = 14
"""Manual linking: how long before the purchase a credit may be dated."""


def _ensure_credit_item(conn: sqlite3.Connection, credit_bank_id: int) -> tuple[str, bool]:
    """Make the credit row active with a whole-row line item.

    Returns:
        ``(previous status, whether a line item was created)``.
    """
    bank = conn.execute(
        "SELECT status, merchant, description, amount_cents FROM bank_transactions WHERE id = ?",
        (credit_bank_id,),
    ).fetchone()
    created = False
    has_item = conn.execute(
        "SELECT COUNT(*) FROM line_items WHERE bank_txn_id = ?", (credit_bank_id,)
    ).fetchone()[0]
    if not has_item:
        conn.execute(
            "INSERT INTO line_items (bank_txn_id, seq, merchant, description, amount_cents, "
            "category, subcategory, is_return, categorized_by, updated_at) "
            "VALUES (?, 0, ?, ?, ?, 'Uncategorized', '', 1, 'import', ?)",
            (
                credit_bank_id,
                bank["merchant"],
                bank["description"],
                bank["amount_cents"],
                db.now_iso(),
            ),
        )
        created = True
    if bank["status"] != "active":
        conn.execute(
            "UPDATE bank_transactions SET status = 'active' WHERE id = ?", (credit_bank_id,)
        )
    return bank["status"], created


def link_credit(
    conn: sqlite3.Connection,
    credit_bank_id: int,
    expense_item_id: int,
    kind: str,
    matched_by: str,
    username: str | None,
) -> None:
    """Link a credit to the line item it pays back (caller commits).

    The credit row is made active (an excluded deposit becomes visible) and
    its line items take the expense's category.

    Args:
        conn: Open connection.
        credit_bank_id: Bank row of the credit (positive amount).
        expense_item_id: Purchased line item.
        kind: ``return`` or ``reimbursement``.
        matched_by: ``auto`` or ``user``.
        username: Acting user.

    Raises:
        ValueError: If the credit is already linked, isn't a credit, or the
            item isn't a purchase.
    """
    expense = conn.execute(
        "SELECT id, category, subcategory, amount_cents FROM line_items WHERE id = ?",
        (expense_item_id,),
    ).fetchone()
    credit = conn.execute(
        "SELECT amount_cents FROM bank_transactions WHERE id = ?", (credit_bank_id,)
    ).fetchone()
    if expense is None or credit is None:
        raise ValueError("unknown transaction")
    if credit["amount_cents"] <= 0 or expense["amount_cents"] >= 0:
        raise ValueError("a credit can only pay back a purchase")
    if conn.execute(
        "SELECT 1 FROM credit_links WHERE credit_bank_id = ?", (credit_bank_id,)
    ).fetchone():
        raise ValueError("that credit is already linked")
    prev_status, created = _ensure_credit_item(conn, credit_bank_id)
    conn.execute(
        "INSERT INTO credit_links (credit_bank_id, expense_item_id, kind, matched_by, "
        "prev_status, created_item, created_by, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            credit_bank_id,
            expense_item_id,
            kind,
            matched_by,
            prev_status,
            int(created),
            username,
            db.now_iso(),
        ),
    )
    conn.execute(
        "UPDATE line_items SET category = ?, subcategory = ?, is_return = 1, "
        "categorized_by = ?, updated_by = ?, updated_at = ? WHERE bank_txn_id = ?",
        (
            expense["category"],
            expense["subcategory"],
            "user" if matched_by == "user" else "rule",
            username,
            db.now_iso(),
            credit_bank_id,
        ),
    )
    db.audit(
        conn,
        username,
        f"link-{kind}",
        f"credit {credit_bank_id} -> item {expense_item_id} ({matched_by})",
    )


def unlink_credit(conn: sqlite3.Connection, credit_bank_id: int, username: str | None) -> bool:
    """Undo a link (caller commits). Restores the credit's previous status.

    The credit keeps its category (now marked as a user choice) unless
    linking created its line item, in which case that item is removed again.

    Returns:
        Whether a link was removed.
    """
    link = conn.execute(
        "SELECT * FROM credit_links WHERE credit_bank_id = ?", (credit_bank_id,)
    ).fetchone()
    if link is None:
        return False
    conn.execute("DELETE FROM credit_links WHERE credit_bank_id = ?", (credit_bank_id,))
    if link["created_item"]:
        conn.execute("DELETE FROM line_items WHERE bank_txn_id = ?", (credit_bank_id,))
    else:
        conn.execute(
            "UPDATE line_items SET categorized_by = 'user', updated_by = ?, updated_at = ? "
            "WHERE bank_txn_id = ?",
            (username, db.now_iso(), credit_bank_id),
        )
    if link["prev_status"] and link["prev_status"] != "active":
        conn.execute(
            "UPDATE bank_transactions SET status = ? WHERE id = ?",
            (link["prev_status"], credit_bank_id),
        )
    db.audit(conn, username, "unlink-credit", f"credit {credit_bank_id}")
    return True


def set_reimbursable(
    conn: sqlite3.Connection, item_id: int, flag: bool, username: str | None
) -> None:
    """Flag (or unflag) an expense as reimbursable (caller commits)."""
    conn.execute(
        "UPDATE line_items SET reimbursable = ?, categorized_by = 'user', updated_by = ?, "
        "updated_at = ? WHERE id = ?",
        (int(flag), username, db.now_iso(), item_id),
    )
    db.audit(conn, username, "reimbursable", f"item {item_id} -> {int(flag)}")


def credit_candidates(conn: sqlite3.Connection, item_id: int, limit: int = 15) -> list[dict]:
    """Unlinked credits that could pay back line item *item_id*, best first.

    Any status counts (a reimbursement deposit is usually excluded as income).
    Credits from :data:`CANDIDATE_DAYS_BEFORE` days before the purchase to
    :data:`RETURN_WINDOW_DAYS` after, no larger than the purchase (plus 2%),
    ranked by how close the amount is, then the date.
    """
    item = conn.execute(
        "SELECT li.amount_cents, b.txn_date FROM line_items li "
        "JOIN bank_transactions b ON b.id = li.bank_txn_id WHERE li.id = ?",
        (item_id,),
    ).fetchone()
    if item is None or item["amount_cents"] >= 0:
        return []
    spent = -item["amount_cents"]
    day = date.fromisoformat(item["txn_date"])
    rows = conn.execute(
        "SELECT b.id, b.txn_date, b.merchant, b.amount_cents, b.account, b.status "
        "FROM bank_transactions b WHERE b.amount_cents > 0 AND b.amount_cents <= ? "
        "AND b.txn_date BETWEEN ? AND ? "
        "AND NOT EXISTS (SELECT 1 FROM credit_links cl WHERE cl.credit_bank_id = b.id) "
        "AND b.status != 'dropped'",
        (
            spent + spent // 50,
            (day - timedelta(days=CANDIDATE_DAYS_BEFORE)).isoformat(),
            (day + timedelta(days=RETURN_WINDOW_DAYS)).isoformat(),
        ),
    ).fetchall()
    ranked = sorted(
        rows,
        key=lambda r: (
            abs(r["amount_cents"] - spent),
            abs((date.fromisoformat(r["txn_date"]) - day).days),
        ),
    )
    return [dict(r) for r in ranked[:limit]]


def _amount_close(a: int, b: int) -> bool:
    """Within the larger of 50 cents or 1% (tax allocation differs slightly)."""
    return abs(a - b) <= max(50, b // 100)


def match_returns(conn: sqlite3.Connection, username: str | None = None) -> int:
    """Link unlinked Amazon/Target refunds to the purchased item they refund.

    A refund matches a purchased line item of the same retailer, bought up to
    :data:`RETURN_WINDOW_DAYS` before the refund, not already refunded, whose
    amount equals the refund (or is within 50 cents / 1% when that item is the
    only close one). Ties between identical items go to the most recent
    purchase. Refunds someone categorized by hand are left alone.

    Returns:
        Number of refunds linked.
    """
    refunds = conn.execute(
        "SELECT b.id, b.txn_date, b.merchant, b.amount_cents FROM bank_transactions b "
        "WHERE b.status = 'active' AND b.amount_cents > 0 "
        "AND NOT EXISTS (SELECT 1 FROM credit_links cl WHERE cl.credit_bank_id = b.id) "
        "AND NOT EXISTS (SELECT 1 FROM line_items li WHERE li.bank_txn_id = b.id "
        "  AND li.categorized_by = 'user') "
        "ORDER BY b.txn_date, b.id"
    ).fetchall()
    linked = 0
    with conn:
        for refund in refunds:
            retailer = retailer_for(refund["merchant"])
            if retailer not in ("Amazon", "Target"):
                continue
            day = date.fromisoformat(refund["txn_date"])
            rows = conn.execute(
                "SELECT li.id, li.amount_cents, b.txn_date, b.merchant FROM line_items li "
                "JOIN bank_transactions b ON b.id = li.bank_txn_id "
                "WHERE b.status = 'active' AND li.amount_cents < 0 "
                "AND b.txn_date BETWEEN ? AND ? "
                "AND NOT EXISTS (SELECT 1 FROM credit_links cl "
                "  WHERE cl.expense_item_id = li.id) "
                "ORDER BY b.txn_date DESC, li.id DESC",
                (
                    (day - timedelta(days=RETURN_WINDOW_DAYS)).isoformat(),
                    day.isoformat(),
                ),
            ).fetchall()
            rows = [r for r in rows if retailer_for(r["merchant"]) == retailer]
            amount = refund["amount_cents"]
            exact = [r for r in rows if -r["amount_cents"] == amount]
            close = [r for r in rows if _amount_close(-r["amount_cents"], amount)]
            if exact:
                best = exact[0]
            elif len(close) == 1:
                best = close[0]
            else:
                continue
            link_credit(conn, refund["id"], best["id"], "return", "auto", username)
            linked += 1
    return linked
