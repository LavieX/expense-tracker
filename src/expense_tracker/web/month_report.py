"""The month report: the in-app replacement for the monthly PDF.

Every figure comes from the same rows as the budget pages (``ACTIVE_ITEMS``:
active rows, net of refunds, without transfers or reimbursable items), so the
report and the dashboard always agree.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

from expense_tracker.budgeting import add_months
from expense_tracker.enrich_app import RETAILERS
from expense_tracker.web import queries

LARGEST_COUNT = 15
MOVERS_COUNT = 6


@dataclass
class CategoryLine:
    """One category in the budget-vs-actual table."""

    category: str
    spent: int
    prev: int
    avg3: int
    budget: int
    available: int
    remaining: int
    has_budget: bool
    subs: list[tuple[str, int]] = field(default_factory=list)

    @property
    def change(self) -> int:
        """Change from the previous month (positive = spent more)."""
        return self.spent - self.prev


@dataclass
class MonthReport:
    """Everything the month report page shows."""

    month: str
    prev_month: str
    complete: bool
    total: int
    prev_total: int
    avg3_total: int
    income: int
    budget_total: int
    budgeted_spent: int
    lines: list[CategoryLine]
    movers_up: list[CategoryLine]
    movers_down: list[CategoryLine]
    top_subcategories: list[tuple[str, str, int]]
    largest: list[sqlite3.Row]
    by_account: list[tuple[str, int, int]]
    recurring: list[tuple[str, str, int]]
    credits: list[sqlite3.Row]
    reimbursable: list[sqlite3.Row]
    quality: dict[str, int]
    over_budget: list[CategoryLine]


def _scalar(conn: sqlite3.Connection, sql: str, params: tuple) -> int:
    return int(conn.execute(sql, params).fetchone()[0] or 0)


def build(
    conn: sqlite3.Connection,
    month: str,
    category_names: list[str],
    non_spend: set[str],
    current_month: str,
) -> MonthReport:
    """Assemble the month report for *month*.

    Args:
        conn: Open connection.
        month: ``YYYY-MM``.
        category_names: Taxonomy category names (budget table order).
        non_spend: Categories that aren't spending (income).
        current_month: Today's ``YYYY-MM`` (a current month is "to date").

    Returns:
        A :class:`MonthReport`.
    """
    prev = add_months(month, -1)
    first3 = add_months(month, -3)
    spent = queries.spent_by_month_category(conn, first3, month)
    seen = {c for (_, c) in spent}
    names = category_names + sorted(seen - set(category_names))
    statuses = queries.budget_status(conn, month, names)
    subs = queries.month_subcategories(conn, month)

    lines: list[CategoryLine] = []
    for c in names:
        if c in non_spend:
            continue
        s = statuses[c]
        cur = spent.get((month, c), 0)
        before = spent.get((prev, c), 0)
        avg3 = sum(spent.get((add_months(month, -k), c), 0) for k in (1, 2, 3)) // 3
        has_budget = bool(s.budget or s.carried_in)
        if not (cur or before or avg3 or has_budget):
            continue
        lines.append(
            CategoryLine(
                category=c,
                spent=cur,
                prev=before,
                avg3=avg3,
                budget=s.budget,
                available=s.available,
                remaining=s.remaining,
                has_budget=has_budget,
                subs=subs.get(c, []),
            )
        )
    lines.sort(key=lambda line: -line.spent)

    total = sum(line.spent for line in lines)
    prev_total = sum(line.prev for line in lines)
    avg3_total = sum(line.avg3 for line in lines)
    income = -sum(spent.get((month, c), 0) for c in non_spend)
    budgeted = [line for line in lines if line.has_budget]

    movers = sorted(lines, key=lambda line: line.change)
    movers_up = [m for m in reversed(movers) if m.change > 0][:MOVERS_COUNT]
    movers_down = [m for m in movers if m.change < 0][:MOVERS_COUNT]

    top_subs = sorted(
        ((c, sub, cents) for c, rows in subs.items() if c not in non_spend for sub, cents in rows),
        key=lambda t: -t[2],
    )[:12]

    largest = conn.execute(
        f"SELECT li.id, li.seq, li.description, li.amount_cents, li.category, li.subcategory, "
        f"b.txn_date, b.merchant AS bank_merchant, b.account {queries.ACTIVE_ITEMS} "
        "AND substr(b.txn_date, 1, 7) = ? AND li.amount_cents < 0 "
        "ORDER BY li.amount_cents LIMIT ?",
        (month, LARGEST_COUNT),
    ).fetchall()

    by_account = [
        (account, int(-total_cents), int(n))
        for account, total_cents, n in conn.execute(
            f"SELECT b.account, SUM(li.amount_cents), COUNT(DISTINCT b.id) {queries.ACTIVE_ITEMS} "
            "AND substr(b.txn_date, 1, 7) = ? AND li.category NOT IN "
            f"({','.join('?' * len(non_spend)) or "''"}) GROUP BY b.account ORDER BY 2",
            (month, *sorted(non_spend)),
        )
    ]

    recurring = [
        (merchant, category, int(-cents))
        for merchant, category, cents in conn.execute(
            f"SELECT b.merchant, li.category, SUM(li.amount_cents) {queries.ACTIVE_ITEMS} "
            "AND li.is_recurring = 1 AND substr(b.txn_date, 1, 7) = ? "
            "GROUP BY b.merchant, li.category ORDER BY 3",
            (month,),
        )
    ]

    credits = conn.execute(
        "SELECT cl.kind, cb.txn_date, cb.amount_cents, e.category, e.subcategory, "
        "CASE WHEN e.seq > 0 THEN e.description ELSE eb.merchant END AS what, "
        "eb.txn_date AS bought "
        "FROM credit_links cl JOIN bank_transactions cb ON cb.id = cl.credit_bank_id "
        "JOIN line_items e ON e.id = cl.expense_item_id "
        "JOIN bank_transactions eb ON eb.id = e.bank_txn_id "
        "WHERE substr(cb.txn_date, 1, 7) = ? ORDER BY cb.txn_date",
        (month,),
    ).fetchall()

    reimbursable = conn.execute(
        "SELECT li.id, b.txn_date, CASE WHEN li.seq > 0 THEN li.description ELSE b.merchant END "
        "AS what, li.amount_cents, "
        "EXISTS (SELECT 1 FROM credit_links cl WHERE cl.expense_item_id = li.id) AS paid "
        "FROM line_items li JOIN bank_transactions b ON b.id = li.bank_txn_id "
        "WHERE b.status = 'active' AND li.reimbursable = 1 AND substr(b.txn_date, 1, 7) = ? "
        "ORDER BY b.txn_date",
        (month,),
    ).fetchall()

    retailer_like = " OR ".join(
        f"upper(b.merchant) LIKE '%{needle}%'"
        for needles in RETAILERS.values()
        for needle in needles
    )
    quality = {
        "uncategorized": _scalar(
            conn,
            f"SELECT COUNT(*) {queries.ACTIVE_ITEMS} AND li.category = 'Uncategorized' "
            "AND substr(b.txn_date, 1, 7) = ?",
            (month,),
        ),
        "no_subcategory": _scalar(
            conn,
            f"SELECT COUNT(*) {queries.ACTIVE_ITEMS} AND li.category != 'Uncategorized' "
            "AND li.subcategory = '' AND substr(b.txn_date, 1, 7) = ?",
            (month,),
        ),
        "pending": _scalar(
            conn,
            "SELECT COUNT(*) FROM bank_transactions b JOIN plaid_transactions p "
            "ON p.bank_txn_id = b.id WHERE p.pending = 1 AND p.removed = 0 "
            "AND substr(b.txn_date, 1, 7) = ?",
            (month,),
        ),
        "not_itemized": _scalar(
            conn,
            "SELECT COUNT(*) FROM bank_transactions b WHERE b.status = 'active' "
            f"AND b.amount_cents < 0 AND ({retailer_like}) AND substr(b.txn_date, 1, 7) = ? "
            "AND NOT EXISTS (SELECT 1 FROM line_items li WHERE li.bank_txn_id = b.id "
            "AND li.seq > 0)",
            (month,),
        ),
        "excluded": _scalar(
            conn,
            "SELECT COUNT(*) FROM bank_transactions b WHERE b.status = 'excluded' "
            "AND substr(b.txn_date, 1, 7) = ?",
            (month,),
        ),
    }

    return MonthReport(
        month=month,
        prev_month=prev,
        complete=month < current_month,
        total=total,
        prev_total=prev_total,
        avg3_total=avg3_total,
        income=income,
        budget_total=sum(line.available for line in budgeted),
        budgeted_spent=sum(line.spent for line in budgeted),
        lines=lines,
        movers_up=movers_up,
        movers_down=movers_down,
        top_subcategories=top_subs,
        largest=largest,
        by_account=by_account,
        recurring=recurring,
        credits=credits,
        reimbursable=reimbursable,
        quality=quality,
        over_budget=[line for line in budgeted if line.remaining < 0],
    )
