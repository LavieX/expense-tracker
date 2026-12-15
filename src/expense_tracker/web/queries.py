"""Read-side queries for the Budget web app.

All money is integer cents. "Spent" is the **negated** sum of line items, so
expenses are positive and refunds reduce spending. Only line items on
``active`` bank transactions count.
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from dataclasses import dataclass

from expense_tracker import db
from expense_tracker.budgeting import CategoryMonth, add_months, compute_category_months

# Line items that count toward spending/income aggregates. Miscellaneous:Transfers
# (loan draws, card payments, account moves the legacy Sheet kept) is money
# moving between our own accounts, not spending; it stays visible on the
# Transactions page but is left out of every report total.
ACTIVE_ITEMS = (
    "FROM line_items li JOIN bank_transactions b ON b.id = li.bank_txn_id "
    "WHERE b.status = 'active' "
    "AND NOT (li.category = 'Miscellaneous' AND li.subcategory = 'Transfers') "
    # Reimbursable expenses don't count, nor do the credits paying them back.
    "AND li.reimbursable = 0 "
    "AND NOT EXISTS (SELECT 1 FROM credit_links cl JOIN line_items e "
    "ON e.id = cl.expense_item_id WHERE cl.credit_bank_id = b.id AND e.reimbursable = 1)"
)


def data_months(conn: sqlite3.Connection) -> list[str]:
    """Months that have any active line items, oldest first."""
    return [
        row[0]
        for row in conn.execute(
            f"SELECT DISTINCT substr(b.txn_date, 1, 7) AS m {ACTIVE_ITEMS} ORDER BY m"
        )
    ]


def spent_by_month_category(
    conn: sqlite3.Connection, start: str, end: str
) -> dict[tuple[str, str], int]:
    """Net spending per (month, category) for months in ``[start, end]``."""
    rows = conn.execute(
        f"SELECT substr(b.txn_date, 1, 7) AS m, li.category, -SUM(li.amount_cents) "
        f"{ACTIVE_ITEMS} AND substr(b.txn_date, 1, 7) BETWEEN ? AND ? GROUP BY m, li.category",
        (start, end),
    )
    return {(m, c): int(total) for m, c, total in rows}


def month_subcategories(conn: sqlite3.Connection, month: str) -> dict[str, list[tuple[str, int]]]:
    """Net spending per subcategory for every category in *month*, largest first.

    Uses the same rows as the budget numbers, so a category's subcategories add
    up to its spent figure. A blank subcategory is returned as ``""``.
    """
    out: dict[str, list[tuple[str, int]]] = {}
    for category, sub, total in conn.execute(
        f"SELECT li.category, li.subcategory, -SUM(li.amount_cents) AS t {ACTIVE_ITEMS} "
        "AND substr(b.txn_date, 1, 7) = ? GROUP BY li.category, li.subcategory "
        "ORDER BY li.category, t DESC",
        (month,),
    ):
        out.setdefault(category, []).append((sub or "", int(total)))
    return out


def spent_by_subcategory(conn: sqlite3.Connection, month_start: str, month_end: str, category: str):
    """Net spending per subcategory of *category* over a month range."""
    return [
        (sub or "(none)", int(total))
        for sub, total in conn.execute(
            f"SELECT li.subcategory, -SUM(li.amount_cents) AS t {ACTIVE_ITEMS} "
            f"AND li.category = ? AND substr(b.txn_date, 1, 7) BETWEEN ? AND ? "
            f"GROUP BY li.subcategory ORDER BY t DESC",
            (category, month_start, month_end),
        )
    ]


def top_merchants(
    conn: sqlite3.Connection,
    month_start: str,
    month_end: str,
    category: str | None = None,
    limit: int = 25,
    subcategory: str | None = None,
) -> list[tuple[str, int, int]]:
    """Top merchants by net spend: ``(merchant, spent_cents, count)``.

    Uses the bank merchant (not the enriched split merchant) so Amazon/Target
    splits roll up under their store. *subcategory* (with *category*; ``"(none)"``
    for items without one) narrows it further.
    """
    params: list = [month_start, month_end]
    extra = ""
    if category:
        extra = " AND li.category = ?"
        params.append(category)
    if category and subcategory is not None:
        extra += " AND li.subcategory = ?"
        params.append("" if subcategory == "(none)" else subcategory)
    params.append(limit)
    return [
        (merchant, int(total), int(n))
        for merchant, total, n in conn.execute(
            f"SELECT b.merchant, -SUM(li.amount_cents) AS t, COUNT(DISTINCT b.id) {ACTIVE_ITEMS} "
            f"AND substr(b.txn_date, 1, 7) BETWEEN ? AND ?{extra} "
            f"GROUP BY b.merchant ORDER BY t DESC LIMIT ?",
            params,
        )
    ]


def budgets_for(conn: sqlite3.Connection, start: str, end: str) -> dict[tuple[str, str], int]:
    """Category-level budgets per (month, category) in ``[start, end]``."""
    rows = conn.execute(
        "SELECT month, category, amount_cents FROM budgets "
        "WHERE subcategory = '' AND month BETWEEN ? AND ?",
        (start, end),
    )
    return {(m, c): int(a) for m, c, a in rows}


def rollover_flags(conn: sqlite3.Connection) -> dict[str, bool]:
    """Per-category rollover flags."""
    return {c: bool(r) for c, r in conn.execute("SELECT category, rollover FROM category_settings")}


def first_budget_month(conn: sqlite3.Connection) -> str | None:
    """Earliest month with any budget."""
    row = conn.execute("SELECT MIN(month) FROM budgets").fetchone()
    return row[0] if row and row[0] else None


def budget_status(
    conn: sqlite3.Connection, month: str, categories: list[str]
) -> dict[str, CategoryMonth]:
    """Budget status per category for *month*, with carry from earlier months.

    Carry is computed from the first budgeted month forward, so rollover
    balances reflect the whole budget history.
    """
    start = min(first_budget_month(conn) or month, month)
    months = []
    cursor = start
    while cursor <= month:
        months.append(cursor)
        cursor = add_months(cursor, 1)
    statuses = compute_category_months(
        months,
        budgets_for(conn, start, month),
        spent_by_month_category(conn, start, month),
        rollover_flags(conn),
        categories,
    )
    return {c: statuses[(month, c)] for c in categories}


@dataclass
class ExpectedRecurring:
    """A recurring charge seen recently but not yet this month."""

    merchant: str
    category: str
    expected_cents: int


def expected_recurring(conn: sqlite3.Connection, month: str) -> list[ExpectedRecurring]:
    """Recurring merchants from the prior 3 months that have not posted in *month*.

    Expected amount is the average monthly net spend for that merchant over
    the months it appeared.
    """
    lookback = add_months(month, -3)
    prior = conn.execute(
        f"SELECT b.merchant, li.category, substr(b.txn_date, 1, 7) AS m, -SUM(li.amount_cents) "
        f"{ACTIVE_ITEMS} AND li.is_recurring = 1 AND substr(b.txn_date, 1, 7) BETWEEN ? AND ? "
        f"GROUP BY b.merchant, li.category, m",
        (lookback, add_months(month, -1)),
    ).fetchall()
    # Compare merchants loosely: the bank CSV and Plaid space names differently.
    seen_now = {
        db.merchant_key(row[0])
        for row in conn.execute(
            f"SELECT DISTINCT b.merchant {ACTIVE_ITEMS} AND substr(b.txn_date, 1, 7) = ?",
            (month,),
        )
    }
    totals: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    names: dict[tuple[str, str], str] = {}
    for merchant, category, m, spent in prior:
        key = (db.merchant_key(merchant), category)
        totals[key][m] += int(spent)
        names[key] = merchant
    expected = [
        ExpectedRecurring(names[key], key[1], sum(v.values()) // len(v))
        for key, v in totals.items()
        if key[0] not in seen_now and sum(v.values()) > 0
    ]
    return sorted(expected, key=lambda e: -e.expected_cents)


ONE_OFF_CENTS = 25000
"""Non-recurring items bigger than this ($250) count once in the forecast, not at pace."""


def forecast_breakdown(
    conn: sqlite3.Connection,
    month: str,
    progress: float,
    expected: list[ExpectedRecurring],
    non_spend: frozenset[str] | set[str],
) -> list[dict]:
    """Where the month's spending forecast comes from, per category.

    For each category: ``so_far`` (spent this month), ``one_off`` (the part
    of it from non-recurring items over :data:`ONE_OFF_CENTS`, which are
    not expected to repeat), ``recurring_due`` (recurring charges expected
    but not yet posted, from *expected*) and ``pace`` (the rest of the month
    for the everyday spending: ``everyday so far / progress - everyday so
    far``). ``total`` is the forecast. Sorted largest first; the sum of
    ``total`` is the dashboard's forecast.
    """
    rows: dict[str, dict] = defaultdict(
        lambda: {"so_far": 0, "everyday": 0, "one_off": 0, "recurring_due": 0, "pace": 0}
    )
    for category, kind, spent in conn.execute(
        "SELECT li.category, CASE WHEN li.is_recurring = 1 THEN 'recurring' "
        "WHEN -li.amount_cents > ? THEN 'one_off' ELSE 'everyday' END AS kind, "
        f"-SUM(li.amount_cents) {ACTIVE_ITEMS} "
        "AND substr(b.txn_date, 1, 7) = ? GROUP BY li.category, kind",
        (ONE_OFF_CENTS, month),
    ):
        if category in non_spend:
            continue
        rows[category]["so_far"] += int(spent)
        if kind in ("everyday", "one_off"):
            rows[category][kind] += int(spent)
    for e in expected:
        if e.category not in non_spend:
            rows[e.category]["recurring_due"] += e.expected_cents
    out = []
    for category, r in rows.items():
        everyday = r.pop("everyday")
        r["pace"] = max(int(everyday / max(progress, 0.05)) - everyday, 0) if everyday > 0 else 0
        r["total"] = r["so_far"] + r["recurring_due"] + r["pace"]
        out.append({"category": category, **r})
    return sorted(out, key=lambda r: -r["total"])


def account_freshness(conn: sqlite3.Connection) -> list[tuple[str, str, str | None]]:
    """``(account, latest transaction date, latest import time)`` per account."""
    return [
        (account, latest, imported)
        for account, latest, imported in conn.execute(
            "SELECT b.account, MAX(b.txn_date), MAX(i.created_at) "
            "FROM bank_transactions b LEFT JOIN imports i ON i.id = b.import_id "
            "GROUP BY b.account ORDER BY b.account"
        )
    ]


@dataclass
class TxnFilter:
    """Filters for the transactions page."""

    month: str | None = None
    category: str | None = None
    subcategory: str | None = None
    account: str | None = None
    search: str | None = None
    uncategorized: bool = False
    include_inactive: bool = False
    only_excluded: bool = False
    import_id: int | None = None
    page: int = 1
    per_page: int = 100


def _filter_where(f: TxnFilter) -> tuple[list[str], list]:
    """SQL conditions and params for *f* (without the status condition)."""
    where: list[str] = []
    params: list = []
    if f.month:
        where.append("substr(b.txn_date, 1, 7) = ?")
        params.append(f.month)
    if f.category:
        where.append("li.category = ?")
        params.append(f.category)
    if f.subcategory is not None and f.subcategory != "":
        where.append("li.subcategory = ?")
        params.append("" if f.subcategory == "(none)" else f.subcategory)
    if f.account:
        where.append("b.account = ?")
        params.append(f.account)
    if f.import_id:
        where.append("b.import_id = ?")
        params.append(f.import_id)
    if f.uncategorized:
        where.append("(li.category = 'Uncategorized' OR li.subcategory = '')")
    if f.search:
        where.append("(b.merchant LIKE ? OR li.description LIKE ? OR li.merchant LIKE ?)")
        like = f"%{f.search}%"
        params.extend([like, like, like])
    return where, params


def spent_for_filter(conn: sqlite3.Connection, f: TxnFilter) -> int:
    """Net spending (cents, expenses positive) of the line items matching *f*.

    Counted exactly like the budget and report totals (:data:`ACTIVE_ITEMS`):
    only active bank transactions, and Miscellaneous:Transfers left out, even
    when *f* lists excluded rows or transfers. So the drill-down from a budget
    category/month shows the same total as the budget page.
    """
    where, params = _filter_where(f)
    extra = "".join(f" AND {w}" for w in where)
    row = conn.execute(f"SELECT COALESCE(-SUM(li.amount_cents), 0) {ACTIVE_ITEMS}{extra}", params)
    return int(row.fetchone()[0])


ROW_COLUMNS = (
    "li.*, b.id AS bank_id, b.txn_date, b.account, b.institution, b.merchant AS bank_merchant, "
    "b.amount_cents AS bank_amount_cents, b.description AS bank_description, b.status, "
    "EXISTS (SELECT 1 FROM plaid_transactions p WHERE p.bank_txn_id = b.id "
    "AND p.pending = 1 AND p.removed = 0) AS pending, "
    # Credits paying this item back: credit_bank_id|kind|date|cents;...
    "(SELECT group_concat(cl.credit_bank_id || '|' || cl.kind || '|' || cb.txn_date "
    " || '|' || cb.amount_cents, ';') "
    " FROM credit_links cl JOIN bank_transactions cb ON cb.id = cl.credit_bank_id "
    " WHERE cl.expense_item_id = li.id) AS paid_back, "
    # What this row's credit pays back: kind|date|description.
    "(SELECT cl.kind || '|' || eb.txn_date || '|' || "
    " CASE WHEN e.seq > 0 THEN e.description ELSE eb.merchant END "
    " FROM credit_links cl JOIN line_items e ON e.id = cl.expense_item_id "
    " JOIN bank_transactions eb ON eb.id = e.bank_txn_id "
    " WHERE cl.credit_bank_id = b.id) AS pays_back"
)
"""Columns for a transaction-list row (``li`` line item joined to ``b`` bank row)."""


def line_item_row(conn: sqlite3.Connection, item_id: int) -> sqlite3.Row | None:
    """One line item with the same columns as :func:`list_line_items` rows."""
    return conn.execute(
        f"SELECT {ROW_COLUMNS} FROM line_items li "
        "JOIN bank_transactions b ON b.id = li.bank_txn_id WHERE li.id = ?",
        (item_id,),
    ).fetchone()


def list_line_items(conn: sqlite3.Connection, f: TxnFilter) -> tuple[list[sqlite3.Row], int]:
    """Line items matching *f*, newest first, plus the total match count."""
    conditions, params = _filter_where(f)
    if f.only_excluded or f.include_inactive:
        # Excluded bank rows (transfers, card payments, deposits) usually have
        # no line item; list them anyway, as bare bank rows (``li.id`` NULL).
        where = ["b.status = 'excluded'"] if f.only_excluded else ["1=1"]
        where.append("(li.id IS NOT NULL OR b.status = 'excluded')")
        join = "FROM bank_transactions b LEFT JOIN line_items li ON li.bank_txn_id = b.id"
    else:
        where = ["b.status = 'active'"]
        join = "FROM line_items li JOIN bank_transactions b ON b.id = li.bank_txn_id"
    where.extend(conditions)
    base = f"{join} WHERE " + " AND ".join(where)
    total = conn.execute(f"SELECT COUNT(*) {base}", params).fetchone()[0]
    rows = conn.execute(
        f"SELECT {ROW_COLUMNS} {base} ORDER BY b.txn_date DESC, b.id DESC, li.seq LIMIT ? OFFSET ?",
        [*params, f.per_page, (max(f.page, 1) - 1) * f.per_page],
    ).fetchall()
    return rows, int(total)


def subcategory_series(
    conn: sqlite3.Connection, months: list[str], category: str, subcategory: str
) -> list[int]:
    """Net spend of *category*/*subcategory* in each of *months* (``"(none)"`` = blank)."""
    spent = dict(
        conn.execute(
            f"SELECT substr(b.txn_date, 1, 7) AS m, -SUM(li.amount_cents) {ACTIVE_ITEMS} "
            "AND li.category = ? AND li.subcategory = ? "
            "AND substr(b.txn_date, 1, 7) BETWEEN ? AND ? GROUP BY m",
            (category, "" if subcategory == "(none)" else subcategory, months[0], months[-1]),
        ).fetchall()
    )
    return [int(spent.get(m, 0)) for m in months]


def monthly_category_series(
    conn: sqlite3.Connection, start: str, end: str
) -> tuple[list[str], dict[str, list[int]]]:
    """Months in range and each category's net spend per month (for charts)."""
    months = []
    cursor = start
    while cursor <= end:
        months.append(cursor)
        cursor = add_months(cursor, 1)
    spent = spent_by_month_category(conn, start, end)
    categories = sorted({c for _, c in spent})
    return months, {c: [spent.get((m, c), 0) for m in months] for c in categories}
