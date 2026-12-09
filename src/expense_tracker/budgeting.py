"""Budget math: monthly budgets with per-category rollover.

Rules (decided 2026-12-09):

* Each category has a monthly budget (cents) and a ``rollover`` flag.
* **Overspend always carries forward** as already-spent dollars: budget 100,
  spent 150 -> next month starts at budget 100 with 50 already used.
* **Underspend carries forward only when rollover is on** for the category
  (e.g. Clothing yes, Restaurants no).
* Spending is the negated sum of line items, so refunds reduce spending.

Everything here is pure (no I/O); the web layer feeds it query results.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass


def month_range(start: str, end: str) -> list[str]:
    """List ``YYYY-MM`` months from *start* through *end* inclusive.

    Args:
        start: First month, ``YYYY-MM``.
        end: Last month, ``YYYY-MM``.

    Returns:
        Months in order; empty if *end* precedes *start*.
    """
    year, month = (int(p) for p in start.split("-"))
    end_year, end_month = (int(p) for p in end.split("-"))
    months: list[str] = []
    while (year, month) <= (end_year, end_month):
        months.append(f"{year:04d}-{month:02d}")
        month += 1
        if month == 13:
            year, month = year + 1, 1
    return months


def add_months(month: str, delta: int) -> str:
    """Shift a ``YYYY-MM`` month by *delta* months.

    Args:
        month: Base month.
        delta: Months to add (negative to go back).

    Returns:
        The shifted month.
    """
    year, mon = (int(p) for p in month.split("-"))
    index = year * 12 + (mon - 1) + delta
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


@dataclass(frozen=True)
class CategoryMonth:
    """Budget status of one category in one month (all values in cents).

    Attributes:
        category: Category name.
        month: ``YYYY-MM``.
        budget: This month's budgeted amount.
        carried_in: Balance carried from last month (negative = overspend
            already used; positive = rolled-over underspend).
        spent: Net spending this month (expenses minus refunds).
        rollover: Whether underspend rolls forward for this category.
    """

    category: str
    month: str
    budget: int
    carried_in: int
    spent: int
    rollover: bool

    @property
    def available(self) -> int:
        """Budget plus carried balance."""
        return self.budget + self.carried_in

    @property
    def remaining(self) -> int:
        """Available minus spent (negative = over budget)."""
        return self.available - self.spent

    @property
    def carry_out(self) -> int:
        """What carries into next month under the rollover rules."""
        if self.remaining < 0:
            return self.remaining
        return self.remaining if self.rollover else 0

    @property
    def percent_used(self) -> float | None:
        """Spent as a fraction of available, or None when nothing is available."""
        if self.available <= 0:
            return None
        return self.spent / self.available


def compute_category_months(
    months: Iterable[str],
    budgets: Mapping[tuple[str, str], int],
    spent: Mapping[tuple[str, str], int],
    rollover: Mapping[str, bool],
    categories: Iterable[str] | None = None,
) -> dict[tuple[str, str], CategoryMonth]:
    """Compute budget status for every (month, category) in order.

    Carry starts at zero in the first month a category has a budget; months
    before that are reported with no carry so unbudgeted history does not
    leak into the budget.

    Args:
        months: Consecutive ``YYYY-MM`` months, oldest first.
        budgets: ``(month, category) -> budget cents``.
        spent: ``(month, category) -> net spent cents`` (positive = spending).
        rollover: ``category -> rollover flag`` (missing = False).
        categories: Categories to report; defaults to every category seen
            in *budgets* or *spent*.

    Returns:
        ``(month, category) -> CategoryMonth``.
    """
    month_list = list(months)
    if categories is None:
        categories = sorted({c for _, c in budgets} | {c for _, c in spent})
    result: dict[tuple[str, str], CategoryMonth] = {}
    for category in categories:
        carry = 0
        budgeted_yet = False
        flag = bool(rollover.get(category, False))
        for month in month_list:
            budget = budgets.get((month, category), 0)
            budgeted_yet = budgeted_yet or (month, category) in budgets
            status = CategoryMonth(
                category=category,
                month=month,
                budget=budget,
                carried_in=carry if budgeted_yet else 0,
                spent=spent.get((month, category), 0),
                rollover=flag,
            )
            result[(month, category)] = status
            carry = status.carry_out if budgeted_yet else 0
    return result


def suggest_budget(history: Iterable[int], method: str = "mean") -> int:
    """Suggest a monthly budget from past monthly spending.

    Args:
        history: Net spent cents per past month (include zero months).
        method: ``"mean"`` or ``"median"``.

    Returns:
        Suggested budget in cents, rounded up to the next whole $10, never
        negative.
    """
    values = sorted(history)
    if not values:
        return 0
    if method == "median":
        mid = len(values) // 2
        raw = values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) // 2
    else:
        raw = sum(values) // len(values)
    raw = max(raw, 0)
    step = 1000
    return -(-raw // step) * step


def month_progress(day: int, days_in_month: int) -> float:
    """Fraction of the month elapsed by the end of *day*.

    Args:
        day: Day of month (1-based).
        days_in_month: Length of the month.

    Returns:
        A value in ``[0, 1]``.
    """
    return max(0.0, min(1.0, day / days_in_month))
