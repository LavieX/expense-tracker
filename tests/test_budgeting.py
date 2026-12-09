"""Tests for budget/rollover math."""

from __future__ import annotations

from expense_tracker.budgeting import (
    add_months,
    compute_category_months,
    month_progress,
    month_range,
    suggest_budget,
)


def test_month_helpers() -> None:
    assert month_range("2026-11", "2027-02") == ["2026-11", "2026-12", "2027-01", "2027-02"]
    assert month_range("2026-03", "2026-01") == []
    assert add_months("2026-01", -1) == "2025-12"
    assert add_months("2026-12", 13) == "2028-01"


def test_overspend_carries_as_already_spent_even_without_rollover() -> None:
    # The user's example: budget 100, spend 150 -> next month 100 with 50 used.
    months = ["2026-01", "2026-02"]
    budgets = {(m, "Restaurants"): 10000 for m in months}
    spent = {("2026-01", "Restaurants"): 15000}
    out = compute_category_months(months, budgets, spent, {"Restaurants": False})
    feb = out[("2026-02", "Restaurants")]
    assert feb.budget == 10000
    assert feb.carried_in == -5000
    assert feb.available == 5000
    assert feb.remaining == 5000


def test_underspend_carries_only_with_rollover() -> None:
    months = ["2026-01", "2026-02"]
    budgets = {(m, c): 10000 for m in months for c in ("Clothing", "Restaurants")}
    spent = {("2026-01", "Clothing"): 4000, ("2026-01", "Restaurants"): 4000}
    out = compute_category_months(months, budgets, spent, {"Clothing": True, "Restaurants": False})
    assert out[("2026-02", "Clothing")].carried_in == 6000
    assert out[("2026-02", "Clothing")].available == 16000
    assert out[("2026-02", "Restaurants")].carried_in == 0


def test_carry_chains_across_months_and_refunds_reduce_spend() -> None:
    months = ["2026-01", "2026-02", "2026-03"]
    budgets = {(m, "Clothing"): 10000 for m in months}
    spent = {
        ("2026-01", "Clothing"): 2000,
        ("2026-02", "Clothing"): 30000,
        ("2026-03", "Clothing"): -1000,
    }
    out = compute_category_months(months, budgets, spent, {"Clothing": True})
    assert out[("2026-02", "Clothing")].carried_in == 8000
    # Feb: available 18000, spent 30000 -> -12000 carries even with rollover
    assert out[("2026-03", "Clothing")].carried_in == -12000
    assert out[("2026-03", "Clothing")].remaining == -12000 + 10000 + 1000


def test_carry_starts_in_first_budgeted_month() -> None:
    months = ["2026-01", "2026-02", "2026-03"]
    budgets = {("2026-02", "Pets"): 5000, ("2026-03", "Pets"): 5000}
    spent = {("2026-01", "Pets"): 99999, ("2026-02", "Pets"): 1000}
    out = compute_category_months(months, budgets, spent, {"Pets": True})
    assert out[("2026-01", "Pets")].carried_in == 0
    assert out[("2026-02", "Pets")].carried_in == 0
    assert out[("2026-03", "Pets")].carried_in == 4000


def test_percent_used_and_unbudgeted() -> None:
    out = compute_category_months(["2026-01"], {}, {("2026-01", "Misc"): 500}, {})
    status = out[("2026-01", "Misc")]
    assert status.percent_used is None
    assert status.remaining == -500


def test_suggest_budget_rounds_up_to_ten_dollars() -> None:
    assert suggest_budget([10000, 20001, 0]) == 10000
    assert suggest_budget([10001]) == 11000
    assert suggest_budget([100, 300, 200, 50_000], method="median") == 1000
    assert suggest_budget([]) == 0
    assert suggest_budget([-500]) == 0


def test_month_progress_is_clamped() -> None:
    assert month_progress(15, 30) == 0.5
    assert month_progress(40, 30) == 1.0
