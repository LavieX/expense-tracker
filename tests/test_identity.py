"""Tests for position-independent identity and import reconciliation."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from expense_tracker.identity import (
    amount_to_cents,
    assign_occurrences,
    cents_to_amount,
    identity_key,
    normalize_merchant,
    reconcile,
)
from expense_tracker.models import Transaction, generate_transaction_id


def _txn(merchant: str, amount: str, day: int = 3, ordinal: int = 0) -> Transaction:
    d = date(2026, 11, day)
    amt = Decimal(amount)
    return Transaction(
        transaction_id=generate_transaction_id("chase", d, merchant, amt, ordinal),
        date=d,
        merchant=merchant,
        description=merchant,
        amount=amt,
        institution="chase",
        account="Chase Sapphire",
    )


def test_normalize_merchant_collapses_whitespace_and_case() -> None:
    assert normalize_merchant("  Sq *Moxie   Bread ") == "SQ *MOXIE BREAD"


def test_amount_cents_round_trip() -> None:
    assert amount_to_cents(Decimal("-3750.00000")) == -375000
    assert amount_to_cents(Decimal("12.345")) == 1235
    assert cents_to_amount(-1250) == Decimal("-12.50")


def test_identity_ignores_file_position() -> None:
    a = _txn("COFFEE", "-4.50", ordinal=0)
    b = _txn("COFFEE", "-4.50", ordinal=17)
    assert a.transaction_id != b.transaction_id  # legacy id depends on position
    key_a = identity_key(a.institution, a.account, a.date, a.merchant, a.amount)
    key_b = identity_key(b.institution, b.account, b.date, b.merchant, b.amount)
    assert key_a == key_b


def test_identity_distinguishes_account_amount_and_date() -> None:
    base = identity_key("chase", "A", date(2026, 11, 3), "X", Decimal("-1.00"))
    assert base != identity_key("chase", "B", date(2026, 11, 3), "X", Decimal("-1.00"))
    assert base != identity_key("chase", "A", date(2026, 11, 4), "X", Decimal("-1.00"))
    assert base != identity_key("chase", "A", date(2026, 11, 3), "X", Decimal("1.00"))


def test_assign_occurrences_numbers_identical_rows() -> None:
    keyed = assign_occurrences(
        [_txn("COFFEE", "-4.50"), _txn("TEA", "-3"), _txn("COFFEE", "-4.50")]
    )
    assert [k.occurrence for k in keyed] == [1, 1, 2]
    assert keyed[0].key == keyed[2].key


def test_reconcile_overlapping_weekly_and_monthly_files() -> None:
    week = assign_occurrences([_txn("COFFEE", "-4.50", 3), _txn("GAS", "-40", 4)])
    month = assign_occurrences(
        [
            _txn("COFFEE", "-4.50", 3, ordinal=5),
            _txn("GAS", "-40", 4, ordinal=6),
            _txn("GROCERY", "-80", 20, ordinal=7),
        ]
    )
    stored: dict[str, int] = {}

    first = reconcile(week, stored)
    assert len(first.new) == 2
    for row in first.new:
        stored[row.key] = stored.get(row.key, 0) + 1

    second = reconcile(month, stored)
    assert [r.transaction.merchant for r in second.new] == ["GROCERY"]
    assert len(second.existing) == 2


def test_reconcile_keeps_genuine_same_day_duplicates() -> None:
    stored: dict[str, int] = {}
    one = assign_occurrences([_txn("COFFEE", "-4.50")])
    for row in reconcile(one, stored).new:
        stored[row.key] = stored.get(row.key, 0) + 1

    two = assign_occurrences([_txn("COFFEE", "-4.50"), _txn("COFFEE", "-4.50")])
    result = reconcile(two, stored)
    assert len(result.new) == 1
    assert result.new[0].occurrence == 2


def test_reimporting_same_file_is_noop() -> None:
    rows = assign_occurrences([_txn("A", "-1"), _txn("A", "-1"), _txn("B", "-2")])
    stored = {"": 0}
    for row in reconcile(rows, stored).new:
        stored[row.key] = stored.get(row.key, 0) + 1
    again = reconcile(rows, stored)
    assert again.new == []
    assert len(again.existing) == 3
