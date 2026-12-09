"""Position-independent transaction identity and import reconciliation.

The legacy ``transaction_id`` hashes a row's *position* in its source CSV, so
the same bank charge appearing in two overlapping exports (a weekly drop and a
month-end download, say) gets two different IDs and is counted twice.

This module identifies a bank row by *what it is* instead:

* ``identity_key`` = hash of (institution, account, date, normalized merchant,
  amount in cents) -- no file position.
* ``occurrence`` = 1..k among rows sharing an ``identity_key`` within one file,
  so two identical coffees on the same day stay two transactions.

Importing a file is then a count-based upsert (:func:`reconcile`): for each
key, if the file holds N rows and the store already has M, only the rows with
``occurrence > M`` are new. Overlapping files of any shape converge on the
true set, and re-importing a file is a no-op.

Depends only on :mod:`expense_tracker.models`.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from expense_tracker.models import Transaction

_WHITESPACE = re.compile(r"\s+")


def normalize_merchant(merchant: str) -> str:
    """Normalize a merchant string for identity hashing.

    Uppercases, trims, and collapses internal whitespace runs, so cosmetic
    spacing differences between exports do not change a transaction's
    identity.

    Args:
        merchant: Merchant/payee string as produced by a parser.

    Returns:
        The normalized merchant string.
    """
    return _WHITESPACE.sub(" ", merchant.strip().upper())


def amount_to_cents(amount: Decimal) -> int:
    """Convert a signed Decimal dollar amount to integer cents.

    Args:
        amount: Dollar amount, e.g. ``Decimal("-12.50")``. Sub-cent
            precision (Elevations exports five decimals) is rounded
            half-up to the cent.

    Returns:
        Signed integer cents, e.g. ``-1250``.
    """
    return int((amount * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def cents_to_amount(cents: int) -> Decimal:
    """Convert integer cents back to a two-decimal Decimal amount.

    Args:
        cents: Signed integer cents.

    Returns:
        Decimal dollars with exactly two decimal places.
    """
    return (Decimal(cents) / 100).quantize(Decimal("0.01"))


def identity_key(
    institution: str,
    account: str,
    txn_date: date,
    merchant: str,
    amount: Decimal,
) -> str:
    """Compute the position-independent identity key for a bank row.

    Args:
        institution: Institution key, e.g. ``"chase"``.
        account: Account name from config.
        txn_date: Transaction date.
        merchant: Merchant string (normalized internally).
        amount: Signed Decimal amount.

    Returns:
        A 16-character lowercase hex string.
    """
    raw = "|".join(
        [
            institution.strip().lower(),
            account.strip(),
            txn_date.isoformat(),
            normalize_merchant(merchant),
            str(amount_to_cents(amount)),
        ]
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class KeyedTransaction:
    """A parsed bank transaction paired with its identity.

    Attributes:
        transaction: The parsed transaction (its ``transaction_id`` is the
            legacy, position-based ID).
        key: Position-independent identity key.
        occurrence: 1-based count of this key within its source file.
    """

    transaction: Transaction
    key: str
    occurrence: int


def assign_occurrences(transactions: Iterable[Transaction]) -> list[KeyedTransaction]:
    """Key a single file's transactions and number repeated identities.

    Call once **per source file**: occurrence numbers are only meaningful
    within the file that produced them.

    Args:
        transactions: Transactions parsed from one CSV file, in file order.

    Returns:
        One :class:`KeyedTransaction` per input transaction, in input order.
    """
    seen: dict[str, int] = {}
    keyed: list[KeyedTransaction] = []
    for txn in transactions:
        key = identity_key(txn.institution, txn.account, txn.date, txn.merchant, txn.amount)
        seen[key] = seen.get(key, 0) + 1
        keyed.append(KeyedTransaction(transaction=txn, key=key, occurrence=seen[key]))
    return keyed


@dataclass
class ReconcileResult:
    """Outcome of reconciling one file against stored transactions.

    Attributes:
        new: Rows not yet stored; insert these.
        existing: Rows already stored (same key and occurrence).
    """

    new: list[KeyedTransaction] = field(default_factory=list)
    existing: list[KeyedTransaction] = field(default_factory=list)


def reconcile(
    keyed: Iterable[KeyedTransaction],
    existing_counts: Mapping[str, int],
) -> ReconcileResult:
    """Split one file's keyed rows into new vs already-stored.

    A row is new when its ``occurrence`` exceeds the number of rows already
    stored under its key. Nothing is ever deleted by an import.

    Args:
        keyed: Output of :func:`assign_occurrences` for one file.
        existing_counts: Stored row count per identity key (keys absent
            from the mapping count as zero).

    Returns:
        A :class:`ReconcileResult`.
    """
    result = ReconcileResult()
    for row in keyed:
        if row.occurrence > existing_counts.get(row.key, 0):
            result.new.append(row)
        else:
            result.existing.append(row)
    return result
