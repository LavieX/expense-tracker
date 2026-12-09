"""Categorization engine: rule matching, LLM fallback, and learn workflow.

This module implements the two-tier categorization system described in
Section 8 of the architecture doc:

1. **Tier 1 -- Rule matching:** Case-insensitive substring matching against
   merchant names. Longest pattern wins; ties broken by list order (user
   rules before learned rules, then insertion order within each group).

2. **Tier 2 -- LLM fallback:** Uncategorized transactions are batched and
   sent to an LLM adapter for suggestions. The adapter must conform to the
   ``LLMAdapter`` protocol defined here.

The ``learn`` function compares an original pipeline output CSV with a
user-corrected version and extracts new/updated learned rules, never
overwriting user rules.

Depends on ``models.py`` only (zero other internal imports at the module
level).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Protocol

from expense_tracker.models import (
    LearnResult,
    MerchantRule,
    StageResult,
    Transaction,
)
from expense_tracker.taxonomy import validate_category_choice

# ---------------------------------------------------------------------------
# LLM Adapter Protocol
# ---------------------------------------------------------------------------


class LLMAdapter(Protocol):
    """Protocol that LLM adapters must implement.

    The categorizer accepts any object conforming to this protocol.  The
    concrete ``AnthropicAdapter`` in ``llm.py`` is the primary
    implementation; tests use a mock.
    """

    def categorize_batch(
        self,
        transactions: list[dict],
        categories: list[dict],
    ) -> list[dict]:
        """Send a batch of transactions to the LLM for categorization.

        Args:
            transactions: List of dicts with keys ``merchant``,
                ``description``, ``amount``, ``date``.
            categories: The category taxonomy as a list of
                ``{"name": str, "subcategories": list[str]}`` dicts.

        Returns:
            A list of dicts, each with keys ``merchant``, ``category``,
            and ``subcategory``.  May return fewer items than the input
            if some could not be categorized.  Returns an empty list if
            the LLM is unavailable or the response cannot be parsed.
        """
        ...


# ---------------------------------------------------------------------------
# Rule matching
# ---------------------------------------------------------------------------


def _is_generic_category(rule: MerchantRule) -> bool:
    """Check if a rule assigns a generic (no-subcategory) category.

    Generic categories like bare "Shopping", "Insurance", or "Business"
    are catch-all labels that multi-product retailers (Amazon, Target,
    Walmart) get assigned when only the merchant name matches.  Product-
    specific rules in the description can often do better.

    Returns:
        True if the rule's subcategory is empty or blank, meaning it's
        a catch-all assignment.
    """
    return not rule.subcategory.strip()


def match_rules(
    merchant: str,
    rules: list[MerchantRule],
    description: str = "",
) -> MerchantRule | None:
    """Find the best matching rule for a merchant string.

    Strategy: case-insensitive substring match, longest pattern wins.
    Rules are expected to be pre-sorted with user rules first, then
    learned rules (as produced by ``config.load_rules()``).  Among all
    matching rules, the one with the longest pattern wins.  Ties are
    broken by list order: the first match at the longest length wins,
    which naturally favors user rules over learned rules.

    When the best merchant match is a generic category (no subcategory)
    and a *description* is provided, the function first tries to find a
    more specific match in the description.  If a description match with
    a subcategory exists, it wins over the generic merchant match.  This
    allows product-specific rules to categorize enriched transactions
    from multi-product retailers like Amazon and Target, where the
    merchant is normalized to the retailer name and the product lives
    in the description.

    If no rule matches the merchant at all and a *description* is
    provided, the same matching logic is applied against the description
    as a final fallback.

    Args:
        merchant: The merchant name to match against.
        rules: Sorted list of ``MerchantRule`` objects (user first,
            then learned).
        description: Optional description string to try matching
            against if no rule matches the merchant.

    Returns:
        The best-matching ``MerchantRule``, or ``None`` if no rule
        matches.
    """
    merchant_upper = merchant.upper()
    best: MerchantRule | None = None
    for rule in rules:
        if rule.pattern.upper() in merchant_upper and (
            best is None or len(rule.pattern) > len(best.pattern)
        ):
            best = rule

    # If the merchant match is generic and we have a description,
    # try to find a more specific match in the description.
    if best is not None and _is_generic_category(best) and description:
        desc_match = _match_against_text(description, rules)
        if desc_match is not None and not _is_generic_category(desc_match):
            return desc_match

    if best is not None:
        return best

    # No merchant match at all: try matching against description.
    if description:
        return _match_against_text(description, rules)
    return None


def _match_against_text(text: str, rules: list[MerchantRule]) -> MerchantRule | None:
    """Find the best matching rule against arbitrary text.

    Same longest-match-wins strategy as merchant matching.

    Args:
        text: The text to match against (e.g. description).
        rules: Sorted list of ``MerchantRule`` objects.

    Returns:
        The best-matching ``MerchantRule``, or ``None``.
    """
    text_upper = text.upper()
    best: MerchantRule | None = None
    for rule in rules:
        if rule.pattern.upper() in text_upper and (
            best is None or len(rule.pattern) > len(best.pattern)
        ):
            best = rule
    return best


# ---------------------------------------------------------------------------
# Categorize stage
# ---------------------------------------------------------------------------


def categorize(
    transactions: list[Transaction],
    rules: list[MerchantRule],
    categories: list[dict],
    llm_adapter: LLMAdapter | None = None,
) -> StageResult:
    """Categorize transactions using AI as the primary engine.

    When an LLM adapter is provided, ALL uncategorized transactions are
    sent to the AI for categorization.  Rules are used only as a fallback
    when no LLM is available (--no-llm mode).

    Args:
        transactions: List of transactions to categorize.
        rules: Merchant rules (used only as fallback when no LLM).
        categories: Category taxonomy for LLM context.
        llm_adapter: LLM adapter (primary categorizer).  Pass ``None``
            to fall back to rule-based categorization.

    Returns:
        A ``StageResult`` containing all transactions with categories.
    """
    warnings: list[str] = []
    errors: list[str] = []

    # Collect uncategorized transactions
    uncategorized: list[Transaction] = [
        txn for txn in transactions if txn.category == "Uncategorized"
    ]

    if uncategorized and llm_adapter is not None:
        # PRIMARY PATH: AI categorization for all uncategorized
        batch = [
            {
                "id": txn.transaction_id,
                "merchant": txn.merchant,
                "description": txn.description,
                "amount": str(txn.amount),
                "date": txn.date.isoformat(),
                "source": txn.source or "",
            }
            for txn in uncategorized
        ]

        try:
            suggestions = llm_adapter.categorize_batch(batch, categories)
        except Exception as exc:
            warnings.append(f"LLM categorization failed: {exc}")
            suggestions = []

        if suggestions:
            # Build lookup by transaction ID
            suggestion_by_id: dict[str, dict] = {}
            suggestion_by_merchant: dict[str, dict] = {}
            for s in suggestions:
                if s.get("id"):
                    suggestion_by_id[s["id"]] = s
                if s.get("merchant"):
                    suggestion_by_merchant[s["merchant"].upper()] = s

            applied = 0
            rejected_cats = 0
            dropped_subcats = 0
            for txn in uncategorized:
                # Try ID match first (reliable), then merchant fallback
                suggestion = suggestion_by_id.get(txn.transaction_id)
                if not suggestion:
                    suggestion = suggestion_by_merchant.get(txn.merchant.upper())

                if suggestion:
                    cat = suggestion.get("category", "")
                    subcat = suggestion.get("subcategory", "") or ""
                    if not cat:
                        continue
                    # Keep LLM output inside the taxonomy: an invented
                    # category stays Uncategorized; an invented subcategory
                    # is dropped (surfacing in the missing-subcategory count).
                    if not validate_category_choice(cat, "", categories)[0]:
                        rejected_cats += 1
                        continue
                    if subcat and not validate_category_choice(cat, subcat, categories)[0]:
                        dropped_subcats += 1
                        subcat = ""
                    txn.category = cat
                    txn.subcategory = subcat
                    applied += 1

            if rejected_cats:
                warnings.append(
                    f"AI categorization: {rejected_cats} suggestion(s) used a category "
                    f"not in categories.toml (left Uncategorized)"
                )
            if dropped_subcats:
                warnings.append(
                    f"AI categorization: dropped {dropped_subcats} subcategory suggestion(s) "
                    f"not in categories.toml"
                )

            still_uncat = len(uncategorized) - applied
            if still_uncat > 0:
                warnings.append(
                    f"AI categorization: {still_uncat} transaction(s) not matched in response"
                )

    elif uncategorized and llm_adapter is None:
        # FALLBACK: Rule-based categorization when no LLM
        truly_uncategorized = 0
        for txn in uncategorized:
            rule = match_rules(txn.merchant, rules, description=txn.description)
            if rule is not None:
                txn.category = rule.category
                txn.subcategory = rule.subcategory
                txn.is_recurring = rule.recurring
            else:
                truly_uncategorized += 1

        if truly_uncategorized > 0:
            warnings.append(
                f"No LLM available: {truly_uncategorized} transaction(s) "
                f"remain uncategorized (run without --no-llm)"
            )

    return StageResult(transactions=transactions, warnings=warnings, errors=errors)


# ---------------------------------------------------------------------------
# Learn workflow
# ---------------------------------------------------------------------------


def learn(
    original_path: Path,
    corrected_path: Path,
    rules: list[MerchantRule],
    categories: list[dict] | None = None,
) -> LearnResult:
    """Compare original and corrected CSVs, extract new/updated rules.

    Reads both CSV files, indexes transactions by ``transaction_id``, and
    for every transaction where the category or subcategory differs between
    the two files:

    - If a **user rule** already matches the merchant, skip (never
      overwrite user rules).
    - If a **learned rule** already exists for the exact merchant pattern,
      update it with the corrected category.
    - Otherwise, add a new learned rule.

    The ``merchant`` field value from the corrected CSV is used verbatim
    as the rule pattern -- no additional normalization is applied.  Parsers
    are responsible for producing stable, matchable merchant strings.

    Args:
        original_path: Path to the pipeline's original output CSV.
        corrected_path: Path to the user-corrected CSV.
        rules: The current rule list (user + learned), as returned by
            ``config.load_rules()``.
        categories: Optional taxonomy.  When given, corrections whose
            category/subcategory is not in it are rejected (reported in
            ``LearnResult.invalid``) instead of becoming rules -- a typo'd
            or ad-hoc name in a corrected sheet would otherwise fork a
            category into near-duplicate buckets.

    Returns:
        A ``LearnResult`` with counts of added, updated, and skipped
        rules, rejected corrections, plus the complete updated rule list.
    """
    original_txns = _read_csv_indexed(original_path)
    corrected_txns = _read_csv_indexed(corrected_path)

    added = 0
    updated = 0
    skipped = 0
    invalid: list[str] = []

    # Build mutable copies of rule lookups for efficient access.
    # User rules: keyed by pattern.upper() for matching checks.
    user_patterns: set[str] = set()
    for r in rules:
        if r.source == "user":
            user_patterns.add(r.pattern.upper())

    # Learned rules: keyed by pattern (exact, case-preserved) for
    # update-in-place.  We work on the actual list elements.
    learned_by_pattern: dict[str, MerchantRule] = {}
    for r in rules:
        if r.source == "learned":
            learned_by_pattern[r.pattern] = r

    for txn_id, corrected in corrected_txns.items():
        original = original_txns.get(txn_id)
        if original is None:
            # Transaction only in corrected file -- skip.
            continue

        orig_cat = original.get("category", "")
        orig_sub = original.get("subcategory", "")
        corr_cat = corrected.get("category", "")
        corr_sub = corrected.get("subcategory", "")

        if orig_cat == corr_cat and orig_sub == corr_sub:
            # No change.
            continue

        merchant = corrected.get("merchant", "")
        if not merchant:
            continue

        if categories is not None:
            ok, message = validate_category_choice(corr_cat, corr_sub, categories)
            if not ok or not corr_cat:
                invalid.append(f"{merchant!r}: {message or 'empty category'}")
                continue

        # Check if a user rule covers this merchant.
        if _has_user_rule_match(merchant, rules):
            skipped += 1
            continue

        # Check if a learned rule exists for this exact merchant pattern.
        if merchant in learned_by_pattern:
            existing = learned_by_pattern[merchant]
            existing.category = corr_cat
            existing.subcategory = corr_sub
            updated += 1
        else:
            new_rule = MerchantRule(
                pattern=merchant,
                category=corr_cat,
                subcategory=corr_sub,
                source="learned",
            )
            rules.append(new_rule)
            learned_by_pattern[merchant] = new_rule
            added += 1

    return LearnResult(
        added=added,
        updated=updated,
        skipped=skipped,
        rules=rules,
        invalid=invalid,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _has_user_rule_match(merchant: str, rules: list[MerchantRule]) -> bool:
    """Check if any user rule matches (substring, case-insensitive) the merchant."""
    merchant_upper = merchant.upper()
    return any(rule.source == "user" and rule.pattern.upper() in merchant_upper for rule in rules)


def _read_csv_indexed(path: Path) -> dict[str, dict[str, str]]:
    """Read a CSV file and return rows indexed by transaction_id.

    Args:
        path: Path to the CSV file.

    Returns:
        A dict mapping ``transaction_id`` to a dict of column values.

    Raises:
        FileNotFoundError: If the file does not exist.
        KeyError: If the CSV does not contain a ``transaction_id`` column.
    """
    result: dict[str, dict[str, str]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            txn_id = row["transaction_id"]
            result[txn_id] = dict(row)
    return result
