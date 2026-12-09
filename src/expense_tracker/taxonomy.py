"""Category taxonomy validation.

The taxonomy (``categories.toml``) is the single source of truth for valid
category/subcategory names.  The LLM is constrained to it by its prompt, but
rules and user corrections are free text -- this module is what keeps them
from drifting into near-duplicate names (``Gas`` vs ``Gas/Fuel``) that
silently split spending across pivot-table buckets.

Depends only on ``models.py`` so the categorizer, config, and CLI layers
can all use it without breaking the dependency rules.
"""

from __future__ import annotations

from expense_tracker.models import MerchantRule

UNCATEGORIZED = "Uncategorized"


def validate_category_choice(
    category: object,
    subcategory: object,
    categories: list[dict],
) -> tuple[bool, str]:
    """Validate a category/subcategory pair against the taxonomy.

    A ``None`` category means "unchanged" (only the subcategory is checked,
    against every category's subcategories).  An empty/``None`` subcategory
    is always valid -- it marks a generic, catch-all assignment.

    Args:
        category: Category name, or ``None`` if not being set.
        subcategory: Subcategory name, or ``None``/``""`` for none.
        categories: Taxonomy as ``{"name", "subcategories"}`` dicts.

    Returns:
        ``(ok, message)``; *message* is empty when *ok* is True.
    """
    cat_map = {c["name"]: list(c.get("subcategories", [])) for c in categories}
    if category is not None and category not in cat_map and category != UNCATEGORIZED:
        valid = ", ".join(sorted(cat_map))
        return False, f"unknown category {category!r}. Valid categories: {valid}"
    if subcategory in (None, ""):
        return True, ""
    if category is not None and category in cat_map:
        subs = cat_map[category]
        if subcategory not in subs:
            valid = ", ".join(subs) if subs else "(none)"
            return False, f"{subcategory!r} is not a subcategory of {category!r}. Valid: {valid}"
        return True, ""
    valid_subs = sorted({s for subs in cat_map.values() for s in subs})
    if subcategory not in valid_subs:
        return False, f"unknown subcategory {subcategory!r}"
    return True, ""


def find_invalid_rules(rules: list[MerchantRule], categories: list[dict]) -> list[str]:
    """Return a message for every *effective* rule that violates the taxonomy.

    A learned rule whose exact pattern is also a user rule is shadowed (the
    user rule always wins the longest-match tie), so it is not reported --
    that is the supported way to override a stale learned rule without
    hand-editing ``[learned_rules]``.

    Args:
        rules: Rules as returned by ``config.load_rules()``.
        categories: Taxonomy as ``{"name", "subcategories"}`` dicts.

    Returns:
        Human-readable problems, one per invalid rule, in rule order.
    """
    user_patterns = {r.pattern.upper() for r in rules if r.source == "user"}
    problems: list[str] = []
    for rule in rules:
        if rule.source != "user" and rule.pattern.upper() in user_patterns:
            continue
        # A rule always names its category; never treat it as "unchanged".
        ok, message = validate_category_choice(rule.category, rule.subcategory, categories)
        if not rule.category:
            ok, message = False, "empty category"
        if not ok:
            problems.append(f"[{rule.source}_rules] {rule.pattern!r}: {message}")
    return problems
