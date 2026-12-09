"""Tests for taxonomy validation, plus drift guards on the repo's own TOML files.

The guard tests load the committed ``categories.toml`` and ``rules.toml``
(knowledge-base files, not real financial data) so a rule that names a
category outside the taxonomy fails CI instead of silently splitting
spending across near-duplicate buckets.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from expense_tracker.config import _DEFAULT_CATEGORIES_TOML, load_categories, load_rules
from expense_tracker.models import MerchantRule
from expense_tracker.taxonomy import find_invalid_rules, validate_category_choice

REPO_ROOT = Path(__file__).resolve().parent.parent

CATEGORIES = [
    {"name": "Transportation", "subcategories": ["Gas/Fuel", "Parking"]},
    {"name": "Shopping", "subcategories": ["General"]},
    {"name": "Insurance", "subcategories": []},
]


class TestValidateCategoryChoice:
    def test_valid_pair(self) -> None:
        assert validate_category_choice("Transportation", "Gas/Fuel", CATEGORIES) == (True, "")

    def test_blank_subcategory_is_generic_and_valid(self) -> None:
        assert validate_category_choice("Shopping", "", CATEGORIES)[0]

    def test_unknown_category(self) -> None:
        ok, message = validate_category_choice("Taxes", "", CATEGORIES)
        assert not ok
        assert "unknown category" in message

    def test_subcategory_from_wrong_category(self) -> None:
        ok, message = validate_category_choice("Shopping", "Parking", CATEGORIES)
        assert not ok
        assert "not a subcategory of 'Shopping'" in message

    def test_category_without_subcategories_rejects_any(self) -> None:
        ok, message = validate_category_choice("Insurance", "Life", CATEGORIES)
        assert not ok
        assert "(none)" in message

    def test_none_category_checks_subcategory_globally(self) -> None:
        assert validate_category_choice(None, "Parking", CATEGORIES)[0]
        assert not validate_category_choice(None, "Gas", CATEGORIES)[0]


class TestFindInvalidRules:
    def test_reports_invalid_rules(self) -> None:
        rules = [
            MerchantRule("SHELL", "Transportation", "Gas", source="user"),
            MerchantRule("LOWES", "Shopping", "General", source="user"),
        ]
        problems = find_invalid_rules(rules, CATEGORIES)
        assert len(problems) == 1
        assert "'SHELL'" in problems[0]
        assert problems[0].startswith("[user_rules]")

    def test_learned_rule_shadowed_by_user_rule_is_ignored(self) -> None:
        rules = [
            MerchantRule("SHELL", "Transportation", "Gas/Fuel", source="user"),
            MerchantRule("shell", "Transportation", "Gas", source="learned"),
        ]
        assert find_invalid_rules(rules, CATEGORIES) == []

    def test_unshadowed_learned_rule_is_reported(self) -> None:
        rules = [MerchantRule("CHEVRON", "Transportation", "Gas", source="learned")]
        assert find_invalid_rules(rules, CATEGORIES)[0].startswith("[learned_rules]")

    def test_empty_category_is_reported(self) -> None:
        rules = [MerchantRule("X", "", "", source="user")]
        assert "empty category" in find_invalid_rules(rules, CATEGORIES)[0]


class TestRepoKnowledgeBase:
    def test_every_effective_rule_is_in_the_taxonomy(self) -> None:
        problems = find_invalid_rules(load_rules(REPO_ROOT), load_categories(REPO_ROOT))
        assert problems == [], "\n".join(problems)

    def test_init_template_matches_repo_categories(self) -> None:
        repo = (REPO_ROOT / "categories.toml").read_text()
        assert repo == _DEFAULT_CATEGORIES_TOML
        assert tomllib.loads(_DEFAULT_CATEGORIES_TOML) == tomllib.loads(repo)
