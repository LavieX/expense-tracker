"""Tests for upload ingestion (detection, rules, LLM backfill)."""

from __future__ import annotations

from pathlib import Path

from expense_tracker import db, ingest
from expense_tracker.config import load_config
from expense_tracker.models import MerchantRule

FIXTURES = Path(__file__).parent / "fixtures"


def test_detect_account_picks_matching_parser(tmp_project_dir: Path) -> None:
    config = load_config(tmp_project_dir)
    for fixture, institution in (
        ("chase_valid.csv", "chase"),
        ("capital_one_valid.csv", "capital_one"),
        ("elevations_valid.csv", "elevations"),
    ):
        account = ingest.detect_account(config, fixture, (FIXTURES / fixture).read_bytes())
        assert account is not None and account.institution == institution, fixture
    assert ingest.detect_account(config, "x.csv", b"nope\n1\n") is None


def test_app_rules_win_over_toml_rules() -> None:
    app_rules = [MerchantRule("KING SOOPERS", "Food & Dining", "Groceries", source="app")]
    toml_rules = [MerchantRule("KING", "Shopping", "General")]
    assert ingest.categorize_by_rules("KING SOOPERS #1", "", app_rules, toml_rules) == (
        "Food & Dining",
        "Groceries",
    )
    assert ingest.categorize_by_rules("KING ARTHUR", "", app_rules, toml_rules) == (
        "Shopping",
        "General",
    )
    assert ingest.categorize_by_rules("ZZZ", "", [], []) == ("Uncategorized", "")


def test_commit_excludes_and_llm_backfills(tmp_project_dir: Path) -> None:
    config = load_config(tmp_project_dir)
    account = next(a for a in config.accounts if a.institution == "chase")
    content = (FIXTURES / "chase_valid.csv").read_bytes()
    conn = db.connect(tmp_project_dir / "data" / "budget.db")

    preview, _, _ = ingest.build_preview(conn, account, "c.csv", content, [], ["CHIPOTLE"])
    assert preview.count("excluded") == 1

    import_id, preview = ingest.commit_upload(
        conn, account, "c.csv", content, [], ["CHIPOTLE"], "lavie"
    )
    assert import_id > 0
    excluded = conn.execute(
        "SELECT COUNT(*) FROM bank_transactions WHERE status = 'excluded'"
    ).fetchone()[0]
    assert excluded == 1

    seen: list[list[dict]] = []

    def fake_llm(batch: list[dict], categories: list[dict]) -> list[dict]:
        seen.append(batch)
        return [{"id": row["id"], "category": "Shopping", "subcategory": "Bogus"} for row in batch]

    def valid(category: str, subcategory: str) -> tuple[str, str]:
        return (category, "") if subcategory == "Bogus" else (category, subcategory)

    done = ingest.categorize_pending_with_llm(conn, fake_llm, [], valid)
    assert done == preview.count("new")
    assert seen and all(row["id"].isdigit() for row in seen[0])
    left = conn.execute(
        "SELECT COUNT(*) FROM line_items WHERE category = 'Uncategorized'"
    ).fetchone()[0]
    assert left == 0
    assert ingest.categorize_pending_with_llm(conn, fake_llm, [], valid) == 0
