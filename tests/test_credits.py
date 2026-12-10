"""Tests for returns and reimbursements (credit links)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from expense_tracker import credits, db, enrich_app, ingest
from expense_tracker.config import load_config
from expense_tracker.web import queries
from expense_tracker.web.app import Settings, create_app
from expense_tracker.web.auth import create_user

HEADER = b"Transaction Date,Post Date,Description,Category,Type,Amount,Memo\n"


def _rows(*lines: str) -> bytes:
    return HEADER + "".join(line + "\n" for line in lines).encode()


@pytest.fixture
def env(tmp_project_dir: Path):
    conn = db.connect(tmp_project_dir / "data" / "budget.db")
    account = next(a for a in load_config(tmp_project_dir).accounts if a.parser == "chase")
    return conn, account, tmp_project_dir


def _bank_id(conn, merchant: str) -> int:
    return conn.execute(
        "SELECT id FROM bank_transactions WHERE merchant = ?", (merchant,)
    ).fetchone()[0]


def _spent(conn, month: str, category: str) -> int:
    return queries.budget_status(conn, month, [category])[category].spent


def test_amazon_refund_links_to_the_returned_item(env) -> None:
    conn, account, _ = env
    csv = _rows(
        "11/02/2026,11/03/2026,AMAZON MKTPL*AB12CD,Shopping,Sale,-30.00,",
        "11/20/2026,11/21/2026,AMAZON MKTPL*REFUND1,Shopping,Return,20.00,",
        "11/21/2026,11/22/2026,TARGET 00012345,Shopping,Return,20.00,",
    )
    ingest.commit_upload(conn, account, "nov.csv", csv, [], [], "lavie")
    purchase = _bank_id(conn, "AMAZON MKTPL*AB12CD")
    key, occ = conn.execute(
        "SELECT identity_key, occurrence FROM bank_transactions WHERE id = ?", (purchase,)
    ).fetchone()
    enrich_app.apply_enrichment(
        conn,
        [
            {
                "identity_key": key,
                "occurrence": occ,
                "retailer": "Amazon",
                "items": [
                    {"description": "Socks", "amount_cents": -1000},
                    {"description": "Pan set", "amount_cents": -2000},
                ],
            }
        ],
        [],
        [],
        "lavie",
    )
    with conn:
        conn.execute(
            "UPDATE line_items SET category = 'Home & Garden', subcategory = 'Kitchen' "
            "WHERE description = 'Pan set'"
        )
    pan = conn.execute("SELECT id FROM line_items WHERE description = 'Pan set'").fetchone()[0]

    # Only the Amazon refund matches (the Target one has no Target purchase).
    assert credits.match_returns(conn, "lavie") == 1
    refund = _bank_id(conn, "AMAZON MKTPL*REFUND1")
    link = conn.execute("SELECT * FROM credit_links").fetchone()
    assert (link["credit_bank_id"], link["expense_item_id"], link["kind"]) == (
        refund,
        pan,
        "return",
    )
    cat = conn.execute(
        "SELECT category, subcategory FROM line_items WHERE bank_txn_id = ?", (refund,)
    ).fetchone()
    assert tuple(cat) == ("Home & Garden", "Kitchen")
    assert _spent(conn, "2026-11", "Home & Garden") == 0  # bought and returned
    assert credits.match_returns(conn, "lavie") == 0  # idempotent

    row = queries.line_item_row(conn, pan)
    assert row["paid_back"] == f"{refund}|return|2026-11-20|2000"
    refund_item = conn.execute(
        "SELECT id FROM line_items WHERE bank_txn_id = ?", (refund,)
    ).fetchone()[0]
    assert queries.line_item_row(conn, refund_item)["pays_back"] == "return|2026-11-02|Pan set"


def test_refund_left_alone_when_ambiguous_or_hand_categorized(env) -> None:
    conn, account, _ = env
    csv = _rows(
        "11/02/2026,11/03/2026,AMAZON MKTPL*A1,Shopping,Sale,-10.20,",
        "11/03/2026,11/04/2026,AMAZON MKTPL*A2,Shopping,Sale,-9.90,",
        "11/20/2026,11/21/2026,AMAZON MKTPL*R1,Shopping,Return,10.00,",
        "11/22/2026,11/23/2026,AMAZON MKTPL*R2,Shopping,Return,9.90,",
    )
    ingest.commit_upload(conn, account, "nov.csv", csv, [], [], "lavie")
    with conn:
        conn.execute(
            "UPDATE line_items SET categorized_by = 'user' WHERE bank_txn_id = ?",
            (_bank_id(conn, "AMAZON MKTPL*R2"),),
        )
    # R1 is close to two purchases (no exact match): skipped. R2 was set by hand.
    assert credits.match_returns(conn) == 0


def test_reimbursable_check_and_rejected_deposit(env) -> None:
    conn, account, _ = env
    csv = _rows(
        "12/02/2026,12/02/2026,CHECK # 3039,Misc,Sale,-3750.00,",
        "12/09/2026,12/09/2026,MOBILE CHECK DEPOSIT,Misc,Payment,3750.00,",
    )
    ingest.commit_upload(conn, account, "dec.csv", csv, [], ["MOBILE CHECK DEPOSIT"], "lavie")
    check_bank = _bank_id(conn, "CHECK # 3039")
    deposit = _bank_id(conn, "MOBILE CHECK DEPOSIT")
    assert (
        conn.execute("SELECT status FROM bank_transactions WHERE id = ?", (deposit,)).fetchone()[0]
        == "excluded"
    )
    item = conn.execute(
        "SELECT id, category FROM line_items WHERE bank_txn_id = ?", (check_bank,)
    ).fetchone()
    category = item["category"]
    assert _spent(conn, "2026-12", category) == 375000

    with conn:
        credits.set_reimbursable(conn, item["id"], True, "lavie")
    assert _spent(conn, "2026-12", category) == 0

    # The excluded deposit is offered, and linking it keeps the budget at zero.
    cands = credits.credit_candidates(conn, item["id"])
    assert [c["id"] for c in cands] == [deposit]
    with conn:
        credits.link_credit(conn, deposit, item["id"], "reimbursement", "user", "lavie")
    assert (
        conn.execute("SELECT status FROM bank_transactions WHERE id = ?", (deposit,)).fetchone()[0]
        == "active"
    )
    assert _spent(conn, "2026-12", category) == 0
    with pytest.raises(ValueError):
        credits.link_credit(conn, deposit, item["id"], "reimbursement", "user", "lavie")

    # Without the flag, the deposit nets against the check instead.
    with conn:
        credits.set_reimbursable(conn, item["id"], False, "lavie")
    assert _spent(conn, "2026-12", category) == 0

    with conn:
        assert credits.unlink_credit(conn, deposit, "lavie")
    assert (
        conn.execute("SELECT status FROM bank_transactions WHERE id = ?", (deposit,)).fetchone()[0]
        == "excluded"
    )
    assert not conn.execute(
        "SELECT COUNT(*) FROM line_items WHERE bank_txn_id = ?", (deposit,)
    ).fetchone()[0]
    assert _spent(conn, "2026-12", category) == 375000


def test_web_reimbursable_and_link(tmp_project_dir: Path) -> None:
    settings = Settings(
        root=tmp_project_dir,
        db_path=tmp_project_dir / "data" / "budget.db",
        secret="s",
        llm="none",
        today=date(2026, 12, 15),
    )
    client = TestClient(create_app(settings))
    conn = db.connect(settings.db_path)
    create_user(conn, "lavie", "Lavie", "correct horse")
    account = next(a for a in load_config(tmp_project_dir).accounts if a.parser == "chase")
    csv = _rows(
        "12/02/2026,12/02/2026,CHECK # 3039,Misc,Sale,-3750.00,",
        "12/09/2026,12/09/2026,MOBILE CHECK DEPOSIT,Misc,Payment,3750.00,",
    )
    ingest.commit_upload(conn, account, "dec.csv", csv, [], ["MOBILE CHECK DEPOSIT"], "lavie")
    check = conn.execute(
        "SELECT li.id FROM line_items li JOIN bank_transactions b ON b.id = li.bank_txn_id "
        "WHERE b.merchant = 'CHECK # 3039'"
    ).fetchone()[0]
    deposit = _bank_id(conn, "MOBILE CHECK DEPOSIT")
    client.post("/login", data={"username": "lavie", "password": "correct horse", "next": "/"})

    form = client.get(f"/transactions/{check}/edit").text
    assert "Someone will pay me back" in form and f'<option value="{deposit}">' in form

    row = client.post(f"/transactions/{check}/reimbursable", data={"flag": "1"}).text
    assert "reimbursable</span>" in row
    row = client.post(
        f"/transactions/{check}/link", data={"credit_bank_id": deposit, "kind": "reimbursement"}
    ).text
    assert "Reimbursed: $3,750.00 on 2026-12-09" in row
    assert (
        client.post(
            f"/transactions/{check}/link", data={"credit_bank_id": deposit, "kind": "return"}
        ).status_code
        == 400
    )
    # A linked purchase can't be dropped from spending until it's unlinked.
    assert client.post(f"/transactions/{check}/counted", data={"counted": ""}).status_code == 400
    row = client.post(f"/transactions/{check}/unlink", data={"credit_bank_id": deposit}).text
    assert "Unlinked" in row
    assert "Pays back" not in client.get("/transactions?month=2026-12").text
