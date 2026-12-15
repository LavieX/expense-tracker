"""Tests for the Plaid bank feed (fake Plaid server; no network)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from expense_tracker import db, ingest, plaid
from expense_tracker.config import load_config, load_exclude_patterns, load_rules

FIXTURES = Path(__file__).parent / "fixtures"
CHASE = "Chase Credit Card"


def _txn(tid: str, day: str, name: str, amount: float, **extra) -> dict:
    """A Plaid transaction (Plaid sign: positive = money out)."""
    return {
        "transaction_id": tid,
        "account_id": extra.pop("account_id", "acc1"),
        "date": extra.pop("date", day),
        "authorized_date": day,
        "name": name,
        "merchant_name": extra.pop("merchant_name", None),
        "amount": amount,
        "pending": extra.pop("pending", False),
        "pending_transaction_id": extra.pop("pending_transaction_id", None),
        "personal_finance_category": {"detailed": extra.pop("pfc", "GENERAL_MERCHANDISE")},
    }


class FakePlaid:
    """Scripted Plaid: each /transactions/sync call pops the next script entry."""

    def __init__(self) -> None:
        self.syncs: list[dict | str] = []
        self.calls: list[tuple[str, dict]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        path = request.url.path
        self.calls.append((path, body))
        assert body["client_id"] == "cid" and body["secret"] == "sec"
        if path == "/link/token/create":
            return httpx.Response(200, json={"link_token": "link-sandbox-1"})
        if path == "/item/public_token/exchange":
            return httpx.Response(200, json={"access_token": "access-1", "item_id": "item-1"})
        if path == "/accounts/get":
            return httpx.Response(
                200,
                json={
                    "item": {"institution_id": "ins_3"},
                    "accounts": [
                        {
                            "account_id": "acc1",
                            "name": "Sapphire",
                            "mask": "1234",
                            "type": "credit",
                            "subtype": "credit card",
                        },
                        {
                            "account_id": "acc2",
                            "name": "Freedom",
                            "mask": "9999",
                            "type": "credit",
                            "subtype": "credit card",
                        },
                    ],
                },
            )
        if path == "/institutions/get_by_id":
            return httpx.Response(200, json={"institution": {"name": "Chase"}})
        if path == "/transactions/sync":
            step = self.syncs.pop(0)
            if step == "mutation":
                return httpx.Response(
                    400,
                    json={
                        "error_code": "TRANSACTIONS_SYNC_MUTATION_DURING_PAGINATION",
                        "error_message": "retry",
                    },
                )
            if step == "login":
                return httpx.Response(
                    400, json={"error_code": "ITEM_LOGIN_REQUIRED", "error_message": "re-auth"}
                )
            return httpx.Response(200, json=step)
        if path == "/item/remove":
            return httpx.Response(200, json={})
        return httpx.Response(404, json={"error_code": "NOT_FOUND", "error_message": path})


def _page(added=(), modified=(), removed=(), cursor="c", has_more=False) -> dict:
    return {
        "added": list(added),
        "modified": list(modified),
        "removed": [{"transaction_id": t} for t in removed],
        "next_cursor": cursor,
        "has_more": has_more,
    }


@pytest.fixture()
def env(tmp_project_dir: Path):
    config = load_config(tmp_project_dir)
    conn = db.connect(tmp_project_dir / "data" / "budget.db")
    account = next(a for a in config.accounts if a.name == CHASE)
    content = (FIXTURES / "chase_valid.csv").read_bytes()  # Jan 15-20, 2026
    ingest.commit_upload(conn, account, "jan.csv", content, [], [], "lavie")
    fake = FakePlaid()
    client = plaid.PlaidClient("cid", "sec", "sandbox", transport=httpx.MockTransport(fake.handler))
    assert plaid.add_item(conn, client, "public-1", "lavie") == "Chase"
    plaid.map_account(conn, "acc1", CHASE, "lavie")  # acc2 stays unmapped
    rules = load_rules(tmp_project_dir)
    excl = load_exclude_patterns(tmp_project_dir)

    def run_apply():
        return plaid.apply(conn, config.accounts, [], rules, excl, "lavie")

    return conn, client, fake, config, account, run_apply


def _bank(conn, bank_id):
    return conn.execute("SELECT * FROM bank_transactions WHERE id = ?", (bank_id,)).fetchone()


def test_full_lifecycle(env) -> None:
    conn, client, fake, config, _account, run_apply = env
    start = conn.execute(
        "SELECT start_date FROM plaid_accounts WHERE account_id = 'acc1'"
    ).fetchone()[0]
    assert start == "2026-01-20"
    before = conn.execute("SELECT COUNT(*) FROM bank_transactions").fetchone()[0]

    fake.syncs = [
        _page(
            added=[
                # Same as the CSV's KING SOOPERS row, different text, posted a day later.
                _txn(
                    "p_match", "2026-01-16", "KING SOOPERS 0123 BOULDER", 87.32, date="2026-01-17"
                ),
                _txn("p_hist", "2026-01-10", "OLD THING", 9.99),
            ],
            cursor="c1",
            has_more=True,
        ),
        _page(
            added=[
                _txn("p_pend", "2026-01-22", "STARBUCKS STORE 4567", 5.00, pending=True),
                _txn(
                    "p_pay",
                    "2026-01-23",
                    "Payment Thank You",
                    -500.0,
                    pfc="LOAN_PAYMENTS_CREDIT_CARD_PAYMENT",
                ),
                _txn("p_new", "2026-01-24", "CHIPOTLE 1234", 15.00),
                _txn("p_other", "2026-01-24", "UNMAPPED", 1.00, account_id="acc2"),
            ],
            cursor="c2",
        ),
    ]
    item = conn.execute("SELECT item_id FROM plaid_items").fetchone()[0]
    got = plaid.fetch_item(conn, client, item)
    assert (got.added, got.error) == (6, "")
    assert conn.execute("SELECT cursor FROM plaid_items").fetchone()[0] == "c2"

    # Not live yet: dry-run plan only, nothing written.
    kinds = {a.plaid_id: a.kind for a in plaid.plan(conn, config.accounts, [], live_only=False)}
    assert kinds == {
        "p_match": "match",
        "p_hist": "history",
        "p_pend": "new",
        "p_pay": "excluded",
        "p_new": "new",
    }
    assert run_apply().counts == {}
    assert conn.execute("SELECT COUNT(*) FROM bank_transactions").fetchone()[0] == before

    conn.execute("UPDATE plaid_items SET live = 1")
    conn.commit()
    result = run_apply()
    assert result.counts == {"match": 1, "history": 1, "new": 2, "excluded": 1}
    assert conn.execute("SELECT COUNT(*) FROM bank_transactions").fetchone()[0] == before + 3
    cats = dict(
        conn.execute(
            "SELECT li.merchant, li.category || ':' || li.subcategory FROM line_items li "
            "JOIN plaid_links k ON k.bank_txn_id = li.bank_txn_id AND k.kind = 'created'"
        ).fetchall()
    )
    assert cats == {
        "STARBUCKS STORE 4567": "Food & Dining:Coffee",
        "CHIPOTLE 1234": "Food & Dining:Fast Food",
    }
    pay = conn.execute(
        "SELECT status FROM bank_transactions WHERE merchant = 'Payment Thank You'"
    ).fetchone()
    assert pay["status"] == "excluded"
    assert run_apply().counts == {"history": 1}  # idempotent

    # The pending coffee posts with a tip (and Plaid retries after a mutation).
    fake.syncs = [
        "mutation",
        _page(
            added=[
                _txn(
                    "p_post",
                    "2026-01-22",
                    "STARBUCKS STORE 4567",
                    6.25,
                    date="2026-01-23",
                    pending_transaction_id="p_pend",
                )
            ],
            removed=["p_pend"],
            cursor="c3",
        ),
    ]
    assert plaid.fetch_item(conn, client, item).error == ""
    result = run_apply()
    assert result.counts.get("posted") == 1 and "remove" not in result.counts
    coffee = conn.execute(
        "SELECT b.amount_cents, li.amount_cents FROM bank_transactions b "
        "JOIN line_items li ON li.bank_txn_id = b.id WHERE b.merchant LIKE 'STARBUCKS%' "
        "AND b.txn_date = '2026-01-22'"
    ).fetchall()
    assert [tuple(r) for r in coffee] == [(-625, -625)]

    # Plaid drops a transaction it created -> it leaves the books.
    fake.syncs = [_page(removed=["p_new"], cursor="c4")]
    plaid.fetch_item(conn, client, item)
    assert run_apply().counts.get("remove") == 1
    assert (
        conn.execute(
            "SELECT COUNT(*) FROM bank_transactions WHERE merchant = 'CHIPOTLE 1234'"
        ).fetchone()[0]
        == 0
    )

    # Login expired: stored on the item, not raised.
    fake.syncs = ["login"]
    assert "ITEM_LOGIN_REQUIRED" in plaid.fetch_item(conn, client, item).error
    assert "ITEM_LOGIN_REQUIRED" in conn.execute("SELECT last_error FROM plaid_items").fetchone()[0]


def test_csv_upload_adopts_plaid_rows(env) -> None:
    conn, client, fake, _config, account, run_apply = env
    conn.execute("UPDATE plaid_items SET live = 1")
    conn.commit()
    fake.syncs = [_page(added=[_txn("p_new", "2026-01-24", "CHIPOTLE 1234", 15.00)])]
    plaid.fetch_item(conn, client, "item-1")
    run_apply()
    before = conn.execute("SELECT COUNT(*) FROM bank_transactions").fetchone()[0]

    csv = (
        b"Transaction Date,Post Date,Description,Category,Type,Amount,Memo\n"
        b"01/24/2026,01/25/2026,CHIPOTLE MEXICAN GRIL,Food & Drink,Sale,-15.00,\n"
        b"01/25/2026,01/26/2026,KING SOOPERS #123,Groceries,Sale,-40.00,\n"
    )
    preview, _, new_indexes = ingest.build_preview(conn, account, "feb.csv", csv, [], [])
    assert preview.count("existing") == 1 and len(new_indexes) == 1
    ingest.commit_upload(conn, account, "feb.csv", csv, [], [], "lavie")
    assert conn.execute("SELECT COUNT(*) FROM bank_transactions").fetchone()[0] == before + 1
    row = conn.execute(
        "SELECT b.merchant, k.kind FROM bank_transactions b "
        "JOIN plaid_links k ON k.bank_txn_id = b.id"
    ).fetchone()
    assert tuple(row) == ("CHIPOTLE MEXICAN GRIL", "matched")

    # Re-uploading changes nothing, and the next Plaid apply doesn't re-add it.
    _, _, again = ingest.build_preview(conn, account, "feb.csv", csv, [], [])
    assert again == set()
    assert "new" not in run_apply().counts


def test_month_sync_adopts_plaid_rows(env) -> None:
    """``expense db sync`` attaches enrichment splits to a Plaid-created row."""
    from expense_tracker.sync import apply_payload

    conn, client, fake, _config, account, run_apply = env
    conn.execute("UPDATE plaid_items SET live = 1")
    conn.commit()
    fake.syncs = [_page(added=[_txn("p_amz", "2026-01-24", "AMAZON MKTPL*AB12", 30.00)])]
    plaid.fetch_item(conn, client, "item-1")
    run_apply()
    before = conn.execute("SELECT COUNT(*) FROM bank_transactions").fetchone()[0]

    bank = {
        "identity_key": "csvkey0000000001",
        "occurrence": 1,
        "legacy_id": "legacy-amz-1",
        "txn_date": "2026-01-23",
        "merchant": "AMAZON MKTPL*AB12CD",
        "description": "",
        "amount_cents": -3000,
        "institution": account.institution,
        "account": account.name,
    }
    items = [
        {
            "seq": 1,
            "merchant": "Amazon",
            "description": "Socks",
            "amount_cents": -1000,
            "category": "Shopping",
            "subcategory": "Clothing",
        },
        {
            "seq": 2,
            "merchant": "Amazon",
            "description": "Pans",
            "amount_cents": -2000,
            "category": "Shopping",
            "subcategory": "Home",
        },
    ]
    payload = {"month": "2026-01", "groups": [{"bank": bank, "items": items}]}
    result = apply_payload(conn, payload, "lavie")
    assert (result.created, result.updated, result.adopted) == (0, 1, 1)
    assert conn.execute("SELECT COUNT(*) FROM bank_transactions").fetchone()[0] == before
    bank_id = db.bank_txn_id_for(conn, "csvkey0000000001", 1)
    assert bank_id is not None
    descs = [
        r[0]
        for r in conn.execute(
            "SELECT description FROM line_items WHERE bank_txn_id = ? ORDER BY seq", (bank_id,)
        )
    ]
    assert descs == ["Socks", "Pans"]
    # Re-running the sync finds it by identity now; Plaid doesn't re-add it.
    again = apply_payload(conn, payload, "lavie")
    assert (again.created, again.adopted) == (0, 0)
    assert "new" not in run_apply().counts


def test_link_token_and_disconnect(env) -> None:
    conn, client, fake, *_ = env
    assert client.link_token("lavie") == "link-sandbox-1"
    body = fake.calls[-1][1]
    assert body["products"] == ["transactions"] and body["user"] == {"client_user_id": "lavie"}
    client.link_token("lavie", access_token="access-1")
    assert "products" not in fake.calls[-1][1]
    plaid.remove_item(conn, client, "item-1", "lavie")
    assert conn.execute("SELECT COUNT(*) FROM plaid_accounts").fetchone()[0] == 0
    with pytest.raises(ValueError):
        plaid.PlaidClient("a", "b", "development")


def test_connections_web_flow(tmp_project_dir: Path) -> None:
    from fastapi.testclient import TestClient

    from expense_tracker.web.app import Settings, create_app
    from expense_tracker.web.auth import create_user

    fake = FakePlaid()
    base = {
        "root": tmp_project_dir,
        "db_path": tmp_project_dir / "data" / "budget.db",
        "secret": "s",
        "plaid_sync_hours": 0,
    }
    conn = db.connect(base["db_path"])
    create_user(conn, "lavie", "Lavie", "correct horse")

    plain = TestClient(create_app(Settings(**base)))
    plain.post("/login", data={"username": "lavie", "password": "correct horse"})
    assert "isn't configured" in plain.get("/connections").text

    settings = Settings(
        **base,
        plaid_client_id="cid",
        plaid_secret="sec",
        plaid_env="sandbox",
        extra={"plaid_transport": httpx.MockTransport(fake.handler)},
    )
    client = TestClient(create_app(settings))
    client.post("/login", data={"username": "lavie", "password": "correct horse"})
    assert client.post("/connections/link-token").json() == {"link_token": "link-sandbox-1"}
    page = client.post("/connections/exchange", data={"public_token": "public-1"})
    assert "Connected Chase" in page.text and "Sapphire" in page.text

    client.post("/connections/accounts/acc1/map", data={"app_account": CHASE})
    today = date.today().isoformat()  # empty books -> rows may start today
    assert (
        client.post("/connections/accounts/acc1/map", data={"app_account": "Nope"}).status_code
        == 400
    )
    fake.syncs = [_page(added=[_txn("p1", today, "CHIPOTLE 9", 11.0, pending=True)])]
    page = client.post("/connections/sync")
    assert "Nothing new to add" in page.text and "1 new" in page.text  # preview only
    assert conn.execute("SELECT COUNT(*) FROM bank_transactions").fetchone()[0] == 0

    fake.syncs = [_page()]
    page = client.post("/connections/item-1/live", data={"live": "1"})
    assert "Applied: 1 new" in page.text
    txns = client.get(f"/transactions?month={today[:7]}").text
    assert "CHIPOTLE 9" in txns and ">pending<" in txns

    page = client.post("/connections/item-1/remove")
    assert "Disconnected" in page.text
    assert conn.execute("SELECT COUNT(*) FROM bank_transactions").fetchone()[0] == 1


def test_new_row_inherits_recurring_despite_spacing(env) -> None:
    """The CSV spaced the mortgage's name differently; Plaid's row still recurs."""
    conn, client, fake, _config, account, run_apply = env
    with conn:
        bank_id = conn.execute(
            "SELECT id FROM bank_transactions WHERE merchant = 'STARBUCKS STORE 4567'"
        ).fetchone()
        assert bank_id, "fixture changed"
        conn.execute(
            "UPDATE bank_transactions SET merchant = 'STARBUCKS  STORE  4567' WHERE id = ?",
            (bank_id[0],),
        )
        conn.execute("UPDATE line_items SET is_recurring = 1 WHERE bank_txn_id = ?", (bank_id[0],))
        conn.execute("UPDATE plaid_items SET live = 1")
    fake.syncs = [
        _page(
            added=[
                _txn("p_sb", "2026-01-25", "Starbucks Store 4567", 7.77),
                _txn("p_new", "2026-01-25", "CHIPOTLE 1234", 15.00),
            ]
        )
    ]
    item = conn.execute("SELECT item_id FROM plaid_items").fetchone()[0]
    plaid.fetch_item(conn, client, item)
    run_apply()
    flags = dict(
        conn.execute(
            "SELECT b.merchant, li.is_recurring FROM line_items li "
            "JOIN bank_transactions b ON b.id = li.bank_txn_id WHERE b.txn_date = '2026-01-25'"
        ).fetchall()
    )
    assert flags == {"Starbucks Store 4567": 1, "CHIPOTLE 1234": 0}
