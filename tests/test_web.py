"""End-to-end tests for the Budget web app (FastAPI TestClient, fixture data only)."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from expense_tracker import db
from expense_tracker.web.app import Settings, create_app, money, parse_dollars
from expense_tracker.web.auth import authenticate, create_user, hash_password, verify_password

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def settings(tmp_project_dir: Path) -> Settings:
    return Settings(
        root=tmp_project_dir,
        db_path=tmp_project_dir / "data" / "budget.db",
        secret="test-secret",
        llm="none",
        today=date(2026, 1, 20),
    )


@pytest.fixture
def client(settings: Settings) -> TestClient:
    app = create_app(settings)
    conn = db.connect(settings.db_path)
    create_user(conn, "lavie", "Lavie", "correct horse")
    conn.close()
    test_client = TestClient(app)
    resp = test_client.post(
        "/login", data={"username": "lavie", "password": "correct horse", "next": "/"}
    )
    assert resp.status_code == 200
    return test_client


def _upload(client: TestClient, name: str = "chase_valid.csv", account: str = "") -> str:
    content = (FIXTURES / name).read_bytes()
    resp = client.post(
        "/imports/upload",
        files={"file": (name, content, "text/csv")},
        data={"account": account},
    )
    assert resp.status_code == 200, resp.text
    match = re.search(r'name="token" value="([^"]+)"', resp.text)
    assert match, resp.text
    return match.group(1)


def test_password_hashing_round_trip() -> None:
    stored = hash_password("s3cret-pass")
    assert verify_password("s3cret-pass", stored)
    assert not verify_password("wrong", stored)
    assert not verify_password("x", "garbage")


def test_create_user_validates_and_authenticates(settings: Settings) -> None:
    conn = db.connect(settings.db_path)
    with pytest.raises(ValueError):
        create_user(conn, "a", "A", "short")
    create_user(conn, " Colleen ", "Colleen", "longenough")
    assert authenticate(conn, "colleen", "longenough") is not None
    assert authenticate(conn, "colleen", "nope") is None
    assert authenticate(conn, "nobody", "longenough") is None


def test_pages_require_login(settings: Settings) -> None:
    client = TestClient(create_app(settings))
    resp = client.get("/", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"].startswith("/login")
    assert client.get("/healthz").json()["ok"] is True


def test_bad_login_shows_error(settings: Settings) -> None:
    client = TestClient(create_app(settings))
    resp = client.post("/login", data={"username": "x", "password": "y"})
    assert "Wrong username or password" in resp.text


def test_upload_preview_commit_and_reupload_is_noop(client: TestClient, settings: Settings) -> None:
    token = _upload(client)
    resp = client.post("/imports/commit", data={"token": token})
    assert resp.status_code == 200
    assert "Imported chase_valid.csv" in resp.text

    conn = db.connect(settings.db_path)
    first = conn.execute("SELECT COUNT(*) FROM bank_transactions").fetchone()[0]
    assert first > 0

    token = _upload(client)
    client.post("/imports/commit", data={"token": token})
    assert conn.execute("SELECT COUNT(*) FROM bank_transactions").fetchone()[0] == first
    last = conn.execute("SELECT n_new, n_existing FROM imports ORDER BY id DESC").fetchone()
    assert tuple(last) == (0, first)


def test_upload_rejects_unknown_format(client: TestClient) -> None:
    resp = client.post(
        "/imports/upload",
        files={"file": ("junk.csv", b"a,b,c\n1,2,3\n", "text/csv")},
    )
    assert "Couldn" in resp.text


def test_undo_import_removes_rows(client: TestClient, settings: Settings) -> None:
    client.post("/imports/commit", data={"token": _upload(client)})
    conn = db.connect(settings.db_path)
    import_id = conn.execute("SELECT MAX(id) FROM imports").fetchone()[0]
    resp = client.post(f"/imports/{import_id}/undo")
    assert "Undid import" in resp.text
    assert conn.execute("SELECT COUNT(*) FROM bank_transactions").fetchone()[0] == 0


def test_recategorize_with_merchant_rule(client: TestClient, settings: Settings) -> None:
    client.post("/imports/commit", data={"token": _upload(client)})
    conn = db.connect(settings.db_path)
    item = conn.execute("SELECT id FROM line_items ORDER BY id LIMIT 1").fetchone()[0]
    resp = client.post(
        f"/transactions/{item}/category",
        data={"choice": "Food & Dining|Restaurant", "apply_all": "1"},
    )
    assert resp.status_code == 200
    assert 'id="item-' in resp.text
    row = conn.execute(
        "SELECT category, subcategory, categorized_by FROM line_items WHERE id = ?", (item,)
    ).fetchone()
    assert tuple(row) == ("Food & Dining", "Restaurant", "user")
    assert conn.execute("SELECT COUNT(*) FROM app_rules").fetchone()[0] == 1

    edit = client.get(f"/transactions/{item}/edit")
    assert 'name="category"' in edit.text and 'name="subcategory"' in edit.text
    assert "<select" not in client.get(f"/transactions/{item}/row").text

    bad = client.post(f"/transactions/{item}/category", data={"choice": "Nope|Nada"})
    assert bad.status_code == 400


def test_edit_panel_sets_category_and_subcategory(client: TestClient, settings: Settings) -> None:
    client.post("/imports/commit", data={"token": _upload(client)})
    conn = db.connect(settings.db_path)
    item = conn.execute("SELECT id FROM line_items ORDER BY id LIMIT 1").fetchone()[0]

    edit = client.get(f"/transactions/{item}/edit").text
    assert 'class="edit-panel"' in edit and f'<tbody id="item-{item}"' in edit
    # The page carries the taxonomy for the dependent subcategory list.
    assert 'id="taxonomy"' in client.get("/transactions").text

    resp = client.post(
        f"/transactions/{item}/category",
        data={"category": "Food & Dining", "subcategory": "Groceries"},
    )
    assert resp.status_code == 200 and "edit-panel" not in resp.text
    row = conn.execute(
        "SELECT category, subcategory FROM line_items WHERE id = ?", (item,)
    ).fetchone()
    assert tuple(row) == ("Food & Dining", "Groceries")
    bad = client.post(
        f"/transactions/{item}/category", data={"category": "Shopping", "subcategory": "Groceries"}
    )
    assert bad.status_code == 400


def test_exclude_a_transaction_from_spending(client: TestClient, settings: Settings) -> None:
    client.post("/imports/commit", data={"token": _upload(client)})
    conn = db.connect(settings.db_path)
    item, bank_id = conn.execute(
        "SELECT id, bank_txn_id FROM line_items ORDER BY id LIMIT 1"
    ).fetchone()

    resp = client.post(f"/transactions/{item}/counted", data={"counted": ""})
    assert "Not counted as spending" in resp.text and "edit-panel" in resp.text
    status = "SELECT status FROM bank_transactions WHERE id = ?"
    assert conn.execute(status, (bank_id,)).fetchone()[0] == "excluded"
    assert f'id="item-{item}"' not in client.get("/transactions").text
    assert f'id="item-{item}"' in client.get("/transactions?all=1").text

    client.post(f"/transactions/{item}/counted", data={"counted": "1"})
    assert conn.execute(status, (bank_id,)).fetchone()[0] == "active"


def test_budgets_save_and_dashboard_shows_progress(client: TestClient, settings: Settings) -> None:
    client.post("/imports/commit", data={"token": _upload(client)})
    resp = client.post(
        "/budgets",
        data={
            "month": "2026-01",
            "through": "2026-03",
            "budget::Food & Dining": "500",
            "rollover::Food & Dining": "on",
            "budget::Shopping": "$1,200",
        },
    )
    assert "Budgets saved" in resp.text
    conn = db.connect(settings.db_path)
    assert conn.execute("SELECT COUNT(*) FROM budgets").fetchone()[0] == 6
    assert (
        conn.execute(
            "SELECT rollover FROM category_settings WHERE category = 'Food & Dining'"
        ).fetchone()[0]
        == 1
    )

    page = client.get("/?month=2026-01")
    assert page.status_code == 200
    assert "Budget progress" in page.text

    bad = client.post("/budgets", data={"month": "2026-01", "budget::Shopping": "lots"})
    assert "Not saved" in bad.text


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/?month=2025-12",
        "/transactions",
        "/transactions?uncategorized=1&q=KING",
        "/budgets",
        "/reports/budget",
        "/reports/budget?year=2025",
        "/reports/trends?months=6",
        "/reports/category/Food%20%26%20Dining",
        "/reports/merchants",
        "/reports/annual",
        "/imports",
        "/activity",
    ],
)
def test_pages_render(client: TestClient, path: str) -> None:
    client.post("/imports/commit", data={"token": _upload(client)})
    resp = client.get(path)
    assert resp.status_code == 200, resp.text[:500]


def test_money_helpers() -> None:
    assert money(-123456) == "-$1,234.56"
    assert money(500, signed=True) == "+$5.00"
    assert parse_dollars(" $1,234.5 ") == 123450
    assert parse_dollars("") is None
    with pytest.raises(ValueError):
        parse_dollars("abc")


def test_change_password(client: TestClient, settings: Settings) -> None:
    assert client.get("/account").status_code == 200
    bad = client.post(
        "/account", data={"current": "wrong", "new": "newpass123", "confirm": "newpass123"}
    )
    assert "Current password is wrong" in bad.text
    mismatch = client.post(
        "/account", data={"current": "correct horse", "new": "newpass123", "confirm": "x"}
    )
    assert "match" in mismatch.text
    ok = client.post(
        "/account",
        data={"current": "correct horse", "new": "newpass123", "confirm": "newpass123"},
    )
    assert "Password changed" in ok.text
    conn = db.connect(settings.db_path)
    assert authenticate(conn, "lavie", "newpass123") is not None


def test_transfers_are_not_spending(client: TestClient, settings: Settings) -> None:
    from expense_tracker.web import queries

    client.post("/imports/commit", data={"token": _upload(client)})
    conn = db.connect(settings.db_path)
    item_id, month, amount = conn.execute(
        "SELECT li.id, substr(b.txn_date, 1, 7), li.amount_cents FROM line_items li "
        "JOIN bank_transactions b ON b.id = li.bank_txn_id ORDER BY li.id LIMIT 1"
    ).fetchone()
    before = sum(queries.spent_by_month_category(conn, month, month).values())
    conn.execute(
        "UPDATE line_items SET category = 'Miscellaneous', subcategory = 'Transfers' WHERE id = ?",
        (item_id,),
    )
    conn.commit()
    after = sum(queries.spent_by_month_category(conn, month, month).values())
    assert after == before + amount  # its (negative) spend no longer counts
    assert client.get(f"/transactions?month={month}").text.count(f'id="item-{item_id}"') == 1


def test_budget_category_drills_down_to_that_months_transactions(
    client: TestClient, settings: Settings
) -> None:
    """Budget category -> that month's line items, totalled exactly like the budget page."""
    from expense_tracker.web import queries
    from expense_tracker.web.app import money

    client.post("/imports/commit", data={"token": _upload(client)})
    settings.today = date(2026, 3, 5)  # January is now a past month, not month-to-date
    conn = db.connect(settings.db_path)
    ids = dict(
        conn.execute(
            "SELECT b.merchant, li.id FROM line_items li "
            "JOIN bank_transactions b ON b.id = li.bank_txn_id"
        ).fetchall()
    )

    def set_item(merchant_prefix: str, sub: str) -> int:
        item = next(v for k, v in ids.items() if k.upper().startswith(merchant_prefix))
        conn.execute(
            "UPDATE line_items SET category = 'Miscellaneous', subcategory = ? WHERE id = ?",
            (sub, item),
        )
        return item

    fee = set_item("CHIPOTLE", "Fees")  # -12.50, counts
    refund = set_item("AMAZON", "Fees")  # +25.99 refund, reduces spend
    transfer = set_item("KING", "Transfers")  # listed but never counts as spending
    later = set_item("STARBUCKS", "Fees")  # moved to February: not in January
    conn.execute(
        "UPDATE bank_transactions SET txn_date = '2026-02-03' "
        "WHERE id = (SELECT bank_txn_id FROM line_items WHERE id = ?)",
        (later,),
    )
    conn.commit()

    expected = queries.budget_status(conn, "2026-01", ["Miscellaneous"])["Miscellaneous"].spent
    assert expected == 1250 - 2599

    budgets = client.get("/budgets?month=2026-01").text
    drill = "/transactions?month=2026-01&amp;category=Miscellaneous"
    assert f'href="{drill}"' in budgets
    assert "/reports/category/Miscellaneous" not in budgets
    dashboard = client.get("/?month=2026-01").text
    assert 'href="/transactions?month=2026-01&category=Miscellaneous"' in dashboard

    page = client.get(drill.replace("&amp;", "&"))
    assert page.status_code == 200
    assert "Miscellaneous · Jan 2026" in page.text
    assert f'<strong id="filter-spent">{money(expected)}</strong>' in page.text
    for item in (fee, refund, transfer):
        assert f'id="item-{item}"' in page.text
    assert f'id="item-{later}"' not in page.text

    sub = client.get("/transactions?month=2026-01&category=Miscellaneous&subcategory=Fees")
    assert "Miscellaneous: Fees · Jan 2026" in sub.text
    assert f'<strong id="filter-spent">{money(expected)}</strong>' in sub.text
    assert f'id="item-{transfer}"' not in sub.text

    assert client.get("/transactions?month=2026-13").status_code == 200


def test_ago() -> None:
    from datetime import UTC, datetime

    from expense_tracker.web.app import ago

    now = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    assert ago("2026-12-10T11:59:30+00:00", now) == "just now"
    assert ago("2026-12-10T11:45:00+00:00", now) == "15 min ago"
    assert ago("2026-12-10T09:00:00+00:00", now) == "3 h ago"
    assert ago("2026-12-08T12:00:00+00:00", now) == "2 days ago"
    assert ago("garbage", now) == "garbage"


def test_ai_status_on_transactions_page(settings: Settings) -> None:
    """The AI button shows how many items it would send and the last run's result."""
    import dataclasses

    # Only renders pages; nothing here starts a run (no upload, no button click).
    app = create_app(dataclasses.replace(settings, llm="claude"))
    conn = db.connect(settings.db_path)
    create_user(conn, "lavie", "Lavie", "correct horse")
    with conn:
        db.audit(conn, "lavie", "llm-categorize", "36 line items")
    conn.close()
    client = TestClient(app)
    client.post("/login", data={"username": "lavie", "password": "correct horse", "next": "/"})
    page = client.get("/transactions").text
    assert re.search(r"Categorize \d+ uncategorized with AI", page)
    assert "Last AI run just now: 36 line items" in page


def test_dashboard_expands_category_into_subcategories(
    client: TestClient, settings: Settings
) -> None:
    from expense_tracker.web import queries

    client.post("/imports/commit", data={"token": _upload(client)})
    conn = db.connect(settings.db_path)
    with conn:
        conn.execute(
            "UPDATE line_items SET category = 'Food & Dining', subcategory = 'Coffee Shops' "
            "WHERE merchant LIKE 'STARBUCKS%'"
        )
        conn.execute(
            "UPDATE line_items SET category = 'Food & Dining', subcategory = 'Restaurant' "
            "WHERE merchant LIKE 'CHIPOTLE%'"
        )
    subs = dict(queries.month_subcategories(conn, "2026-01")["Food & Dining"])
    assert subs["Restaurant"] == 1250 and subs["Coffee Shops"] == 575
    status = queries.budget_status(conn, "2026-01", ["Food & Dining"])["Food & Dining"]
    assert sum(subs.values()) == status.spent

    page = client.get("/?month=2026-01").text
    assert 'class="expander"' in page
    assert re.search(r'<tr class="subrow" data-subs="[bu]\d+" hidden>', page)
    assert "category=Food%20%26%20Dining&subcategory=Restaurant" in page


def test_month_report(client: TestClient, settings: Settings) -> None:
    from expense_tracker.web import month_report

    client.post("/imports/commit", data={"token": _upload(client)})
    client.post("/budgets", data={"month": "2026-01", "budget::Food & Dining": "10"})
    from expense_tracker import credits

    conn = db.connect(settings.db_path)
    with conn:
        items = {
            r["merchant"]: r["id"]
            for r in conn.execute("SELECT li.id, li.merchant FROM line_items li")
        }
        conn.execute(
            "UPDATE line_items SET is_recurring = 1 WHERE id = ?", (items["STARBUCKS STORE 4567"],)
        )
        credits.set_reimbursable(conn, items["KING SOOPERS #123"], True, "lavie")
        refund_bank = conn.execute(
            "SELECT bank_txn_id FROM line_items WHERE id = ?", (items["AMAZON.COM REFUND"],)
        ).fetchone()[0]
        credits.link_credit(
            conn, refund_bank, items["CHIPOTLE MEXICAN GRIL"], "return", "user", "lavie"
        )
    page = client.get("/reports/month?month=2026-01")
    assert page.status_code == 200, page.text[:500]
    text = page.text
    for heading in ("Budget vs actual", "Largest purchases", "By account", "Data quality"):
        assert heading in text
    assert "month to date" in text  # settings.today is 2026-01-20
    assert "Recurring charges" in text and "Waiting to be reimbursed" in text
    assert "return · bought 2026-01-15" in text

    report = month_report.build(
        conn, "2026-01", ["Food & Dining", "Shopping"], {"Income"}, "2026-02"
    )
    from expense_tracker.web import queries

    for line in report.lines:
        assert (
            line.spent
            == queries.budget_status(conn, "2026-01", [line.category])[line.category].spent
        )
        assert sum(c for _, c in line.subs) == line.spent
    assert report.total == sum(line.spent for line in report.lines)
    assert report.complete
    food = next(line for line in report.lines if line.category == "Food & Dining")
    if food.spent > 1000:
        assert food in report.over_budget
    # Default month is last month; the empty previous month still renders.
    assert client.get("/reports/month").status_code == 200
    assert client.get("/reports/month?month=2025-11").status_code == 200


def _bank_row(conn, day: str, merchant: str, cents: int, status: str = "active") -> int:
    """Insert a bank row directly (no line item); returns its id."""
    cur = conn.execute(
        "INSERT INTO bank_transactions (institution, account, txn_date, merchant, description, "
        "amount_cents, identity_key, occurrence, status) VALUES ('chase', 'Chase Credit Card', "
        "?, ?, '', ?, ?, 0, ?)",
        (day, merchant, cents, f"k-{day}-{merchant}-{cents}", status),
    )
    return cur.lastrowid


def _item(conn, bank_id: int, merchant: str, cents: int, category: str, recurring: int = 0):
    conn.execute(
        "INSERT INTO line_items (bank_txn_id, seq, merchant, description, amount_cents, "
        "category, subcategory, is_recurring) VALUES (?, 0, ?, '', ?, ?, '', ?)",
        (bank_id, merchant, cents, category, recurring),
    )


def test_excluded_only_lists_rows_without_items(client: TestClient, settings: Settings) -> None:
    client.post("/imports/commit", data={"token": _upload(client)})
    conn = db.connect(settings.db_path)
    with conn:
        deposit = _bank_row(conn, "2026-01-12", "MOBILE CHECK DEPOSIT", 375000, "excluded")
    page = client.get("/transactions?month=2026-01&excluded=1").text
    assert f'id="bank-{deposit}"' in page and "MOBILE CHECK DEPOSIT" in page
    assert "STARBUCKS" not in page  # counted rows are left out
    assert f'id="bank-{deposit}"' in client.get("/transactions?month=2026-01&all=1").text
    assert f'id="bank-{deposit}"' not in client.get("/transactions?month=2026-01").text
    report = client.get("/reports/month?month=2026-01").text
    assert "/transactions?month=2026-01&excluded=1" in report

    resp = client.post(f"/bank/{deposit}/count")
    assert resp.status_code == 204 and resp.headers["HX-Refresh"] == "true"
    row = conn.execute(
        "SELECT b.status, li.category, li.amount_cents FROM bank_transactions b "
        "JOIN line_items li ON li.bank_txn_id = b.id WHERE b.id = ?",
        (deposit,),
    ).fetchone()
    assert tuple(row) == ("active", "Uncategorized", 375000)
    assert client.post(f"/bank/{deposit}/count").status_code == 400


def test_recurring_matches_merchant_despite_spacing(settings: Settings) -> None:
    from expense_tracker.web import queries

    conn = db.connect(settings.db_path)
    with conn:
        for day in ("2025-11-03", "2025-12-01"):
            b = _bank_row(conn, day, "DOVENMUEHLE MTG TYPE: MORTG PYMT  ID: 1", -230370)
            _item(conn, b, "DOVENMUEHLE", -230370, "Housing", recurring=1)
        b = _bank_row(conn, "2026-01-02", "DOVENMUEHLE MTG TYPE: MORTG PYMT ID: 1", -230370)
        _item(conn, b, "DOVENMUEHLE", -230370, "Housing")
        b = _bank_row(conn, "2025-12-05", "NETFLIX", -1549)
        _item(conn, b, "NETFLIX", -1549, "Entertainment", recurring=1)
    expected = queries.expected_recurring(conn, "2026-01")
    assert [(e.merchant, e.expected_cents) for e in expected] == [("NETFLIX", 1549)]


def test_forecast_breakdown_adds_up(client: TestClient, settings: Settings) -> None:
    from expense_tracker.web import queries

    conn = db.connect(settings.db_path)
    with conn:
        b = _bank_row(conn, "2025-12-05", "NETFLIX", -1549)
        _item(conn, b, "NETFLIX", -1549, "Entertainment", recurring=1)
        b = _bank_row(conn, "2026-01-02", "MORTGAGE", -200000)
        _item(conn, b, "MORTGAGE", -200000, "Housing", recurring=1)
        b = _bank_row(conn, "2026-01-10", "KING SOOPERS", -20000)
        _item(conn, b, "KING SOOPERS", -20000, "Food & Dining")
        b = _bank_row(conn, "2026-01-11", "WHOLE FOODS", -10000)
        _item(conn, b, "WHOLE FOODS", -10000, "Food & Dining")
        b = _bank_row(conn, "2026-01-12", "CHECK # 3040", -358601)
        _item(conn, b, "CHECK # 3040", -358601, "Home & Garden")
    expected = queries.expected_recurring(conn, "2026-01")
    rows = {
        r["category"]: r
        for r in queries.forecast_breakdown(conn, "2026-01", 0.5, expected, {"Income"})
    }
    assert rows["Housing"]["total"] == 200000  # recurring: no pace
    assert rows["Food & Dining"]["pace"] == 30000  # half the month gone
    assert rows["Home & Garden"]["one_off"] == 358601  # big one-off: counted once
    assert (rows["Home & Garden"]["pace"], rows["Home & Garden"]["total"]) == (0, 358601)
    assert rows["Entertainment"]["recurring_due"] == 1549

    page = client.get("/").text  # today is 2026-01-20
    assert 'id="forecast"' in page and "Forecast by category" in page


def test_category_report_narrows_to_a_subcategory(client: TestClient, settings: Settings) -> None:
    conn = db.connect(settings.db_path)
    with conn:
        for day, merchant, cents, sub in (
            ("2025-12-05", "CHIPOTLE", -1500, "Fast Food"),
            ("2025-12-06", "FRASCA", -12000, "Restaurant"),
            ("2026-01-07", "FRASCA", -8000, "Restaurant"),
            ("2026-01-08", "KING SOOPERS", -9000, "Groceries"),
        ):
            b = _bank_row(conn, day, merchant, cents)
            conn.execute(
                "INSERT INTO line_items (bank_txn_id, seq, merchant, description, amount_cents, "
                "category, subcategory) VALUES (?, 0, ?, '', ?, 'Food & Dining', ?)",
                (b, merchant, cents, sub),
            )
    whole = client.get("/reports/category/Food%20%26%20Dining?months=3").text
    assert "?months=3&sub=Restaurant" in whole and "Month by month" in whole
    assert "$170" in whole  # January, all of Food & Dining: 80 + 90

    page = client.get("/reports/category/Food%20%26%20Dining?months=3&sub=Restaurant")
    assert page.status_code == 200
    text = page.text
    assert "<title>Food &amp; Dining: Restaurant" in text
    assert "Month by month" in text and "$120" in text and "$80" in text
    assert "KING SOOPERS" not in text and "CHIPOTLE" not in text  # merchants narrowed
    assert "category=Food%20%26%20Dining&amp;subcategory=Restaurant" in text
    assert "All of Food &amp; Dining" in text
