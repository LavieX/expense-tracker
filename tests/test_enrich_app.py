"""Tests for enriching the Budget app's transactions to date (no network, no browser)."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from expense_tracker import db, enrich_app, ingest
from expense_tracker.config import load_config
from expense_tracker.web.app import Settings, create_app

CSV = (
    b"Transaction Date,Post Date,Description,Category,Type,Amount,Memo\n"
    b"11/28/2026,11/29/2026,AMAZON MKTPL*AB12CD,Shopping,Sale,-30.00,\n"
    b"12/02/2026,12/03/2026,AMAZON MKTPL*ZZ99XX,Shopping,Sale,-12.00,\n"
    b"12/03/2026,12/04/2026,TARGET 00012345,Shopping,Sale,-20.00,\n"
    b"12/04/2026,12/05/2026,CHIPOTLE MEXICAN GRIL,Food & Drink,Sale,-11.00,\n"
)
HEADERS = {"Authorization": "Bearer tok", "X-Budget-User": "lavie"}


@pytest.fixture
def setup(tmp_project_dir: Path):
    settings = Settings(
        root=tmp_project_dir,
        db_path=tmp_project_dir / "data" / "budget.db",
        secret="s",
        llm="none",
        api_token="tok",
        today=date(2026, 12, 7),
    )
    client = TestClient(create_app(settings))
    conn = db.connect(settings.db_path)
    account = next(a for a in load_config(tmp_project_dir).accounts if a.parser == "chase")
    ingest.commit_upload(conn, account, "dec.csv", CSV, [], [], "lavie")
    conn.execute(
        "INSERT INTO app_rules (pattern, category, subcategory, created_at) "
        "VALUES ('WOOL SOCKS', 'Shopping', 'Clothing', '2026-12-01')"
    )
    conn.commit()
    return client, conn, tmp_project_dir / "enrichment-cache"


def _write_cache(cache_dir: Path, cand: dict, items: list[tuple[str, str]]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "retailer": "Amazon",
        "items": [{"description": d, "amount": a} for d, a in items],
    }
    (cache_dir / f"{enrich_app.enrichment_id(cand)}.json").write_text(json.dumps(data))


def test_enrich_to_date_round_trip(setup) -> None:
    client, conn, cache_dir = setup
    assert client.get("/api/enrich/candidates").status_code == 401
    resp = client.get("/api/enrich/candidates?since=2026-11-01&until=2026-12-07", headers=HEADERS)
    cands = resp.json()["candidates"]
    assert len(cands) == 4
    by_merchant = {c["merchant"]: c for c in cands}
    assert {c["retailer"] for c in cands} == {"Amazon", "Target", ""}

    # Only months with un-itemized rows of that retailer are scraped.
    assert enrich_app.months_to_scrape(cands, "Amazon") == ["2026-11", "2026-12"]
    assert enrich_app.months_to_scrape(cands, "Target") == ["2026-12"]
    assert enrich_app.months_to_scrape(cands, "Venmo") == []
    dec = enrich_app.provider_transactions(cands, "2026-12")
    assert len(dec) == 3 and all(t["transaction_id"].startswith("app-") for t in dec)
    assert {t["amount"] for t in dec} == {"-12.00", "-20.00", "-11.00"}

    # A provider wrote cache files: one that adds up, one that doesn't.
    nov = by_merchant["AMAZON MKTPL*AB12CD"]
    _write_cache(cache_dir, nov, [("Wool socks, 3 pack", "-10.00"), ("Pan set", "-20.00")])
    _write_cache(cache_dir, by_merchant["AMAZON MKTPL*ZZ99XX"], [("Thing", "-5.00")])
    groups, warnings = enrich_app.collect_groups(cands, cache_dir)
    assert len(groups) == 1 and len(warnings) == 1

    resp = client.post("/api/enrich", json={"groups": groups}, headers=HEADERS)
    out = resp.json()
    assert (out["split"], out["items"], out["categorized"], out["skipped"]) == (1, 2, 1, 0)
    rows = conn.execute(
        "SELECT seq, merchant, description, amount_cents, category, subcategory "
        "FROM line_items WHERE bank_txn_id = ? ORDER BY seq",
        (nov["id"],),
    ).fetchall()
    assert [tuple(r) for r in rows] == [
        (1, "Amazon", "Wool socks, 3 pack", -1000, "Shopping", "Clothing"),
        (2, "Amazon", "Pan set", -2000, "Uncategorized", ""),
    ]

    # Running again: that row is itemized now, so nothing is re-sent or re-scraped.
    cands = client.get("/api/enrich/candidates?since=2026-11-01", headers=HEADERS).json()[
        "candidates"
    ]
    assert enrich_app.months_to_scrape(cands, "Amazon") == ["2026-12"]
    assert enrich_app.collect_groups(cands, cache_dir)[0] == []
    again = client.post("/api/enrich", json={"groups": groups}, headers=HEADERS).json()
    assert (again["split"], again["skipped"]) == (0, 1)


def test_user_edited_rows_are_left_alone(setup) -> None:
    client, conn, cache_dir = setup
    cands = client.get("/api/enrich/candidates?since=2026-11-01", headers=HEADERS).json()[
        "candidates"
    ]
    target = next(c for c in cands if c["retailer"] == "Target")
    conn.execute(
        "UPDATE line_items SET categorized_by = 'user' WHERE bank_txn_id = ?", (target["id"],)
    )
    conn.commit()
    cands = client.get("/api/enrich/candidates?since=2026-11-01", headers=HEADERS).json()[
        "candidates"
    ]
    assert enrich_app.months_to_scrape(cands, "Target") == []
    target = next(c for c in cands if c["retailer"] == "Target")
    _write_cache(cache_dir, target, [("Lamp", "-20.00")])
    assert enrich_app.collect_groups(cands, cache_dir)[0] == []
    group = {
        "identity_key": target["identity_key"],
        "occurrence": target["occurrence"],
        "retailer": "Target",
        "items": [{"description": "Lamp", "amount_cents": -2000}],
    }
    out = client.post("/api/enrich", json={"groups": [group]}, headers=HEADERS).json()
    assert (out["split"], out["skipped"]) == (0, 1)


def test_bad_since_is_rejected(setup) -> None:
    client, *_ = setup
    resp = client.get("/api/enrich/candidates?since=yesterday", headers=HEADERS)
    assert resp.status_code == 400


def test_tax_line_is_spread_over_items() -> None:
    from expense_tracker.enrichment.cache import spread_adjustments

    items = [
        {"description": "Paper towels", "amount": "-20.00"},
        {"description": "Bananas", "amount": "-5.00"},
        {"description": "Gift card refund", "amount": "3.00"},
        {"description": "Sales tax and adjustments", "amount": "-2.01"},
    ]
    spread = spread_adjustments(items)
    assert [i["description"] for i in spread] == ["Paper towels", "Bananas", "Gift card refund"]
    assert [i["amount"] for i in spread] == ["-21.61", "-5.40", "3.00"]
    total = sum(Decimal(i["amount"]) for i in spread)
    assert total == sum(Decimal(i["amount"]) for i in items)

    # Nothing priced to spread over ($0 items): leave the line alone.
    unpriced = [
        {"description": "Thing", "amount": "0"},
        {"description": "Sales tax and adjustments", "amount": "-9.99"},
    ]
    assert spread_adjustments(unpriced) == unpriced
    plain = [{"description": "Thing", "amount": "-1.00"}]
    assert spread_adjustments(plain) is plain


def _split_target(conn, items: list[tuple[str, int]]) -> int:
    key, occ, bank_id = conn.execute(
        "SELECT identity_key, occurrence, id FROM bank_transactions "
        "WHERE merchant = 'TARGET 00012345'"
    ).fetchone()
    enrich_app.apply_enrichment(
        conn,
        [
            {
                "identity_key": key,
                "occurrence": occ,
                "retailer": "Target",
                "items": [{"description": d, "amount_cents": c} for d, c in items],
            }
        ],
        [],
        [],
        "lavie",
    )
    return bank_id


def _items(conn, bank_id: int) -> list[tuple[str, int]]:
    return [
        tuple(r)
        for r in conn.execute(
            "SELECT description, amount_cents FROM line_items WHERE bank_txn_id = ? ORDER BY seq",
            (bank_id,),
        )
    ]


def test_respread_existing_tax_lines(setup) -> None:
    _, conn, _ = setup
    bank_id = _split_target(
        conn, [("Towels", -1500), ("Soap", -350), ("Sales tax and adjustments", -150)]
    )
    with conn:
        assert enrich_app.respread_tax_lines(conn, "lavie") == 1
    assert _items(conn, bank_id) == [("Towels", -1622), ("Soap", -378)]
    with conn:
        assert enrich_app.respread_tax_lines(conn, "lavie") == 0


def test_respread_leaves_edited_rows_alone(setup) -> None:
    _, conn, _ = setup
    bank_id = _split_target(conn, [("Towels", -1850), ("Sales tax and adjustments", -150)])
    with conn:
        conn.execute(
            "UPDATE line_items SET categorized_by = 'user' WHERE bank_txn_id = ? AND seq = 1",
            (bank_id,),
        )
        assert enrich_app.respread_tax_lines(conn, "lavie") == 0
    assert len(_items(conn, bank_id)) == 2


def test_broken_split_is_undone_and_reenrichable(setup) -> None:
    client, conn, _ = setup
    bank_id = _split_target(conn, [("Towels", 0), ("Sales tax and adjustments", -2000)])
    assert enrich_app.broken_splits(conn) == [bank_id]
    with conn:
        assert enrich_app.respread_tax_lines(conn, "lavie") == 0  # nothing priced
        enrich_app.unsplit(conn, bank_id, "lavie")
    assert [a for _, a in _items(conn, bank_id)] == [-2000]
    assert enrich_app.broken_splits(conn) == []
    cand = next(
        c
        for c in enrich_app.candidates(conn, date(2026, 12, 1), date(2026, 12, 31))
        if c["id"] == bank_id
    )
    assert not cand["split"]
    with pytest.raises(ValueError):
        enrich_app.unsplit(conn, bank_id, "lavie")


def test_undo_split_from_the_edit_panel(setup) -> None:
    client, conn, _ = setup
    bank_id = _split_target(conn, [("Towels", -1500), ("Soap", -500)])
    from expense_tracker.web.auth import create_user

    create_user(conn, "lavie", "Lavie", "correct horse")
    client.post("/login", data={"username": "lavie", "password": "correct horse", "next": "/"})
    item = conn.execute(
        "SELECT id FROM line_items WHERE bank_txn_id = ? AND seq = 1", (bank_id,)
    ).fetchone()[0]
    assert "Undo split" in client.get(f"/transactions/{item}/edit").text
    resp = client.post(f"/transactions/{item}/unsplit")
    assert resp.status_code == 204 and resp.headers["HX-Refresh"] == "true"
    assert len(_items(conn, bank_id)) == 1


def test_unpriced_cache_is_not_applied(setup) -> None:
    """A failed detail-page scrape ($0 items + tax line) isn't split until re-scraped."""
    _, conn, cache_dir = setup
    cands = enrich_app.candidates(conn, date(2026, 12, 1), date(2026, 12, 31))
    target = next(c for c in cands if c["merchant"] == "TARGET 00012345")
    _write_cache(cache_dir, target, [("Towels", "0"), ("Sales tax and adjustments", "-20.00")])
    groups, warnings = enrich_app.collect_groups(cands, cache_dir)
    assert not any(g["bank_txn_id"] == target["id"] for g in groups)
    assert any("prices are missing" in w for w in warnings)


@pytest.mark.parametrize(("by", "included"), [("llm", True), ("rule", False), ("user", False)])
def test_only_ai_guessed_transfers_are_enriched(setup, by: str, included: bool) -> None:
    client, conn, _ = setup
    url = "/api/enrich/candidates?since=2026-11-01"
    chipotle = next(
        c for c in client.get(url, headers=HEADERS).json()["candidates"] if c["retailer"] == ""
    )
    conn.execute(
        "UPDATE line_items SET category = 'Miscellaneous', subcategory = 'Transfers', "
        "categorized_by = ? WHERE bank_txn_id = ?",
        (by, chipotle["id"]),
    )
    conn.commit()
    ids = {c["id"] for c in client.get(url, headers=HEADERS).json()["candidates"]}
    assert (chipotle["id"] in ids) is included
