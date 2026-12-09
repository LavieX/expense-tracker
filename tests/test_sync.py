"""Tests for pushing a processed month into the Budget database."""

from __future__ import annotations

import csv
from pathlib import Path

from fastapi.testclient import TestClient

from expense_tracker import db, ingest
from expense_tracker.config import load_config
from expense_tracker.export import CSV_COLUMNS
from expense_tracker.parsers import get_parser
from expense_tracker.sync import apply_payload, build_payload
from expense_tracker.web.app import Settings, create_app

FIXTURES = Path(__file__).parent / "fixtures"


def _setup(project: Path) -> tuple[list, str]:
    (project / "input" / "chase" / "Activity2026.csv").write_bytes(
        (FIXTURES / "chase_valid.csv").read_bytes()
    )
    txns = get_parser("chase")(
        project / "input" / "chase" / "Activity2026.csv", "chase", "Chase Credit Card"
    ).transactions
    parent = txns[0]
    month = parent.date.strftime("%Y-%m")
    rows = []
    for t in txns:
        if t.date.strftime("%Y-%m") != month:
            continue
        base = {
            "transaction_id": t.transaction_id,
            "date": t.date.isoformat(),
            "month": month,
            "merchant": t.merchant,
            "description": t.description,
            "amount": str(t.amount),
            "institution": t.institution,
            "account": t.account,
            "category": "Shopping",
            "subcategory": "General",
            "is_return": "False",
            "is_recurring": "False",
            "split_from": "",
            "source": "",
        }
        if t is parent:
            half = t.amount / 2
            for i in (1, 2):
                rows.append(
                    base
                    | {
                        "transaction_id": f"{t.transaction_id}-{i}",
                        "split_from": t.transaction_id,
                        "amount": str(half),
                        "merchant": "Amazon",
                        "description": f"item {i}",
                        "category": "Kids",
                        "subcategory": "Toys",
                    }
                )
        else:
            rows.append(base)
    out = project / "output" / f"{month}.csv"
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return txns, month


def test_sync_attaches_splits_to_uploaded_rows_and_respects_user_edits(
    tmp_project_dir: Path,
) -> None:
    txns, month = _setup(tmp_project_dir)
    config = load_config(tmp_project_dir)
    conn = db.connect(tmp_project_dir / "data" / "budget.db")
    account = next(a for a in config.accounts if a.institution == "chase")
    # The app already has these rows from a web upload (different file name, same rows).
    ingest.commit_upload(
        conn, account, "weekly.csv", (FIXTURES / "chase_valid.csv").read_bytes(), [], [], "x"
    )
    before = conn.execute("SELECT COUNT(*) FROM bank_transactions").fetchone()[0]

    # Someone fixed one non-split row by hand in the app.
    edited = conn.execute(
        "SELECT li.id FROM line_items li JOIN bank_transactions b ON b.id = li.bank_txn_id "
        "WHERE b.merchant = ?",
        (txns[1].merchant,),
    ).fetchone()[0]
    conn.execute("UPDATE line_items SET categorized_by = 'user' WHERE id = ?", (edited,))
    conn.commit()

    payload, warnings = build_payload(config, tmp_project_dir, month)
    assert not warnings
    result = apply_payload(conn, payload, "lavie")

    assert conn.execute("SELECT COUNT(*) FROM bank_transactions").fetchone()[0] == before
    assert result.created == 0
    assert result.kept_user_edits == (1 if txns[1].date.strftime("%Y-%m") == month else 0)
    split = conn.execute("SELECT COUNT(*), MIN(category) FROM line_items WHERE seq > 0").fetchone()
    assert tuple(split) == (2, "Kids")

    # Re-sync is idempotent.
    apply_payload(conn, payload, "lavie")
    assert conn.execute("SELECT COUNT(*) FROM line_items WHERE seq > 0").fetchone()[0] == 2


def test_sync_creates_missing_rows_and_api_requires_token(tmp_project_dir: Path) -> None:
    _, month = _setup(tmp_project_dir)
    payload, _ = build_payload(load_config(tmp_project_dir), tmp_project_dir, month)
    settings = Settings(
        root=tmp_project_dir,
        db_path=tmp_project_dir / "data" / "budget.db",
        secret="s",
        api_token="tok",
    )
    client = TestClient(create_app(settings))
    assert client.post("/api/sync", json=payload).status_code == 401
    assert (
        client.post("/api/sync", json=payload, headers={"Authorization": "Bearer nope"}).status_code
        == 401
    )
    resp = client.post("/api/sync", json=payload, headers={"Authorization": "Bearer tok"})
    assert resp.status_code == 200
    assert resp.json()["created"] == len(payload["groups"])
