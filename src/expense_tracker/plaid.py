"""Automatic bank feeds through Plaid (``/transactions/sync``).

Two stages, kept separate so a connection can be reviewed before it touches
the books:

1. **Fetch** (:func:`fetch_item`): page through Plaid's cursor-based
   ``/transactions/sync`` and mirror every added/modified/removed
   transaction into ``plaid_transactions``. Nothing else is written.
2. **Apply** (:func:`plan` / :func:`apply`): turn mirrored rows from accounts
   mapped to a configured account into ``bank_transactions``:

   - a posted transaction whose pending version is already in the books
     updates that row (amount/date can change when a charge posts);
   - otherwise it is **matched** to an existing bank row (same account and
     amount, date within :data:`MATCH_DAYS`) -- this is how rows already
     imported from CSV are recognized despite different merchant text;
   - otherwise, on/after the account's ``start_date``, it becomes a **new**
     bank row categorized by app rules, then rules.toml; before
     ``start_date`` (history the CSVs already cover) it is only reported.

   Plaid removals delete rows Plaid created and unlink rows it only matched.

CSV uploads stay canonical: when a later CSV row matches a Plaid-created row,
:mod:`expense_tracker.ingest` re-keys that row to the CSV's identity.

Plaid's amount sign is the opposite of ours (positive = money out); rows are
stored in our convention (negative = spending).
"""

from __future__ import annotations

import contextlib
import sqlite3
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal

import httpx

from expense_tracker import db
from expense_tracker.identity import KeyedTransaction, amount_to_cents, identity_key
from expense_tracker.models import AccountConfig, MerchantRule, Transaction

MATCH_DAYS = 3
HOSTS = {
    "sandbox": "https://sandbox.plaid.com",
    "production": "https://production.plaid.com",
}
# Plaid personal-finance categories that are money moving between our own
# accounts; stored as excluded rows, like the CSV ``[exclude]`` patterns.
EXCLUDED_PFC = {
    "LOAN_PAYMENTS_CREDIT_CARD_PAYMENT",
    "TRANSFER_IN_ACCOUNT_TRANSFER",
    "TRANSFER_OUT_ACCOUNT_TRANSFER",
}
UNCATEGORIZED = "Uncategorized"


class PlaidError(Exception):
    """An error response from the Plaid API.

    Attributes:
        code: Plaid ``error_code`` (e.g. ``ITEM_LOGIN_REQUIRED``).
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class PlaidClient:
    """Minimal Plaid REST client (only the endpoints this app uses)."""

    def __init__(
        self,
        client_id: str,
        secret: str,
        env: str = "production",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Create a client.

        Args:
            client_id: Plaid ``client_id``.
            secret: Secret for ``env``.
            env: ``sandbox`` or ``production``.
            transport: Optional httpx transport (tests).

        Raises:
            ValueError: For an unknown ``env``.
        """
        if env not in HOSTS:
            raise ValueError(f"PLAID_ENV must be one of {sorted(HOSTS)}")
        self.env = env
        self._auth = {"client_id": client_id, "secret": secret}
        self._http = httpx.Client(base_url=HOSTS[env], timeout=60, transport=transport)

    def post(self, path: str, body: dict) -> dict:
        """POST to a Plaid endpoint.

        Args:
            path: Endpoint path, e.g. ``/accounts/get``.
            body: Request body (credentials are added).

        Returns:
            The decoded JSON response.

        Raises:
            PlaidError: On a Plaid error response.
        """
        resp = self._http.post(path, json={**self._auth, **body})
        data = resp.json()
        if resp.status_code != 200:
            raise PlaidError(
                data.get("error_code", str(resp.status_code)), data.get("error_message", "")
            )
        return data

    def link_token(
        self, user_id: str, redirect_uri: str = "", access_token: str | None = None
    ) -> str:
        """Create a Link token (new connection, or update mode to re-login).

        Args:
            user_id: Stable id of the app user.
            redirect_uri: OAuth redirect URI registered with Plaid, if any.
            access_token: Existing item's token for update mode.

        Returns:
            The ``link_token``.
        """
        body: dict = {
            "client_name": "Budget",
            "user": {"client_user_id": user_id},
            "country_codes": ["US"],
            "language": "en",
        }
        if access_token:
            body["access_token"] = access_token
        else:
            body["products"] = ["transactions"]
            body["transactions"] = {"days_requested": 180}
        if redirect_uri:
            body["redirect_uri"] = redirect_uri
        return self.post("/link/token/create", body)["link_token"]


@dataclass
class FetchResult:
    """Outcome of mirroring one item's transactions."""

    added: int = 0
    modified: int = 0
    removed: int = 0
    error: str = ""


@dataclass
class Action:
    """One planned change from :func:`plan`.

    Attributes:
        kind: ``posted``, ``update``, ``match``, ``new``, ``excluded``,
            ``history`` (before start date, no match -- reported only),
            ``remove`` or ``unlink``.
        plaid_id: Plaid ``transaction_id``.
        account: Configured account name.
        txn_date: Transaction date (ISO).
        name: Plaid transaction name.
        amount_cents: Signed amount, our convention.
        pending: Whether Plaid still reports it as pending.
        bank_txn_id: Existing bank row affected, if any.
    """

    kind: str
    plaid_id: str
    account: str
    txn_date: str
    name: str
    amount_cents: int
    pending: bool = False
    bank_txn_id: int | None = None


@dataclass
class ApplyResult:
    """Counts from :func:`apply`, plus the planned actions."""

    counts: dict[str, int] = field(default_factory=dict)
    actions: list[Action] = field(default_factory=list)


# --------------------------------------------------------------------- items


def add_item(
    conn: sqlite3.Connection, client: PlaidClient, public_token: str, username: str
) -> str:
    """Exchange a Link ``public_token`` and store the item and its accounts.

    Args:
        conn: Open connection.
        client: Plaid client.
        public_token: Token from Link's ``onSuccess``.
        username: Connecting user.

    Returns:
        The institution name.
    """
    exchanged = client.post("/item/public_token/exchange", {"public_token": public_token})
    access_token, item_id = exchanged["access_token"], exchanged["item_id"]
    info = client.post("/accounts/get", {"access_token": access_token})
    institution_id = info.get("item", {}).get("institution_id") or ""
    name = institution_id
    if institution_id:
        with contextlib.suppress(PlaidError, KeyError):
            name = client.post(
                "/institutions/get_by_id",
                {"institution_id": institution_id, "country_codes": ["US"]},
            )["institution"]["name"]
    with conn:
        conn.execute(
            "INSERT INTO plaid_items (item_id, access_token, institution_id, institution_name, "
            "created_by, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (item_id, access_token, institution_id, name, username, db.now_iso()),
        )
        for acct in info.get("accounts", []):
            conn.execute(
                "INSERT OR REPLACE INTO plaid_accounts (account_id, item_id, name, mask, type, "
                "subtype) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    acct["account_id"],
                    item_id,
                    acct.get("official_name") or acct.get("name") or "",
                    acct.get("mask") or "",
                    acct.get("type") or "",
                    acct.get("subtype") or "",
                ),
            )
        db.audit(conn, username, "plaid-connect", name)
    return name


def map_account(
    conn: sqlite3.Connection, account_id: str, app_account: str | None, username: str
) -> None:
    """Map a Plaid account to a configured account (``None`` to ignore it).

    The account's ``start_date`` -- the first day Plaid may *create* rows --
    is set to the latest date already in the books for that account, so
    CSV-covered history is only matched, never duplicated.

    Args:
        conn: Open connection.
        account_id: Plaid account id.
        app_account: Configured account name, or ``None``.
        username: Acting user.
    """
    start = None
    if app_account:
        latest = conn.execute(
            "SELECT MAX(txn_date) FROM bank_transactions WHERE account = ?", (app_account,)
        ).fetchone()[0]
        start = latest or date.today().isoformat()
    with conn:
        conn.execute(
            "UPDATE plaid_accounts SET app_account = ?, start_date = ? WHERE account_id = ?",
            (app_account, start, account_id),
        )
        db.audit(conn, username, "plaid-map", f"{account_id} -> {app_account or '(ignored)'}")


def remove_item(
    conn: sqlite3.Connection, client: PlaidClient | None, item_id: str, username: str
) -> None:
    """Disconnect an item (bank rows already in the books are kept).

    Args:
        conn: Open connection.
        client: Plaid client (``None`` to skip the Plaid-side removal).
        item_id: Plaid item id.
        username: Acting user.
    """
    row = conn.execute(
        "SELECT access_token, institution_name FROM plaid_items WHERE item_id = ?", (item_id,)
    ).fetchone()
    if row is None:
        return
    if client is not None:
        with contextlib.suppress(PlaidError):
            client.post("/item/remove", {"access_token": row["access_token"]})
    with conn:
        conn.execute(
            "DELETE FROM plaid_transactions WHERE account_id IN "
            "(SELECT account_id FROM plaid_accounts WHERE item_id = ?)",
            (item_id,),
        )
        conn.execute("DELETE FROM plaid_items WHERE item_id = ?", (item_id,))
        db.audit(conn, username, "plaid-disconnect", row["institution_name"] or item_id)


# --------------------------------------------------------------------- fetch


def _mirror(conn: sqlite3.Connection, txn: dict) -> None:
    pfc = txn.get("personal_finance_category") or {}
    conn.execute(
        "INSERT INTO plaid_transactions (transaction_id, account_id, txn_date, posted_date, "
        "name, merchant_name, amount_cents, pending, pending_transaction_id, pfc_detailed, "
        "removed, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?) "
        "ON CONFLICT(transaction_id) DO UPDATE SET account_id = excluded.account_id, "
        "txn_date = excluded.txn_date, posted_date = excluded.posted_date, "
        "name = excluded.name, merchant_name = excluded.merchant_name, "
        "amount_cents = excluded.amount_cents, pending = excluded.pending, "
        "pending_transaction_id = excluded.pending_transaction_id, "
        "pfc_detailed = excluded.pfc_detailed, removed = 0, updated_at = excluded.updated_at",
        (
            txn["transaction_id"],
            txn["account_id"],
            txn.get("authorized_date") or txn["date"],
            txn["date"],
            txn.get("name") or txn.get("merchant_name") or "",
            txn.get("merchant_name") or "",
            -amount_to_cents(Decimal(str(txn["amount"]))),
            int(bool(txn.get("pending"))),
            txn.get("pending_transaction_id"),
            pfc.get("detailed") or "",
            db.now_iso(),
        ),
    )


def fetch_item(conn: sqlite3.Connection, client: PlaidClient, item_id: str) -> FetchResult:
    """Mirror one item's new transaction changes into ``plaid_transactions``.

    Pages through ``/transactions/sync`` from the stored cursor; the cursor
    and the mirrored rows are committed together, so an interrupted fetch
    simply repeats. A mid-pagination mutation restarts from the old cursor,
    as Plaid requires. Errors (e.g. ``ITEM_LOGIN_REQUIRED``) are stored on
    the item and returned, never raised.

    Args:
        conn: Open connection.
        client: Plaid client.
        item_id: Plaid item id.

    Returns:
        A :class:`FetchResult`.
    """
    item = conn.execute("SELECT * FROM plaid_items WHERE item_id = ?", (item_id,)).fetchone()
    result = FetchResult()
    for _attempt in range(3):
        cursor = item["cursor"] or ""
        added: list[dict] = []
        modified: list[dict] = []
        removed: list[dict] = []
        try:
            while True:
                body = {"access_token": item["access_token"], "count": 500}
                if cursor:
                    body["cursor"] = cursor
                page = client.post("/transactions/sync", body)
                added += page.get("added", [])
                modified += page.get("modified", [])
                removed += page.get("removed", [])
                cursor = page.get("next_cursor", cursor)
                if not page.get("has_more"):
                    break
        except PlaidError as exc:
            if exc.code == "TRANSACTIONS_SYNC_MUTATION_DURING_PAGINATION":
                continue
            result.error = str(exc)
            break
        with conn:
            for txn in added + modified:
                _mirror(conn, txn)
            for gone in removed:
                conn.execute(
                    "UPDATE plaid_transactions SET removed = 1, updated_at = ? "
                    "WHERE transaction_id = ?",
                    (db.now_iso(), gone["transaction_id"]),
                )
            conn.execute(
                "UPDATE plaid_items SET cursor = ?, last_sync_at = ?, last_error = NULL "
                "WHERE item_id = ?",
                (cursor, db.now_iso(), item_id),
            )
        result.added, result.modified, result.removed = len(added), len(modified), len(removed)
        return result
    else:
        result.error = result.error or "transactions changed during every sync attempt"
    with conn:
        conn.execute(
            "UPDATE plaid_items SET last_error = ?, last_sync_at = ? WHERE item_id = ?",
            (result.error, db.now_iso(), item_id),
        )
    return result


# --------------------------------------------------------------------- apply


def _excluded(name: str, pfc: str, patterns: list[str]) -> bool:
    upper = name.upper()
    return pfc in EXCLUDED_PFC or any(p.upper() in upper for p in patterns)


def _find_match(
    conn: sqlite3.Connection,
    account: AccountConfig,
    amount_cents: int,
    dates: list[str],
    claimed: set[int],
) -> int | None:
    days = sorted({date.fromisoformat(d) for d in dates})
    lo = (days[0] - timedelta(days=MATCH_DAYS)).isoformat()
    hi = (days[-1] + timedelta(days=MATCH_DAYS)).isoformat()
    candidates = conn.execute(
        "SELECT b.id, b.txn_date FROM bank_transactions b WHERE b.institution = ? "
        "AND b.account = ? AND b.amount_cents = ? AND b.txn_date BETWEEN ? AND ? "
        "AND NOT EXISTS (SELECT 1 FROM plaid_transactions p WHERE p.bank_txn_id = b.id)",
        (account.institution, account.name, amount_cents, lo, hi),
    ).fetchall()
    best: tuple[int, int] | None = None
    for row in candidates:
        if row["id"] in claimed:
            continue
        distance = min(abs((date.fromisoformat(row["txn_date"]) - d).days) for d in days)
        if best is None or (distance, row["id"]) < best:
            best = (distance, row["id"])
    return None if best is None else best[1]


def plan(
    conn: sqlite3.Connection,
    accounts: list[AccountConfig],
    exclude_patterns: list[str],
    live_only: bool = True,
) -> list[Action]:
    """Work out what applying the mirrored Plaid rows would do (no writes).

    Args:
        conn: Open connection.
        accounts: Configured accounts.
        exclude_patterns: ``[exclude]`` patterns from rules.toml.
        live_only: Only consider items switched to live (``False`` gives the
            dry-run preview for every item).

    Returns:
        Planned actions in the order they would be applied.
    """
    by_name = {a.name: a for a in accounts}
    live_clause = "AND i.live = 1" if live_only else ""
    rows = conn.execute(
        "SELECT p.*, a.app_account, a.start_date, "
        "(SELECT kind FROM plaid_links k WHERE k.bank_txn_id = p.bank_txn_id) AS link_kind "
        "FROM plaid_transactions p JOIN plaid_accounts a ON a.account_id = p.account_id "
        "JOIN plaid_items i ON i.item_id = a.item_id "
        f"WHERE a.app_account IS NOT NULL {live_clause} "
        "ORDER BY p.removed, p.txn_date, p.transaction_id"
    ).fetchall()
    by_id = {r["transaction_id"]: r for r in rows}
    actions: list[Action] = []
    claimed: set[int] = set()
    handed_over: set[str] = set()

    def act(kind: str, r: sqlite3.Row, bank_id: int | None = None) -> None:
        actions.append(
            Action(
                kind=kind,
                plaid_id=r["transaction_id"],
                account=r["app_account"],
                txn_date=r["txn_date"],
                name=r["name"],
                amount_cents=r["amount_cents"],
                pending=bool(r["pending"]),
                bank_txn_id=bank_id,
            )
        )

    for r in rows:
        account = by_name.get(r["app_account"])
        if account is None:
            continue
        if r["removed"]:
            if r["bank_txn_id"] is not None and r["transaction_id"] not in handed_over:
                act("remove" if r["link_kind"] == "created" else "unlink", r, r["bank_txn_id"])
            continue
        if r["bank_txn_id"] is not None:
            if r["link_kind"] == "created" and _drifted(conn, r):
                act("update", r, r["bank_txn_id"])
            continue
        pending_row = by_id.get(r["pending_transaction_id"] or "")
        if pending_row is not None and pending_row["bank_txn_id"] is not None:
            handed_over.add(pending_row["transaction_id"])
            act("posted", r, pending_row["bank_txn_id"])
            continue
        match = _find_match(
            conn, account, r["amount_cents"], [r["txn_date"], r["posted_date"]], claimed
        )
        if match is not None:
            claimed.add(match)
            act("match", r, match)
        elif r["start_date"] and r["txn_date"] < r["start_date"]:
            act("history", r)
        elif _excluded(r["name"], r["pfc_detailed"], exclude_patterns):
            act("excluded", r)
        else:
            act("new", r)
    return actions


def _drifted(conn: sqlite3.Connection, r: sqlite3.Row) -> bool:
    bank = conn.execute(
        "SELECT txn_date, amount_cents FROM bank_transactions WHERE id = ?", (r["bank_txn_id"],)
    ).fetchone()
    return bank is not None and (
        bank["txn_date"] != r["txn_date"] or bank["amount_cents"] != r["amount_cents"]
    )


def _next_occurrence(conn: sqlite3.Connection, key: str) -> int:
    current = conn.execute(
        "SELECT MAX(occurrence) FROM bank_transactions WHERE identity_key = ?", (key,)
    ).fetchone()[0]
    return (current or 0) + 1


def _set_amount(conn: sqlite3.Connection, bank_id: int, txn_date: str, amount_cents: int) -> None:
    conn.execute(
        "UPDATE bank_transactions SET txn_date = ?, amount_cents = ? WHERE id = ?",
        (txn_date, amount_cents, bank_id),
    )
    # Keep an unsplit row's single line item in step (tips, FX, holds).
    items = conn.execute("SELECT id FROM line_items WHERE bank_txn_id = ?", (bank_id,)).fetchall()
    if len(items) == 1:
        conn.execute(
            "UPDATE line_items SET amount_cents = ?, is_return = ? WHERE id = ?",
            (amount_cents, int(amount_cents > 0), items[0]["id"]),
        )


def apply(
    conn: sqlite3.Connection,
    accounts: list[AccountConfig],
    app_rules: list[MerchantRule],
    rules: list[MerchantRule],
    exclude_patterns: list[str],
    username: str | None,
) -> ApplyResult:
    """Apply mirrored Plaid rows from live items to the books.

    Args:
        conn: Open connection.
        accounts: Configured accounts.
        app_rules: Rules created in the app.
        rules: rules.toml rules.
        exclude_patterns: ``[exclude]`` patterns.
        username: Acting user (``None`` for the scheduler).

    Returns:
        An :class:`ApplyResult`.
    """
    from expense_tracker.ingest import categorize_by_rules

    by_name = {a.name: a for a in accounts}
    actions = plan(conn, accounts, exclude_patterns, live_only=True)
    result = ApplyResult(actions=actions)
    for a in actions:
        result.counts[a.kind] = result.counts.get(a.kind, 0) + 1
    if not any(a.kind != "history" for a in actions):
        return result
    with conn:
        import_id = db.create_import(conn, "plaid", "bank sync", None, username)
        n_new = 0
        recurring: set[str] | None = None
        for a in actions:
            if a.kind == "history":
                continue
            if a.kind in ("remove", "unlink"):
                conn.execute(
                    "UPDATE plaid_transactions SET bank_txn_id = NULL WHERE transaction_id = ?",
                    (a.plaid_id,),
                )
                if a.kind == "remove":
                    conn.execute("DELETE FROM bank_transactions WHERE id = ?", (a.bank_txn_id,))
                continue
            if a.kind == "update":
                _set_amount(conn, a.bank_txn_id, a.txn_date, a.amount_cents)
                continue
            if a.kind == "posted":
                kind = conn.execute(
                    "SELECT kind FROM plaid_links WHERE bank_txn_id = ?", (a.bank_txn_id,)
                ).fetchone()
                conn.execute(
                    "UPDATE plaid_transactions SET bank_txn_id = NULL "
                    "WHERE bank_txn_id = ? AND transaction_id != ?",
                    (a.bank_txn_id, a.plaid_id),
                )
                _link(conn, a.plaid_id, a.bank_txn_id, kind["kind"] if kind else "created")
                if kind is None or kind["kind"] == "created":
                    _set_amount(conn, a.bank_txn_id, a.txn_date, a.amount_cents)
                continue
            if a.kind == "match":
                _link(conn, a.plaid_id, a.bank_txn_id, "matched")
                continue
            # new / excluded
            account = by_name[a.account]
            amount = Decimal(a.amount_cents) / 100
            txn = Transaction(
                transaction_id=f"plaid:{a.plaid_id}",
                date=date.fromisoformat(a.txn_date),
                merchant=a.name,
                description="",
                amount=amount,
                institution=account.institution,
                account=account.name,
            )
            key = identity_key(txn.institution, txn.account, txn.date, txn.merchant, amount)
            status = "excluded" if a.kind == "excluded" else "active"
            bank_id = db.insert_bank_transaction(
                conn,
                KeyedTransaction(txn, key, _next_occurrence(conn, key)),
                import_id,
                status=status,
            )
            _link(conn, a.plaid_id, bank_id, "created")
            n_new += 1
            if status == "active":
                merchant_name = conn.execute(
                    "SELECT merchant_name FROM plaid_transactions WHERE transaction_id = ?",
                    (a.plaid_id,),
                ).fetchone()[0]
                category, subcategory = categorize_by_rules(
                    a.name, merchant_name or "", app_rules, rules
                )
                if recurring is None:
                    recurring = db.recurring_merchants(conn)
                conn.execute(
                    "INSERT INTO line_items (bank_txn_id, seq, merchant, description, "
                    "amount_cents, category, subcategory, is_return, is_recurring, "
                    "categorized_by, updated_at) "
                    "VALUES (?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        bank_id,
                        a.name,
                        merchant_name or "",
                        a.amount_cents,
                        category,
                        subcategory,
                        int(a.amount_cents > 0),
                        # A merchant that recurred before still recurs.
                        int(db.merchant_key(a.name) in recurring),
                        "rule" if category != UNCATEGORIZED else "import",
                        db.now_iso(),
                    ),
                )
        db.finish_import(conn, import_id, n_new, len(actions) - n_new)
        summary = ", ".join(f"{v} {k}" for k, v in sorted(result.counts.items()))
        db.audit(conn, username, "plaid-sync", summary)
    return result


def _link(conn: sqlite3.Connection, plaid_id: str, bank_id: int, kind: str) -> None:
    conn.execute(
        "UPDATE plaid_transactions SET bank_txn_id = ? WHERE transaction_id = ?",
        (bank_id, plaid_id),
    )
    conn.execute(
        "INSERT INTO plaid_links (bank_txn_id, kind) VALUES (?, ?) "
        "ON CONFLICT(bank_txn_id) DO UPDATE SET kind = excluded.kind",
        (bank_id, kind),
    )


def find_plaid_row_for_csv(
    conn: sqlite3.Connection,
    institution: str,
    account: str,
    txn_date: date,
    amount_cents: int,
    claimed: set[int],
) -> int | None:
    """Find a Plaid-created bank row that a CSV row duplicates.

    Args:
        conn: Open connection.
        institution: CSV row institution.
        account: CSV row account name.
        txn_date: CSV row date.
        amount_cents: CSV row amount.
        claimed: Bank ids already matched by earlier rows of the same file.

    Returns:
        The bank row id, or ``None``.
    """
    lo = (txn_date - timedelta(days=MATCH_DAYS)).isoformat()
    hi = (txn_date + timedelta(days=MATCH_DAYS)).isoformat()
    rows = conn.execute(
        "SELECT b.id, b.txn_date FROM bank_transactions b "
        "JOIN plaid_links k ON k.bank_txn_id = b.id AND k.kind = 'created' "
        "WHERE b.institution = ? AND b.account = ? AND b.amount_cents = ? "
        "AND b.txn_date BETWEEN ? AND ?",
        (institution, account, amount_cents, lo, hi),
    ).fetchall()
    best = None
    for row in rows:
        if row["id"] in claimed:
            continue
        distance = abs((date.fromisoformat(row["txn_date"]) - txn_date).days)
        if best is None or (distance, row["id"]) < best:
            best = (distance, row["id"])
    return None if best is None else best[1]


def adopt_csv_identity(
    conn: sqlite3.Connection, bank_id: int, row: KeyedTransaction, import_id: int
) -> None:
    """Re-key a Plaid-created bank row to the CSV row that duplicates it.

    The CSV's merchant text and identity become canonical (so re-uploads
    match exactly and rules.toml patterns apply); the Plaid link remains,
    now as ``matched``.

    Args:
        conn: Open connection.
        bank_id: Plaid-created bank row.
        row: The matching keyed CSV row.
        import_id: The CSV import.
    """
    txn = row.transaction
    try:
        conn.execute(
            "UPDATE bank_transactions SET merchant = ?, description = ?, txn_date = ?, "
            "identity_key = ?, occurrence = ? WHERE id = ?",
            (txn.merchant, txn.description, txn.date.isoformat(), row.key, row.occurrence, bank_id),
        )
    except sqlite3.IntegrityError:
        # That identity slot is taken (unusual repeats); keep Plaid's key.
        conn.execute(
            "UPDATE bank_transactions SET merchant = ?, description = ? WHERE id = ?",
            (txn.merchant, txn.description, bank_id),
        )
    conn.execute(
        "UPDATE line_items SET merchant = ?, description = ? "
        "WHERE bank_txn_id = ? AND seq = 0 AND categorized_by != 'user'",
        (txn.merchant, txn.description, bank_id),
    )
    conn.execute("UPDATE plaid_links SET kind = 'matched' WHERE bank_txn_id = ?", (bank_id,))
    db.add_legacy_id(conn, txn.transaction_id, bank_id)
