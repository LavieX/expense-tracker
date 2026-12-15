"""SQLite storage for the Budget app (schema, migrations, small repository).

The database is the app's source of truth. It separates what the **bank**
reported from how we **categorize** it:

* ``bank_transactions`` -- one row per real bank charge/credit, identified
  by ``(identity_key, occurrence)`` (see :mod:`expense_tracker.identity`).
  ``status`` says whether it counts toward spending.
* ``line_items`` -- the categorized pieces of a bank transaction: one item
  for an ordinary charge, several for an enriched Amazon/Target split.
* ``legacy_ids`` -- every legacy position-based ``transaction_id`` that
  ever pointed at a bank row (lets old output CSVs and enrichment caches
  find their row).
* ``imports`` -- one row per ingested file, for audit and undo.
* ``budgets`` / ``category_settings`` -- forward-looking budgets and the
  per-category rollover flag (used from phase 2 on).

Money is stored as signed integer cents, dates as ISO ``YYYY-MM-DD`` text.
Migrations are numbered SQL scripts tracked with ``PRAGMA user_version``.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from expense_tracker.identity import KeyedTransaction, amount_to_cents

DEFAULT_DB_PATH = "data/budget.db"

#: Bank-row statuses. Only ``active`` rows count toward spending.
STATUSES = ("active", "excluded", "dropped", "unprocessed")

_MIGRATIONS: list[str] = [
    # 1 -- initial schema
    """
    CREATE TABLE imports (
        id           INTEGER PRIMARY KEY,
        source       TEXT NOT NULL,          -- history | web | slack | cli
        filename     TEXT,
        sha256       TEXT,
        imported_by  TEXT,
        created_at   TEXT NOT NULL,
        n_rows       INTEGER NOT NULL DEFAULT 0,
        n_new        INTEGER NOT NULL DEFAULT 0,
        n_existing   INTEGER NOT NULL DEFAULT 0,
        undone_at    TEXT
    );

    CREATE TABLE bank_transactions (
        id            INTEGER PRIMARY KEY,
        institution   TEXT NOT NULL,
        account       TEXT NOT NULL,
        txn_date      TEXT NOT NULL,
        merchant      TEXT NOT NULL,
        description   TEXT NOT NULL,
        amount_cents  INTEGER NOT NULL,
        identity_key  TEXT NOT NULL,
        occurrence    INTEGER NOT NULL,
        status        TEXT NOT NULL DEFAULT 'unprocessed'
                      CHECK (status IN ('active', 'excluded', 'dropped', 'unprocessed')),
        import_id     INTEGER REFERENCES imports(id),
        UNIQUE (identity_key, occurrence)
    );
    CREATE INDEX ix_bank_txn_date ON bank_transactions (txn_date);

    CREATE TABLE legacy_ids (
        legacy_id    TEXT PRIMARY KEY,
        bank_txn_id  INTEGER NOT NULL REFERENCES bank_transactions(id) ON DELETE CASCADE
    );

    CREATE TABLE line_items (
        id              INTEGER PRIMARY KEY,
        bank_txn_id     INTEGER NOT NULL REFERENCES bank_transactions(id) ON DELETE CASCADE,
        seq             INTEGER NOT NULL,     -- 0 = whole charge; 1..n = split items
        merchant        TEXT NOT NULL,
        description     TEXT NOT NULL,
        amount_cents    INTEGER NOT NULL,
        category        TEXT NOT NULL,
        subcategory     TEXT NOT NULL DEFAULT '',
        is_return       INTEGER NOT NULL DEFAULT 0,
        is_recurring    INTEGER NOT NULL DEFAULT 0,
        source          TEXT NOT NULL DEFAULT '',
        categorized_by  TEXT NOT NULL DEFAULT 'import',   -- import | rule | llm | user
        updated_by      TEXT,
        updated_at      TEXT,
        UNIQUE (bank_txn_id, seq)
    );
    CREATE INDEX ix_line_items_category ON line_items (category, subcategory);

    CREATE TABLE category_settings (
        category  TEXT PRIMARY KEY,
        rollover  INTEGER NOT NULL DEFAULT 0
    );

    CREATE TABLE budgets (
        id            INTEGER PRIMARY KEY,
        month         TEXT NOT NULL,             -- YYYY-MM
        category      TEXT NOT NULL,
        subcategory   TEXT NOT NULL DEFAULT '',  -- '' = whole category
        amount_cents  INTEGER NOT NULL,
        UNIQUE (month, category, subcategory)
    );
    """,
    # 2 -- web app: users, app-made rules, audit log, staged uploads
    """
    CREATE TABLE users (
        id             INTEGER PRIMARY KEY,
        username       TEXT NOT NULL UNIQUE,
        display_name   TEXT NOT NULL,
        password_hash  TEXT NOT NULL,
        created_at     TEXT NOT NULL
    );

    CREATE TABLE app_rules (
        id           INTEGER PRIMARY KEY,
        pattern      TEXT NOT NULL UNIQUE,
        category     TEXT NOT NULL,
        subcategory  TEXT NOT NULL DEFAULT '',
        created_by   TEXT,
        created_at   TEXT NOT NULL
    );

    CREATE TABLE audit_log (
        id        INTEGER PRIMARY KEY,
        at        TEXT NOT NULL,
        username  TEXT,
        action    TEXT NOT NULL,
        detail    TEXT
    );

    CREATE TABLE staged_uploads (
        token       TEXT PRIMARY KEY,
        created_by  TEXT,
        created_at  TEXT NOT NULL,
        account     TEXT NOT NULL,
        filename    TEXT NOT NULL,
        content     BLOB NOT NULL
    );

    CREATE INDEX ix_bank_import ON bank_transactions (import_id);
    """,
    # 3 -- Plaid bank feeds (see plaid.py)
    """
    CREATE TABLE plaid_items (
        id                INTEGER PRIMARY KEY,
        item_id           TEXT NOT NULL UNIQUE,
        access_token      TEXT NOT NULL,
        institution_id    TEXT,
        institution_name  TEXT,
        cursor            TEXT,
        live              INTEGER NOT NULL DEFAULT 0,
        created_by        TEXT,
        created_at        TEXT NOT NULL,
        last_sync_at      TEXT,
        last_error        TEXT
    );

    CREATE TABLE plaid_accounts (
        account_id   TEXT PRIMARY KEY,
        item_id      TEXT NOT NULL REFERENCES plaid_items(item_id) ON DELETE CASCADE,
        name         TEXT NOT NULL DEFAULT '',
        mask         TEXT NOT NULL DEFAULT '',
        type         TEXT NOT NULL DEFAULT '',
        subtype      TEXT NOT NULL DEFAULT '',
        app_account  TEXT,               -- configured account name; NULL = ignored
        start_date   TEXT                -- first date Plaid may create rows
    );

    CREATE TABLE plaid_transactions (
        transaction_id          TEXT PRIMARY KEY,
        account_id              TEXT NOT NULL,
        txn_date                TEXT NOT NULL,   -- authorized date (matches CSVs)
        posted_date             TEXT NOT NULL,
        name                    TEXT NOT NULL,
        merchant_name           TEXT NOT NULL DEFAULT '',
        amount_cents            INTEGER NOT NULL, -- our sign: negative = spending
        pending                 INTEGER NOT NULL DEFAULT 0,
        pending_transaction_id  TEXT,
        pfc_detailed            TEXT NOT NULL DEFAULT '',
        removed                 INTEGER NOT NULL DEFAULT 0,
        bank_txn_id             INTEGER REFERENCES bank_transactions(id) ON DELETE SET NULL,
        updated_at              TEXT NOT NULL
    );
    CREATE INDEX ix_plaid_txn_bank ON plaid_transactions (bank_txn_id);
    CREATE INDEX ix_plaid_txn_account ON plaid_transactions (account_id);

    -- How a bank row relates to Plaid: 'created' by Plaid, or 'matched' to a
    -- row from a CSV (the CSV's identity is canonical for matched rows).
    CREATE TABLE plaid_links (
        bank_txn_id  INTEGER PRIMARY KEY REFERENCES bank_transactions(id) ON DELETE CASCADE,
        kind         TEXT NOT NULL CHECK (kind IN ('created', 'matched'))
    );
    """,
    # 4: returns and reimbursements
    """
    -- Reimbursable: someone else will pay this back, so it doesn't count
    -- toward budgets (nor does the credit that later pays it back).
    ALTER TABLE line_items ADD COLUMN reimbursable INTEGER NOT NULL DEFAULT 0;

    -- A credit (refund, reimbursement) paying back a purchased line item.
    -- The credit takes the item's category so the two net out.
    CREATE TABLE credit_links (
        credit_bank_id   INTEGER PRIMARY KEY
                         REFERENCES bank_transactions(id) ON DELETE CASCADE,
        expense_item_id  INTEGER NOT NULL REFERENCES line_items(id) ON DELETE CASCADE,
        kind             TEXT NOT NULL CHECK (kind IN ('return', 'reimbursement')),
        matched_by       TEXT NOT NULL CHECK (matched_by IN ('auto', 'user')),
        prev_status      TEXT,          -- credit's status before linking (restored on unlink)
        created_item     INTEGER NOT NULL DEFAULT 0,  -- linking created its line item
        created_by       TEXT,
        created_at       TEXT NOT NULL
    );
    CREATE INDEX ix_credit_links_expense ON credit_links (expense_item_id);
    """,
]


def schema_version(conn: sqlite3.Connection) -> int:
    """Return the database's applied migration count.

    Args:
        conn: Open SQLite connection.

    Returns:
        The ``PRAGMA user_version`` value.
    """
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def migrate(conn: sqlite3.Connection) -> int:
    """Apply any pending migrations.

    Args:
        conn: Open SQLite connection.

    Returns:
        The schema version after migrating.
    """
    version = schema_version(conn)
    for number, script in enumerate(_MIGRATIONS[version:], start=version + 1):
        with conn:
            conn.executescript(script)
            conn.execute(f"PRAGMA user_version = {number}")
    return schema_version(conn)


def connect(path: Path | str) -> sqlite3.Connection:
    """Open (creating if needed) and migrate the database at *path*.

    Args:
        path: Database file path; parent directories are created.

    Returns:
        A connection with foreign keys on, WAL journaling, and
        :class:`sqlite3.Row` rows.
    """
    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # One connection per request, but FastAPI may create it in a worker thread
    # and use it on the event loop, so same-thread checking must be off.
    conn = sqlite3.connect(db_path, check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    migrate(conn)
    return conn


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def existing_counts(conn: sqlite3.Connection, keys: set[str]) -> dict[str, int]:
    """Count stored bank rows per identity key.

    Args:
        conn: Open connection.
        keys: Identity keys to look up.

    Returns:
        Mapping of key to stored row count (keys with no rows are omitted).
    """
    counts: dict[str, int] = {}
    key_list = sorted(keys)
    for start in range(0, len(key_list), 500):
        chunk = key_list[start : start + 500]
        marks = ",".join("?" * len(chunk))
        rows = conn.execute(
            f"SELECT identity_key, COUNT(*) FROM bank_transactions "
            f"WHERE identity_key IN ({marks}) GROUP BY identity_key",
            chunk,
        )
        counts.update({key: n for key, n in rows})
    return counts


def create_import(
    conn: sqlite3.Connection,
    source: str,
    filename: str | None = None,
    sha256: str | None = None,
    imported_by: str | None = None,
) -> int:
    """Record a new import and return its id.

    Args:
        conn: Open connection.
        source: ``history``, ``web``, ``slack`` or ``cli``.
        filename: Original file name, if any.
        sha256: Hex digest of the file contents, if any.
        imported_by: User who performed the import, if known.

    Returns:
        The new ``imports.id``.
    """
    cur = conn.execute(
        "INSERT INTO imports (source, filename, sha256, imported_by, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (source, filename, sha256, imported_by, _now()),
    )
    return int(cur.lastrowid)


def finish_import(conn: sqlite3.Connection, import_id: int, n_new: int, n_existing: int) -> None:
    """Store an import's row counts.

    Args:
        conn: Open connection.
        import_id: Import to update.
        n_new: Rows inserted.
        n_existing: Rows that were already stored.
    """
    conn.execute(
        "UPDATE imports SET n_rows = ?, n_new = ?, n_existing = ? WHERE id = ?",
        (n_new + n_existing, n_new, n_existing, import_id),
    )


def insert_bank_transaction(
    conn: sqlite3.Connection,
    row: KeyedTransaction,
    import_id: int | None,
    status: str = "unprocessed",
) -> int:
    """Insert one bank row and return its id.

    Args:
        conn: Open connection.
        row: Keyed transaction to store.
        import_id: Import that introduced it.
        status: Initial status (one of :data:`STATUSES`).

    Returns:
        The new ``bank_transactions.id``.
    """
    txn = row.transaction
    cur = conn.execute(
        "INSERT INTO bank_transactions (institution, account, txn_date, merchant, description, "
        "amount_cents, identity_key, occurrence, status, import_id) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            txn.institution,
            txn.account,
            txn.date.isoformat(),
            txn.merchant,
            txn.description,
            amount_to_cents(txn.amount),
            row.key,
            row.occurrence,
            status,
            import_id,
        ),
    )
    return int(cur.lastrowid)


def bank_txn_id_for(conn: sqlite3.Connection, key: str, occurrence: int) -> int | None:
    """Look up a stored bank row by identity.

    Args:
        conn: Open connection.
        key: Identity key.
        occurrence: Occurrence number.

    Returns:
        The row id, or ``None`` if not stored.
    """
    found = conn.execute(
        "SELECT id FROM bank_transactions WHERE identity_key = ? AND occurrence = ?",
        (key, occurrence),
    ).fetchone()
    return int(found[0]) if found else None


def add_legacy_id(conn: sqlite3.Connection, legacy_id: str, bank_txn_id: int) -> None:
    """Map a legacy position-based transaction id to a bank row.

    The first mapping wins; re-adding an existing legacy id is a no-op.

    Args:
        conn: Open connection.
        legacy_id: Legacy 12-char ``transaction_id``.
        bank_txn_id: Target bank row.
    """
    conn.execute(
        "INSERT OR IGNORE INTO legacy_ids (legacy_id, bank_txn_id) VALUES (?, ?)",
        (legacy_id, bank_txn_id),
    )


def bank_txn_for_legacy(conn: sqlite3.Connection, legacy_id: str) -> int | None:
    """Resolve a legacy transaction id to a bank row id.

    Args:
        conn: Open connection.
        legacy_id: Legacy ``transaction_id``.

    Returns:
        The bank row id, or ``None`` if unknown.
    """
    found = conn.execute(
        "SELECT bank_txn_id FROM legacy_ids WHERE legacy_id = ?", (legacy_id,)
    ).fetchone()
    return int(found[0]) if found else None


def monthly_totals(conn: sqlite3.Connection) -> dict[str, int]:
    """Sum active line items per month (by bank transaction date).

    Args:
        conn: Open connection.

    Returns:
        Mapping of ``YYYY-MM`` to signed total cents.
    """
    rows = conn.execute(
        "SELECT substr(b.txn_date, 1, 7) AS month, SUM(li.amount_cents) "
        "FROM line_items li JOIN bank_transactions b ON b.id = li.bank_txn_id "
        "WHERE b.status = 'active' GROUP BY month ORDER BY month"
    )
    return {month: int(total) for month, total in rows}


def audit(conn: sqlite3.Connection, username: str | None, action: str, detail: str = "") -> None:
    """Append an entry to the audit log.

    Args:
        conn: Open connection.
        username: Acting user, if any.
        action: Short verb, e.g. ``recategorize``.
        detail: Free-text detail.
    """
    conn.execute(
        "INSERT INTO audit_log (at, username, action, detail) VALUES (?, ?, ?, ?)",
        (_now(), username, action, detail),
    )


def merchant_key(merchant: str) -> str:
    """*merchant* compared loosely: case and runs of whitespace ignored.

    Bank CSVs and Plaid spell the same merchant with different spacing
    (``"MORTG PYMT  ID:"`` vs ``"MORTG PYMT ID:"``).
    """
    return " ".join(merchant.split()).casefold()


def recurring_merchants(conn: sqlite3.Connection) -> set[str]:
    """:func:`merchant_key` of every merchant with a line item marked recurring."""
    return {
        merchant_key(m)
        for (m,) in conn.execute(
            "SELECT DISTINCT b.merchant FROM line_items li "
            "JOIN bank_transactions b ON b.id = li.bank_txn_id WHERE li.is_recurring = 1"
        )
    }


def now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string (seconds precision)."""
    return _now()
