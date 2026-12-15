"""Budget web app: dashboard, transactions, budgets, reports, imports.

Run with ``uvicorn expense_tracker.web.app:create_app --factory``. Settings come
from the environment (see :class:`Settings`).

Note: no ``from __future__ import annotations`` here -- FastAPI resolves the
``Annotated`` dependency aliases defined inside :func:`create_app` at runtime,
which string annotations would break.
"""

import calendar
import contextlib
import logging
import os
import secrets
import shutil
import sqlite3
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from expense_tracker import credits, db, enrich_app, ingest, plaid
from expense_tracker.budgeting import add_months, month_progress, suggest_budget
from expense_tracker.config import load_categories, load_config, load_exclude_patterns, load_rules
from expense_tracker.taxonomy import validate_category_choice
from expense_tracker.web import auth, month_report, queries

logger = logging.getLogger(__name__)

HERE = Path(__file__).parent
NON_SPEND_CATEGORIES = {"Income"}
UNCATEGORIZED = "Uncategorized"


@dataclass
class Settings:
    """App settings, normally read from the environment.

    Attributes:
        root: Project directory holding ``config.toml``, ``rules.toml`` and
            ``categories.toml`` (``BUDGET_ROOT``, default cwd).
        db_path: SQLite database (``BUDGET_DB``, default
            ``<root>/data/budget.db``).
        secret: Session-signing secret (``BUDGET_SECRET``; random per
            process when unset, which logs everyone out on restart).
        plaid_client_id: Plaid ``client_id`` (``PLAID_CLIENT_ID``); bank
            connections are disabled when empty.
        plaid_secret: Plaid secret for ``plaid_env`` (``PLAID_SECRET``, else
            ``PLAID_PROD_SECRET`` / ``PLAID_SANDBOX_SECRET`` by environment).
        plaid_env: ``production`` or ``sandbox`` (``PLAID_ENV``).
        plaid_redirect_uri: OAuth redirect URI registered with Plaid, if any
            (``PLAID_REDIRECT_URI``, e.g. ``https://budget.lab/connections/oauth``).
        plaid_sync_hours: Background sync interval; 0 disables it
            (``PLAID_SYNC_HOURS``, default 4).
        api_token: Bearer token for ``/api/*`` (``BUDGET_API_TOKEN``; the
            API is disabled when empty).
        llm: ``claude`` to categorize new rows with the Claude CLI, or
            ``none`` (``BUDGET_LLM``, default ``claude`` when the CLI is on
            PATH).
        today: Override for "today" (tests).
    """

    root: Path
    db_path: Path
    secret: str
    llm: str = "none"
    today: date | None = None
    https_only: bool = False
    api_token: str = ""
    plaid_client_id: str = ""
    plaid_secret: str = ""
    plaid_env: str = "production"
    plaid_redirect_uri: str = ""
    plaid_sync_hours: float = 4.0
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings from ``BUDGET_*`` environment variables."""
        root = Path(os.environ.get("BUDGET_ROOT", os.getcwd()))
        default_llm = "claude" if shutil.which("claude") else "none"
        plaid_env = os.environ.get("PLAID_ENV", "production")
        per_env = "PLAID_SANDBOX_SECRET" if plaid_env == "sandbox" else "PLAID_PROD_SECRET"
        plaid_secret = os.environ.get("PLAID_SECRET") or os.environ.get(per_env, "")
        return cls(
            root=root,
            db_path=Path(os.environ.get("BUDGET_DB", root / "data" / "budget.db")),
            secret=os.environ.get("BUDGET_SECRET") or secrets.token_hex(32),
            llm=os.environ.get("BUDGET_LLM", default_llm),
            https_only=os.environ.get("BUDGET_HTTPS_ONLY", "") == "1",
            api_token=os.environ.get("BUDGET_API_TOKEN", ""),
            plaid_client_id=os.environ.get("PLAID_CLIENT_ID", ""),
            plaid_secret=plaid_secret,
            plaid_env=plaid_env,
            plaid_redirect_uri=os.environ.get("PLAID_REDIRECT_URI", ""),
            plaid_sync_hours=float(os.environ.get("PLAID_SYNC_HOURS", "4") or 0),
        )


class LoginRequired(Exception):
    """Raised by :func:`current_user` when the session has no user."""


def money(cents: int | None, signed: bool = False) -> str:
    """Format cents as dollars, e.g. ``$1,234.56`` / ``-$12.00``."""
    if cents is None:
        return ""
    sign = "-" if cents < 0 else ("+" if signed and cents > 0 else "")
    return f"{sign}${abs(cents) / 100:,.2f}"


def money0(cents: int | None) -> str:
    """Format cents as whole dollars, e.g. ``$1,235``."""
    if cents is None:
        return ""
    sign = "-" if cents < 0 else ""
    return f"{sign}${abs(cents) / 100:,.0f}"


def ago(iso: str, now: datetime | None = None) -> str:
    """Render an ISO timestamp as ``just now`` / ``5 min ago`` / ``3 h ago`` / ``2 days ago``."""
    try:
        then = datetime.fromisoformat(iso)
    except (TypeError, ValueError):
        return str(iso)
    if then.tzinfo is None:
        then = then.replace(tzinfo=UTC)
    seconds = ((now or datetime.now(UTC)) - then).total_seconds()
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{int(seconds // 60)} min ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)} h ago"
    return f"{int(seconds // 86400)} days ago"


def parse_dollars(text: str) -> int | None:
    """Parse a dollar amount typed into a form into cents (None if blank)."""
    cleaned = (text or "").strip().replace("$", "").replace(",", "")
    if not cleaned:
        return None
    try:
        return int((Decimal(cleaned) * 100).quantize(Decimal("1")))
    except InvalidOperation as exc:
        raise ValueError(f"not a dollar amount: {text!r}") from exc


def month_label(month: str) -> str:
    """``2026-11`` -> ``Nov 2026``."""
    year, mon = month.split("-")
    return f"{calendar.month_abbr[int(mon)]} {year}"


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create the FastAPI application.

    Args:
        settings: App settings; read from the environment when omitted.

    Returns:
        The configured app.
    """
    settings = settings or Settings.from_env()
    app = FastAPI(title="Budget", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        SessionMiddleware,
        secret_key=settings.secret,
        same_site="lax",
        https_only=settings.https_only,
        max_age=60 * 60 * 24 * 30,
    )
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.filters["money"] = money
    templates.env.filters["money0"] = money0
    templates.env.filters["month_label"] = month_label
    templates.env.filters["ago"] = ago
    templates.env.globals["add_months"] = add_months

    # Ensure schema exists at startup.
    db.connect(settings.db_path).close()
    llm_lock = threading.Lock()

    def today() -> date:
        return settings.today or date.today()

    def get_conn() -> Iterator[sqlite3.Connection]:
        conn = db.connect(settings.db_path)
        try:
            yield conn
        finally:
            conn.close()

    Conn = Annotated[sqlite3.Connection, Depends(get_conn)]

    def current_user(request: Request) -> str:
        user = request.session.get("user")
        if not user:
            raise LoginRequired
        return user

    User = Annotated[str, Depends(current_user)]

    def taxonomy() -> list[dict]:
        return load_categories(settings.root)

    def category_names() -> list[str]:
        return [c["name"] for c in taxonomy()]

    def render(request: Request, name: str, **context) -> HTMLResponse:
        context.setdefault("user", request.session.get("user"))
        context.setdefault("display_name", request.session.get("display_name"))
        context.setdefault("flash", request.session.pop("flash", None))
        context.setdefault("today", today())
        return templates.TemplateResponse(request, name, context)

    def flash(request: Request, message: str) -> None:
        request.session["flash"] = message

    def valid_month(month: str | None) -> str:
        current = today().strftime("%Y-%m")
        if not month:
            return current
        try:
            year, mon = month.split("-")
            if len(year) == 4 and 1 <= int(mon) <= 12:
                return f"{int(year):04d}-{int(mon):02d}"
        except ValueError:
            pass
        return current

    @app.exception_handler(LoginRequired)
    async def _login_redirect(request: Request, _exc: LoginRequired) -> Response:
        if request.headers.get("HX-Request"):
            return Response(status_code=401, headers={"HX-Redirect": "/login"})
        return RedirectResponse(f"/login?next={request.url.path}", status_code=303)

    # ------------------------------------------------------------------ auth

    @app.get("/healthz")
    def healthz(conn: Conn) -> JSONResponse:
        conn.execute("SELECT 1").fetchone()
        return JSONResponse({"ok": True, "schema": db.schema_version(conn)})

    @app.get("/login", response_class=HTMLResponse)
    def login_form(request: Request, next: str = "/") -> HTMLResponse:
        return render(request, "login.html", next=next, error=None)

    @app.post("/login", response_model=None)
    def login(
        request: Request,
        conn: Conn,
        username: Annotated[str, Form()],
        password: Annotated[str, Form()],
        next: Annotated[str, Form()] = "/",
    ) -> Response:
        user = auth.authenticate(conn, username, password)
        if user is None:
            return render(request, "login.html", next=next, error="Wrong username or password")
        request.session["user"] = user["username"]
        request.session["display_name"] = user["display_name"]
        target = next if next.startswith("/") and not next.startswith("//") else "/"
        return RedirectResponse(target, status_code=303)

    @app.post("/logout")
    def logout(request: Request) -> RedirectResponse:
        request.session.clear()
        return RedirectResponse("/login", status_code=303)

    @app.get("/account", response_class=HTMLResponse)
    def account_page(request: Request, user: User):
        return render(request, "account.html", error=None)

    @app.post("/account", response_model=None)
    def change_password(
        request: Request,
        conn: Conn,
        user: User,
        current: Annotated[str, Form()],
        new: Annotated[str, Form()],
        confirm: Annotated[str, Form()],
    ) -> Response:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (user,)).fetchone()
        if row is None or auth.authenticate(conn, user, current) is None:
            return render(request, "account.html", error="Current password is wrong")
        if new != confirm:
            return render(request, "account.html", error="New passwords don't match")
        try:
            auth.create_user(conn, user, row["display_name"], new)
        except ValueError as exc:
            return render(request, "account.html", error=str(exc))
        with conn:
            db.audit(conn, user, "password", "changed own password")
        flash(request, "Password changed")
        return RedirectResponse("/", status_code=303)

    # ------------------------------------------------------------- dashboard

    @app.get("/", response_class=HTMLResponse)
    def dashboard(request: Request, conn: Conn, user: User, month: str | None = None):
        month = valid_month(month)
        names = category_names()
        spent_now = queries.spent_by_month_category(conn, month, month)
        extra = sorted({c for _, c in spent_now} - set(names))
        statuses = queries.budget_status(conn, month, names + extra)

        current = today().strftime("%Y-%m")
        days = calendar.monthrange(int(month[:4]), int(month[5:]))[1]
        if month == current:
            progress = month_progress(today().day, days)
        else:
            progress = 1.0 if month < current else 0.0

        spend_rows = [s for c, s in statuses.items() if c not in NON_SPEND_CATEGORIES]
        budgeted = sorted(
            (s for s in spend_rows if s.budget or s.carried_in),
            key=lambda s: -s.available,
        )
        unbudgeted = sorted(
            (s for s in spend_rows if not (s.budget or s.carried_in) and s.spent),
            key=lambda s: -s.spent,
        )
        total_budget = sum(s.available for s in budgeted)
        total_spent = sum(s.spent for s in spend_rows)
        budgeted_spent = sum(s.spent for s in budgeted)
        income = -sum(s.spent for c, s in statuses.items() if c in NON_SPEND_CATEGORIES)

        recurring = queries.expected_recurring(conn, month) if month == current else []
        recurring_total = sum(r.expected_cents for r in recurring)
        forecast = None
        forecast_rows: list[dict] = []
        if month == current and progress > 0:
            forecast_rows = queries.forecast_breakdown(
                conn, month, progress, recurring, NON_SPEND_CATEGORIES
            )
            forecast = sum(r["total"] for r in forecast_rows)

        uncategorized = conn.execute(
            f"SELECT COUNT(*) {queries.ACTIVE_ITEMS} AND li.category = ? "
            "AND substr(b.txn_date, 1, 7) = ?",
            (UNCATEGORIZED, month),
        ).fetchone()[0]
        return render(
            request,
            "dashboard.html",
            month=month,
            budgeted=budgeted,
            unbudgeted=unbudgeted,
            progress=progress,
            total_budget=total_budget,
            total_spent=total_spent,
            budgeted_spent=budgeted_spent,
            income=income,
            recurring=recurring[:12],
            recurring_total=recurring_total,
            forecast=forecast,
            forecast_rows=forecast_rows,
            freshness=queries.account_freshness(conn),
            uncategorized=uncategorized,
            subs=queries.month_subcategories(conn, month),
            has_budgets=queries.first_budget_month(conn) is not None,
        )

    # ---------------------------------------------------------- transactions

    def category_choices() -> list[tuple[str, list[str]]]:
        return [(c["name"], c["subcategories"]) for c in taxonomy()]

    @app.get("/transactions", response_class=HTMLResponse)
    def transactions(
        request: Request,
        conn: Conn,
        user: User,
        month: str | None = None,
        category: str | None = None,
        subcategory: str | None = None,
        account: str | None = None,
        q: str | None = None,
        uncategorized: bool = False,
        all: bool = False,
        excluded: bool = False,
        import_id: int | None = None,
        page: int = 1,
    ):
        f = queries.TxnFilter(
            # A malformed month would match nothing; drop it rather than 500.
            month=month if month and valid_month(month) == month else None,
            category=category or None,
            subcategory=subcategory,
            account=account or None,
            search=(q or "").strip() or None,
            uncategorized=uncategorized,
            include_inactive=all and not excluded,
            only_excluded=excluded,
            import_id=import_id,
            page=max(page, 1),
        )
        rows, total = queries.list_line_items(conn, f)
        accounts = [r[0] for r in conn.execute("SELECT DISTINCT account FROM bank_transactions")]
        filtered = any(
            (
                f.month,
                f.category,
                f.subcategory,
                f.account,
                f.search,
                f.import_id,
                f.uncategorized,
                f.only_excluded,
            )
        )
        return render(
            request,
            "transactions.html",
            rows=rows,
            total=total,
            f=f,
            q=q or "",
            accounts=sorted(accounts),
            choices=category_choices(),
            pages=(total + f.per_page - 1) // f.per_page,
            months=list(reversed(queries.data_months(conn))),
            spent=queries.spent_for_filter(conn, f),
            filtered=filtered,
            llm_enabled=settings.llm == "claude",
            llm_running=llm_lock.locked(),
            llm_last=conn.execute(
                "SELECT at, detail FROM audit_log WHERE action IN "
                "('llm-categorize', 'llm-error') ORDER BY id DESC LIMIT 1"
            ).fetchone(),
            uncategorized=conn.execute(
                "SELECT COUNT(*) FROM line_items li JOIN bank_transactions b "
                "ON b.id = li.bank_txn_id WHERE b.status = 'active' "
                "AND li.category = 'Uncategorized'"
            ).fetchone()[0],
        )

    def _row_context(conn: sqlite3.Connection, item_id: int) -> sqlite3.Row:
        row = queries.line_item_row(conn, item_id)
        if row is None:
            raise HTTPException(404)
        return row

    def render_editor(
        request: Request, conn: sqlite3.Connection, item_id: int, note: str = ""
    ) -> HTMLResponse:
        """The row with its edit panel open."""
        r = _row_context(conn, item_id)
        order = conn.execute(
            "SELECT COUNT(*) AS n, SUM(amount_cents) AS total FROM line_items "
            "WHERE bank_txn_id = ? AND seq > 0",
            (r["bank_txn_id"],),
        ).fetchone()
        same_merchant = conn.execute(
            "SELECT COUNT(*) FROM line_items li JOIN bank_transactions b "
            "ON b.id = li.bank_txn_id WHERE li.seq = 0 AND b.merchant = ? AND li.id != ?",
            (r["bank_merchant"], item_id),
        ).fetchone()[0]
        locked = conn.execute(
            "SELECT 1 FROM credit_links cl JOIN line_items e ON e.id = cl.expense_item_id "
            "WHERE cl.credit_bank_id = ? OR e.bank_txn_id = ?",
            (r["bank_txn_id"], r["bank_txn_id"]),
        ).fetchone()
        return render(
            request,
            "_txn_row.html",
            r=r,
            editing=True,
            choices=category_choices(),
            candidates=credits.credit_candidates(conn, item_id),
            order=order if order["n"] else None,
            same_merchant=same_merchant,
            count_locked=locked is not None,
            note=note,
        )

    @app.get("/transactions/{item_id}/edit", response_class=HTMLResponse)
    def edit_row(request: Request, conn: Conn, user: User, item_id: int):
        return render_editor(request, conn, item_id)

    @app.post("/transactions/{item_id}/unsplit")
    def unsplit_route(request: Request, conn: Conn, user: User, item_id: int) -> Response:
        """Put a split charge back to one line (the next enrich re-splits it)."""
        row = _row_context(conn, item_id)
        try:
            with conn:
                enrich_app.unsplit(conn, row["bank_txn_id"], user)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        # Sibling item rows are on the page too; reload it.
        return Response(status_code=204, headers={"HX-Refresh": "true"})

    @app.post("/bank/{bank_id}/count")
    def count_bank_row(conn: Conn, user: User, bank_id: int) -> Response:
        """Count an excluded bank row that has no line item (e.g. a deposit) as spending."""
        b = conn.execute(
            "SELECT merchant, description, amount_cents, status FROM bank_transactions "
            "WHERE id = ?",
            (bank_id,),
        ).fetchone()
        if b is None:
            raise HTTPException(404)
        if (
            b["status"] != "excluded"
            or conn.execute("SELECT 1 FROM line_items WHERE bank_txn_id = ?", (bank_id,)).fetchone()
        ):
            raise HTTPException(400, "only an excluded row with no line items can be added")
        category, subcategory = ingest.categorize_by_rules(
            b["merchant"], b["description"], ingest.load_app_rules(conn), load_rules(settings.root)
        )
        with conn:
            conn.execute(
                "INSERT INTO line_items (bank_txn_id, seq, merchant, description, amount_cents, "
                "category, subcategory, is_return, categorized_by, updated_by, updated_at) "
                "VALUES (?, 0, ?, '', ?, ?, ?, 0, ?, ?, ?)",
                (
                    bank_id,
                    b["merchant"],
                    b["amount_cents"],
                    category,
                    subcategory,
                    "rule" if category != ingest.UNCATEGORIZED else "import",
                    user,
                    db.now_iso(),
                ),
            )
            conn.execute("UPDATE bank_transactions SET status = 'active' WHERE id = ?", (bank_id,))
            db.audit(conn, user, "set-status", f"bank {bank_id} -> active")
        return Response(status_code=204, headers={"HX-Refresh": "true"})

    @app.post("/transactions/{item_id}/counted", response_class=HTMLResponse)
    def set_counted(
        request: Request,
        conn: Conn,
        user: User,
        item_id: int,
        counted: Annotated[str, Form()] = "",
    ):
        """Exclude a whole bank row from spending (e.g. a transfer), or count it again."""
        row = _row_context(conn, item_id)
        if row["status"] not in ("active", "excluded"):
            raise HTTPException(400, f"can't change a {row['status']} transaction")
        if conn.execute(
            "SELECT 1 FROM credit_links cl JOIN line_items e ON e.id = cl.expense_item_id "
            "WHERE cl.credit_bank_id = ? OR e.bank_txn_id = ?",
            (row["bank_txn_id"], row["bank_txn_id"]),
        ).fetchone():
            raise HTTPException(400, "unlink its refund or reimbursement first")
        status = "active" if counted == "1" else "excluded"
        with conn:
            conn.execute(
                "UPDATE bank_transactions SET status = ? WHERE id = ?",
                (status, row["bank_txn_id"]),
            )
            conn.execute(
                "UPDATE line_items SET updated_by = ?, updated_at = ? WHERE bank_txn_id = ?",
                (user, db.now_iso(), row["bank_txn_id"]),
            )
            db.audit(conn, user, "set-status", f"bank {row['bank_txn_id']} -> {status}")
        note = "Counts toward spending" if status == "active" else "Not counted as spending"
        return render_editor(request, conn, item_id, note)

    @app.post("/transactions/{item_id}/reimbursable", response_class=HTMLResponse)
    def mark_reimbursable(
        request: Request,
        conn: Conn,
        user: User,
        item_id: int,
        flag: Annotated[str, Form()] = "",
    ):
        row = _row_context(conn, item_id)
        if row["amount_cents"] >= 0:
            raise HTTPException(400, "only purchases can be reimbursable")
        with conn:
            credits.set_reimbursable(conn, item_id, flag == "1", user)
        note = "Won't count toward budgets" if flag == "1" else "Counts toward budgets again"
        return render_editor(request, conn, item_id, note)

    @app.post("/transactions/{item_id}/link", response_class=HTMLResponse)
    def link_credit_route(
        request: Request,
        conn: Conn,
        user: User,
        item_id: int,
        credit_bank_id: Annotated[int, Form()],
        kind: Annotated[str, Form()] = "reimbursement",
    ):
        if kind not in ("return", "reimbursement"):
            raise HTTPException(400, "kind must be return or reimbursement")
        try:
            with conn:
                credits.link_credit(conn, credit_bank_id, item_id, kind, "user", user)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return render_editor(request, conn, item_id, "Linked")

    @app.post("/transactions/{item_id}/unlink", response_class=HTMLResponse)
    def unlink_credit_route(
        request: Request,
        conn: Conn,
        user: User,
        item_id: int,
        credit_bank_id: Annotated[int, Form()],
    ):
        with conn:
            credits.unlink_credit(conn, credit_bank_id, user)
        if queries.line_item_row(conn, item_id) is None:
            return HTMLResponse("")  # the credit's own row went away with the link
        return render_editor(request, conn, item_id, "Unlinked")

    @app.get("/transactions/{item_id}/row", response_class=HTMLResponse)
    def show_row(request: Request, conn: Conn, user: User, item_id: int):
        return render(request, "_txn_row.html", r=_row_context(conn, item_id))

    @app.post("/transactions/{item_id}/category", response_class=HTMLResponse)
    def recategorize(
        request: Request,
        conn: Conn,
        user: User,
        item_id: int,
        category: Annotated[str, Form()] = "",
        subcategory: Annotated[str, Form()] = "",
        choice: Annotated[str, Form()] = "",
        apply_all: Annotated[str | None, Form()] = None,
    ):
        if choice:  # older single-select form: "Category|Subcategory"
            category, _, subcategory = choice.partition("|")
        ok, message = validate_category_choice(category, subcategory, taxonomy())
        if not ok:
            raise HTTPException(400, message)
        row = _row_context(conn, item_id)
        changed = 1
        with conn:
            conn.execute(
                "UPDATE line_items SET category = ?, subcategory = ?, categorized_by = 'user', "
                "updated_by = ?, updated_at = ? WHERE id = ?",
                (category, subcategory, user, db.now_iso(), item_id),
            )
            if apply_all and row["seq"] == 0:
                pattern = row["bank_merchant"]
                conn.execute(
                    "INSERT INTO app_rules (pattern, category, subcategory, created_by, "
                    "created_at) VALUES (?, ?, ?, ?, ?) ON CONFLICT(pattern) DO UPDATE SET "
                    "category = excluded.category, subcategory = excluded.subcategory, "
                    "created_by = excluded.created_by, created_at = excluded.created_at",
                    (pattern, category, subcategory, user, db.now_iso()),
                )
                changed += conn.execute(
                    "UPDATE line_items SET category = ?, subcategory = ?, "
                    "categorized_by = 'user', updated_by = ?, updated_at = ? "
                    "WHERE seq = 0 AND id != ? AND bank_txn_id IN "
                    "(SELECT id FROM bank_transactions WHERE merchant = ?)",
                    (category, subcategory, user, db.now_iso(), item_id, pattern),
                ).rowcount
            db.audit(
                conn,
                user,
                "recategorize",
                f"item {item_id} ({row['bank_merchant']}) -> {category}:{subcategory}"
                + (f"; rule + {changed - 1} other rows" if apply_all else ""),
            )
        return render(
            request,
            "_txn_row.html",
            r=_row_context(conn, item_id),
            choices=category_choices(),
            note=f"Updated {changed} row(s)" if changed > 1 else "Saved",
        )

    def _run_llm(username: str) -> None:
        """Categorize pending items; the caller holds ``llm_lock``."""
        try:
            from expense_tracker.llm import ClaudeCodeAdapter

            cats = taxonomy()

            def valid(category: str, subcategory: str) -> tuple[str, str]:
                if not validate_category_choice(category, "", cats)[0]:
                    return UNCATEGORIZED, ""
                if subcategory and not validate_category_choice(category, subcategory, cats)[0]:
                    return category, ""
                return category, subcategory

            conn = db.connect(settings.db_path)
            try:
                done = ingest.categorize_pending_with_llm(
                    conn, ClaudeCodeAdapter().categorize_batch, cats, valid
                )
                with conn:
                    db.audit(conn, username, "llm-categorize", f"{done} line items")
            finally:
                conn.close()
        except Exception as exc:  # noqa: BLE001 -- background job must never crash the app
            logger.exception("LLM categorization failed")
            with contextlib.suppress(Exception):
                conn = db.connect(settings.db_path)
                with conn:
                    db.audit(conn, username, "llm-error", str(exc)[:200])
                conn.close()
        finally:
            llm_lock.release()

    def start_llm(username: str) -> bool:
        if settings.llm != "claude" or not llm_lock.acquire(blocking=False):
            return False
        threading.Thread(target=_run_llm, args=(username,), daemon=True).start()
        return True

    @app.post("/transactions/categorize-ai")
    def categorize_ai(request: Request, user: User) -> RedirectResponse:
        started = start_llm(user)
        flash(
            request,
            "AI categorization started in the background (refresh in a minute or two)"
            if started
            else "AI categorization is not available or already running",
        )
        return RedirectResponse("/transactions?uncategorized=1", status_code=303)

    # --------------------------------------------------------------- budgets

    def _averages(conn: sqlite3.Connection, month: str, n: int) -> dict[str, int]:
        start, end = add_months(month, -n), add_months(month, -1)
        spent = queries.spent_by_month_category(conn, start, end)
        out: dict[str, int] = {}
        for category in {c for _, c in spent}:
            values = [spent.get((add_months(start, i), category), 0) for i in range(n)]
            out[category] = suggest_budget(values)
        return out

    @app.get("/budgets", response_class=HTMLResponse)
    def budgets_page(request: Request, conn: Conn, user: User, month: str | None = None):
        month = valid_month(month)
        names = [c for c in category_names() if c not in NON_SPEND_CATEGORIES]
        current = dict(
            conn.execute(
                "SELECT category, amount_cents FROM budgets WHERE month = ? AND subcategory = ''",
                (month,),
            ).fetchall()
        )
        statuses = queries.budget_status(conn, month, names)
        last_month = add_months(month, -1)
        spent_last = queries.spent_by_month_category(conn, last_month, last_month)
        avgs = {n: _averages(conn, month, n) for n in (3, 6, 12)}
        rows = [
            {
                "category": c,
                "budget": current.get(c),
                "rollover": statuses[c].rollover,
                "carried_in": statuses[c].carried_in,
                "spent": statuses[c].spent,
                "last": spent_last.get((last_month, c), 0),
                "avg3": avgs[3].get(c, 0),
                "avg6": avgs[6].get(c, 0),
                "avg12": avgs[12].get(c, 0),
            }
            for c in names
        ]
        planned = conn.execute(
            "SELECT month, SUM(amount_cents) FROM budgets WHERE subcategory = '' "
            "AND month >= ? GROUP BY month ORDER BY month LIMIT 13",
            (add_months(month, -1),),
        ).fetchall()
        return render(
            request,
            "budgets.html",
            month=month,
            rows=rows,
            total=sum(r["budget"] or 0 for r in rows),
            planned=planned,
        )

    @app.post("/budgets")
    async def save_budgets(request: Request, conn: Conn, user: User) -> RedirectResponse:
        form = await request.form()
        month = valid_month(str(form.get("month", "")))
        through = valid_month(str(form.get("through") or month))
        if through < month:
            through = month
        names = [c for c in category_names() if c not in NON_SPEND_CATEGORIES]
        errors = []
        amounts: dict[str, int | None] = {}
        for c in names:
            try:
                amounts[c] = parse_dollars(str(form.get(f"budget::{c}", "")))
            except ValueError as exc:
                errors.append(f"{c}: {exc}")
        if errors:
            flash(request, "Not saved — " + "; ".join(errors))
            return RedirectResponse(f"/budgets?month={month}", status_code=303)
        months = []
        cursor = month
        while cursor <= through:
            months.append(cursor)
            cursor = add_months(cursor, 1)
        with conn:
            for m in months:
                for c, cents in amounts.items():
                    if cents is None:
                        conn.execute(
                            "DELETE FROM budgets WHERE month = ? AND category = ? "
                            "AND subcategory = ''",
                            (m, c),
                        )
                    else:
                        conn.execute(
                            "INSERT INTO budgets (month, category, subcategory, amount_cents) "
                            "VALUES (?, ?, '', ?) ON CONFLICT(month, category, subcategory) "
                            "DO UPDATE SET amount_cents = excluded.amount_cents",
                            (m, c, cents),
                        )
            for c in names:
                conn.execute(
                    "INSERT INTO category_settings (category, rollover) VALUES (?, ?) "
                    "ON CONFLICT(category) DO UPDATE SET rollover = excluded.rollover",
                    (c, int(form.get(f"rollover::{c}") == "on")),
                )
            db.audit(conn, user, "budgets", f"saved {month}..{through}")
        span = month_label(month) + (f" – {month_label(through)}" if through != month else "")
        flash(request, f"Budgets saved for {span}")
        return RedirectResponse(f"/budgets?month={month}", status_code=303)

    # --------------------------------------------------------------- reports

    @app.get("/reports", response_class=HTMLResponse)
    def reports_index(request: Request, user: User):
        return RedirectResponse("/reports/budget", status_code=303)

    @app.get("/reports/budget", response_class=HTMLResponse)
    def report_budget(request: Request, conn: Conn, user: User, year: int | None = None):
        year = year or today().year
        last = min(f"{year:04d}-12", today().strftime("%Y-%m"))
        months = [f"{year:04d}-{m:02d}" for m in range(1, 13) if f"{year:04d}-{m:02d}" <= last]
        names = [c for c in category_names() if c not in NON_SPEND_CATEGORIES]
        spent = queries.spent_by_month_category(conn, f"{year:04d}-01", last)
        extra = sorted({c for _, c in spent} - set(names) - NON_SPEND_CATEGORIES)
        cats = names + extra
        grid = {}
        for m in months:
            statuses = queries.budget_status(conn, m, cats)
            for c in cats:
                grid[(m, c)] = statuses[c]
        rows = []
        for c in cats:
            cells = [grid[(m, c)] for m in months]
            ytd_budget = sum(s.budget for s in cells)
            ytd_spent = sum(s.spent for s in cells)
            if not ytd_budget and not ytd_spent:
                continue
            rows.append(
                {
                    "category": c,
                    "cells": cells,
                    "ytd_budget": ytd_budget,
                    "ytd_spent": ytd_spent,
                    "balance": cells[-1].carry_out if cells else 0,
                }
            )
        totals = {
            m: (
                sum(grid[(m, c)].budget for c in cats),
                sum(grid[(m, c)].spent for c in cats),
            )
            for m in months
        }
        years = sorted({int(m[:4]) for m in queries.data_months(conn)} | {today().year})
        return render(
            request,
            "report_budget.html",
            year=year,
            years=years,
            months=months,
            rows=rows,
            totals=totals,
            ytd_budget=sum(r["ytd_budget"] for r in rows),
            ytd_spent=sum(r["ytd_spent"] for r in rows),
        )

    @app.get("/reports/month", response_class=HTMLResponse)
    def report_month(request: Request, conn: Conn, user: User, month: str | None = None):
        month = valid_month(month or add_months(today().strftime("%Y-%m"), -1))
        report = month_report.build(
            conn,
            month,
            category_names(),
            NON_SPEND_CATEGORIES,
            today().strftime("%Y-%m"),
        )
        return render(request, "report_month.html", month=month, r=report)

    @app.get("/reports/trends", response_class=HTMLResponse)
    def report_trends(request: Request, conn: Conn, user: User, months: int = 12):
        months = max(3, min(months, 60))
        end = add_months(today().strftime("%Y-%m"), -1)
        start = add_months(end, -(months - 1))
        labels, series = queries.monthly_category_series(conn, start, end)
        series = {c: v for c, v in series.items() if c not in NON_SPEND_CATEGORIES}
        stats = []
        for c, values in series.items():
            recent = values[-3:]
            prior = values[:-3] or values
            recent_avg = sum(recent) / len(recent)
            prior_avg = sum(prior) / len(prior)
            stats.append(
                {
                    "category": c,
                    "total": sum(values),
                    "avg": sum(values) / len(values),
                    "min": min(values),
                    "max": max(values),
                    "recent_avg": recent_avg,
                    "change": (recent_avg - prior_avg) / prior_avg if prior_avg > 0 else None,
                }
            )
        stats.sort(key=lambda s: -s["total"])
        monthly_totals = [sum(v[i] for v in series.values()) for i in range(len(labels))]
        return render(
            request,
            "report_trends.html",
            months=months,
            labels=labels,
            series=series,
            stats=stats,
            monthly_totals=monthly_totals,
            order=[s["category"] for s in stats],
        )

    @app.get("/reports/category/{category}", response_class=HTMLResponse)
    def report_category(
        request: Request,
        conn: Conn,
        user: User,
        category: str,
        months: int = 12,
        sub: str | None = None,
    ):
        months = max(3, min(months, 60))
        end = today().strftime("%Y-%m")
        start = add_months(end, -(months - 1))
        sub = sub or None
        labels, series = queries.monthly_category_series(conn, start, end)
        if sub is None:
            values = series.get(category, [0] * len(labels))
            budgets = queries.budgets_for(conn, start, end)
            budget_line = [budgets.get((m, category)) for m in labels]
        else:
            # Budgets are per category, so there's no budget line for a subcategory.
            values = queries.subcategory_series(conn, labels, category, sub)
            budget_line = [None] * len(labels)
        return render(
            request,
            "report_category.html",
            category=category,
            sub=sub,
            months=months,
            labels=labels,
            values=values,
            budget_line=budget_line,
            subcats=queries.spent_by_subcategory(conn, start, end, category),
            merchants=queries.top_merchants(conn, start, end, category, limit=20, subcategory=sub),
            start=start,
            end=end,
        )

    @app.get("/reports/merchants", response_class=HTMLResponse)
    def report_merchants(
        request: Request,
        conn: Conn,
        user: User,
        start: str | None = None,
        end: str | None = None,
    ):
        end = valid_month(end)
        start = valid_month(start) if start else add_months(end, -11)
        return render(
            request,
            "report_merchants.html",
            start=start,
            end=end,
            merchants=queries.top_merchants(conn, start, end, limit=75),
        )

    @app.get("/reports/annual", response_class=HTMLResponse)
    def report_annual(request: Request, conn: Conn, user: User):
        rows = conn.execute(
            f"SELECT substr(b.txn_date, 1, 4) AS y, li.category, -SUM(li.amount_cents) "
            f"{queries.ACTIVE_ITEMS} GROUP BY y, li.category"
        ).fetchall()
        years = sorted({r[0] for r in rows})
        table: dict[str, dict[str, int]] = {}
        for y, c, total in rows:
            table.setdefault(c, {})[y] = int(total)
        month_counts = {
            y: len([m for m in queries.data_months(conn) if m.startswith(y)]) for y in years
        }
        order = sorted(table, key=lambda c: -sum(table[c].values()))
        return render(
            request,
            "report_annual.html",
            years=years,
            table=table,
            order=[c for c in order if c not in NON_SPEND_CATEGORIES],
            income=table.get("Income", {}),
            month_counts=month_counts,
        )

    # --------------------------------------------------------------- imports

    def app_config():
        return load_config(settings.root)

    @app.get("/imports", response_class=HTMLResponse)
    def imports_page(request: Request, conn: Conn, user: User):
        history = conn.execute(
            "SELECT * FROM imports WHERE source != 'history-output' ORDER BY id DESC LIMIT 60"
        ).fetchall()
        return render(
            request,
            "imports.html",
            history=history,
            accounts=app_config().accounts,
            freshness=queries.account_freshness(conn),
        )

    @app.post("/imports/upload", response_class=HTMLResponse)
    async def upload(
        request: Request,
        conn: Conn,
        user: User,
        file: Annotated[UploadFile, File()],
        account: Annotated[str, Form()] = "",
    ):
        content = await file.read()
        filename = Path(file.filename or "upload.csv").name
        if not content:
            flash(request, "That file is empty")
            return RedirectResponse("/imports", status_code=303)
        if len(content) > 5_000_000:
            flash(request, "That file is too large (5 MB max)")
            return RedirectResponse("/imports", status_code=303)
        config = app_config()
        chosen = next((a for a in config.accounts if a.name == account), None)
        if chosen is None:
            chosen = ingest.detect_account(config, filename, content)
        if chosen is None:
            flash(request, f"Couldn't recognise {filename} as any configured bank export")
            return RedirectResponse("/imports", status_code=303)
        preview, _, _ = ingest.build_preview(
            conn,
            chosen,
            filename,
            content,
            load_rules(settings.root),
            load_exclude_patterns(settings.root),
        )
        token = secrets.token_urlsafe(16)
        with conn:
            conn.execute("DELETE FROM staged_uploads WHERE created_at < datetime('now', '-1 day')")
            conn.execute(
                "INSERT INTO staged_uploads (token, created_by, created_at, account, filename, "
                "content) VALUES (?, ?, ?, ?, ?, ?)",
                (token, user, db.now_iso(), chosen.name, filename, content),
            )
        return render(
            request,
            "import_preview.html",
            preview=preview,
            token=token,
            accounts=config.accounts,
            llm_enabled=settings.llm == "claude",
        )

    @app.post("/imports/commit")
    def commit(
        request: Request,
        conn: Conn,
        user: User,
        token: Annotated[str, Form()],
    ) -> RedirectResponse:
        staged = conn.execute("SELECT * FROM staged_uploads WHERE token = ?", (token,)).fetchone()
        if staged is None:
            flash(request, "That upload expired — please upload it again")
            return RedirectResponse("/imports", status_code=303)
        config = app_config()
        account = next((a for a in config.accounts if a.name == staged["account"]), None)
        if account is None:
            raise HTTPException(400, "unknown account")
        try:
            import_id, preview = ingest.commit_upload(
                conn,
                account,
                staged["filename"],
                bytes(staged["content"]),
                load_rules(settings.root),
                load_exclude_patterns(settings.root),
                user,
            )
        except ValueError as exc:
            flash(request, f"Import failed: {exc}")
            return RedirectResponse("/imports", status_code=303)
        with conn:
            conn.execute("DELETE FROM staged_uploads WHERE token = ?", (token,))
        credits.match_returns(conn, user)
        pending = sum(1 for r in preview.rows if r.state == "new" and r.category == UNCATEGORIZED)
        message = (
            f"Imported {staged['filename']}: {preview.count('new')} new, "
            f"{preview.count('existing')} already imported, {preview.count('excluded')} excluded"
        )
        if pending and start_llm(user):
            message += f". AI is categorizing {pending} row(s) in the background"
        flash(request, message)
        return RedirectResponse(f"/transactions?import_id={import_id}", status_code=303)

    @app.post("/imports/{import_id}/undo")
    def undo(request: Request, conn: Conn, user: User, import_id: int) -> RedirectResponse:
        row = conn.execute("SELECT * FROM imports WHERE id = ?", (import_id,)).fetchone()
        if row is None or row["source"] in ("history", "history-output") or row["undone_at"]:
            flash(request, "That import can't be undone")
        else:
            removed = ingest.undo_import(conn, import_id, user)
            flash(request, f"Undid import of {row['filename']}: removed {removed} transaction(s)")
        return RedirectResponse("/imports", status_code=303)

    # ------------------------------------------------------- bank connections

    plaid_lock = threading.Lock()

    def plaid_client() -> plaid.PlaidClient | None:
        if not (settings.plaid_client_id and settings.plaid_secret):
            return None
        transport = settings.extra.get("plaid_transport")
        return plaid.PlaidClient(
            settings.plaid_client_id, settings.plaid_secret, settings.plaid_env, transport
        )

    def run_plaid_sync(username: str | None) -> dict[str, int]:
        """Fetch every connection, apply live ones, then AI-categorize new rows."""
        client = plaid_client()
        if client is None or not plaid_lock.acquire(blocking=False):
            return {}
        try:
            conn = db.connect(settings.db_path)
            try:
                for (item_id,) in conn.execute("SELECT item_id FROM plaid_items").fetchall():
                    plaid.fetch_item(conn, client, item_id)
                result = plaid.apply(
                    conn,
                    app_config().accounts,
                    ingest.load_app_rules(conn),
                    load_rules(settings.root),
                    load_exclude_patterns(settings.root),
                    username,
                )
                credits.match_returns(conn, username)
            finally:
                conn.close()
            if result.counts.get("new"):
                start_llm(username or "bank-sync")
            return result.counts
        except Exception:  # noqa: BLE001 -- background job must never crash the app
            logger.exception("Plaid sync failed")
            return {}
        finally:
            plaid_lock.release()

    def _scheduler() -> None:
        stop = threading.Event()
        while not stop.wait(settings.plaid_sync_hours * 3600):
            run_plaid_sync(None)

    if plaid_client() is not None and settings.plaid_sync_hours > 0:
        threading.Thread(target=_scheduler, name="plaid-sync", daemon=True).start()

    @app.get("/connections", response_class=HTMLResponse)
    def connections(request: Request, conn: Conn, user: User):
        items = conn.execute("SELECT * FROM plaid_items ORDER BY id").fetchall()
        accounts = conn.execute(
            "SELECT a.*, (SELECT COUNT(*) FROM plaid_transactions p "
            "WHERE p.account_id = a.account_id AND p.removed = 0) AS n_txns, "
            "(SELECT MAX(p.txn_date) FROM plaid_transactions p "
            "WHERE p.account_id = a.account_id AND p.removed = 0) AS latest "
            "FROM plaid_accounts a ORDER BY a.item_id, a.name"
        ).fetchall()
        preview: dict[str, dict] = {}
        for action in plaid.plan(
            conn, app_config().accounts, load_exclude_patterns(settings.root), live_only=False
        ):
            entry = preview.setdefault(action.account, {"counts": {}, "samples": {}})
            entry["counts"][action.kind] = entry["counts"].get(action.kind, 0) + 1
            samples = entry["samples"].setdefault(action.kind, [])
            if len(samples) < 15:
                samples.append(action)
        return render(
            request,
            "connections.html",
            configured=plaid_client() is not None,
            env=settings.plaid_env,
            items=items,
            accounts=accounts,
            app_accounts=[a.name for a in app_config().accounts],
            preview=preview,
            sync_hours=settings.plaid_sync_hours,
            syncing=plaid_lock.locked(),
        )

    @app.post("/connections/link-token")
    def link_token(user: User, conn: Conn, item_id: Annotated[str, Form()] = "") -> JSONResponse:
        client = plaid_client()
        if client is None:
            return JSONResponse({"error": "Plaid is not configured"}, status_code=400)
        access_token = None
        if item_id:
            row = conn.execute(
                "SELECT access_token FROM plaid_items WHERE item_id = ?", (item_id,)
            ).fetchone()
            if row is None:
                return JSONResponse({"error": "unknown connection"}, status_code=404)
            access_token = row["access_token"]
        try:
            token = client.link_token(user, settings.plaid_redirect_uri, access_token)
        except plaid.PlaidError as exc:
            return JSONResponse({"error": str(exc)}, status_code=502)
        return JSONResponse({"link_token": token})

    @app.post("/connections/exchange")
    def exchange(
        request: Request, conn: Conn, user: User, public_token: Annotated[str, Form()]
    ) -> RedirectResponse:
        client = plaid_client()
        if client is None:
            raise HTTPException(400, "Plaid is not configured")
        try:
            name = plaid.add_item(conn, client, public_token, user)
        except plaid.PlaidError as exc:
            flash(request, f"Connecting failed: {exc}")
            return RedirectResponse("/connections", status_code=303)
        flash(
            request,
            f"Connected {name}. Map its accounts below; Plaid can take a few minutes to "
            "gather history, then press Sync now.",
        )
        return RedirectResponse("/connections", status_code=303)

    @app.post("/connections/{item_id}/reconnected")
    def reconnected(request: Request, conn: Conn, user: User, item_id: str) -> RedirectResponse:
        with conn:
            conn.execute("UPDATE plaid_items SET last_error = NULL WHERE item_id = ?", (item_id,))
            db.audit(conn, user, "plaid-reconnect", item_id)
        flash(request, "Reconnected. Press Sync now to catch up.")
        return RedirectResponse("/connections", status_code=303)

    @app.post("/connections/accounts/{account_id}/map")
    def map_account(
        request: Request,
        conn: Conn,
        user: User,
        account_id: str,
        app_account: Annotated[str, Form()] = "",
    ) -> RedirectResponse:
        if app_account and app_account not in {a.name for a in app_config().accounts}:
            raise HTTPException(400, "Unknown account")
        plaid.map_account(conn, account_id, app_account or None, user)
        return RedirectResponse("/connections", status_code=303)

    @app.post("/connections/{item_id}/live")
    def set_live(
        request: Request, conn: Conn, user: User, item_id: str, live: Annotated[int, Form()]
    ) -> RedirectResponse:
        with conn:
            conn.execute(
                "UPDATE plaid_items SET live = ? WHERE item_id = ?", (int(bool(live)), item_id)
            )
            db.audit(conn, user, "plaid-live" if live else "plaid-paused", item_id)
        if live:
            counts = run_plaid_sync(user)
            done = ", ".join(f"{v} {k}" for k, v in sorted(counts.items()) if k != "history")
            flash(request, f"Live. Applied: {done or 'nothing new'}.")
        else:
            flash(request, "Paused: transactions are still fetched but not added.")
        return RedirectResponse("/connections", status_code=303)

    @app.post("/connections/sync")
    def sync_now(request: Request, user: User) -> RedirectResponse:
        counts = run_plaid_sync(user)
        done = ", ".join(f"{v} {k}" for k, v in sorted(counts.items()) if k != "history")
        flash(request, f"Synced. {done or 'Nothing new to add.'}")
        return RedirectResponse("/connections", status_code=303)

    @app.post("/connections/{item_id}/remove")
    def remove_connection(request: Request, conn: Conn, user: User, item_id: str):
        plaid.remove_item(conn, plaid_client(), item_id, user)
        flash(request, "Disconnected. Transactions already added were kept.")
        return RedirectResponse("/connections", status_code=303)

    @app.get("/connections/oauth", response_class=HTMLResponse)
    def plaid_oauth(request: Request, user: User):
        return render(request, "connections_oauth.html")

    def api_authorized(request: Request) -> bool:
        header = request.headers.get("authorization", "")
        token = header.removeprefix("Bearer ").strip()
        return bool(settings.api_token) and secrets.compare_digest(token, settings.api_token)

    @app.get("/api/enrich/candidates")
    def api_enrich_candidates(
        request: Request, conn: Conn, since: str = "", until: str = ""
    ) -> JSONResponse:
        if not api_authorized(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)

        try:
            start = date.fromisoformat(since) if since else date.today() - timedelta(days=60)
            end = date.fromisoformat(until) if until else date.today()
        except ValueError:
            return JSONResponse({"error": "dates must be YYYY-MM-DD"}, status_code=400)
        return JSONResponse({"candidates": enrich_app.candidates(conn, start, end)})

    @app.post("/api/enrich")
    async def api_enrich(request: Request, conn: Conn) -> JSONResponse:
        if not api_authorized(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)

        payload = await request.json()
        user = request.headers.get("x-budget-user") or "enrich"
        result = enrich_app.apply_enrichment(
            conn,
            payload.get("groups", []),
            ingest.load_app_rules(conn),
            load_rules(settings.root),
            user,
        )
        returns = credits.match_returns(conn, user)
        llm_started = result.items > result.categorized and start_llm(user)
        return JSONResponse(
            {
                "split": result.split,
                "items": result.items,
                "categorized": result.categorized,
                "skipped": result.skipped,
                "llm_started": llm_started,
                "returns_linked": returns,
                "warnings": result.warnings,
            }
        )

    @app.post("/api/sync")
    async def api_sync(request: Request, conn: Conn) -> JSONResponse:
        if not api_authorized(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        from expense_tracker.sync import apply_payload

        payload = await request.json()
        user = request.headers.get("x-budget-user") or "sync"
        result = apply_payload(conn, payload, user)
        credits.match_returns(conn, user)
        return JSONResponse(
            {
                "updated": result.updated,
                "created": result.created,
                "kept_user_edits": result.kept_user_edits,
                "adopted": result.adopted,
                "warnings": result.warnings,
            }
        )

    @app.get("/activity", response_class=HTMLResponse)
    def activity(request: Request, conn: Conn, user: User):
        rows = conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT 200").fetchall()
        rules = conn.execute("SELECT * FROM app_rules ORDER BY created_at DESC").fetchall()
        return render(request, "activity.html", rows=rows, rules=rules)

    return app
