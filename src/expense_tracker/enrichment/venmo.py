"""Venmo transaction enrichment provider.

Logs into Venmo (browser-based, since 2FA/MFA needs a real browser), then
reads transaction history directly from Venmo's own JSON API -- the same
``/api/stories`` endpoint its web app's "Load More" button calls -- rather
than scraping the DOM. The DOM approach proved unreliable: CSS-in-JS class
names are rehashed on every deploy, the feed is manually paginated (a "Load
More" click, not infinite scroll), and relative dates ("17d") don't match a
calendar format. The API returns a stable native id, an ISO date, a signed
amount, the memo, and sender/receiver, paged via a ``nextId`` cursor.

Bank transactions from Elevations appear as generic "VENMO TYPE: PAYMENT..."
entries. This enrichment replaces the generic description with the actual
Venmo memo (e.g. "Babysitter", "Hockey", "Dinner split") so the transaction
can be properly categorized.

Two Venmo accounts are supported:
- Colleen's: colleentenedios@gmail.com
- Lavie's: lavie.tobey@gmail.com

Uses persistent browser profiles so "Remember Me" / device trust persists.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

logger = logging.getLogger(__name__)

VENMO_LOGIN_URL = "https://venmo.com/account/sign-in"
VENMO_PROFILE_API = "https://account.venmo.com/api/user/profile"
VENMO_STORIES_API = "https://account.venmo.com/api/stories"

# Proton Pass entry titles for the two accounts.
VENMO_ACCOUNTS = [
    {"label": "colleen", "entry_title": "Venmo (Colleen)", "url": "https://venmo.com"},
    {"label": "lavie", "entry_title": "Venmo (Lavie)", "url": "https://id.venmo.com"},
]

MFA_TIMEOUT = 180  # seconds


@dataclass
class VenmoTransaction:
    """A single Venmo transaction with memo detail."""

    transaction_id: str
    date: date
    amount: Decimal
    note: str  # The memo/description from Venmo
    payer: str
    payee: str
    transaction_type: str  # "Payment", "Charge"
    account_label: str


def _is_logged_in(context_or_page) -> bool:
    """Check whether the current browser session is authenticated.

    DOM/URL heuristics proved unreliable: Venmo's client router can render
    a logged-out "sign in to pay this person" prompt on a URL that looks
    authenticated, and a bare-domain login page shows no password field
    until the user starts interacting with it. The profile API is the one
    unambiguous signal -- 200 means authenticated, 401 means not -- and
    it's the same call the real scrape needs to make anyway.

    Accepts either a Playwright ``Page`` or ``BrowserContext``.
    """
    context = getattr(context_or_page, "context", context_or_page)
    try:
        resp = context.request.get(VENMO_PROFILE_API)
        return resp.status == 200
    except Exception:  # noqa: BLE001
        return False


def _is_login_page(context_or_page) -> bool:
    """Return True if we need to log in (the inverse of :func:`_is_logged_in`)."""
    return not _is_logged_in(context_or_page)


def scrape_venmo_transactions(
    month: str,
    auth_dir: Path | None = None,
    accounts: list[dict] | None = None,
) -> list[VenmoTransaction]:
    """Scrape Venmo transaction history for all configured accounts.

    Args:
        month: Target month as "YYYY-MM".
        auth_dir: Base auth directory. Defaults to ".auth".
        accounts: List of account configs. Defaults to VENMO_ACCOUNTS.

    Returns:
        List of VenmoTransaction objects for the target month.
    """
    from playwright.sync_api import sync_playwright

    if auth_dir is None:
        auth_dir = Path(".auth")
    if accounts is None:
        accounts = VENMO_ACCOUNTS

    year, mon = month.split("-")
    year_int, mon_int = int(year), int(mon)

    all_transactions: list[VenmoTransaction] = []

    for acct in accounts:
        label = acct["label"]
        logger.info("Scraping Venmo transactions (%s)...", label)

        try:
            from expense_tracker.download.base import get_credentials

            username, password = get_credentials(entry_title=acct["entry_title"])
        except Exception as exc:
            # Credentials may be unavailable (pass-cli not installed/logged
            # in, or the item was renamed). Fall back to the persisted
            # browser session; if it has expired, the login wait below lets
            # an operator sign in.
            logger.warning(
                "Could not get credentials for Venmo (%s): %s. "
                "Falling back to saved browser session.",
                label,
                exc,
            )
            username, password = "", ""

        profile = auth_dir / f"venmo-{label}" / "browser-profile"
        profile.mkdir(parents=True, exist_ok=True)

        with sync_playwright() as p:
            context = p.chromium.launch_persistent_context(
                user_data_dir=str(profile),
                headless=False,
                viewport={"width": 1280, "height": 900},
                args=["--disable-blink-features=AutomationControlled", "--no-sandbox"],
            )
            page = context.pages[0] if context.pages else context.new_page()

            try:
                txns = _scrape_account(
                    page,
                    username,
                    password,
                    label,
                    year_int,
                    mon_int,
                    login_url=acct.get("url"),
                )
                all_transactions.extend(txns)
                logger.info("Venmo (%s): found %d transactions for %s", label, len(txns), month)
            except Exception as exc:
                logger.error("Venmo scraping failed (%s): %s", label, exc)
            finally:
                context.close()

    return all_transactions


def _scrape_account(
    page,
    username: str,
    password: str,
    label: str,
    year: int,
    month: int,
    login_url: str | None = None,
) -> list[VenmoTransaction]:
    """Log into one Venmo account and fetch its transactions via the API."""

    page.goto(login_url or VENMO_LOGIN_URL, wait_until="domcontentloaded", timeout=30_000)
    time.sleep(3)

    # Check if we need to log in
    if _is_login_page(page):
        logger.info("Venmo (%s) login required. Filling credentials...", label)

        # Fill login form
        try:
            email_input = page.query_selector(
                'input[name="phoneEmailUsername"], input[type="email"], input[name="email"]'
            )
            if email_input:
                email_input.fill(username)

            pass_input = page.query_selector('input[name="password"], input[type="password"]')
            if pass_input:
                pass_input.fill(password)

            time.sleep(1)

            signin_btn = page.query_selector('button:has-text("Sign In"), button[type="submit"]')
            if signin_btn:
                signin_btn.click()

            print(f"  Venmo ({label}): Creds filled. Complete MFA if prompted...")
        except Exception as exc:
            logger.warning("Could not fill Venmo login: %s. Please log in manually.", exc)

        # Wait for login to complete
        start_time = time.time()
        while time.time() - start_time < MFA_TIMEOUT:
            if _is_logged_in(page):
                logger.info("Venmo (%s) login successful!", label)
                break
            time.sleep(3)
        else:
            raise RuntimeError(f"Venmo ({label}) login timed out.")

    external_id = _fetch_own_external_id(page.context)
    if not external_id:
        logger.warning("Venmo (%s): could not resolve own account id.", label)
        return []

    month_start = date(year, month, 1)
    if month == 12:
        month_end = date(year + 1, 1, 1) - timedelta(days=1)
    else:
        month_end = date(year, month + 1, 1) - timedelta(days=1)

    return _fetch_stories(page.context, external_id, label, month_start, month_end)


def _fetch_own_external_id(context) -> str | None:
    """Fetch the signed-in user's own Venmo id via the profile API.

    Needed to address ``/api/stories``, which takes the viewer's own id as
    an ``externalId`` query parameter.
    """
    try:
        resp = context.request.get(VENMO_PROFILE_API)
        if resp.status != 200:
            return None
        return resp.json().get("id")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not fetch Venmo profile: %s", exc)
        return None


def _fetch_stories(
    context,
    external_id: str,
    label: str,
    month_start: date,
    month_end: date,
    max_pages: int = 50,
) -> list[VenmoTransaction]:
    """Page through ``/api/stories`` (newest first), collecting transactions
    within ``[month_start, month_end]`` and stopping once stories age past
    ``month_start``.
    """
    transactions: list[VenmoTransaction] = []
    next_id: str | None = None

    for _page_num in range(max_pages):
        url = f"{VENMO_STORIES_API}?feedType=me&externalId={external_id}"
        if next_id:
            url += f"&nextId={next_id}"

        resp = context.request.get(url)
        if resp.status != 200:
            break

        data = resp.json()
        stories = data.get("stories", [])
        if not stories:
            break

        reached_before_month = False
        for story in stories:
            story_date = _parse_story_date(story.get("date", ""))
            if story_date is None:
                continue
            if story_date < month_start:
                reached_before_month = True
                continue
            if story_date > month_end:
                continue
            txn = _story_to_transaction(story, label, story_date)
            if txn:
                transactions.append(txn)

        if reached_before_month:
            break

        next_id = data.get("nextId")
        if not next_id:
            break

    return transactions


def _parse_story_date(date_str: str) -> date | None:
    try:
        return datetime.fromisoformat(date_str).date()
    except ValueError:
        return None


def _story_to_transaction(
    story: dict,
    label: str,
    txn_date: date,
) -> VenmoTransaction | None:
    """Convert one ``/api/stories`` entry into a :class:`VenmoTransaction`."""
    # Observed format is e.g. "- $1.00" -- a space between the sign and the
    # "$", which trips up Decimal() if not stripped along with "$" and ",".
    cleaned = story.get("amount", "").replace("$", "").replace(",", "").replace(" ", "")
    try:
        amount = Decimal(cleaned)
    except Exception:  # noqa: BLE001
        return None
    if amount == 0:
        return None

    title = story.get("title") or {}
    sender = title.get("sender") or {}
    receiver = title.get("receiver") or {}

    if amount < 0:
        payer, payee, txn_type = "You", receiver.get("displayName", ""), "Payment"
    else:
        payer, payee, txn_type = sender.get("displayName", ""), "You", "Charge"

    note = (story.get("note") or {}).get("content", "")
    story_id = story.get("id") or f"{txn_date.isoformat()}-{amount}"

    return VenmoTransaction(
        transaction_id=f"venmo-{label}-{story_id}",
        date=txn_date,
        amount=abs(amount),
        note=note,
        payer=payer,
        payee=payee,
        transaction_type=txn_type,
        account_label=label,
    )


def match_venmo_to_bank(
    venmo_txns: list[VenmoTransaction],
    bank_txns: list[dict],
    date_window: int = 3,
) -> list[dict]:
    """Match Venmo transactions to bank transactions by date and amount.

    Bank transactions from Elevations appear as:
        "VENMO TYPE: PAYMENT  ID: ... CO: VENMO NAME: ..."

    Returns list of matches: [{bank_txn_id, venmo_txn, ...}]
    """
    matches = []
    matched_bank_ids = set()
    matched_venmo_ids = set()

    # Filter bank txns to just Venmo entries
    venmo_bank = [
        t
        for t in bank_txns
        if "venmo" in (t.get("merchant", "") + t.get("description", "")).lower()
    ]

    for vtxn in venmo_txns:
        best_match = None
        best_date_diff = date_window + 1

        for btxn in venmo_bank:
            if btxn.get("transaction_id") in matched_bank_ids:
                continue

            # Compare amounts (bank has negative sign for debits)
            bank_amt = abs(Decimal(str(btxn.get("amount", 0))))
            if bank_amt != vtxn.amount:
                continue

            # Compare dates (within window)
            try:
                bank_date = date.fromisoformat(btxn["date"])
            except (KeyError, ValueError):
                continue

            diff = abs((bank_date - vtxn.date).days)
            if diff <= date_window and diff < best_date_diff:
                best_match = btxn
                best_date_diff = diff

        if best_match:
            matches.append(
                {
                    "bank_transaction_id": best_match["transaction_id"],
                    "venmo_note": vtxn.note,
                    "venmo_payer": vtxn.payer,
                    "venmo_payee": vtxn.payee,
                    "venmo_type": vtxn.transaction_type,
                    "venmo_account": vtxn.account_label,
                }
            )
            matched_bank_ids.add(best_match["transaction_id"])
            matched_venmo_ids.add(vtxn.transaction_id)

    return matches


def enrich_venmo(
    month: str,
    transactions: list[dict],
    cache_dir: Path,
    auth_dir: Path | None = None,
    accounts: list[dict] | None = None,
) -> dict:
    """Scrape Venmo and write enrichment cache files.

    Args:
        month: Target month as ``"YYYY-MM"`` string.
        transactions: Bank transactions to match against.
        cache_dir: Directory for enrichment cache files.
        auth_dir: Base auth directory. Defaults to ``.auth``.
        accounts: Optional subset of ``VENMO_ACCOUNTS`` to scrape. When
            ``None``, all configured accounts are scraped.

    Returns summary dict with counts.
    """
    venmo_txns = scrape_venmo_transactions(month, auth_dir=auth_dir, accounts=accounts)
    matches = match_venmo_to_bank(venmo_txns, transactions)

    cache_dir.mkdir(parents=True, exist_ok=True)
    bank_txn_by_id = {t["transaction_id"]: t for t in transactions}

    for match in matches:
        bank_txn = bank_txn_by_id.get(match["bank_transaction_id"])
        amount = bank_txn["amount"] if bank_txn else "0"
        description = match["venmo_note"] or f"{match['venmo_payer']} / {match['venmo_payee']}"

        cache_file = cache_dir / f"{match['bank_transaction_id']}.json"
        cache_data = {
            "transaction_id": match["bank_transaction_id"],
            "source": "venmo",
            "venmo_note": match["venmo_note"],
            "venmo_payer": match["venmo_payer"],
            "venmo_payee": match["venmo_payee"],
            "venmo_type": match["venmo_type"],
            "venmo_account": match["venmo_account"],
            "matched_at": datetime.now().isoformat(),
            # The pipeline's enrich stage only replaces a transaction's
            # merchant/description when it finds an "items" list -- a
            # single-item "split" renames the generic bank description to
            # the actual Venmo memo so categorization rules can match it.
            "items": [
                {
                    "name": description,
                    "merchant": "Venmo",
                    "description": description,
                    "amount": amount,
                    "quantity": 1,
                }
            ],
        }
        with open(cache_file, "w") as f:
            json.dump(cache_data, f, indent=2)
        logger.info("Wrote Venmo enrichment: %s", cache_file)

    return {
        "venmo_transactions": len(venmo_txns),
        "matched": len(matches),
        "cache_written": len(matches),
    }
