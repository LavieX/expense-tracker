"""Tests for Venmo enrichment login-state detection and the stories-API
scraper (date parsing, story-to-transaction conversion, pagination)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from expense_tracker.enrichment.venmo import (
    _fetch_stories,
    _is_logged_in,
    _is_login_page,
    _parse_story_date,
    _story_to_transaction,
)


class FakeResponse:
    def __init__(self, status: int, payload: dict | None = None):
        self.status = status
        self._payload = payload or {}

    def json(self):
        return self._payload


class FakeRequest:
    def __init__(self, status: int):
        self._status = status

    def get(self, url: str):
        return FakeResponse(self._status)


class FakeContext:
    def __init__(self, status: int):
        self.request = FakeRequest(status)


class FakePage:
    """Minimal stand-in for a Playwright Page, exposing just .context."""

    def __init__(self, context: FakeContext):
        self.context = context


def test_authenticated_session_is_logged_in():
    """Regression: DOM/URL heuristics were unreliable (Venmo's client
    router can render a logged-out "sign in to pay this person" prompt on
    a URL that looks authenticated, and a bare-domain login page shows no
    password field until clicked into). The profile API's status code is
    the only signal that's actually trustworthy.
    """
    page = FakePage(FakeContext(status=200))
    assert _is_login_page(page) is False
    assert _is_logged_in(page) is True


def test_unauthenticated_session_needs_login():
    page = FakePage(FakeContext(status=401))
    assert _is_login_page(page) is True
    assert _is_logged_in(page) is False


def test_request_error_treated_as_needs_login():
    class ExplodingContext:
        class request:
            @staticmethod
            def get(url):
                raise RuntimeError("network error")

    page = FakePage(ExplodingContext())
    assert _is_login_page(page) is True
    assert _is_logged_in(page) is False


def test_is_logged_in_accepts_context_directly():
    assert _is_logged_in(FakeContext(status=200)) is True
    assert _is_logged_in(FakeContext(status=401)) is False


def _story(amount: str, txn_date: str, note: str = "", sender="", receiver="", story_id="s1"):
    return {
        "id": story_id,
        "date": txn_date,
        "amount": amount,
        "note": {"content": note},
        "title": {
            "sender": {"displayName": sender},
            "receiver": {"displayName": receiver},
        },
    }


def test_parse_story_date_iso():
    assert _parse_story_date("2026-09-13T14:30:00") == date(2026, 9, 13)


def test_parse_story_date_invalid_returns_none():
    assert _parse_story_date("not-a-date") is None


def test_story_to_transaction_you_paid():
    story = _story("-50.00", "2026-09-13T14:30:00", note="Hockey", receiver="Jane Doe")
    txn = _story_to_transaction(story, "lavie", date(2026, 9, 13))
    assert txn is not None
    assert txn.amount == Decimal("50.00")
    assert txn.payer == "You"
    assert txn.payee == "Jane Doe"
    assert txn.transaction_type == "Payment"
    assert txn.note == "Hockey"
    assert txn.transaction_id == "venmo-lavie-s1"


def test_story_to_transaction_paid_you():
    story = _story("+12.50", "2026-09-13T14:30:00", note="Lunch", sender="Jane Doe")
    txn = _story_to_transaction(story, "lavie", date(2026, 9, 13))
    assert txn is not None
    assert txn.payer == "Jane Doe"
    assert txn.payee == "You"
    assert txn.transaction_type == "Charge"


def test_story_to_transaction_zero_amount_dropped():
    story = _story("0.00", "2026-09-13T14:30:00")
    assert _story_to_transaction(story, "lavie", date(2026, 9, 13)) is None


def test_story_to_transaction_unparseable_amount_dropped():
    story = _story("not-a-number", "2026-09-13T14:30:00")
    assert _story_to_transaction(story, "lavie", date(2026, 9, 13)) is None


def test_story_to_transaction_handles_space_before_dollar_sign():
    """Regression: the real API returns amounts like "- $1.00" -- a space
    between the sign and the "$" -- which previously made every real story
    silently fail Decimal parsing and get dropped.
    """
    story = _story("- $647.00", "2026-09-13T14:30:00", receiver="Jane Doe")
    txn = _story_to_transaction(story, "lavie", date(2026, 9, 13))
    assert txn is not None
    assert txn.amount == Decimal("647.00")
    assert txn.payer == "You"


class FakeStoriesRequest:
    """Serves canned /api/stories pages keyed by whether the URL carries a
    nextId cursor, simulating Venmo's newest-first pagination."""

    def __init__(self, pages: list[dict]):
        self._pages = pages
        self.calls = 0

    def get(self, url: str):
        page = self._pages[self.calls] if self.calls < len(self._pages) else None
        self.calls += 1
        if page is None:
            return FakeResponse(200, {"stories": []})
        return FakeResponse(200, page)


class FakeStoriesContext:
    def __init__(self, pages: list[dict]):
        self.request = FakeStoriesRequest(pages)


def test_fetch_stories_single_page_within_month():
    pages = [
        {
            "nextId": None,
            "stories": [
                _story("-10.00", "2026-09-05T10:00:00", receiver="A", story_id="a"),
                _story("-20.00", "2026-09-10T10:00:00", receiver="B", story_id="b"),
            ],
        }
    ]
    context = FakeStoriesContext(pages)
    txns = _fetch_stories(context, "ext123", "lavie", date(2026, 9, 1), date(2026, 9, 30))
    assert {t.transaction_id for t in txns} == {"venmo-lavie-a", "venmo-lavie-b"}


def test_fetch_stories_stops_after_crossing_month_start():
    """Regression: pagination must stop once stories age past the target
    month instead of paging through the whole history.
    """
    pages = [
        {
            "nextId": "cursor1",
            "stories": [
                _story("-10.00", "2026-09-20T10:00:00", receiver="A", story_id="a"),
                _story("-20.00", "2026-08-25T10:00:00", receiver="B", story_id="b"),
            ],
        },
        {
            "nextId": "cursor2",
            "stories": [
                _story("-30.00", "2026-07-01T10:00:00", receiver="C", story_id="c"),
            ],
        },
    ]
    context = FakeStoriesContext(pages)
    txns = _fetch_stories(context, "ext123", "lavie", date(2026, 9, 1), date(2026, 9, 30))
    assert {t.transaction_id for t in txns} == {"venmo-lavie-a"}
    assert context.request.calls == 1


def test_fetch_stories_pages_through_newer_month():
    """Entries newer than the target month (e.g. scraping August while
    September stories lead the feed) are skipped, not treated as a stop
    signal.
    """
    pages = [
        {
            "nextId": "cursor1",
            "stories": [
                _story("-10.00", "2026-09-20T10:00:00", receiver="A", story_id="a"),
            ],
        },
        {
            "nextId": None,
            "stories": [
                _story("-20.00", "2026-08-15T10:00:00", receiver="B", story_id="b"),
            ],
        },
    ]
    context = FakeStoriesContext(pages)
    txns = _fetch_stories(context, "ext123", "lavie", date(2026, 8, 1), date(2026, 8, 31))
    assert {t.transaction_id for t in txns} == {"venmo-lavie-b"}
    assert context.request.calls == 2
