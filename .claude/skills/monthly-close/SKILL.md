---
name: monthly-close
description: Enrich and close expenses in the Budget app (http://budget.lab). Use when the user says "enrich", "enrich to date", "pull in Amazon/Target/Venmo", "close out <month>", "do the month report", or (legacy) "new files are ready". Bank transactions arrive automatically via Plaid; this skill runs the Amazon/Target/Venmo enrichment that needs a real browser, then reviews the month in the app.
---

# Enrich anytime, close when you like

Since 2026-12-10 bank transactions reach the Budget app on their own (Plaid,
every 4 hours; CSV upload in the app is the fallback). Nothing needs
downloading. What still needs this workstation is **enrichment**: splitting
Amazon/Target/Venmo charges into items, which drives a real Chrome with the
user's saved logins and sometimes needs them for 2FA or a human check.

Follow AGENTS.md's hard rules throughout: never read/print/commit real data
files yourself (`config.toml`, `input/`, `output/`, `enrichment-cache/`,
`.auth/`); only the project's own CLI commands touch their contents. Run
tests (`pytest`) and lint on any code you change.

The CLI talks to the app with the API token from `BUDGET_API_TOKEN` or
`~/.config/expense-tracker/api-token` (0600; copied from `/opt/budget/.env`).
**Tests must never see that token** (`tests/conftest.py` strips it); a CLI
test that reached the app once launched real browsers.

## A. Enrich to date (any day, as often as the user likes)

Confirm first (it opens real browsers against real accounts), then run in
the background with output to a log and **no timeout** (see notes below):

```
.venv/bin/expense enrich --verbose > <scratchpad>/enrich.log 2>&1         # all three sources
.venv/bin/expense enrich --source amazon --verbose > <scratchpad>/enrich.log 2>&1   # one source
```

What it does: asks the app for posted transactions from the last 60 days
(`--since YYYY-MM-DD` to reach further back), scrapes only the months that
still have un-itemized rows for that retailer, sends the item lines to the
app, which categorizes them by rules and hands the rest to the AI. Rows
someone edited in the app are never touched; re-running is harmless.

Then report from the summary: per source, orders found/matched, then the
final line ("Sent to app: N transactions split into M items ..."). A drop to
0 found for an account that's usually active means something broke (see the
retrospective below), not that spending stopped.

Refunds are linked to the item they refund automatically (Amazon/Target,
same amount within 50c, up to 120 days back); the app shows the item as
"Returned".

## B. Review in the app (GATE)

Point the user at http://budget.lab:

- **Dashboard** — budget progress; ▸ expands a category into subcategories.
- **Transactions → Categorize N uncategorized with AI** if any remain.
- **Reports → Month report** (`/reports/month?month=YYYY-MM`) — replaces
  the PDF: summary, budget vs actual, movers, largest purchases, returns
  and reimbursements, and a data-quality panel (uncategorized, missing
  subcategories, pending, not-yet-itemized Amazon/Target/Venmo charges).
  "Print / save as PDF" prints it.

Help with anything the data-quality panel flags: suggest `[user_rules]`
patterns in `rules.toml` for recurring misses (names must come from
`categories.toml`; never hand-edit `[learned_rules]`), or recategorize in
the app (the "all from merchant" box creates an app rule).

Reimbursements: a purchase someone will pay back can be marked
**reimbursable** in its edit form (stops counting toward budgets); when the
money arrives, link the credit there ("Paid back by").

## C. Close a month

There is no separate close step any more. A month is "closed" when the
user has looked at its month report and is happy with it. Late Chase rows
(statement cycle ends ~29th) arrive by Plaid on their own.

## Legacy: local CSV month (only if Plaid is down)

The old pipeline still works for a month of CSVs in `input/<account>/`
(**don't run `expense download`**; check file names/timestamps only):

```
.venv/bin/expense enrich --month $MONTH --source amazon|target|venmo --verbose
.venv/bin/expense process --month $MONTH --verbose
.venv/bin/expense db sync --month $MONTH     # attaches splits to the app's rows
```

`expense db sync` recognizes rows Plaid already created (same account,
amount, ±3 days) and attaches the splits to them instead of duplicating.
`expense push` (Google Sheet) is retired; the Sheet is kept for posterity
only. Confirm with the user before any push.

---

## Browser automation notes (read before enriching)

These are hard-won lessons from debugging this project's scrapers — read
before assuming something is broken vs. expected:

- **Browser channel is automatic now.** `AMAZON_BROWSER_CHANNEL` /
  `TARGET_BROWSER_CHANNEL` no longer need to be set — `resolve_browser_channel()`
  (in `src/expense_tracker/enrichment/browser.py`) defaults to real Chrome
  whenever it's installed, since Playwright's bundled Chromium is much more
  likely to get trapped in Amazon's signin loop or Target's PerimeterX
  challenge. Only set the env var (to `chrome`, or `""` to force bundled) if
  you need to override this.
- **Amazon**: headful by design (2FA needs a visible browser). A saved
  session usually logs in silently; if it doesn't, the command waits up to
  `AMAZON_LOGIN_TIMEOUT` (default 300s) for the human to complete login/2FA
  in the window, in the *same* process — no separate step needed.
- **Target**: can show a PerimeterX CAPTCHA or a "human verification" step
  — wait for the user to clear it in the browser window
  (`TARGET_CAPTCHA_TIMEOUT`, default 300s) before it proceeds.
- **Proton Pass session can silently lapse** (2026-12: "Local encryption key
  not found … Forcing logout"). Enrichment falls back to saved browser
  sessions / manual login, so it still works, but ask the user to run
  `! pass-cli login` if the log shows "Could not get credentials".
- **Venmo**: login detection checks the real session via
  `GET /api/user/profile` (200 vs 401) rather than guessing from the page —
  this was a recurring source of silent failures before 2026-10-06's rewrite
  (see below), so trust it. Data comes from the real `/api/stories` JSON API
  (the same one the web app's "Load More" button calls), not DOM scraping.
- **Never put a time limit on an enrich run.** Enrichment waits on humans
  (2FA, CAPTCHAs) and Target can take well over 10 minutes. A tool-level
  `timeout` (or a `timeout N` wrapper) SIGTERM-kills the live browser
  session mid-run — that's how a Target run died on 2026-11-03. Run it in
  the background with no timeout, and send output to a log file
  (`> log 2>&1`), not `| tail`, which shows nothing if the run dies.
- **If you ever pop open a throwaway browser window yourself** (e.g. to
  visually confirm which account a saved session belongs to) — always give
  it a clean shutdown path (a SIGTERM handler that calls `context.close()`),
  never leave it in a bare `while True: sleep()` loop that has to be killed
  outright. Repeated abrupt kills against the same profile correlated
  directly with Venmo forcing re-logins. Also: never trust "0 results" or "no
  login needed" from a fresh/rarely-used account without a quick visual
  identity check first (navigate to the account's own page, ask the user
  "whose account is this?") — a stale or wrong session can silently return
  plausible-looking but empty/wrong data.

### Session retrospective (2026-10-06/07)

A single real month-close session uncovered and fixed, in order: Amazon's
Chromium signin-loop (→ real-Chrome default), a stale Amazon "secondary"
session that was silently re-scraping the primary account, Venmo's
DOM-scraping approach being fundamentally broken (rehashed CSS-in-JS class
names, manually-paginated feed, a logged-out routing quirk that faked
"logged in"), a Decimal-parsing bug on Venmo's real amount format
(e.g. `- 1.00` with a space between the sign and the dollar sign), an un-excluded large internal transfer
inflating Miscellaneous, ~80 Shopping-category rows with no subcategory (and
several outright miscategorized), and an Amazon item-name extraction gap
specific to Whole Foods Market pickup orders. None of this was obvious
upfront — if next month surfaces something equally surprising, debug it the
same way: pop open a visible browser on the live session, verify identity
and real page structure before assuming the code or the data is wrong, and
prefer a real upstream API over scraping the DOM when one is discoverable
(network-tab style capture, e.g. watching what a "Load More" button
actually calls).
