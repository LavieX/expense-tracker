---
name: monthly-close
description: Run the full monthly expense close for this project (download, enrich Amazon/Target/Venmo, process, review, learn, push). Use when the user asks to "do September", "close out last month", "process <month>", or similar for the expense-tracker project.
---

# Monthly Expense Close

Run the monthly close for the target month (`args`, e.g. `2026-10`; if not
given, ask the user which month). Follow AGENTS.md's hard rules throughout:
never read/print/commit real data files yourself (`config.toml`, `input/`,
`output/`, `enrichment-cache/`, `.auth/`) — only the project's own CLI
commands touch them. Run tests (`pytest`) and lint on any code you change.

This skill assumes the environment is already set up as of 2026-10: real
Chrome installed (enrichment defaults to it automatically now — see
"Browser automation notes" below), both Amazon accounts and both Venmo
accounts previously authenticated at least once, and `rules.toml` already
carrying a large base of merchant/product rules. A brand-new environment
will hit more friction than described here; fall back to first-principles
debugging and update this skill with what you learn.

Execute these steps in order, stopping at each **GATE** for the user:

## 1. Download bank CSVs

Hits real bank accounts — confirm with the user first.

```
.venv/bin/expense download --month $MONTH
```

May require interactive MFA (headful browser, human-in-the-loop). Skip this
step if the month's CSVs already exist in `input/*/`.

## 2. Enrich (Amazon, Target, Venmo)

Also real browser automation against real retailer/P2P accounts — confirm
first. Skip any source the user doesn't want. Default (no `--amazon-account`
/ `--venmo-account` flag) covers **both** configured accounts per source in
one call:

```
.venv/bin/expense enrich --month $MONTH --source amazon --verbose
.venv/bin/expense enrich --month $MONTH --source target --verbose
.venv/bin/expense enrich --month $MONTH --source venmo --verbose
```

See "Browser automation notes" below for what to expect and how to handle
login/verification prompts. After this step, sanity-check the counts in each
summary (orders/transactions found and matched) look plausible for a normal
month — a sudden drop to 0 for an account that's usually active is a signal
something broke, not that spending stopped (see the session retrospective at
the bottom of this file for why that's historically been the case here).

## 3. Process

```
.venv/bin/expense process --month $MONTH --verbose
```

## 4. GATE — review

Show the user the full processing summary: categorization rate, top
uncategorized merchants, **missing-subcategory warning** (added 2026-10-07 —
if transactions are categorized but blank-subcategory, this now shows up
automatically as a warning line instead of needing manual CSV inspection),
spending by category, and any other warnings. Flag anything that looks
unusual, e.g.:

- A category total far larger than its neighbors (historically this has
  meant an un-excluded internal transfer landed in Miscellaneous — check
  `rules.toml`'s `[exclude]` section, add a precise pattern, re-process).
- A nonzero missing-subcategory count — ask the user for the merchant/item
  patterns if you can't tell from context, add `[user_rules]` entries in
  `rules.toml` (exact merchant/description string, matching existing style
  — see nearby entries for the convention), re-process to confirm it clears.

Ask whether they want anything corrected before learning/pushing.

## 5. Learn (optional)

Only after the user produces a corrected CSV (e.g. edited in Sheets and
exported, or a local corrected copy):

```
.venv/bin/expense learn --original output/$MONTH.csv --corrected output/$MONTH-corrected.csv --verbose
```

If corrections were learned, re-run step 3 so the output reflects the new
rules.

## 6. GATE — push

Confirm before writing to the real Google Sheet, then upsert only this
month (never `--all` unless explicitly requested):

```
.venv/bin/expense push --month $MONTH --verbose
```

## 7. Recap

Report: transactions processed, categorization rate, rules learned (if any),
rows pushed.

---

## Browser automation notes (read before step 2)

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
- **Venmo**: login detection checks the real session via
  `GET /api/user/profile` (200 vs 401) rather than guessing from the page —
  this was a recurring source of silent failures before 2026-10-06's rewrite
  (see below), so trust it. Data comes from the real `/api/stories` JSON API
  (the same one the web app's "Load More" button calls), not DOM scraping.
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
(`"- $1.00"`, space before `$`), an un-excluded large internal transfer
inflating Miscellaneous, ~80 Shopping-category rows with no subcategory (and
several outright miscategorized), and an Amazon item-name extraction gap
specific to Whole Foods Market pickup orders. None of this was obvious
upfront — if next month surfaces something equally surprising, debug it the
same way: pop open a visible browser on the live session, verify identity
and real page structure before assuming the code or the data is wrong, and
prefer a real upstream API over scraping the DOM when one is discoverable
(network-tab style capture, e.g. watching what a "Load More" button
actually calls).
