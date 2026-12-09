---
name: monthly-close
description: Run the full monthly expense close for this project (verify the user's manually downloaded bank CSVs, enrich Amazon/Target/Venmo, process, review, learn, push, report). The kickoff phrase is "new files are ready" — the user has just dropped fresh bank exports into input/. Also use when the user asks to "do September", "close out last month", "process <month>", or similar for the expense-tracker project.
---

# Monthly Expense Close

**Kickoff:** the user downloads bank CSVs by hand (the banks' bot detection
defeats scripted downloads) and saves them into `input/<account>/`, then
says **"new files are ready"**. That message starts this whole workflow.

Follow AGENTS.md's hard rules throughout: never read/print/commit real data
files yourself (`config.toml`, `input/`, `output/`, `enrichment-cache/`,
`.auth/`) — only the project's own CLI commands touch their contents. Run
tests (`pytest`) and lint on any code you change.

This skill assumes the environment is already set up as of 2026-10: real
Chrome installed (enrichment defaults to it automatically — see "Browser
automation notes" below), both Amazon accounts and both Venmo accounts
previously authenticated at least once, and `rules.toml` carrying a large
base of merchant/product rules validated against `categories.toml`. A
brand-new environment will hit more friction than described here; fall
back to first-principles debugging and update this skill with what you
learn.

Execute these steps in order, stopping at each **GATE** for the user:

## 0. Pick the month

Use the month the user named (`args`, e.g. `2026-10`, or "new files are
ready for October"). Otherwise assume the **previous calendar month** —
the usual case, since exports are pulled after a month closes — and state
that assumption in the step 2 confirmation so the user can correct it.

## 1. Confirm the files landed

**Do not run `expense download`.** It exists but is not used: the banks'
bot detection blocks it. Downloads are the user's job.

Check file *names and timestamps only* (never open or print contents):

```
ls -lt input/*/
```

Each account directory (Chase, Capital One, Elevations — see
`config.toml.example` for the layout) should have a recently modified CSV.
If one looks stale or missing, tell the user which account before going
further; a missing export silently drops that account's spending from the
month. The step 3 summary's per-institution counts are the second check.

## 2. Enrich (Amazon, Target, Venmo)

Real browser automation against real retailer/P2P accounts — confirm
first, in one question that also restates the month. Skip any source the
user doesn't want. Default (no `--amazon-account` / `--venmo-account`
flag) covers **both** configured accounts per source in one call:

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

Check the per-institution transaction counts: an account with 0 (or far
fewer than usual) usually means its CSV didn't cover the month.

## 4. GATE — review

Show the user the full processing summary: categorization rate, top
uncategorized merchants, missing-subcategory warning, spending by category,
and any other warnings. Flag anything that looks unusual, e.g.:

- A category total far larger than its neighbors (historically this has
  meant an un-excluded internal transfer landed in Miscellaneous — check
  `rules.toml`'s `[exclude]` section, add a precise pattern, re-process).
- A nonzero missing-subcategory count — ask the user for the merchant/item
  patterns if you can't tell from context, add `[user_rules]` entries in
  `rules.toml` (exact merchant/description string, matching existing style
  — see nearby entries for the convention), re-process to confirm it clears.
- **"Rule outside categories.toml taxonomy"** warnings — a rule names a
  category/subcategory that doesn't exist. Fix the rule (or, if it's a real
  new bucket, add it to `categories.toml` *and* the `_DEFAULT_CATEGORIES_TOML`
  copy in `config.py` — `tests/test_taxonomy.py` enforces both). To fix a
  stale **learned** rule, add a `[user_rules]` entry with the identical
  pattern (see the "Overrides for stale [learned_rules]" block) — never
  hand-edit `[learned_rules]`.
- "AI categorization: ... not in categories.toml" — the LLM invented a
  name; those rows are left Uncategorized / subcategory-blank for review.
- **LLM categorization is not deterministic across re-runs.** Any re-process
  (e.g. after adding a rule) can move large *unruled* merchants between
  categories (2026-11: a $2.2k Tuff Shed charge flipped Housing → Home &
  Garden; $750 flipped Health & Fitness → Travel). After every re-process,
  compare category totals to the previous run; for any big swing, ask the
  user and pin the merchant with a `[user_rules]` entry before pushing.
- Elevations rejected mobile deposits show up as a `MOBILE DEP REJ` debit
  whose matching `Deposit by Check` credit is already excluded — both are
  excluded now (`[exclude]`); watch for similar reversal pairs.

Ask whether they want anything corrected before learning/pushing.

## 5. Learn (optional)

Only after the user produces a corrected CSV (e.g. edited in Sheets and
exported, or a local corrected copy):

```
.venv/bin/expense learn --original output/$MONTH.csv --corrected output/$MONTH-corrected.csv --verbose
```

Corrections that use a name outside `categories.toml` are rejected and
listed ("Rejected (not in categories.toml)") — fix the spelling in the
corrected CSV and re-run. If corrections were learned, re-run step 3 so
the output reflects the new rules. For one-off fixes directly in the sheet,
`expense update` patches single rows (validated against the taxonomy too).

## 6. GATE — sync to the Budget app

As of 2026-12-09 the **Budget web app** (<http://budget.lab>, VM 140; see
`deploy/README.md`) is the source of truth; the Google Sheet is kept for
posterity and no longer pushed. Confirm with the user, then push the
processed month (categories + Amazon/Target/Venmo splits) into the app:

```
export BUDGET_API_TOKEN=...   # ask the user, or: ssh budget@budget.lab 'grep API /opt/budget/.env'
.venv/bin/expense db sync --month $MONTH
```

It attaches line items to bank rows the app already has (from weekly web
uploads) by position-independent identity, creates any it doesn't, and
never overwrites rows someone edited in the app (reported as "left alone").
If rules.toml changed during the close, run `deploy/deploy.sh` so the app's
upload categorization uses the new rules too.

Only push to the Sheet (`expense push --month $MONTH`) if the user asks.

## 7. Report (optional) and recap

Offer to build the month's PDF report (system Python, which has
matplotlib + fpdf; the script lives in the gitignored `reports/` dir):

```
python3 reports/monthly_report.py $MONTH
```

## 8. Re-close the previous month (Chase boundary days)

(With the app, boundary days are handled automatically: uploads are filed by
transaction date and deduplicated by identity. Re-processing the prior month
locally and re-running `expense db sync --month <prev>` is still how its
splits/categories reach the app.)


Chase exports follow the **statement cycle** (~29th to ~29th), not the
calendar month, so the last day or two of every month only arrive in the
*next* month's export (found 2026-11: Sep 30's Chase rows were missing from
September's output). After closing $MONTH, re-run `expense process` for the
previous month (enrichment cache is reused; no browser needed), show the
before/after per-category deltas, and offer `expense push --month <prev>`.
This month's own tail days get picked up the same way next month.

Then recap: transactions processed per account, categorization rate, rules
learned/rejected (if any), rows pushed, report path, prior-month delta.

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
