# Budget — household budgeting app (design)

Status: **MVP deployed 2026-12-09** (see `deploy/README.md`). A simplified, self-hosted take on Mint-style
budgeting built on top of the existing `expense_tracker` pipeline.

## Goals

1. **Track** — every household transaction, categorized, searchable, editable.
2. **Budget forward** — a monthly amount per category (optionally per
   subcategory), planned for the months ahead.
3. **Report progress** — how each category is tracking against budget this
   month and year-to-date; over/under spends; trends.
4. **Ingest often** — weekly (or ad-hoc) bank CSV drops, not just a monthly
   close, without double counting.

Non-goals (for now): bank API connections (bank bot detection is why we
download by hand), investments/net worth, bill pay, mobile app (the web UI
should work on phones).

## Decisions (from the user, 2026-12-09)

| Topic | Decision |
|---|---|
| Name / host | `budget`, Proxmox **VM 140**, `192.168.50.40`, `budget.lab` |
| Source of truth | **The app's database.** Google Sheets push retired; one final full export kept for posterity. |
| Users | **Separate logins** for each household member; edits are attributed. |
| Ingestion | Multiple times a month: **web upload** and **Slack (`tobey.fam`) file drop**; CLI stays for enrichment. |
| Budgets | Monthly per category; **rollover is a per-category flag**. |
| Overspend | Carries into next month as **already-spent dollars** (budget 100, spent 150 → next month 100 with 50 used). |
| LLM categorization | **Max plan via the `claude` CLI** (`claude setup-token` → `CLAUDE_CODE_OAUTH_TOKEN`); revisit the API-key adapter if it proves fragile. |

## Architecture

```
 workstation (WSL)                          VM 140 "budget" (Docker Compose)
 ───────────────────                        ─────────────────────────────────
 bank CSVs (manual) ──upload──────────────▶ web app (FastAPI + HTMX)
 expense enrich (Chrome, 2FA)                 │  import service ◀── Slack bot
   └─ expense sync ──HTTPS (token)──────────▶ │  (Socket Mode, #expenses)
                                              ▼
                                         SQLite (WAL) ── nightly backup
                                              │
                                         expense_tracker library
                                         (parsers, rules, categorizer, LLM)
```

- **One codebase.** The app lives in this repo as `src/expense_tracker/web/`
  (plus `budget/` service bits as needed) and imports the existing parsers,
  rule engine, taxonomy and LLM adapters. The CLI keeps working.
- **Stack (as built):** FastAPI, stdlib `sqlite3` (WAL) with numbered
  migrations in `db.py` (`PRAGMA user_version`), Jinja2 + HTMX, Chart.js
  (both vendored under `web/static`), stdlib scrypt password hashing,
  signed-cookie sessions. No JS build step.
- **Rules stay in `rules.toml`** (versioned in git, readable by the CLI).
  The app writes `[user_rules]`/`[learned_rules]` through the existing
  `categorizer` functions, never by hand. *(Open: whether the server copy is
  a git checkout that commits rule changes, or rules move into the DB with a
  TOML export. Leaning git checkout for auditability.)*

## Data model (sketch)

- `users` (id, name, email, password_hash)
- `accounts` (institution, account name/type — mirrors `[[accounts]]`)
- `imports` (id, user, source = web|slack|cli, account, filename, sha256,
  row counts new/existing/changed, created_at, undone_at)
- `transactions` (id, account, txn_date, post_date, merchant, description,
  amount Decimal-as-text/integer cents, category, subcategory, is_return,
  is_recurring, source, split_from, identity_key, occurrence, import_id,
  categorized_by = rule|llm|user, updated_by, updated_at)
- `excluded_transactions` (same identity, reason) — so excluded rows also
  dedupe and can be reviewed
- `enrichment_items` (line items from Amazon/Target/Venmo, linked to parent)
- `budgets` (category, subcategory nullable, month, amount)
- `category_settings` (category, rollover bool)
- `audit_log` (who changed what, when)

Money is stored as integer cents (Decimal in Python); dates as ISO dates.

## Transaction identity and deduplication (the hard part)

**Problem found:** today's `generate_transaction_id` hashes the row's
*position in the CSV file* (`row_ordinal`). The same charge in a weekly
export and a month-end export lands at different positions → different IDs
→ double counting. (The docstring's claim of stability across overlapping
downloads is wrong.)

**New identity:**

```
identity_key = hash(account, txn_date, amount_cents, normalized_merchant)
occurrence   = 1..k among rows with the same identity_key *in one file*
```

**Import reconciliation (count-based upsert):** for each `identity_key`,
let N = occurrences in the incoming file and M = rows already stored. Insert
`max(0, N − M)` new rows; never delete on import. Overlapping weekly,
monthly and Slack drops of the same period therefore converge on the true
set. Two identical coffees on the same day are both kept (N = 2).

Edge cases to handle:
- **Description drift** between exports (Chase occasionally changes the
  description text for the same charge once it posts): normalize merchant
  aggressively; flag "probable duplicates" (same account/amount, date ±3
  days, similar merchant) in the import preview instead of auto-merging.
- **Pending vs posted:** only import posted rows (Chase/Elevations exports
  include a status/post-date column); pending rows are skipped and counted.
- **Corrections survive re-import:** user edits live on the stored row;
  re-importing never overwrites category/subcategory set by a user.
- **Every import is previewed** (new / existing / suspected duplicate /
  skipped) and can be **undone** as a unit.

Months are assigned from `txn_date`, so the Chase statement-cycle "re-close
the previous month" step disappears.

## Ingestion paths

1. **Web upload** — drag a CSV; the institution is auto-detected from the
   header (parsers registry); preview → confirm.
2. **Slack** — a bot in `tobey.fam` (Socket Mode, no public endpoint, own
   app separate from the gc gateway) watches `#expenses`. A CSV posted there
   is imported as the posting user (Slack user ↔ app user mapping) and the
   bot replies in-thread with the import summary and a budget snapshot.
   Needs `files:read`, `chat:write`, `channels:history` scopes. Confirmation
   via an in-thread button, or auto-commit with an "undo" button.
3. **CLI `expense sync`** — after `expense enrich` on the workstation, push
   enrichment line items to the app (API token). Enrichment stays on the
   workstation because it needs real Chrome + human 2FA.

Categorization on import: rules first, then the LLM for the remainder, the
same pipeline as today, run only on the *new* rows.

## Budgets and rollover

For category *c* and month *m*:

```
carry(c, m)     = available(c, m−1) − spent(c, m−1)
                  where available(c, m−1) − spent(c, m−1) < 0  → always carried (overspend)
                  where it is > 0                              → carried only if rollover(c)
available(c, m) = budget(c, m) + carry(c, m)
```

Displayed as: *budget* $100, *carried in* −$50 ("already spent"),
*spent this month*, *remaining*. Assumption to confirm: overspend carries
for **all** categories; underspend carries only for rollover categories.

Planner: seed next 12 months from trailing 3/6/12-month averages per
category (excluding one-offs flagged by the user), edit inline, copy-forward.
Unbudgeted spending shows in its own bucket so nothing disappears.

## Reporting

- **Dashboard:** per-category progress bars vs. % of month elapsed; month
  forecast (spend-to-date + expected recurring charges not yet seen, from
  `recurring.py`); top merchants; recent imports.
- **Over/under:** month-by-month budget vs actual per category, with
  rollover balances.
- **Trends:** category and merchant history (12–24 months), YTD vs budget.
- **Transactions:** filter/search, inline recategorize (optionally "always
  do this" → creates a rule), split view for enriched orders. Clicking a
  category on the Budgets page or dashboard drills down to
  `/transactions?month=YYYY-MM&category=…[&subcategory=…]`: that month's line
  items, with a "spent" total counted exactly like the budget (active rows,
  refunds net, Miscellaneous:Transfers excluded).
- The existing PDF monthly report can be generated from the DB.

## Deployment

- Proxmox VM 140, Ubuntu 24.04 (VM 130's pattern), 2 vCPU / 2 GB RAM / 20 GB disk, `192.168.50.40`.
- Docker Compose: `app` (uvicorn), `slackbot`, optional `caddy` for TLS
  with an internal CA. LAN + Tailscale only; no port forwards.
- Update homelab docs: AdGuard rewrite `budget.lab`, `bin/lab-hosts.txt`,
  `docs/agents.md` as-built table.
- Backups: nightly `sqlite3 .backup` to a dated file kept 30 days + Proxmox
  vzdump of the VM. Restore drill documented.
- Secrets (`ANTHROPIC_API_KEY` or `CLAUDE_CODE_OAUTH_TOKEN`, Slack tokens,
  session secret) in an `.env` with mode 0600, never in git.

## Phases

0. **Foundation** — new identity + reconciliation (with tests for
   overlapping files), DB schema + migrations, `expense db import-history`
   from `output/*.csv`; verify per-month totals match the sheet.
1. **Read-only app** — auth (two users), dashboard, transactions, reports on
   history.
2. **Budgets** — planner, per-category rollover, recategorize → rules.
3. **Ingest** — web upload with preview/undo; `expense sync` for enrichment.
4. **Slack** — `#expenses` bot in `tobey.fam`.
5. **Deploy + cutover** — VM 140, DNS, backups, final Sheets export; retire
   `expense push`.

## Open questions

- LLM path: API key (recommended) vs Max `setup-token`.
- Overspend carry for non-rollover categories (assumed: yes).
- Rules storage on the server: git checkout vs DB-backed.
- Slack import: confirm-before-commit vs auto-commit-with-undo.

## As built (MVP, 2026-12-09)

| Module | Role |
|---|---|
| `identity.py` | `identity_key` + per-file `occurrence`; `reconcile()` count-based upsert |
| `db.py` | schema + migrations (bank_transactions, line_items, legacy_ids, imports, budgets, category_settings, users, app_rules, audit_log, staged_uploads) |
| `history.py` | `expense db import-history --from sheet`: all input CSVs + every Sheet row; per-month reconciliation |
| `budgeting.py` | pure rollover/overspend math, budget suggestions |
| `ingest.py` | upload preview/commit/undo, account auto-detect, app rules → rules.toml → Claude CLI |
| `sync.py` | `expense db sync` / `POST /api/sync`: push a locally closed month (with splits) |
| `web/` | FastAPI app, templates, vendored HTMX + Chart.js |

**History import result (2026-12-09):** 39 bank CSVs → 6,227 distinct bank
transactions; 7,523 Sheet rows → 7,436 line items. 87 Sheet rows (≈$16.5k:
Feb 2025 $2,048, Nov 2025 $367, Feb 2026 $7,466, Mar 2026 $6,583) were legacy
double counts from overlapping input files and are stored once. Every other
month matches the Sheet to the cent.

Resolved open questions: overspend carries for all categories (rollover only
governs underspend); rules made in the app live in the DB (`app_rules`);
Slack ingestion is deferred — web upload is the MVP path.

## As built: bank feeds, enrichment, returns, month report (2026-12-10)

- **Plaid bank feeds** (`plaid.py`, `/connections`): Chase, Capital One and
  Elevations connected on the Trial plan; `/transactions/sync` every 4 h
  (`PLAID_SYNC_HOURS`). New connections start in preview; matching rows
  link to CSV history, new ones are created, card payments/transfers are
  excluded. CSV uploads and `expense db sync` adopt Plaid-created rows
  (same account and amount, ±3 days) instead of duplicating them.
- **Enrich to date** (`enrich_app.py`, `expense enrich` without `--month`):
  `GET /api/enrich/candidates` → scrape only months with un-itemized
  Amazon/Target/Venmo rows (cache ids `app-<identity>-<occurrence>`) →
  `POST /api/enrich`. Rules categorize items; generic matches and misses go
  to the AI. Rows edited in the app are never touched.
- **Returns and reimbursements** (`credits.py`, migration 4):
  `credit_links` pairs a credit bank row with the purchased line item it
  pays back; the credit takes the item's category so the two net out.
  Amazon/Target refunds are matched automatically after every sync,
  upload, enrichment and month sync (same retailer, ≤120 days, exact
  amount or the only item within 50c/1% — Colorado's ~30c delivery fee
  isn't refunded). `line_items.reimbursable` keeps a purchase (and any
  credit linked to it) out of budgets; linking an excluded deposit makes
  it active, unlinking restores it.
- **Month report** (`web/month_report.py`, `/reports/month`): replaces the
  PDF. Same rows as budgets (`ACTIVE_ITEMS`), so totals always agree.
- **AI categorization** runs in the container with
  `CLAUDE_CODE_OAUTH_TOKEN`; the Transactions page shows the pending count,
  a running indicator and the last run.
