# Deploying Budget (VM 140 · budget.lab · 192.168.50.40)

The Budget web app runs as one Docker container on Proxmox VM 140 (Ubuntu
24.04, user `budget`, `ssh -i ~/.ssh/id_ed25519 budget@budget.lab`). It is
reachable on the LAN at <http://budget.lab> (and via Tailscale's subnet
router when away).

## Layout on the VM

```
/opt/budget/
  app/          repo copy (build context) — written by deploy.sh
  config/       config.toml, rules.toml, categories.toml (read-only in container)
  data/         budget.db  (SQLite, WAL) — THE source of truth
  backups/      nightly budget-YYYY-MM-DD.db.gz, 30 days kept
  compose.yaml  from deploy/compose.yaml
  .env          BUDGET_SECRET, BUDGET_API_TOKEN, CLAUDE_CODE_OAUTH_TOKEN (0600)
  backup.sh     run by cron at 02:30
```

## Deploy / update

From the workstation checkout:

```bash
deploy/deploy.sh             # sync code + config, rebuild, restart, health-check
deploy/deploy.sh --seed-db   # first install only: also upload data/budget.db
```

`deploy.sh` re-copies `rules.toml` and `categories.toml` each time, so rule
changes made during the monthly close reach the app on the next deploy.
Rules created in the app ("all from merchant") live in the database
(`app_rules`) and take precedence over `rules.toml`.

## Users

```bash
ssh budget@budget.lab
cd /opt/budget && docker compose exec budget expense db add-user colleen --name Colleen
```

`add-user` prompts for the password and also resets an existing user's
password. Everyone can change their own password at `/account`.

## AI categorization (Claude Max via the CLI)

New uploaded rows that no rule matches are sent to the `claude` CLI in the
background. To enable it:

1. On any machine logged in to Claude Code with the Max plan: `claude setup-token`
2. Put the token in `/opt/budget/.env` as `CLAUDE_CODE_OAUTH_TOKEN=...`
3. `cd /opt/budget && docker compose up -d` (the log line
   `budget: AI categorization = claude` confirms it)

Without a token the app still works; unmatched rows stay "Uncategorized" for
review and the Transactions page shows them under "needs category".

## Bank feeds (Plaid)

`/connections` (Import → "Bank connections") links banks through Plaid's free
Trial plan (≤10 connected logins). Settings in `/opt/budget/.env`:
`PLAID_CLIENT_ID`, `PLAID_PROD_SECRET` (and `PLAID_SANDBOX_SECRET`),
optional `PLAID_ENV` (default `production`), `PLAID_SYNC_HOURS` (default 4;
0 = only "Sync now"), `PLAID_REDIRECT_URI` (only for mobile OAuth; needs
HTTPS). Connect banks from a **desktop** browser.

How it behaves (`src/expense_tracker/plaid.py`):

- A new connection starts in **preview**: transactions are fetched into
  `plaid_transactions` and the page shows what would happen (match / new /
  excluded / history) without touching the books. **Go live** applies them.
- Each Plaid account maps to a configured account. Its start date is the
  latest date already in the books; earlier Plaid rows are only *matched*
  (same account + amount within 3 days), never added, so CSV history is
  never duplicated.
- Pending charges are added (marked *pending*) and updated in place when
  they post. Card payments / account transfers are stored as excluded.
- A later CSV upload that contains a Plaid-added row adopts it (CSV text
  and identity win) instead of adding a duplicate.
- Expired bank logins show a **Re-login** button.

## Monthly close → app

The Claude-driven monthly close (enrichment, LLM categorization) still runs on
the workstation. After `expense process --month YYYY-MM`:

```bash
export BUDGET_API_TOKEN=...   # from /opt/budget/.env on the VM
expense db sync --month YYYY-MM          # posts to http://budget.lab/api/sync
```

This attaches the categorized line items (including Amazon/Target/Venmo item
splits) to the bank rows the app already has, creating any it doesn't.
Rows someone edited in the app are left alone.

## Backups and restore

`backup.sh` runs nightly (`crontab -l` as `budget`). To restore:

```bash
cd /opt/budget && docker compose stop
gunzip -c backups/budget-YYYY-MM-DD.db.gz > data/budget.db && rm -f data/budget.db-wal data/budget.db-shm
docker compose start
```

VM 140 is not yet in a Proxmox vzdump job (same as VMs 120/130).

## Health

`curl http://budget.lab/healthz` → `{"ok": true, "schema": N}`;
`docker compose logs -f budget` for logs.
