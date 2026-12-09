#!/usr/bin/env bash
# Deploy the Budget app to VM 140 from a workstation checkout.
#
#   deploy/deploy.sh             # update code + config, rebuild, restart
#   deploy/deploy.sh --seed-db   # also upload data/budget.db (first install only;
#                                # refuses to overwrite an existing server DB)
set -euo pipefail

HOST="${BUDGET_HOST:-budget@192.168.50.40}"
KEY="${BUDGET_SSH_KEY:-$HOME/.ssh/id_ed25519}"
SSH=(ssh -i "$KEY" -o BatchMode=yes "$HOST")
RSYNC_SSH="ssh -i $KEY -o BatchMode=yes"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "==> code"
rsync -az --delete -e "$RSYNC_SSH" \
  --exclude '__pycache__' --exclude '*.pyc' \
  pyproject.toml README.md src deploy "$HOST:/opt/budget/app/"

echo "==> config (accounts, rules, taxonomy)"
"${SSH[@]}" 'mkdir -p /opt/budget/config'
rsync -az -e "$RSYNC_SSH" config.toml rules.toml categories.toml "$HOST:/opt/budget/config/"

if [[ "${1:-}" == "--seed-db" ]]; then
  if "${SSH[@]}" 'test -e /opt/budget/data/budget.db'; then
    echo "!! server already has a database; not overwriting" >&2
    exit 1
  fi
  echo "==> seeding database"
  .venv/bin/python - <<'PY'
import sqlite3
conn = sqlite3.connect("data/budget.db")
conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
conn.close()
PY
  rsync -az -e "$RSYNC_SSH" data/budget.db "$HOST:/opt/budget/data/budget.db"
fi

echo "==> server setup + restart"
"${SSH[@]}" 'bash -s' <<'REMOTE'
set -euo pipefail
cd /opt/budget
install -m 0644 app/deploy/compose.yaml compose.yaml
install -m 0755 app/deploy/backup.sh backup.sh
if [ ! -f .env ]; then
  umask 077
  cat > .env <<ENV
BUDGET_SECRET=$(openssl rand -hex 32)
BUDGET_API_TOKEN=$(openssl rand -hex 24)
# Paste the token from \`claude setup-token\` to enable AI categorization:
CLAUDE_CODE_OAUTH_TOKEN=
ENV
  echo "created /opt/budget/.env"
fi
{ crontab -l 2>/dev/null || true; } | { grep -v '/opt/budget/backup.sh' || true; } > /tmp/budget.cron
echo '30 2 * * * /opt/budget/backup.sh >> /opt/budget/backups/backup.log 2>&1' >> /tmp/budget.cron
crontab /tmp/budget.cron && rm -f /tmp/budget.cron
docker compose up -d --build
docker image prune -f >/dev/null
for i in $(seq 1 30); do
  if curl -fsS http://localhost/healthz >/dev/null 2>&1; then echo "healthy"; exit 0; fi
  sleep 2
done
echo "!! app did not become healthy" >&2
docker compose logs --tail 50
exit 1
REMOTE
echo "==> done: http://budget.lab  (or http://192.168.50.40)"
