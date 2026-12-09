#!/bin/sh
# Nightly consistent SQLite backup, keeping 30 days. Installed into the budget
# user's crontab by deploy.sh.
set -eu
cd /opt/budget
stamp=$(date +%Y-%m-%d)
sqlite3 data/budget.db ".backup backups/budget-${stamp}.db"
gzip -f "backups/budget-${stamp}.db"
find backups -name 'budget-*.db.gz' -mtime +30 -delete
