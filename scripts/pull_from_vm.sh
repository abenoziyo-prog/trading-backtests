#!/usr/bin/env bash
# Copy the cloud server's map data to this Mac: data/schwab/gex/ on the server -> data/schwab/gex_cloud/ here.
# A separate folder, so the server's gex_live.csv, gex_greeks.csv etc. never overwrite the Mac's own history from
# before the move. Only new or changed files travel, so after the first run it takes seconds. Needs Tailscale on (or any SSH route).
#
#   scripts/pull_from_vm.sh                 # server "gex-map", your Mac user name on it
#   scripts/pull_from_vm.sh ari@gex-map     # another user or host
#
# Nightly, with cron (crontab -e), 01:30 Istanbul = after the 16:15 New York stop:
#   30 1 * * 2-6 cd ~/trading-backtests && scripts/pull_from_vm.sh >> data/schwab/gex_cloud/pull.log 2>&1
set -euo pipefail
HOST="${1:-gex-map}"
cd "$(dirname "$0")/.."
mkdir -p data/schwab/gex_cloud
# --exclude /live/ (the top-level live/ only; SPX_0DTE/live/ etc. are the archive): the page files are rewritten every second and belong to the server's map, not the archive
rsync -az --exclude '/live/' --exclude '*.tmp' "$HOST:trading-backtests/data/schwab/gex/" data/schwab/gex_cloud/
echo "$(date '+%Y-%m-%d %H:%M') pulled from $HOST"
