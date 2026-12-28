#!/usr/bin/env bash
# Install or update the paper trading engine on the cloud server. Run it there as your normal user, no sudo needed:
#
#   ssh <user>@gex-map 'bash -s' < deploy/gcp/install_paper.sh
#
# It keeps its own checkout in ~/paper-engine, so an update never touches the live map in ~/trading-backtests, and uses
# that one's Python environment and recorder files. cron starts scripts/algo_paper.py --once every five minutes; flock
# lets only one run, and outside a session it stops at once. So it survives a crash or a reboot.
# Needs ~/paper-engine/reports/algo/library/library.csv (the ES library, copied from the Mac).
# Simulated fills only: no order code, no Schwab access.
set -euo pipefail
MAP="$HOME/trading-backtests"
DIR="$HOME/paper-engine"
if [ -d "$DIR/.git" ]; then git -C "$DIR" pull -q --ff-only; else git clone -q https://github.com/abenoziyo-prog/trading-backtests.git "$DIR"; fi
mkdir -p "$DIR/reports/paper" "$DIR/reports/algo/library"
RUN="cd $DIR && flock -n reports/paper/.lock nice -n 15 $MAP/.venv/bin/python -u -W ignore scripts/algo_paper.py --once --workers 2 --root $MAP/data/schwab/gex/rec --page $MAP/data/schwab/gex/live >> reports/paper/engine.log 2>&1"
{ crontab -l 2>/dev/null | grep -v algo_paper.py || true; echo "*/5 * * * * $RUN"; } | crontab -
echo "installed at $(git -C "$DIR" log --oneline -1)"
[ -f "$DIR/reports/algo/library/library.csv" ] || echo "MISSING: reports/algo/library/library.csv (copy it from the Mac)"
