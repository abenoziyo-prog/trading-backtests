#!/usr/bin/env bash
# Run the live map (ES and NQ) until 16:15 New York, starting it again if it stops early (a crash, a lost
# connection). Started each weekday at 06:25 New York by gex-live.timer. Market data only: no orders exist in the code.
set -u
cd "$(dirname "$0")/../.."
source .venv/bin/activate
UNTIL="${GEX_UNTIL:-16:15}"
ARGS="${GEX_ARGS:---underlying BOTH}"
past_until() { [ "$(TZ=America/New_York date +%H:%M)" \> "$UNTIL" ] || [ "$(TZ=America/New_York date +%H:%M)" = "$UNTIL" ]; }
while ! past_until; do
  # shellcheck disable=SC2086
  python bots/gex_live.py $ARGS --until "$UNTIL"
  past_until && break
  echo "$(TZ=America/New_York date +%H:%M:%S) map stopped before $UNTIL New York; starting again in 30 seconds"
  sleep 30
done
echo "done for the day"
