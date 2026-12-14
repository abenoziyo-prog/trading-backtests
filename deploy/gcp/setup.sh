#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu 24.04 server for the live GEX map. Run it as your normal user (not root):
#
#   curl -fsSL https://raw.githubusercontent.com/abenoziyo-prog/trading-backtests/main/deploy/gcp/setup.sh | bash
#
# It installs Python and Tailscale, clones the repository to ~/trading-backtests, makes the virtual environment,
# creates an empty .env (mode 600) for the Schwab keys, and installs three systemd units:
#   gex-map-server.service  always on: serves data/schwab/gex/live on port 8080 to Tailscale devices only
#   gex-live.timer          starts gex-live.service (deploy/gcp/run_map.sh) at 06:25 New York, Monday to Friday
# Safe to run again: it pulls the latest code and rewrites the units.
set -euo pipefail
REPO_URL="https://github.com/abenoziyo-prog/trading-backtests.git"
ROOT="$HOME/trading-backtests"
USER_NAME="$(id -un)"

echo "== packages"
sudo apt-get update -qq
sudo apt-get install -y -qq git python3 python3-venv python3-pip curl rsync >/dev/null

echo "== repository"
if [ -d "$ROOT/.git" ]; then git -C "$ROOT" pull --ff-only; else git clone "$REPO_URL" "$ROOT"; fi
cd "$ROOT"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -e ".[nqbot]"

echo "== keys file"
if [ ! -f .env ]; then
  umask 077
  cat > .env <<'ENV'
# Schwab developer app used by this server (keep it separate from the Mac's app). Never commit this file.
SCHWAB_API_KEY=
SCHWAB_APP_SECRET=
SCHWAB_CALLBACK_URL=https://127.0.0.1:8182
ENV
fi
chmod 600 .env
mkdir -p state/nqbot data/schwab/gex/live
chmod 700 state

echo "== systemd units"
for unit in gex-live.service gex-live.timer gex-map-server.service; do
  sed -e "s|@USER@|$USER_NAME|g" -e "s|@ROOT@|$ROOT|g" "deploy/gcp/$unit" | sudo tee "/etc/systemd/system/$unit" >/dev/null
done
sudo systemctl daemon-reload
sudo systemctl enable --now gex-map-server.service gex-live.timer

echo "== Tailscale"
if ! command -v tailscale >/dev/null; then curl -fsSL https://tailscale.com/install.sh | sh; fi
sudo tailscale up --hostname gex-map || true

cat <<MSG

Done. Next:
  1. nano $ROOT/.env        put in SCHWAB_API_KEY and SCHWAB_APP_SECRET, then save (Ctrl-O, Enter, Ctrl-X)
  2. cd $ROOT && source .venv/bin/activate && python bots/schwab_login.py
  3. On the Mac (with Tailscale on): open http://gex-map:8080/live_map.html once the map has run
The map starts by itself at 06:25 New York on weekdays. To start it now:  sudo systemctl start gex-live.service
Its output:  journalctl -u gex-live.service -f
MSG
