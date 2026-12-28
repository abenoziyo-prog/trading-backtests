# Run the live GEX map on a Google Cloud server

The map (`bots/gex_live.py --underlying BOTH`) runs on a small Google Cloud VM every weekday from 06:25 to 16:15
New York. You watch it from the Mac (or phone) over Tailscale, and each night the Mac copies the data home.
Market data only: the code has no order calls.

| Piece | What it does |
|---|---|
| `deploy/gcp/setup.sh` | One-time setup on the VM: Python, repo, virtual env, `.env`, Tailscale, the systemd units below |
| `gex-live.timer` → `deploy/gcp/run_map.sh` | Starts the map at 06:25 New York Mon-Fri; starts it again after 30 s if it stops before 16:15 |
| `gex-map-server.service` → `bots/map_server.py` | Serves `data/schwab/gex/live/` on port 8080 to Tailscale devices only, gzip + 304 Not Modified |
| `scripts/pull_from_vm.sh` (Mac) | Copies the VM's `data/schwab/gex/` to the Mac's `data/schwab/gex_cloud/` (new files only) |

## 1. Create the VM (Google Cloud console)
Compute Engine → **Create a VM**:
- Name `gex-map`, region `us-east1`.
- Machine: E2, **e2-standard-2** (2 vCPU, 8 GB).
- OS and storage: **Ubuntu 24.04 LTS (x86/64)**, Standard persistent disk, **50 GB**.
- Networking: leave HTTP/HTTPS unticked; Network Service Tier **Standard**.
- Security → Manage access → add the Mac's public key (`ssh-keygen -t ed25519`, then `cat ~/.ssh/id_ed25519.pub`).
  The last word of that line is the user name on the VM.

Check that Billing shows the trial credit first. Port 8080 stays closed to the internet: Google's default firewall only
opens SSH, and `map_server.py` refuses any address outside this machine and Tailscale anyway.

## 2. Set it up (on the VM)
```bash
ssh <user>@<External IP>
curl -fsSL https://raw.githubusercontent.com/abenoziyo-prog/trading-backtests/main/deploy/gcp/setup.sh | bash
```
It ends with a Tailscale login link: open it and approve. Then:
```bash
nano ~/trading-backtests/.env          # SCHWAB_API_KEY and SCHWAB_APP_SECRET of the server's own Schwab app
cd ~/trading-backtests && source .venv/bin/activate && python bots/schwab_login.py
```
Use a **separate Schwab developer app** for the server. One token file must never be used on two machines (schwab-py:
whichever renews first locks the other out), and the Mac keeps its own login for the positioning brief.

## 3. Watch it (Mac, Tailscale on)
`http://gex-map:8080/live_map.html`. To start the map outside the timer: `sudo systemctl start gex-live.service`;
to watch its output: `journalctl -u gex-live.service -f`. **Stop running the map on the Mac**: the two runs cannot see
each other and would share Schwab's request limit.

## 4. Data back to the Mac
```bash
cd ~/trading-backtests && scripts/pull_from_vm.sh          # first time by hand (creates data/schwab/gex_cloud/)
crontab -e                                                 # then nightly, 01:30 Istanbul:
30 1 * * 2-6 cd ~/trading-backtests && scripts/pull_from_vm.sh >> data/schwab/gex_cloud/pull.log 2>&1
```
The VM's files go to `gex_cloud/`, so its `gex_live.csv` and friends never overwrite the Mac's own history.

## Every 7 days
```bash
ssh <user>@gex-map 'cd trading-backtests && .venv/bin/python bots/schwab_login.py'
```
(or log in and run it). The Schwab refresh token lasts 7 days and cannot be extended.

## Updating the code
```bash
ssh <user>@gex-map 'cd trading-backtests && git pull && sudo systemctl restart gex-map-server'
```
The map picks up new code at its next start (next weekday 06:25, or `sudo systemctl restart gex-live.service`).

## Limits
- Trial: $300 for 90 days. On day 91 without an upgrade Google stops the VM and deletes it after 30 days; with an
  upgrade e2-standard-2 costs about $49 a month. Decide by day 80.
- The timer also fires on market holidays; the map then retries until 16:15 and writes nothing useful.
- Disk: up to ~170 MB a day (estimate), so 50 GB lasts most of a year; nothing is deleted automatically.

## Paper trading engine

`deploy/gcp/install_paper.sh` installs `scripts/algo_paper.py` in its own checkout, `~/paper-engine`. cron starts it on weekdays
before the open; it reads the recorder's files, simulates every kept model and stops after the close. No order code, no Schwab access.

- Totals: `http://gex-map:8080/paper.html` (any device on your Tailscale network).
- Logs: `~/paper-engine/reports/paper/` on the server; `scripts/pull_from_vm.sh` copies them to `reports/paper/` on the Mac.
- Install or update, from the Mac: `ssh <user>@gex-map 'bash -s' < deploy/gcp/install_paper.sh`. A running engine takes new code at its next start.
- ES library: `scp reports/algo/library/library.csv <user>@gex-map:paper-engine/reports/algo/library/`.
- Stop it: `crontab -e` on the server, remove the `algo_paper.py` line, then `pkill -f algo_paper.py`.
- If prices stop during a session (`WARNING` on the page), renew the Schwab login: `python bots/schwab_login.py`, then `pkill -f gex_live.py`
  if the map is running (it starts again within 30 seconds). The engine finishes the interrupted session by itself the next weekday
  from 07:00 New York, once the recorder has fetched the missing bars.
