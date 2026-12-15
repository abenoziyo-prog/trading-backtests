"""Backfill 1-minute ES bars (with volume) from Yahoo for the exit study (scripts/exit_study.py).

    python scripts/fetch_es_history.py                 # the last 29 days of ES=F -> data/yahoo/ES_hist_1min.parquet
    python scripts/fetch_es_history.py --days 20 --ticker ESH27.CME

Yahoo keeps 1-minute bars for about the last 30 days and serves at most about 8 days per request, so this asks in
7-day pieces and merges them into the file (re-running adds new days, keeps old ones). Run it every few weeks to
keep growing the history.

ES=F is the front month: it rolls (December -> March around 2026-12-10), so prices jump ~50 points between the
two contracts. Each session is one contract, so VWAP / SD / ATR inside a day are fine; only moving averages that
warm up across the roll day carry the jump for a few bars. The roll day is printed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from fetch_es_volume import download  # noqa: E402

NY = "America/New_York"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=29, help="calendar days back from today (Yahoo keeps ~30)")
    ap.add_argument("--ticker", default="ES=F")
    ap.add_argument("--out", default=str(ROOT / "data" / "yahoo" / "ES_hist_1min.parquet"))
    a = ap.parse_args(argv)
    end = pd.Timestamp.now(tz=NY).normalize() + pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=a.days + 1)
    parts, t = [], start
    while t < end:
        u = min(t + pd.Timedelta(days=7), end)
        b = download(a.ticker, t.strftime("%Y-%m-%d"), u.strftime("%Y-%m-%d"))
        print(f"{a.ticker} {t:%Y-%m-%d} -> {u:%Y-%m-%d}: {len(b):,} bars")
        if len(b):
            parts.append(b)
        t = u
    if not parts:
        print("nothing downloaded (Yahoo keeps about 30 days of 1-minute bars; try fewer --days)")
        return 1
    new = pd.concat(parts)
    f = Path(a.out)
    f.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_parquet(f) if f.exists() else pd.DataFrame()
    allb = pd.concat([old, new]) if len(old) else new
    allb = allb[~allb.index.duplicated(keep="last")].sort_index()
    allb.to_parquet(f)
    rth = allb.between_time("09:30", "15:59")
    days = rth.groupby(rth.index.strftime("%Y-%m-%d")).size()
    full = days[days >= 300]
    print(f"saved -> {f}: {len(allb):,} bars, {len(full)} full cash sessions ({full.index.min()} .. {full.index.max()})")
    c = allb.close
    jumps = (c.diff().abs() > 25) & (c.index.to_series().diff() > pd.Timedelta(minutes=30)).to_numpy()
    for ts in c.index[jumps]:
        print(f"  gap of {c.diff().loc[ts]:+.2f} pts at {ts:%Y-%m-%d %H:%M} (contract roll or weekend gap)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
