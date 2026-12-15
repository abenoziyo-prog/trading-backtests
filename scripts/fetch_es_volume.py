"""1-minute ES bars WITH VOLUME from Yahoo Finance (free), for the VWAP in scripts/greek_price_report.py.

    python scripts/fetch_es_volume.py --day 2026-12-14                       # one day -> data/yahoo/ES_1min.parquet
    python scripts/fetch_es_volume.py --day 2026-12-14 --to 2026-12-15
    python scripts/greek_price_report.py --day 2026-12-14 --root data/schwab/gex_cloud/rec --archive data/yahoo --open

Yahoo keeps 1-minute bars for about the last 30 days, at most 8 days per request, so run it within a few weeks.

Which contract. The map's ES price is Schwab's /ES. Yahoo's ES=F is its own continuous front month, and around a
quarterly roll (the weeks before the 3rd Friday of Mar, Jun, Sep, Dec) the two can point at different contracts,
which trade 30-80 points apart and with very different volume. So the script also downloads the two nearest
quarterly contracts (e.g. ESZ26.CME, ESH27.CME), compares each one's closes with the ES prices the recorder saw
in the same minutes, and keeps the one that matches (median gap under --max-gap points). It refuses to save a series
that matches none, because a VWAP of the wrong contract would sit tens of points off the price line.

Output: <out>/ES_1min.parquet in the 1-minute archive format (index: bar start, America/New_York; open, high, low,
close, volume), merged with what is already there; the chosen ticker goes to <out>/ES_1min_source.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant.live import greek_price as gp  # noqa: E402
from quant.live import livedata as ld  # noqa: E402

NY = "America/New_York"
MONTHS = {3: "H", 6: "M", 9: "U", 12: "Z"}


def third_friday(year: int, month: int) -> pd.Timestamp:
    d = pd.Timestamp(year=year, month=month, day=15)
    return d + pd.Timedelta(days=(4 - d.weekday()) % 7)


def contracts(day) -> list[str]:
    """Yahoo tickers of the two quarterly ES contracts alive on `day`: the front one (expiring on or after it) and
    the next."""
    d = pd.Timestamp(day)
    out, y, m = [], d.year, d.month
    while len(out) < 2:
        if m in MONTHS and third_friday(y, m) >= d.normalize():
            out.append(f"ES{MONTHS[m]}{y % 100:02d}.CME")
        m += 1
        if m > 12:
            m, y = 1, y + 1
    return out


def download(ticker: str, start, end) -> pd.DataFrame:
    """1-minute bars from Yahoo (bar start, New York time), columns open, high, low, close, volume. Empty on failure."""
    import yfinance as yf
    try:
        df = yf.download(ticker, start=start, end=end, interval="1m", prepost=True, progress=False, auto_adjust=False,
                         threads=False)
    except Exception as e:   # network, rate limit, unknown ticker: try the next one
        print(f"{ticker}: download failed ({e})")
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].astype(float)
    idx = df.index if df.index.tz is not None else df.index.tz_localize("UTC")
    df.index = idx.tz_convert(NY)
    df.index.name = "datetime"
    return df[~df.index.duplicated(keep="last")].sort_index()


def gap_to_recorded(bars: pd.DataFrame, rec: pd.DataFrame) -> tuple[float, int]:
    """Median |Yahoo close - recorded ES| in points over the minutes both have (a bar's close is matched with the
    recorded price at the bar's end), and how many minutes that is."""
    if bars.empty or rec.empty:
        return np.inf, 0
    end = bars.close.copy()
    end.index = end.index + pd.Timedelta(minutes=1)
    r = rec.set_index("t_ny").es
    both = pd.concat([end.rename("y"), r.rename("r")], axis=1, join="inner").dropna()
    if both.empty:
        return np.inf, 0
    return float((both.y - both.r).abs().median()), len(both)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", required=True, help="first New York date (YYYY-MM-DD)")
    ap.add_argument("--to", help="last date (default: --day)")
    ap.add_argument("--symbol", default="SPX", help="recorder symbol whose ES prices are the check (default SPX)")
    ap.add_argument("--root", default=str(ROOT / "data" / "schwab" / "gex_cloud" / "rec"), help="recorder folder")
    ap.add_argument("--out", default=str(ROOT / "data" / "yahoo"), help="folder for ES_1min.parquet (default data/yahoo)")
    ap.add_argument("--ticker", help="use this Yahoo ticker only (e.g. ESH27.CME), still checked against the recording")
    ap.add_argument("--max-gap", type=float, default=2.0, help="largest median price gap accepted, points (default 2)")
    a = ap.parse_args()
    last = a.to or a.day
    # from the day before, so the Globex session (opens 18:00 New York the evening before) is complete
    start, end = pd.Timestamp(a.day) - pd.Timedelta(days=1), pd.Timestamp(last) + pd.Timedelta(days=1)
    rec = gp.frame(a.symbol, a.day, a.to, root=Path(a.root), rth=False, archive=Path("/nonexistent"))
    if rec.empty:
        print(f"note: no recorded {a.symbol} minutes under {a.root}, so the contract cannot be checked")
    tickers = [a.ticker] if a.ticker else ["ES=F"] + contracts(a.day)
    best = None
    for t in tickers:
        b = download(t, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        if b.empty:
            print(f"{t}: no 1-minute bars (Yahoo keeps about 30 days)")
            continue
        g, n = gap_to_recorded(b, rec)
        rth = b.between_time("09:30", "15:59")
        print(f"{t}: {len(b):,} bars, RTH volume {rth.volume.sum():,.0f}, median gap to the recorded ES {g:.2f} pts over {n:,} minutes")
        if best is None or g < best[1] or (g == best[1] and rth.volume.sum() > best[2].between_time("09:30", "15:59").volume.sum()):
            best = (t, g, b)
    if best is None:
        sys.exit("nothing downloaded")
    t, g, b = best
    if rec.empty and not a.ticker:
        sys.exit("no recording to check the contract against: pass --ticker to save one anyway")
    if not rec.empty and not g <= a.max_gap:
        sys.exit(f"no ticker matches the recorded ES within {a.max_gap} points (best {t}: {g:.2f}); nothing saved")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "ES_1min.parquet"
    old = pd.read_parquet(f) if f.exists() else pd.DataFrame()
    allb = pd.concat([old, b]) if len(old) else b
    allb = allb[~allb.index.duplicated(keep="last")].sort_index()
    allb.to_parquet(f)
    src = pd.DataFrame([dict(day=d, ticker=t, gap_pts=round(g, 3)) for d in ld.days_of(a.day, a.to)])
    log = out / "ES_1min_source.csv"
    src.to_csv(log, mode="a", header=not log.exists(), index=False)
    print(f"saved {len(b):,} bars of {t} -> {f}  (now {len(allb):,} bars)\n"
          f"next: python scripts/greek_price_report.py --day {a.day}{' --to ' + a.to if a.to else ''} --root {a.root} --archive {out} --open")


if __name__ == "__main__":
    main()
