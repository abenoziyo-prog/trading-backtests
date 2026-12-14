"""Load the live map's recorded snapshots and line them up with ES prices (docs/LIVE_DATA.md).

    python scripts/load_live_data.py --list                                  # what is recorded: rows and MB per stream and day
    python scripts/load_live_data.py --day 2026-12-15                        # SPX features + ES every second -> panel parquet
    python scripts/load_live_data.py --day 2026-12-15 --every 1min --corr    # 1-minute panel and a first correlation table
    python scripts/load_live_data.py --day 2026-12-15 --to 2026-12-19 --symbol NDX --every 5s --out nq.parquet
    python scripts/load_live_data.py --day 2026-12-15 --csv data/schwab/gex/gex_live.csv   # join another CSV with an asof column

The panel has one row per --every: the snapshot's numbers known at that moment (snap_age_s says how old), the
all-expiries totals (all_*), the ES price (es, es_src, es_age_s), backward ES log returns (ret_<h>s) and forward ones
(fwd_ret_<h>s, the targets). In a notebook: `from quant.live import livedata as ld; ld.panel("SPX", "2026-12-15")`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant.live import livedata as ld  # noqa: E402
from quant.live.recorder import STREAMS  # noqa: E402


def listing(root: Path) -> pd.DataFrame:
    rows = []
    for s in STREAMS:
        for d in sorted((root / s).glob("*/*")) if (root / s).exists() else []:
            fs = list(d.glob("*.parquet"))
            if not fs:
                continue
            import pyarrow.parquet as pq
            n = sum(pq.ParquetFile(f).metadata.num_rows for f in fs)
            rows.append(dict(stream=s, symbol=d.parent.name, day=d.name, files=len(fs), rows=n,
                             mb=round(sum(f.stat().st_size for f in fs) / 1e6, 2)))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list what is recorded and stop")
    ap.add_argument("--day", help="first New York date (YYYY-MM-DD)")
    ap.add_argument("--to", help="last date (default: --day)")
    ap.add_argument("--symbol", default="SPX", help="SPX (default), NDX, SPY or QQQ")
    ap.add_argument("--every", default="1s", help="panel resolution, a pandas frequency: 1s (default), 5s, 1min ...")
    ap.add_argument("--es", default="auto", choices=["auto", "quotes", "snap", "1min"], help="ES price source (see quant.live.livedata)")
    ap.add_argument("--horizons", default="60,300,900", help="seconds of the forward / backward ES returns (default 60,300,900)")
    ap.add_argument("--csv", nargs="*", default=[], help="CSV files with an asof column to join as well")
    ap.add_argument("--corr", action="store_true", help="print the Spearman correlations of the features with the forward returns")
    ap.add_argument("--out", help="where to save the panel (.parquet or .csv; default data/schwab/gex/rec/panel_<symbol>_<day>_<every>.parquet)")
    ap.add_argument("--root", default=str(ld.REC), help="recorder folder (default data/schwab/gex/rec)")
    a = ap.parse_args()
    root = Path(a.root)
    if a.list or not a.day:
        t = listing(root)
        print(t.to_string(index=False) if len(t) else f"nothing recorded under {root}")
        if len(t):
            print("\nMB per day:\n" + t.groupby(["symbol", "day"]).mb.sum().to_string())
        return
    p = ld.panel(a.symbol, a.day, a.to, every=a.every, es=a.es, horizons=[int(h) for h in a.horizons.split(",") if h],
                 csv=[Path(c) for c in a.csv], root=root)
    if p.empty:
        sys.exit(f"no {a.symbol} snapshots recorded for {a.day}{' to ' + a.to if a.to else ''} under {root}")
    out = Path(a.out) if a.out else root / f"panel_{a.symbol}_{a.day}{'_' + a.to if a.to else ''}_{a.every}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    (p.to_csv(out, index=False) if out.suffix == ".csv" else p.to_parquet(out, index=False))
    src = p.es_src.value_counts(normalize=True).round(3).to_dict() if "es_src" in p else {}
    print(f"{len(p):,} rows every {a.every}, {p.t_ny.min():%Y-%m-%d %H:%M:%S} to {p.t_ny.max():%H:%M:%S} New York; "
          f"ES price sources {src}\nsaved {out}")
    if a.corr:
        pd.set_option("display.width", 200)
        print("\nSpearman correlation with forward ES returns (overlapping windows: a first look, not a test):")
        print(ld.correlations(p).round(3).to_string())


if __name__ == "__main__":
    main()
