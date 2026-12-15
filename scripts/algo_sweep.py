"""Sweep systematic ES models (VWAP, EMA/WMA, VWAP SD bands, dealer greeks) over one day on 1- and 5-minute bars and
write what each setting would have made after costs. quant.live.algo_models has the rules and the fill model.

    python scripts/algo_sweep.py --day 2026-12-14 --archive data/yahoo --root data/schwab/gex_cloud/rec
    python scripts/algo_sweep.py --day 2026-12-14 --archive data/yahoo          # no greek filters
    python scripts/algo_sweep.py --demo                                          # SYNTHETIC bars, to see the output

Writes to reports/algo/<day>/ (or --out):
  models.csv       every setting, ranked by net $ (1 contract, after costs), with its parameters, trade count,
                   win rate, max drawdown; the two benchmark rows (short open->close, hindsight high->low) on top
  top_models.csv   the best setting of each family x timeframe x side x greek filter: the "various models" view
  families.csv     per family and timeframe: settings run, share profitable, median / best / worst net $
  trades.csv       every trade of the top --trades settings and of each top_models row

ONE DAY IS ONE SAMPLE. Picking the best of thousands of settings on the day they are scored is curve fitting: every
row is in-sample and descriptive. Read families.csv (is the median setting profitable?) before any single row, and
re-run the winners on days they were not picked on before trusting them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant.live import algo_models as am  # noqa: E402

TOP_KEYS = ["family", "timeframe", "side", "greek_filter"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", default="2026-12-14")
    ap.add_argument("--archive", default="data/yahoo", help="folder with ES_1min.parquet (scripts/fetch_es_volume.py)")
    ap.add_argument("--root", default=None, help="recorder folder for the greek filters (e.g. data/schwab/gex_cloud/rec)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--slip", type=float, default=am.TICK, help="points of slippage per market fill (default 1 tick)")
    ap.add_argument("--commission", type=float, default=2.50, help="$ per side per contract")
    ap.add_argument("--trades", type=int, default=50, help="write the trades of this many top settings")
    ap.add_argument("--demo", action="store_true", help="synthetic bars, no files needed")
    a = ap.parse_args(argv)

    if a.demo:
        bars, greeks = am.synthetic_day(a.day), None
    else:
        bars = am.load_bars(a.day, ROOT / a.archive if not Path(a.archive).is_absolute() else Path(a.archive))
        greeks = None
        if a.root:
            root = Path(a.root) if Path(a.root).is_absolute() else ROOT / a.root
            greeks = am.load_greeks(a.day, root)
            if greeks is None or greeks.empty:
                print(f"no greeks recorded for {a.day} under {root}: greek filters skipped")
                greeks = None
            else:
                print(f"greeks from {greeks.index.min():%H:%M} to {greeks.index.max():%H:%M} ET ({len(greeks)} minutes)")
    day_bars = bars[bars.index.strftime("%Y-%m-%d") == a.day]
    if day_bars.empty:
        print(f"no 1-minute bars for {a.day} in the archive")
        return 1
    costs = am.Costs(slip_pts=a.slip, commission=a.commission)
    print(f"{len(day_bars)} bars on {a.day}; running the sweep ...")
    res, trades = am.sweep(bars, a.day, greeks=greeks, costs=costs)
    bench = pd.DataFrame(am.benchmarks(bars, a.day, costs))
    out = Path(a.out) if a.out else ROOT / "reports" / "algo" / (a.day + ("-DEMO" if a.demo else ""))
    out.mkdir(parents=True, exist_ok=True)

    models = pd.concat([bench, res], ignore_index=True)
    models.to_csv(out / "models.csv", index=False)
    top = res.drop_duplicates(TOP_KEYS).sort_values("net_usd", ascending=False, ignore_index=True)
    top.to_csv(out / "top_models.csv", index=False)
    fam = am.robustness(res)
    fam.to_csv(out / "families.csv", index=False)
    keep = set(res.model_id.head(a.trades)) | set(top.model_id)
    if len(trades):
        trades[trades.model_id.isin(keep)].to_csv(out / "trades.csv", index=False)

    pd.set_option("display.width", 220)
    print("\nIN-SAMPLE, ONE DAY: descriptive only, not a validated edge. Costs:", costs.label)
    if len(bench):
        print(bench[["model_id", "params", "net_pts", "net_usd"]].to_string(index=False))
    print(f"\n{len(res)} settings, {int((res.net_usd > 0).sum())} profitable after costs.\nBy family:")
    print(fam.to_string(index=False))
    print("\nBest setting per family / timeframe / side / greek filter (top 15):")
    print(top.head(15)[["rank", "family", "params", "trades", "win_rate", "net_usd", "max_dd_usd"]].to_string(index=False))
    print(f"\nwrote {out}/models.csv, top_models.csv, families.csv, trades.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
