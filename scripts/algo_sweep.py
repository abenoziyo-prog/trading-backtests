"""Sweep systematic ES models (VWAP, EMA/WMA, VWAP SD bands, dealer greeks) over one day on 1- and 5-minute bars and
write what each setting would have made after costs. quant.live.algo_models has the rules and the fill model.

    python scripts/algo_sweep.py --day 2026-12-14 --archive data/yahoo --root data/schwab/gex_cloud/rec
    python scripts/algo_sweep.py --day 2026-12-14 --archive data/yahoo          # no greek filters
    python scripts/algo_sweep.py --demo                                          # SYNTHETIC bars, to see the output

Writes to reports/algo/<day>/ (or --out):
  algo_<day>.csv   ONE comma-separated file for Google Sheets (File > Import), in sections: SUMMARY (account,
                   costs, benchmarks), TOP 10 TRADES, TOP MODELS (best setting of each model type, PnL and % of the
                   account), TRADES OF THE TOP MODELS (PnL per trade, running account balance), MODEL TYPES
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
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant.live import algo_models as am  # noqa: E402

TOP_KEYS = ["family", "timeframe", "side", "greek_filter"]


def add_pnl(trades: pd.DataFrame, account: float) -> pd.DataFrame:
    """Trades with pnl_usd (after costs), pnl_pct of the account, and per model the running PnL and balance."""
    t = trades.rename(columns={"usd": "pnl_usd"}).copy()
    t["pnl_usd"] = t.pnl_usd.round(2)
    t["pnl_pct"] = (t.pnl_usd / account * 100).round(3)
    t["trade_no"] = t.groupby("model_id").cumcount() + 1
    t["cum_pnl_usd"] = t.groupby("model_id").pnl_usd.cumsum().round(2)
    t["balance_usd"] = (account + t.cum_pnl_usd).round(2)
    return t


def write_sheet(path: Path, day: str, account: float, costs, bench: pd.DataFrame, res: pd.DataFrame,
                top: pd.DataFrame, fam: pd.DataFrame, trades: pd.DataFrame, n_top: int = 10) -> None:
    """One comma-separated file in titled sections, each with its own header row, separated by a blank row."""
    pct = lambda usd: round(usd / account * 100, 2)  # noqa: E731
    sections: list[tuple[str, pd.DataFrame]] = []
    summ = [("Day", day), ("Account balance $", f"{account:.0f}"), ("Contracts per trade", costs.contracts),
            ("Instrument", "ES (E-mini S&P 500 March 2027); $50 per point per contract"), ("Costs", costs.label),
            ("Settings tested", len(res)), ("Settings profitable after costs", int((res.net_usd > 0).sum())),
            ("Sample", "IN-SAMPLE, ONE DAY: the best rows are the best fit to this day, not a proven edge"),
            ("Fills", "signal at bar close, entry/exit at the next bar open; stop fills at the stop; target fills at the "
                      "band; stop wins if a bar hits both; flat by 16:00")]
    for _, b in bench.iterrows():
        summ.append((f"Benchmark: {b.params}", f"{b.net_usd:.2f} $ ({pct(b.net_usd)}% of account)"))
    sections.append(("SUMMARY", pd.DataFrame(summ, columns=["Item", "Value"])))

    desc = res.set_index("model_id").description
    if len(trades):
        # many settings take the very same trade: list each distinct trade once, with how many settings took it
        t = trades.copy()
        key = ["side", "entry_t", "exit_t", "entry", "exit"]
        t["settings_with_this_trade"] = t.groupby(key).model_id.transform("size")
        t = t.sort_values("pnl_usd", ascending=False, kind="stable").drop_duplicates(key).head(n_top)
        tt = pd.DataFrame({"#": range(1, len(t) + 1), "Model ID": t.model_id, "Model": t.model_id.map(desc),
                           "Side": t.side, "Entry time": t.entry_t, "Entry price": t.entry.round(2),
                           "Exit time": t.exit_t, "Exit price": t.exit.round(2), "Exit reason": t.why,
                           "Points": t.pts.round(2), "PnL $": t.pnl_usd, "PnL % of account": t.pnl_pct,
                           "Settings with this trade": t.settings_with_this_trade})
        sections.append((f"TOP {n_top} TRADES (after costs; each distinct trade once)", tt))

    tm = pd.DataFrame({"Rank (all settings)": top["rank"], "Model ID": top.model_id, "Model type": top.family,
                       "Timeframe": top.timeframe, "Side": top.side, "Greek filter": top.greek_filter,
                       "Rules": top.description, "Trades": top.trades, "Wins": top.wins,
                       "Win rate %": (top.win_rate * 100).round(1), "Net PnL $": top.net_usd,
                       "Return % of account": top.net_usd.map(pct), "Ending balance $": (account + top.net_usd).round(2),
                       "Max drawdown $": top.max_dd_usd, "Max drawdown % of account": top.max_dd_usd.map(pct),
                       "Profit factor": top.profit_factor.map(lambda v: "no losses" if v == np.inf else v), "First entry": top.first_entry, "Last exit": top.last_exit})
    sections.append(("TOP MODELS (best setting of each model type x timeframe x side x greek filter)", tm))

    if len(trades):
        t = trades[trades.model_id.isin(top.model_id)].copy()
        order = {m: i for i, m in enumerate(top.model_id)}
        t = t.sort_values(["model_id", "trade_no"], key=lambda c: c.map(order) if c.name == "model_id" else c)
        sections.append(("TRADES OF THE TOP MODELS", pd.DataFrame({
            "Model ID": t.model_id, "Trade #": t.trade_no, "Side": t.side, "Entry time": t.entry_t,
            "Entry price": t.entry.round(2), "Exit time": t.exit_t, "Exit price": t.exit.round(2), "Exit reason": t.why,
            "Points": t.pts.round(2), "PnL $": t.pnl_usd, "PnL % of account": t.pnl_pct,
            "Cumulative PnL $": t.cum_pnl_usd, "Account balance $": t.balance_usd})))

    sections.append(("MODEL TYPES (is the typical setting profitable, or only the best one?)", fam.rename(columns={
        "family": "Model type", "timeframe": "Timeframe", "settings": "Settings tested",
        "profitable_share": "Share profitable", "median_net_usd": "Median net PnL $", "best_net_usd": "Best net PnL $",
        "worst_net_usd": "Worst net PnL $", "median_trades": "Median trades"})))

    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        for i, (title, df) in enumerate(sections):
            if i:
                w.writerow([])
            w.writerow([title])
            w.writerow(list(df.columns))
            for row in df.itertuples(index=False):
                w.writerow(["" if (isinstance(v, float) and not np.isfinite(v) and not np.isinf(v)) else v for v in row])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", default="2026-12-14")
    ap.add_argument("--archive", default="data/yahoo", help="folder with ES_1min.parquet (scripts/fetch_es_volume.py)")
    ap.add_argument("--root", default=None, help="recorder folder for the greek filters (e.g. data/schwab/gex_cloud/rec)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--slip", type=float, default=am.TICK, help="points of slippage per market fill (default 1 tick)")
    ap.add_argument("--commission", type=float, default=2.50, help="$ per side per contract")
    ap.add_argument("--account", type=float, default=25_000, help="account balance in $ for %% returns (default 25,000)")
    ap.add_argument("--contracts", type=int, default=1, help="ES contracts per trade (default 1)")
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
    costs = am.Costs(slip_pts=a.slip, commission=a.commission, contracts=a.contracts)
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
        trades = add_pnl(trades, a.account)
        trades[trades.model_id.isin(keep)].to_csv(out / "trades.csv", index=False)
    sheet = out / f"algo_{a.day}.csv"
    write_sheet(sheet, a.day, a.account, costs, bench, res, top, fam, trades)

    pd.set_option("display.width", 220)
    print("\nIN-SAMPLE, ONE DAY: descriptive only, not a validated edge. Costs:", costs.label)
    if len(bench):
        print(bench[["model_id", "params", "net_pts", "net_usd"]].to_string(index=False))
    print(f"\n{len(res)} settings, {int((res.net_usd > 0).sum())} profitable after costs.\nBy family:")
    print(fam.to_string(index=False))
    print("\nBest setting per family / timeframe / side / greek filter (top 15):")
    print(top.head(15)[["rank", "family", "params", "trades", "win_rate", "net_usd", "max_dd_usd"]].to_string(index=False))
    print(f"\nGoogle Sheets file: {sheet}\nalso wrote {out}/models.csv, top_models.csv, families.csv, trades.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
