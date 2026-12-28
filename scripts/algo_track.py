"""Daily out-of-sample record of the frozen algo candidates (quant.live.algo_track): charm sizing, the charm
breakeven stop and the gamma negative + vega falling filter, each next to the base setting it was built on.

    python scripts/algo_track.py --day 2026-12-16 --archive data/schwab --root data/schwab/gex_cloud/rec
    python scripts/algo_track.py --day 2026-12-14 2026-12-15 2026-12-16 ...   # several days at once
    python scripts/algo_track.py --demo                                       # SYNTHETIC data

Each run adds its days to reports/algo/track/ledger.csv (a day run again replaces its old rows) and writes
reports/algo/track/track_<last day>.csv for Google Sheets:
  SUMMARY       days in the ledger, out-of-sample days so far
  SCORECARD     per candidate over the out-of-sample days: total, vs its own base setting, days it beat the base,
                closing-equity drawdown, worst intraday drawdown (in-sample total for reference)
  DAY           the last day: PnL, trades, intraday drawdown, base PnL, short-and-hold
  DAILY PnL     every day in the ledger x candidate
  TRADES        the last day's trades of every candidate
Days up to 2026-12-15 are in-sample (the candidates were picked on them); only later days count.

Every run also follows the algo-soft-lock environment (envs/algo-soft-lock/models.json, quant.live.soft_lock): its own
ledger.csv, scorecard and trades in reports/algo/algo-soft-lock/. Most of those models read price only, so they are recorded
even when a day has no greeks. Its NQ VWAP models need the recorded NQ bars (recorder stream fut_bars/NQ or
<archive>/NQ_1min.parquet). With --library the NQ VWAP library (envs/nq-vwap-library) is followed too:
vwap_library_ledger.csv and vwap_library_scorecard.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from quant.live import algo_models as am  # noqa: E402
from quant.live import algo_track as at  # noqa: E402
from quant.live import algo_twoday as tw  # noqa: E402
from quant.live import levels as lv  # noqa: E402
from quant.live import livedata as ld  # noqa: E402
from quant.live import model_library as ml  # noqa: E402
from quant.live import soft_lock as sl  # noqa: E402
from quant.live import vwap_library as vl  # noqa: E402
from algo_two_day import write_sections  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", nargs="+", required=False, default=None, help="day(s) to add, YYYY-MM-DD")
    ap.add_argument("--archive", default="data/schwab", help="folder with ES_1min.parquet (fills minutes not recorded)")
    ap.add_argument("--root", default="data/schwab/gex_cloud/rec", help="recorder folder: greeks and recorded ES bars")
    ap.add_argument("--out", default=None, help="folder for ledger.csv and the sheet (default reports/algo/track)")
    ap.add_argument("--account", type=float, default=25_000)
    ap.add_argument("--allow-no-greeks", action="store_true", help="run even if a day has no greeks recorded (the charm "
                    "and greek candidates then just copy their base settings)")
    ap.add_argument("--library", nargs="?", const="reports/algo/library/library.csv", default=None,
                    help="also follow every model of the model library (scripts/build_library.py; default file "
                         "reports/algo/library/library.csv): library_ledger.csv and library_track_<day>.csv")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args(argv)
    costs = am.Costs()
    cands = at.candidates()
    models = {k: m for k, (_, _, m) in cands.items()}

    root = None
    if a.demo:
        days = sorted(a.day or ["2026-12-15", "2026-12-16"])
        bars, greeks = tw.synthetic_runs(tuple(days))
    else:
        if not a.day:
            print("give --day YYYY-MM-DD (one or more)")
            return 1
        days = sorted(a.day)
        root = Path(a.root) if Path(a.root).is_absolute() else ROOT / a.root
        arch = Path(a.archive) if Path(a.archive).is_absolute() else ROOT / a.archive
        bars, greeks = {}, {}
        for d in days:
            try:
                bars[d] = am.load_bars(d, arch, rec=root)
            except FileNotFoundError as exc:
                print(exc)
                return 1
            if not (bars[d].index.strftime("%Y-%m-%d") == d).any():
                print(f"no 1-minute bars for {d}: pull from the VM first (scripts/pull_from_vm.sh)")
                return 1
            g = am.load_greeks(d, root)
            greeks[d] = g if g is not None and len(g) else None
            print(f"{d}: greeks {'NONE (charm and greek filters cannot trigger)' if greeks[d] is None else f'{len(greeks[d])} minutes'}")
        missing = [d for d in days if greeks[d] is None or "charm" not in greeks[d]]
        nq = nq_bars(days, arch, root)
        track_soft_lock(days, bars, costs, ROOT / "reports" / "algo" / sl.NAME if not a.out else Path(a.out) / sl.NAME, nq, greeks, root)
        if a.library:
            track_vwap_library(days, nq, Path(a.out) if a.out else ROOT / "reports" / "algo" / "track")
        if missing and not a.allow_no_greeks:
            print(f"no greeks (or no charm) under {root} for {', '.join(missing)}: the charm and greek candidates would "
                  "just copy their base settings, so only the soft-lock set was written. Check --root (usually "
                  "data/schwab/gex_cloud/rec, after scripts/pull_from_vm.sh), or pass --allow-no-greeks.")
            return 1
    for d in days:                         # the price levels (flip, walls, PDH/PDL, Asia/London...) for the level models
        greeks[d] = lv.with_levels(greeks[d], lv.frame(bars[d], d, root))

    out = Path(a.out) if a.out else ROOT / "reports" / "algo" / ("track-DEMO" if a.demo else "track")
    out.mkdir(parents=True, exist_ok=True)
    runs = tw.run_days(days, bars, greeks, models, costs)
    new, trades = [], []
    for d in days:
        r = runs[d]
        eq = tw.equity({d: r}, list(models) + ["SHORT_HOLD"], costs)
        st = tw.equity_stats(eq, list(models) + ["SHORT_HOLD"])
        new.append(at.day_rows(d, r["res"], st, cands))
        if len(r["trades"]):
            trades.append(r["trades"])
    lp = out / "ledger.csv"
    old = pd.read_csv(lp) if lp.exists() else None
    ledger = at.merge_ledger(old, pd.concat(new, ignore_index=True))
    ledger.to_csv(lp, index=False)

    sc = at.scorecard(ledger)
    last = days[-1]
    today = ledger[ledger.day == last].copy()
    today["vs_base_usd"] = (today.pnl_usd - today.base_pnl_usd).round(2)
    daily = ledger.pivot(index="day", columns="model_id", values="pnl_usd")
    daily = daily[[k for k in at.SPEC if k in daily]]
    daily.insert(0, "short_hold", ledger.groupby("day").short_hold_usd.first())
    daily.insert(0, "sample", ledger.groupby("day")["sample"].first())
    oos_days = sorted(ledger.loc[ledger["sample"] == "out-of-sample", "day"].unique())
    rules = {k: am.describe(m) for k, m in models.items()}
    summ = pd.DataFrame([
        ("Candidates", f"{len(models)} frozen on {at.FROZEN_AFTER} (picked on 2026-12-14 and 2026-12-15)"),
        ("Days in the ledger", ", ".join(sorted(ledger.day.unique()))),
        ("Out-of-sample days", f"{len(oos_days)}" + (f" ({oos_days[0]} to {oos_days[-1]})" if oos_days else ": none yet")),
        ("Costs", costs.label), ("Account $", f"{a.account:,.0f}"),
        ("How to read", "a candidate earns its place only if, over the out-of-sample days, it beats its own base setting; "
                        "check the drawdown columns too, since charm sizing trades 2 contracts on some entries"),
        ("Synthetic", "YES - demo data" if a.demo else "no")], columns=["Item", "Value"])
    t = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    t = t[t.day == last] if len(t) else t
    tt = pd.DataFrame({"Model ID": t.model_id, "Side": t.side, "Contracts": t["size"] if "size" in t else 1,
                       "Entry time": t.entry_t, "Entry price": t.entry.round(2), "Exit time": t.exit_t,
                       "Exit price": t.exit.round(2), "Exit reason": t.why, "Points": t.pts.round(2),
                       "PnL $": t.usd.round(2)}) if len(t) else pd.DataFrame()
    sheet = out / f"track_{last}.csv"
    write_sections(sheet, [
        ("SUMMARY", summ),
        ("SCORECARD over the out-of-sample days (vs base > 0 = the charm / greek part helped that setting)",
         sc.assign(rules=sc.model_id.map(rules))),
        (f"DAY {last} ({'in-sample' if last <= at.FROZEN_AFTER else 'out-of-sample'})",
         today.drop(columns="day").assign(rules=today.model_id.map(rules))),
        ("DAILY PnL $ (every day in the ledger)", daily.reset_index()),
        (f"TRADES {last}", tt),
    ])
    pd.set_option("display.width", 200)
    print(today[["model_id", "role", "pnl_usd", "base_pnl_usd", "vs_base_usd", "trades", "intraday_dd_usd"]].to_string(index=False))
    print(f"\nout-of-sample days so far: {len(oos_days)}")
    if len(oos_days):
        print(sc[["model_id", "role", "oos_days", "oos_total_usd", "oos_vs_base_usd", "oos_days_beat_base"]].to_string(index=False))
    print(f"\nfiles: {sheet} and {lp}")
    if a.library:
        return track_library(a, days, bars, greeks, costs, out)
    return 0


def nq_bars(days, archive, root) -> pd.DataFrame:
    """NQ 1-minute bars by bar END, with 45 days before the first day (20 sessions of usual volume, EMA warm-up)."""
    b = ld.bars_1min("NQ", archive, root)
    if b.empty:
        return b
    b = b[["open", "high", "low", "close", "volume"]].astype(float)
    b.index = b.index + pd.Timedelta(minutes=1)
    t = pd.Timestamp(min(days), tz=am.NY), pd.Timestamp(max(days), tz=am.NY)
    return b[(b.index >= t[0] - pd.Timedelta(days=45)) & (b.index < t[1] + pd.Timedelta(days=1))]


def track_vwap_library(days, nq, out) -> None:
    """Every model of the NQ VWAP library on `days`."""
    lib = vl.load()
    new = vl.day_rows(lib, nq, days)
    if new.empty:
        print(f"NQ VWAP library: no whole NQ cash session in {', '.join(days)}")
        return
    out.mkdir(parents=True, exist_ok=True)
    lp = out / "vwap_library_ledger.csv"
    ledger = ml.merge_ledger(pd.read_csv(lp) if lp.exists() else None, new)
    ledger.to_csv(lp, index=False)
    vl.scorecard(ledger, lib).to_csv(out / "vwap_library_scorecard.csv", index=False)
    for d, g in new.groupby("day"):
        on = g[g.trades > 0]
        print(f"NQ VWAP library {d}: {len(on):,} of {len(g):,} models traded, {int((on.pnl_usd > 0).sum()):,} made money, median ${on.pnl_usd.median():,.0f}")


def track_soft_lock(days, bars, costs, out, nq=None, greeks=None, root=None) -> None:
    """The algo-soft-lock models on `days`: ledger.csv, scorecard.csv and trades_<last day>.csv in `out`."""
    full = sl.load()
    env = {k: e for k, e in full.items() if e["engine"] == "algo"}
    models = {k: e["model"] for k, e in env.items()}
    greeks = greeks or {}
    levels = {d: lv.with_levels(greeks.get(d), lv.frame(bars[d], d, root)) for d in days}
    runs = tw.run_days(days, bars, levels, models, costs)
    new, trades = [], []
    for d in days:
        eq = tw.equity({d: runs[d]}, list(models), costs)
        cash = bars[d][bars[d].index > pd.Timestamp(d, tz=am.NY) + pd.Timedelta(hours=9, minutes=30)]
        hold = (cash.close.iloc[-1] - cash.open.iloc[0] - 2 * costs.slip_pts) * am.POINT - 2 * costs.commission
        use = {k: e for k, e in env.items() if greeks.get(d) is not None or not sl.needs_greeks(e["model"])}
        if len(use) < len(env):
            print(f"{sl.NAME}: no greeks on {d}, so no row for {', '.join(k for k in env if k not in use)}")
        new.append(sl.day_rows(d, runs[d]["res"], tw.equity_stats(eq, list(models)), use, float(hold)))
        if len(runs[d]["trades"]):
            trades.append(runs[d]["trades"])
    more = sl.vwap_rows(days, nq if nq is not None else pd.DataFrame(), {k: e for k, e in full.items() if e["engine"] == "vwap"})
    missing = [d for d in days if more.empty or d not in set(more.day)]
    if missing:
        print(f"{sl.NAME}: no whole NQ cash session for {', '.join(missing)}, so the NQ models have no row for it")
    if len(more):
        new.append(more)
    out.mkdir(parents=True, exist_ok=True)
    lp = out / "ledger.csv"
    ledger = sl.merge_ledger(pd.read_csv(lp) if lp.exists() else None, pd.concat(new, ignore_index=True))
    ledger.to_csv(lp, index=False)
    sc = sl.scorecard(ledger, full, sl.groups())
    sc.to_csv(out / "scorecard.csv", index=False)
    if trades:
        pd.concat(trades, ignore_index=True).to_csv(out / f"trades_{days[-1]}.csv", index=False)
    print(f"\n{sl.NAME}:")
    print(ledger[ledger.day.isin(days)].to_string(index=False))
    print(sc.to_string(index=False))
    print(f"files: {out}\n")


def track_library(a, days, bars, greeks, costs, out) -> int:
    """Every model of the library on `days`: library_ledger.csv (a day run again replaces its rows) and
    library_track_<last day>.csv (SUMMARY, LEADERS, STACKS, SCORECARD, DAY)."""
    path = Path(a.library) if Path(a.library).is_absolute() else ROOT / a.library
    if not path.exists():
        print(f"no library at {path}: run scripts/build_library.py first")
        return 1
    lib, models = ml.load_library(path)
    lib = lib[lib.in_latest_build.astype(bool)] if "in_latest_build" in lib else lib
    models = {k: models[k] for k in lib.library_id}
    print(f"library: {len(models)} models ...", flush=True)
    runs = tw.run_days(days, bars, greeks, models, costs)
    new = []
    for d in days:
        r = runs[d]
        eq = tw.equity({d: r}, list(models) + ["SHORT_HOLD"], costs)
        st = tw.equity_stats(eq, list(models) + ["SHORT_HOLD"])
        new.append(ml.day_rows(d, r["res"], st, lib))
    lp = out / "library_ledger.csv"
    old = pd.read_csv(lp) if lp.exists() else None
    ledger = ml.merge_ledger(old, pd.concat(new, ignore_index=True))
    ledger.to_csv(lp, index=False)
    sc = ml.scorecard(ledger, lib)
    stk = ml.stack_record(ledger, lib)
    last = days[-1]
    today = ledger[ledger.day == last].sort_values("pnl_usd", ascending=False)
    oos = ledger[ledger["sample"] == "out-of-sample"]
    lead = sc[sc.leader.astype(bool)]
    summ = pd.DataFrame([
        ("Library", f"{len(models)} models in {lib.cluster.nunique()} clusters ({path})"),
        ("Days in the library ledger", ", ".join(sorted(ledger.day.unique()))),
        ("Out-of-sample model-days", f"{len(oos):,}"),
        (f"{last}: models up / down / flat", f"{int((today.pnl_usd > 0).sum())} / {int((today.pnl_usd < 0).sum())} / "
                                            f"{int((today.pnl_usd == 0).sum())}"),
        (f"{last}: short-and-hold", f"{float(today.short_hold_usd.iloc[0]):,.2f} $" if len(today) else ""),
        ("How to read", "each model counts only the days after its picked_through date; the stacks are the best cluster "
                        "leaders (by in-sample PnL per drawdown) at 1/N contract each")], columns=["Item", "Value"])
    sheet = out / f"library_track_{last}.csv"
    write_sections(sheet, [
        ("SUMMARY", summ),
        ("STACKS of the cluster leaders, out-of-sample days only", stk),
        ("CLUSTER LEADERS, out-of-sample", lead),
        ("SCORECARD: every library model, out-of-sample (most days, then total)", sc),
        (f"DAY {last}: every library model", today),
    ])
    print(f"library: {int((today.pnl_usd > 0).sum())} of {len(today)} models up on {last}; "
          f"out-of-sample model-days so far {len(oos):,}")
    if len(stk):
        print(stk.drop(columns="model_ids").to_string(index=False))
    print(f"files: {sheet} and {lp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
