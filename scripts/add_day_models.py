"""Search chosen days for new models and add the best few to the model library (quant.live.day_models).

    python scripts/add_day_models.py --days 2026-12-21 2026-12-22 --check-days 2026-12-14 2026-12-15 2026-12-16 2026-12-17 2026-12-18
    python scripts/add_day_models.py --demo               # SYNTHETIC data

Writes reports/algo/day_models/day_models_<first>_<last>.csv (SUMMARY, PICKS, STACKS, TRADES, FAMILIES, NEXT BEST) and
appends the picks to reports/algo/library/library.csv (a copy is kept as library_before_<last>.csv; --dry-run leaves the
library alone). The picks are IN-SAMPLE on --days; --check-days are days they were not picked on, and never affect the pick.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from quant.live import algo_models as am  # noqa: E402
from quant.live import algo_track as at  # noqa: E402
from quant.live import algo_twoday as tw  # noqa: E402
from quant.live import day_models as dm  # noqa: E402
from quant.live import levels as lv  # noqa: E402
from quant.live import model_library as ml  # noqa: E402
from algo_two_day import write_sections  # noqa: E402
from build_library import load  # noqa: E402

REF = "B03202"            # the base setting with the best out-of-sample record so far: the stacks are compared with it


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", nargs="+", default=["2026-12-21", "2026-12-22"], help="days to search")
    ap.add_argument("--check-days", nargs="*", default=[], help="other days to show the picks on")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--archive", default="data/schwab")
    ap.add_argument("--root", default="data/schwab/gex_cloud/rec")
    ap.add_argument("--library", default="reports/algo/library/library.csv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true", help="do not change the library")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args(argv)
    days, costs = sorted(set(a.days)), am.Costs()
    every = sorted(set(days) | set(a.check_days))
    if a.demo:
        bars, g = tw.synthetic_runs(tuple(every))
        greeks = {d: lv.with_levels(g[d], lv.frame(bars[d], d, None)) for d in every}
    else:
        try:
            bars, greeks = load(every, ROOT / a.archive, ROOT / a.root)
        except FileNotFoundError as exc:
            print(exc)
            return 1
    for d in every:
        n = len(tw_session(bars[d], d))
        if n < 380:
            print(f"{d}: only {n} of 390 cash-session minutes; pull the data first (scripts/pull_from_vm.sh)")
            return 1
    lp = ROOT / a.library
    old = pd.read_csv(lp) if lp.exists() else None
    have = set(old.library_id) if old is not None else set()

    models = dm.stage1()
    if a.demo:
        models = {k: v for i, (k, v) in enumerate(models.items()) if i % 40 == 0}
    print(f"stage 1: {len(models):,} settings on {', '.join(days)} ...", flush=True)
    lib1, fl1, _, _ = dm.evaluate(days, bars, greeks, models, costs)
    short = dm.shortlist(lib1)
    extra = dm.stage2({k: models[k][1] for k in short})
    print(f"stage 2: {len(extra):,} variations of the best {len(short)} ...", flush=True)
    if not extra:
        print("no setting made money on every day: nothing to add")
        return 1
    lib2, fl2, _, _ = dm.evaluate(days, bars, greeks, extra, costs)
    models.update(extra)
    lib = pd.concat([lib1, lib2], ignore_index=True)
    flows = pd.concat([fl1, fl2.drop(columns="SHORT_HOLD")], axis=1)
    cands = dm.eligible(lib, exclude=have)
    ids = dm.pick(cands, flows, a.top)
    picks = cands.set_index("source_id").loc[ids].reset_index()
    near = [dm.nearby(lib1, models, k) for k in ids]
    picks["nearby_settings"], picks["nearby_share_up_every_day"] = [x[0] for x in near], [x[1] for x in near]

    # the picks, the reference and equal-weight stacks on every day
    run = {k: models[k] for k in ids} | {REF: ("reference", at.candidates()[REF][2])}
    chk, fl, eq, runs = dm.evaluate(every, bars, greeks, run, costs)
    chk = chk.set_index("source_id")
    for d in every:
        if d not in days:
            picks[f"check_{d}"] = [chk.loc[k, f"pnl_{d}"] for k in ids]
    other = [d for d in every if d not in days]
    if other:
        picks["check_total_usd"] = picks[[f"check_{d}" for d in other]].sum(axis=1).round(2)
    picks[f"corr_with_{REF}"] = [round(float(fl[k].corr(fl[REF])), 2) for k in ids]
    eq["_new"] = eq[ids].mean(axis=1)
    eq["_half"] = (eq["_new"] + eq[REF]) / 2
    st = tw.equity_stats(eq, [REF, "_new", "_half", "SHORT_HOLD"])
    st["model_id"] = st.model_id.replace({REF: f"{REF} alone", "_new": f"the {len(ids)} picks, 1 contract in total",
                                         "_half": f"half {REF}, half the picks", "SHORT_HOLD": "short and hold"})
    st = st.rename(columns={"model_id": "portfolio"})
    tr = pd.concat([r["trades"] for r in runs.values() if len(r["trades"])], ignore_index=True)
    tr = tr[tr.model_id.isin(ids)]
    fam = lib1.groupby("family").agg(settings=("total_usd", "size"), up_every_day=("up_every_day", "sum"),
                                     median_usd=("total_usd", "median"), best_usd=("total_usd", "max")).round(2).reset_index()

    out = Path(a.out) if a.out else ROOT / "reports" / "algo" / ("day_models-DEMO" if a.demo else "day_models")
    out.mkdir(parents=True, exist_ok=True)
    sheet = out / f"day_models_{days[0]}_{days[-1]}.csv"
    summ = pd.DataFrame([
        ("Searched days (IN-SAMPLE)", ", ".join(days)), ("Check days (not used for the pick)", ", ".join(other) or "none"),
        ("Settings run", f"{len(lib):,}"), ("Up on every searched day", f"{int(lib.up_every_day.sum()):,}"),
        ("Distinct and not in the library yet", f"{len(cands):,}"), ("Costs", costs.label),
        ("Left out", "greeks, gamma flip, call / put walls: not recorded for the whole of every searched day"),
        ("Synthetic", "YES - demo data" if a.demo else "no")], columns=["Item", "Value"])
    show = picks.drop(columns=["trade_key", "spec", "source"])
    write_sections(sheet, [("SUMMARY", summ), ("PICKS", show),
                           ("STACKS on all the days (minute equity, drawdown across days)", st),
                           ("TRADES of the picks", tr), ("FAMILIES, stage 1", fam),
                           ("NEXT BEST (not added)", cands[~cands.source_id.isin(ids)].head(30).drop(columns=["trade_key", "spec", "source"]))])
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_colwidth", 220)
    print(summ.to_string(index=False), "\n")
    print(show.T.to_string(), "\n")
    print(st.to_string(index=False), "\n")
    print(fam.to_string(index=False))
    print(f"\nfile: {sheet}")
    if a.dry_run or a.demo:
        print("library not changed")
    elif old is None:
        print(f"no library at {lp}: run scripts/build_library.py first; nothing added")
        return 1
    else:
        shutil.copy2(lp, lp.with_name(f"library_before_{days[-1]}.csv"))
        new = dm.add_to_library(old, picks, days)
        new.to_csv(lp, index=False)
        print(f"library: {len(old):,} -> {len(new):,} models ({lp})")
    return 0


def tw_session(b: pd.DataFrame, day: str) -> pd.DataFrame:
    t0 = pd.Timestamp(day, tz=am.NY) + pd.Timedelta(hours=9, minutes=30)
    return b[(b.index > t0) & (b.index <= t0 + pd.Timedelta(minutes=390))]


if __name__ == "__main__":
    sys.exit(main())
