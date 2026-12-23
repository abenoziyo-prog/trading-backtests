"""The most profit across all the sessions given: every library model, every base setting and level entry of the sweep, and
the filter / exit / sizing variations of the best of them, ranked by total PnL over the days.

    python scripts/solve_aggregate.py --days 2026-12-14 2026-12-15 2026-12-16 2026-12-17 2026-12-18 2026-12-21 2026-12-22
    python scripts/solve_aggregate.py --demo              # SYNTHETIC data

Writes reports/algo/aggregate/aggregate_<first>_<last>.csv: SUMMARY, BEST (1 contract), BEST WITH 2-CONTRACT SIZING, BEST PER
FAMILY, STACKS, LEAVE ONE DAY OUT, CEILING. The library file is not changed.
IN-SAMPLE: the winners are picked on the days they are scored on. LEAVE ONE DAY OUT is the honest check: for each day,
the model that was best on the OTHER days, scored on that day. Greek rules cannot trigger on days without greeks.
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from quant.live import algo_models as am  # noqa: E402
from quant.live import algo_twoday as tw  # noqa: E402
from quant.live import day_models as dm  # noqa: E402
from quant.live import levels as lv  # noqa: E402
from quant.live import model_library as ml  # noqa: E402
from algo_two_day import write_sections  # noqa: E402
from build_library import load  # noqa: E402


def _chunk(args):
    days, bars, greeks, models = args
    lib, _, eq, _ = dm.evaluate(days, bars, greeks, models)
    return lib, eq


def evaluate(days, bars, greeks, models: dict, workers: int):
    """dm.evaluate split over processes: (lib, minute equity)."""
    ids = list(models)
    parts = [{k: models[k] for k in ids[i::workers]} for i in range(min(workers, len(ids)))]
    jobs = [(days, bars, greeks, p) for p in parts]
    if workers == 1:
        res = [_chunk(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_chunk, jobs))
    eq = pd.concat([res[0][1]] + [e.drop(columns=["day", "minute", "time", "SHORT_HOLD"]) for _, e in res[1:]], axis=1)
    return pd.concat([r[0] for r in res], ignore_index=True), eq


def rank(lib: pd.DataFrame, by: str = "usd_per_contract") -> pd.DataFrame:
    """Best first, one row per distinct trade list (the shortest id, i.e. the plainest setting, wins a tie)."""
    x = lib[lib.trades > 0].copy()
    x["_len"] = x.source_id.str.len()
    return x.sort_values([by, "_len"], ascending=[False, True], kind="stable").drop_duplicates("trade_key").drop(
        columns="_len").reset_index(drop=True)


def leave_one_out(lib: pd.DataFrame, days: list[str]) -> pd.DataFrame:
    """Per day: the 1-contract model with the best total on the other days, and what it made on that day."""
    x = lib[(lib.trades_2_contracts == 0) & (lib.trades > 0)].reset_index(drop=True)
    p = x[[f"pnl_{d}" for d in days]].to_numpy(float)
    rows = []
    for j, d in enumerate(days):
        rest = p.sum(axis=1) - p[:, j]
        i = int(np.argmax(rest))
        rows.append(dict(day=d, picked_on_other_days=x.source_id[i], total_on_other_days=round(rest[i], 2),
                         pnl_on_this_day=round(p[i, j], 2), best_possible_model_this_day=round(p[:, j].max(), 2), rules=x.rules[i]))
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", nargs="+", default=["2026-12-21", "2026-12-22"])
    ap.add_argument("--archive", default="data/schwab")
    ap.add_argument("--root", default="data/schwab/gex_cloud/rec")
    ap.add_argument("--library", default="reports/algo/library/library.csv")
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", default=None)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args(argv)
    days = sorted(set(a.days))
    models = dm.stage1()
    if a.demo:
        bars, g = tw.synthetic_runs(tuple(days))
        greeks = {d: lv.with_levels(g[d], lv.frame(bars[d], d, None)) for d in days}
        models = {k: v for i, (k, v) in enumerate(models.items()) if i % 80 == 0}
    else:
        try:
            bars, greeks = load(days, ROOT / a.archive, ROOT / a.root)
        except FileNotFoundError as exc:
            print(exc)
            return 1
        lp = ROOT / a.library
        if lp.exists():
            _, lm = ml.load_library(lp)
            models.update({k: ("library", m) for k, m in lm.items()})
    print(f"stage 1: {len(models):,} models on {len(days)} days, {a.workers} processes ...", flush=True)
    lib1, eq1 = evaluate(days, bars, greeks, models, a.workers)
    r1 = rank(lib1[lib1.source_id.str.startswith(("B", "L"))])       # library models already carry a rule
    short = list(r1[r1.groupby("family").cumcount() < 30].source_id.head(80))
    extra = dm.stage2({k: models[k][1] for k in short})
    print(f"stage 2: {len(extra):,} variations of the best {len(short)} ...", flush=True)
    lib2, eq2 = evaluate(days, bars, greeks, extra, a.workers)
    lib = pd.concat([lib1, lib2], ignore_index=True)
    eq = pd.concat([eq1, eq2.drop(columns=["day", "minute", "time", "SHORT_HOLD"])], axis=1)

    one = rank(lib[lib.trades_2_contracts == 0])
    two = rank(lib[lib.trades_2_contracts > 0], "total_usd")
    fam = one.drop_duplicates("family")
    top = one.head(300)
    flows = ml.block_flows(eq, list(top.source_id))
    rows = [dict(portfolio="short and hold", contracts=1, ids="SHORT_HOLD")]
    for n in (1, 2, 3, 5):
        ids = dm.pick(top, flows, n)
        if len(ids) == n:
            rows.append(dict(portfolio=f"best {n} (correlation < {ml.CORR_THRESHOLD:g}), 1 contract each", contracts=n, ids=" ".join(ids)))
    for r in rows:
        eq["_p"] = eq[r["ids"].split()].sum(axis=1)
        r.update(tw.equity_stats(eq, ["_p"]).iloc[0].drop("model_id").to_dict())
    st = pd.DataFrame(rows)
    st["usd_per_contract"], st["dd_per_contract"] = (st.total_usd / st.contracts).round(2), (st.max_dd_usd / st.contracts).round(2)
    loo = leave_one_out(lib, days)
    ceil = pd.DataFrame([dict(day=d, hindsight_3_trades=(h := am.hindsight(bars[d], d, kmax=3)[0]).net_usd.iloc[-1],
                              best_model_of_the_day=loo.best_possible_model_this_day[j]) for j, d in enumerate(days)])
    summ = pd.DataFrame([
        ("Days (IN-SAMPLE)", ", ".join(days)), ("Models run", f"{len(lib):,}"),
        ("Profitable in total", f"{int((lib.total_usd > 0).sum()):,}"), ("Up on every day", f"{int(lib.up_every_day.sum()):,}"),
        ("Best total, 1 contract", f"{one.total_usd.iloc[0]:,.2f} $ ({one.source_id.iloc[0]})"),
        ("Leave one day out, total", f"{loo.pnl_on_this_day.sum():,.2f} $: what picking this way made on days it had not seen"),
        ("Hindsight ceiling, 3 trades a day", f"{ceil.hindsight_3_trades.sum():,.2f} $"),
        ("Synthetic", "YES - demo data" if a.demo else "no")], columns=["Item", "Value"])
    drop = ["trade_key", "source"]
    out = Path(a.out) if a.out else ROOT / "reports" / "algo" / ("aggregate-DEMO" if a.demo else "aggregate")
    out.mkdir(parents=True, exist_ok=True)
    sheet = out / f"aggregate_{days[0]}_{days[-1]}.csv"
    write_sections(sheet, [("SUMMARY", summ), ("BEST, 1 contract", one.head(50).drop(columns=drop)),
                           ("BEST WITH 2-CONTRACT SIZING (total is for up to 2 contracts)", two.head(20).drop(columns=drop)),
                           ("BEST UP ON EVERY DAY, 1 contract", one[one.up_every_day].head(20).drop(columns=drop)),
                           ("BEST PER FAMILY, 1 contract", fam.drop(columns=drop)), ("STACKS", st),
                           ("LEAVE ONE DAY OUT", loo), ("CEILING", ceil)])
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_colwidth", 60)
    print(summ.to_string(index=False), "\n\n", one.head(10)[["source_id", "family", "total_usd", "max_dd_usd", "trades", "days_up"]].to_string(index=False))
    print("\n", st.drop(columns="ids").to_string(index=False), "\n\n", loo.drop(columns="rules").to_string(index=False), f"\n\nfile: {sheet}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
