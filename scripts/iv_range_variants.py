"""IV expected-range follow-ups: BREAKOUT at the band and the band as a TARGET (ari, 2026-12-23).

    python scripts/iv_range_variants.py                     # last 12 months (data cached by iv_range_test.py)
    python scripts/iv_range_variants.py --es data/yahoo/ES_hist_1min.parquet data/schwab/ES_1min.parquet

The fade test (iv_range_test.py) found that a touch of open +/- k sigma leads to continuation more often than a
return to the open. Two ways to use that:

  BREAKOUT  trade with the first bar that closes (or trades) beyond open +/- k sigma; stop s sigma back; take
            profit e sigma further on, or hold to 15:55.
  TARGET    at a fixed time, go with the move so far when it is at least m sigma, aim for the band edge on that
            side (open +/- k sigma), stop s sigma.

Grids: breakout k x stop x ext x confirm (72); target entry x m x k x stop (144); for VIX1D (prior close and
today's open), VIX9D and VIX. Costs 0.5 ES point round trip; fills next bar open; stop before target in a bar;
a gap through the stop fills at the bar open.

Out-of-sample checks:
  * 6/6 split: best cell on the first half, unchanged on the second
  * rolling: train 4 months, test the next 2, roll by 2 (four test windows, months 5-12 out of sample)
  * stability: share of grid cells positive in each half, and the rank correlation of cells' first-half vs
    second-half avg R (does a good cell stay good?)
Benchmarks: long 09:35 -> 15:55 every day; short the same.
Writes reports/iv_range/VARIANTS.md + CSVs.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from quant import iv_range as ivr  # noqa: E402
from iv_range_test import FREE, OUT, load_es, load_iv, md_table  # noqa: E402

SOURCES = [("VIX1D", "prev_close"), ("VIX1D", "open"), ("VIX9D", "prev_close"), ("VIX", "prev_close")]


def breakout_cells(first_entry):
    for k, stop, ext, conf in itertools.product([0.5, 0.75, 1.0, 1.25], [0.25, 0.5, 0.75], [0.0, 0.5, 1.0],
                                                ["close", "touch"]):
        yield ivr.BreakoutParams(k=k, stop=stop, ext=ext, confirm=conf, first_entry=first_entry)


def target_cells(first_entry):
    for entry, m, k, stop in itertools.product(["09:45", "10:00", "10:30", "11:00"], [0.1, 0.25, 0.5],
                                               [0.75, 1.0, 1.25, 1.5], [0.25, 0.5, 0.75]):
        if entry >= first_entry:
            yield ivr.TargetParams(entry=entry, m=m, k=k, stop=stop)


RULES = {"breakout": (ivr.breakout_day, breakout_cells), "target": (ivr.target_day, target_cells)}


def label(p) -> str:
    if isinstance(p, ivr.BreakoutParams):
        return f"k={p.k} stop={p.stop} ext={'hold' if p.ext == 0 else p.ext} {p.confirm}"
    return f"{p.entry} m={p.m} k={p.k} stop={p.stop}"


def all_trades(days, iv, when, rule, cells) -> dict:
    """Trades per cell over every session (computed once, then sliced by date for each window)."""
    return {label(p): (p, ivr.run(days, iv, when, p, rule)) for p in cells}


def window(tr: pd.DataFrame, lo, hi) -> pd.DataFrame:
    if not len(tr):
        return tr
    return tr[(tr.day >= lo) & (tr.day < hi)]


def pick(res: dict, lo, hi, min_trades: int):
    best, score = None, -np.inf
    for name, (p, tr) in res.items():
        w = window(tr, lo, hi)
        if len(w) >= min_trades and w.r.mean() > score:
            best, score = name, w.r.mean()
    return best


def benchmark(days, side: int, cost=0.5) -> dict:
    rows = []
    for d, g in days.items():
        tod = g.index.strftime("%H:%M")
        a = g.open[tod >= "09:35"].iloc[0]
        b = g.open[tod >= "15:55"].iloc[0] if (tod >= "15:55").any() else g.close.iloc[-1]
        rows.append({"day": d, "net": side * (b - a) - cost})
    t = pd.DataFrame(rows)
    return {"trades": len(t), "win%": round(100 * (t.net > 0).mean(), 1), "net_pts": round(t.net.sum(), 1),
            "avg_pts": round(t.net.mean(), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-12-22")
    ap.add_argument("--end", default="2026-12-22")
    ap.add_argument("--es", nargs="*", default=[])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    iv = load_iv(False)
    bars = ivr.fetch_dukascopy(pd.Timestamp(a.start) - pd.Timedelta(days=3), a.end, FREE / "dukascopy")
    days = ivr.rth_days(bars[(bars.index >= pd.Timestamp(a.start, tz=ivr.NY))
                             & (bars.index < pd.Timestamp(a.end, tz=ivr.NY) + pd.Timedelta(days=1))])
    dl = sorted(days)
    start, end = dl[0], dl[-1] + pd.Timedelta(days=1)
    half = dl[len(dl) // 2]
    roll = []  # (train_lo, train_hi=test_lo, test_hi)
    for i in range(0, 8, 2):
        tlo, thi = start + pd.DateOffset(months=i), start + pd.DateOffset(months=i + 4)
        roll.append((tlo, thi, min(thi + pd.DateOffset(months=2), end)))

    rep = ["# IV expected range: breakout and band-as-target\n",
           f"{len(dl)} cash sessions {dl[0]:%Y-%m-%d} to {dl[-1]:%Y-%m-%d} (Dukascopy S&P 1-min). σ = 09:30 price × IV / √252. "
           f"Costs 0.5 pt round trip, next-bar fills, stop before target, gaps through the stop fill at the open.\n",
           "Benchmarks (one trade a day, 09:35 → 15:55): " +
           f"long {benchmark(days, 1)}; short {benchmark(days, -1)}.\n"]
    summary_rows, es_cfg = [], []
    for rname, (rule, cells_fn) in RULES.items():
        rep.append(f"## {rname.upper()}\n")
        for n, when in SOURCES:
            first = "09:45" if when == "open" else "09:35"
            res = all_trades(days, iv[n], when, rule, list(cells_fn(first)))
            grid = []
            for name, (p, tr) in res.items():
                s12 = ivr.summary(tr)
                h1, h2 = window(tr, start, half), window(tr, half, end)
                grid.append({"cell": name, **s12, "H1 avg R": round(h1.r.mean(), 3) if len(h1) else np.nan,
                             "H2 avg R": round(h2.r.mean(), 3) if len(h2) else np.nan})
            g = pd.DataFrame(grid).set_index("cell")
            g.to_csv(OUT / f"variants_{rname}_{n}_{when}.csv")
            ok = g[g.trades >= 30]
            rho = ok["H1 avg R"].rank().corr(ok["H2 avg R"].rank()) if len(ok) > 5 else np.nan

            # 6/6 split
            b6 = pick(res, start, half, 15)
            t6 = window(res[b6][1], half, end) if b6 else pd.DataFrame()
            s6 = ivr.summary(t6)
            # rolling
            oos = []
            picks = []
            for tlo, thi, ehi in roll:
                b = pick(res, tlo, thi, 10)
                if b:
                    picks.append(b)
                    oos.append(window(res[b][1], thi, ehi))
            ro = pd.concat([x for x in oos if len(x)]) if any(len(x) for x in oos) else pd.DataFrame()
            sr = ivr.summary(ro)
            summary_rows.append({
                "rule": rname, "IV": f"{n} {when}", "cells": len(g),
                "cells > 0 (H1)": f"{100 * (g['H1 avg R'] > 0).mean():.0f}%",
                "cells > 0 (H2)": f"{100 * (g['H2 avg R'] > 0).mean():.0f}%",
                "H1→H2 rank corr": round(rho, 2) if np.isfinite(rho) else "",
                "6/6 pick": b6, "6/6 OOS trades": s6.get("trades", 0), "6/6 OOS avg R": s6.get("avg_R"),
                "6/6 OOS net pts": s6.get("net_pts"), "6/6 OOS PF": s6.get("pf"),
                "rolling OOS trades": sr.get("trades", 0), "rolling OOS avg R": sr.get("avg_R"),
                "rolling OOS net pts": sr.get("net_pts"), "rolling OOS PF": sr.get("pf"),
                "rolling picks": " | ".join(picks)})
            if b6:
                es_cfg.append((rname, n, when, res[b6][0]))
            top = ok.sort_values("avg_R", ascending=False).head(5)
            rep.append(f"**{n} ({when})**: top 5 cells by 12-month avg R (in-sample; ≥30 trades), with each half:\n")
            rep.append(md_table(top[["trades", "win%", "net_pts", "avg_R", "pf", "max_dd_pts", "stop%",
                                     "H1 avg R", "H2 avg R"]]) + "\n")
    sm = pd.DataFrame(summary_rows).set_index("rule")
    sm.to_csv(OUT / "variants_walkforward.csv")
    rep.insert(3, "## Out-of-sample summary\n\n" + md_table(sm.drop(columns=["rolling picks"])) + "\n\n"
               "Rolling picks per window: " + "; ".join(f"{i}. {rule} {r['IV']}: {r['rolling picks']}"
                                                       for i, (rule, r) in enumerate(sm.iterrows(), 1)) + "\n")

    if a.es:
        es = pd.concat([load_es(Path(f)) for f in a.es]).sort_index()
        es = es[~es.index.duplicated(keep="last")]
        es_days = ivr.rth_days(es)
        common = sorted(set(es_days) & set(days))
        rows = {}
        for rname, n, when, p in es_cfg:
            rule = RULES[rname][0]
            c = ivr.summary(ivr.run({d: days[d] for d in common}, iv[n], when, p, rule))
            e = ivr.summary(ivr.run({d: es_days[d] for d in common}, iv[n], when, p, rule))
            rows[f"{rname} {n} {when} CFD"] = c
            rows[f"{rname} {n} {when} ES"] = e
        rep.append(f"## Same picks on CFD vs real ES bars ({len(common)} common sessions)\n")
        rep.append(md_table(pd.DataFrame(rows).T.rename_axis("run")) + "\n")
    (OUT / "VARIANTS.md").write_text("\n".join(rep))
    print("\n".join(rep))


if __name__ == "__main__":
    main()
