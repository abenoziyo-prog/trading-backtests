"""Fresh-year check of the band breakout: settings found on Dec 2025 - Dec 2026, run unchanged on the 12 months before.

    python scripts/iv_range_prior_year.py             # --offline = only the days already cached

The prior year (2024-12-20 to 2025-12-19) was never used to choose anything, so it is out of sample for:
  * the recurring shape: first close beyond open +/- 1 sigma, stop 0.25 sigma, hold to 15:55, for each IV input
  * each IV input's best breakout and band-as-target cell by avg R on the later year (30+ trades)
Reports avg R with a t-stat and a 95% bootstrap interval (days resampled), the total without the 5 best trades,
and long / short separately. Also the share of ALL grid cells positive in each year, and whether cells keep their rank.
Writes reports/iv_range/PRIOR_YEAR.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from quant import iv_range as ivr  # noqa: E402
from iv_range_test import FREE, OUT, load_iv, md_table  # noqa: E402
from iv_range_variants import RULES, SOURCES, all_trades, benchmark, label, window  # noqa: E402

PRIOR = (pd.Timestamp("2024-12-20"), pd.Timestamp("2025-12-20"))
LATER = (pd.Timestamp("2025-12-22"), pd.Timestamp("2026-12-23"))
SHAPE = label(ivr.BreakoutParams(k=1.0, stop=0.25, ext=0.0, confirm="close"))


def stats(tr: pd.DataFrame, seed: int = 7) -> dict:
    if not len(tr):
        return {"trades": 0}
    r = tr.r.to_numpy()
    boot = np.random.default_rng(seed).choice(r, (5000, len(r))).mean(axis=1)   # one trade per day at most
    s = ivr.summary(tr)
    side = tr.groupby("side").net.sum()
    return {"trades": len(tr), "win%": s["win%"], "avg R": s["avg_R"],
            "t": round(r.mean() / (r.std(ddof=1) / np.sqrt(len(r))), 2),
            "95% interval": f"{np.percentile(boot, 2.5):+.2f} to {np.percentile(boot, 97.5):+.2f}",
            "net pts": s["net_pts"], "PF": s["pf"], "max DD": s["max_dd_pts"],
            "net without 5 best": round(tr.net.sum() - tr.net.nlargest(5).sum(), 1),
            "long pts": round(side.get(1, 0.0), 1), "short pts": round(side.get(-1, 0.0), 1)}


def avg_r(tr: pd.DataFrame, lo, hi) -> float:
    w = window(tr, lo, hi)
    return float(w.r.mean()) if len(w) else np.nan


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    iv = load_iv(False)
    bars = ivr.fetch_dukascopy("2024-12-16", "2026-12-22", FREE / "dukascopy", offline="--offline" in sys.argv)
    days = {d: g for d, g in ivr.rth_days(bars).items() if PRIOR[0] <= d < LATER[1]}
    n_prior, n_later = (sum(lo <= d < hi for d in days) for lo, hi in (PRIOR, LATER))
    frozen, grids = [], []
    for rname, (rule, cells_fn) in RULES.items():
        for n, when in SOURCES:
            res = all_trades(days, iv[n], when, rule, list(cells_fn("09:45" if when == "open" else "09:35")))
            g = pd.DataFrame({name: {"prior": avg_r(tr, *PRIOR), "later": avg_r(tr, *LATER),
                                     "n_later": len(window(tr, *LATER))} for name, (_, tr) in res.items()}).T
            g.to_csv(OUT / f"prior_year_{rname}_{n}_{when}.csv")
            grids.append({"rule": rname, "IV": f"{n} {when}", "cells": len(g),
                          "positive, prior year": f"{100 * (g.prior > 0).mean():.0f}%",
                          "positive, later year": f"{100 * (g.later > 0).mean():.0f}%",
                          "median avg R, prior": round(g.prior.median(), 3),
                          "median avg R, later": round(g.later.median(), 3),
                          "rank corr later vs prior": round(g.prior.rank().corr(g.later.rank()), 2)})
            best = g[g.n_later >= 30].later.idxmax()
            picks = [("best later-year cell", best)] + ([("recurring shape", SHAPE)] if rname == "breakout" else [])
            for why, name in picks:
                for yr, w in (("later (chosen here)", LATER), ("PRIOR (fresh)", PRIOR)):
                    frozen.append({"rule": rname, "IV": f"{n} {when}", "setting": name, "why": why, "year": yr,
                                   **stats(window(res[name][1], *w))})
    f = pd.DataFrame(frozen)
    f.to_csv(OUT / "prior_year_frozen.csv", index=False)
    prior_days = {d: g for d, g in days.items() if PRIOR[0] <= d < PRIOR[1]}
    rep = ["# Band breakout and band-as-target on the prior 12 months\n",
           f"Prior year: {n_prior} sessions (2024-12-20 to 2025-12-19), not used to choose any setting. Later year: "
           f"{n_later} sessions (2025-12-22 to 2026-12-22). Costs 0.5 pt round trip.\n",
           f"Benchmarks, prior year, 09:35 to 15:55: long {benchmark(prior_days, 1)}; short {benchmark(prior_days, -1)}.\n"]
    for title, m in (("Recurring breakout shape", f.why == "recurring shape"),
                     ("Best later-year cell per input", f.why == "best later-year cell")):
        rep += [f"## {title}, unchanged\n", md_table(f[m].drop(columns="why").set_index("rule")) + "\n"]
    rep += ["## All cells, year against year\n", md_table(pd.DataFrame(grids).set_index("rule")) + "\n"]
    (OUT / "PRIOR_YEAR.md").write_text("\n".join(rep))
    print("\n".join(rep))


if __name__ == "__main__":
    main()
