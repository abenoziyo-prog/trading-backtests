"""Is the leading VWAP retest setting on NQ a VWAP edge, or just being long?

    python scripts/algo_vwap_check.py --bars FILE [FILE ...] --volume-from NQ_FILE [--start 2018-01-01] [--market NQ]

Compares "first retest by 11:00, bounce, long, stop 1 SD, target 3 SD" with the same long trade (same stop and target
in SDs, same exit) entered at a random minute of the same window, on the same sessions and on all sessions. Also prints
the result without its best days, by year, and for the neighbouring stops, targets and sides.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import algo_vwap as A
from quant.live import vwap_retest as v

RULE = v.Rule("retest", 60, stop=1.0, target=3.0, side="long", how="bounce")


def pnl(days, r, mk):
    """Net $ per session (0 when there is no trade) and whether it traded."""
    t = [v.run_day(d, r, mk) for d in days]
    return np.array([sum(x[2] for x in y) for y in t]), np.array([bool(y) for y in t])


def random_long(d, i, r, mk):
    e = d.o[i + 1]
    return v.trade(d, i + 1, 1, e - d.sd[i] * r.stop, np.full(v.N, e + d.sd[i] * r.target), r.end, mk)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bars", nargs="+", required=True)
    ap.add_argument("--volume-from", nargs="+", required=True)
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--market", default="NQ", choices=("NQ", "ES"))
    ap.add_argument("--reps", type=int, default=500)
    a = ap.parse_args()
    mk = v.NQ if a.market == "NQ" else v.ES
    b = A.read(a.bars)
    b = b[b.index >= pd.Timestamp(a.start, tz=v.NY) - pd.Timedelta(days=7)]
    b = A.with_volume(b, A.read(a.volume_from))
    days = [d for d in v.make_days(b) if d.day >= a.start]
    x, on = pnl(days, RULE, mk)
    year = np.array([d.day[:4] for d in days])
    print(f"{a.market} {len(days)} sessions. {RULE.words()}: {on.sum()} trades, net {x.sum():,.0f}, t {A.tstat(x):.2f}, max DD {A.dd(x):,.0f}")
    print("without the best 5 / 10 / 20 days:", *(f"{np.sort(x)[:-k].sum():,.0f}" for k in (5, 10, 20)))
    rng = np.random.default_rng(0)
    entry = np.array([d.hit for d in days])[on]
    for name, sel in (("same sessions", np.flatnonzero(on)), ("all sessions", np.arange(len(days)))):
        # entry minutes are drawn from the rule's own entry minutes, so the time of day is matched
        tab = {}
        tot = np.zeros(a.reps)
        for q in range(a.reps):
            for j, i in zip(sel, rng.choice(entry, len(sel))):
                if (j, i) not in tab:
                    tab[j, i] = random_long(days[j], int(i), RULE, mk)
                tot[q] += tab[j, i]
        per = tot / len(sel)
        print(f"random long, {name}: per trade mean {per.mean():.1f}, 5th to 95th pct {np.percentile(per, 5):.1f} to {np.percentile(per, 95):.1f};"
              f" rule {x[on].mean():.1f}; share of random runs at least as good {np.mean(per >= x[on].mean()):.3f}")
    print(pd.DataFrame({"trades": pd.Series(on).groupby(year).sum(), "net": pd.Series(x).groupby(year).sum().round(0)}).T.to_string())
    rows = []
    for how in ("bounce", "through"):
        for side in ("long", "short"):
            for at in (60, 120, 330):
                for st in (0.5, 1.0, 2.0):
                    for tg in (0.0, 1.0, 2.0, 3.0):
                        y, o = pnl(days, v.Rule("retest", at, stop=st, target=tg, side=side, how=how), mk)
                        rows.append(dict(how=how, side=side, by=at, stop=st, target=tg, trades=int(o.sum()), net=round(y.sum()), t=round(A.tstat(y), 2)))
    g = pd.DataFrame(rows)
    print(g.groupby(["how", "side"]).agg(settings=("net", "size"), profitable=("net", lambda s: (s > 0).mean()), median_net=("net", "median"), best=("net", "max"), best_t=("t", "max")).round(2).to_string())
    print(g[(g.how == "bounce") & (g.side == "long")].to_string(index=False))


if __name__ == "__main__":
    main()
