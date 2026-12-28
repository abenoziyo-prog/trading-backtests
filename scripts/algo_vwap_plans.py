"""ari's five VWAP retest strategies on NQ: as written, then variations of each (quant.live.vwap_plans).

    python scripts/algo_vwap_plans.py --bars FILE [FILE ...] --volume-from NQ_FILE [--start 2018-01-01] [--end 2026-12-23] [--out DIR] [--procs 4]

Results for the last 6, 12 and 18 months and for the days before them, one NQ at full size, after costs. Settings are
also picked on the first 12 of the 18 months and followed through the last 6.
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import algo_vwap as A  # noqa: E402
from quant.live import vwap_plans as p  # noqa: E402
from quant.live import vwap_retest as v  # noqa: E402

_T = None
NAMES = {"1": "10:00 fade", "2": "delayed fade", "3": "scaled by distance", "4": "after the retest", "5": "confirmation"}


def _trades(q):
    return _T.trades(q)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bars", nargs="+", required=True)
    ap.add_argument("--volume-from", nargs="+", required=True)
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default="2026-12-23")
    ap.add_argument("--out", default="reports/algo/vwap_plans")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args(argv)
    b = A.with_volume(A.read(a.bars), A.read(a.volume_from))
    report([d for d in v.make_days(b) if a.start <= d.day <= a.end], a.end, Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out, a.procs)
    return 0


def report(days, end: str, out: Path, procs: int = 4) -> pd.DataFrame:
    global _T
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 200, "display.max_colwidth", 230)
    T = _T = p.Table(days)
    day = T.day
    cut = {n: str((pd.Timestamp(end) - pd.DateOffset(months=n) + pd.Timedelta(days=1)).date()) for n in (6, 12, 18)}
    W = {"6m": day >= cut[6], "12m": day >= cut[12], "18m": day >= cut[18], "before": day < cut[18]}
    past12, last6 = W["18m"] & ~W["6m"], W["6m"]
    print(f"NQ {len(day)} sessions {day[0]} to {day[-1]}; last 6 / 12 / 18 months: " + " / ".join(str(int(W[n].sum())) for n in ("6m", "12m", "18m")))
    pick = lambda q: [d for d, k in zip(days, q) if k]
    s = {"last 12 months": v.stats(pick(W["12m"])), "last 18 months": v.stats(pick(W["18m"]))}
    if W["before"].sum() > 100:
        s["before"] = v.stats(pick(W["before"]))
    print(pd.DataFrame({k: {m: f"{x[0]:.1%} ({x[1]})" for m, x in d.items()} for k, d in s.items()}).to_string())

    def row(P, C, w):
        r = {}
        for n, q in W.items():
            r[f"n_{n}"], r[f"net_{n}"] = int(C[q].sum()), P[q].sum()
        q = W["18m"]
        return {**r, "win_18m": w[q].sum() / max(C[q].sum(), 1), "dd_18m": A.dd(P[q]), "t_18m": P[q].mean() / max(P[q].std(ddof=1), 1e-9) * np.sqrt(q.sum())}

    first = pd.DataFrame([{"strategy": n, **row(*T.run(r)), "rules": r.words()} for n, r in p.as_written().items()])
    print("\nas written"); print(first.round(2).to_string(index=False))
    first.to_csv(out / "as_written.csv", index=False)

    rows, P = [], []
    for key, plans in p.plans().items():
        with get_context("fork").Pool(procs) as pool:
            tr = pool.map(_trades, plans, chunksize=8)
        for q, t in zip(plans, tr):
            for z, w, sd in p.grid(key):
                r = p.Sized(q, z, w, sd)
                x = p.price(t, r, T.slow)
                if x[1][W["18m"]].sum() < 40:
                    continue
                rows.append({"strategy": p.family(key, r), **row(*x), "first12": x[0][past12].sum(), "t_first12": x[0][past12].mean() / max(x[0][past12].std(ddof=1), 1e-9) * np.sqrt(past12.sum()),
                             "at": q.at, "confirm": q.confirm, "stop": q.stop, "target": q.target, "end": q.end - v.TEN, "after": q.after, "size": "/".join(f"{k:g}" for k in z), "slow": w, "side": sd, "rules": r.words()})
                P.append(x[0].astype(np.float32))
    g, P = pd.DataFrame(rows), np.stack(P)
    g.round(3).to_csv(out / "grid.csv.gz", index=False)
    print(f"\n{len(g):,} settings with 40 trades in 18 months; share that made money")
    u = g.groupby("strategy")
    print(pd.DataFrame({"settings": u.size(), **{n: u[f"net_{n}"].apply(lambda x: (x > 0).mean()) for n in W}, **{f"median_{n}": u[f"net_{n}"].median() for n in W}}).round(2).to_string())
    for c in ("at", "confirm", "stop", "target", "end", "after", "size", "slow", "side"):
        u = g[g.strategy == "4"].groupby(c) if c == "after" else g.groupby(c)
        print(pd.DataFrame({"settings": u.size(), "up_18m": u.net_18m.apply(lambda x: (x > 0).mean()), **{f"median_{n}": u[f"net_{n}"].median() for n in W}}).round(2).to_string())

    show = ["rules", "n_18m", "win_18m", "net_6m", "net_12m", "net_18m", "t_18m", "dd_18m", "net_before"]
    def top(order, m, corr=.8):
        keep = []
        for j in order:
            if all(np.corrcoef(P[j][W["18m"]], P[i][W["18m"]])[0, 1] < corr for i in keep):
                keep.append(j)
            if len(keep) == m:
                break
        return keep
    ix = lambda col, m: list(g[m].sort_values(col, ascending=False).index[:800])
    for k, n in NAMES.items():
        m = g.strategy == k
        if not m.any():
            continue
        print(f"\n{k} {n}: best over the 18 months (in-sample)"); print(g.loc[top(ix("t_18m", m), 3), show].round(2).to_string(index=False))
        js = top(ix("t_first12", m), 3)
        print("picked on the first 12 months, then the last 6"); print(g.loc[js, ["rules", "first12", "net_6m", "net_before"]].round(0).to_string(index=False))
    js = top(ix("t_first12", g.t_first12 > 0), 10)
    print(f"\nten best of the first 12 months, equal mix: {P[js][:, past12].mean(0).sum():,.0f}, then the last 6 months {P[js][:, last6].mean(0).sum():,.0f}")
    h = g[(g.net_6m > 0) & (g.net_12m > g.net_6m) & (g.net_18m > g.net_12m)]
    print(f"{len(h):,} settings made money in each of the three half-years, {int((h.net_before > 0).sum()):,} of them also before")
    if W["before"].sum() > 100:
        print(g.loc[top(ix("net_before", g.index.isin(h.index)), 6), show].round(2).to_string(index=False))
    rng = np.random.default_rng(0)
    Z = P[:, W["18m"]][rng.permutation(len(P))[:20000]]
    Z = Z - Z.mean(1, keepdims=True)
    sd = np.maximum(Z.std(1, ddof=1), 1e-9)
    null = np.concatenate([((Z @ rng.choice(np.float32([-1, 1]), (Z.shape[1], 50))) / sd[:, None]).max(0) for _ in range(6)]) / np.sqrt(Z.shape[1])
    print(f"luck check: best t {g.t_18m.max():.2f}; with no edge the best reaches a median {np.median(null):.2f}, 95th pct {np.quantile(null, .95):.2f}; p = {np.mean(null >= g.t_18m.max()):.2f}")
    return g


if __name__ == "__main__":
    sys.exit(main())
