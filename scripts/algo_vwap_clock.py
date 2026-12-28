"""The 10:00 probability model (quant.live.vwap_clock) on NQ.

    python scripts/algo_vwap_clock.py --bars FILE [FILE ...] --volume-from NQ_FILE [--start 2018-01-01] [--end 2026-12-23] [--out DIR]

Prints and writes to reports/algo/vwap_clock/: chances.csv (chance of a retest by each mark, by side and stretch at
10:00, 10:30 and 11:00, next to the chance the trade needs to break even), grid.csv (every setting by the last 6, 12 and
18 months and by year), and the pick made on the first 12 of the 18 months, scored on the last 6.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import algo_vwap as A  # noqa: E402
from quant.live import vwap_clock as k  # noqa: E402
from quant.live import vwap_retest as v  # noqa: E402


def chances(T: k.Table, q: np.ndarray, both_sides: bool = False) -> pd.DataFrame:
    """For each group: how often VWAP was reached by the mark, and what the trade (to VWAP, no stop) needed and made."""
    rows = []
    for a, at in enumerate(k.DECIDE):
        for s, name in (((0, "both"),) if both_sides else ((1, "above"), (-1, "below"))):
            for z, band in enumerate(k.BANDS):
                m = q & T.live[:, a] & (T.band[:, a] == z) & ((T.side[:, a] == s) | (s == 0))
                if not m.any():
                    continue
                d = {"at": at, "side": name, "stretch": band, "days": int(m.sum())}
                for b, mark in enumerate(k.MARKS):
                    if list(k.MARKS.values())[b] <= k.DECIDE[at]:
                        continue
                    x, h = T.pnl[m, a, b, k.STOPS.index(0.0), 0], T.hit[m, a, b]
                    d[f"chance_{mark}"] = h.mean()
                    if h.any() and (~h).any():             # break-even chance = loss when missed / (loss + gain when reached)
                        g, l = x[h].mean(), -x[~h].mean()
                        d[f"needs_{mark}"] = l / (l + g) if l + g > 0 and l > 0 else np.nan
                    d[f"avg_{mark}"] = x.mean()
                rows.append(d)
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bars", nargs="+", required=True)
    ap.add_argument("--volume-from", nargs="+", required=True)
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default="2026-12-23")
    ap.add_argument("--out", default="reports/algo/vwap_clock")
    a = ap.parse_args(argv)
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200, "display.max_colwidth", 210)
    b = A.with_volume(A.read(a.bars), A.read(a.volume_from))
    report([d for d in v.make_days(b) if a.start <= d.day <= a.end], a.end, out)
    return 0


def report(days, end: str, out: Path) -> None:
    T = k.Table(days)
    day, yr = T.day, pd.Series(T.day).str[:4].to_numpy()
    cut = {n: str((pd.Timestamp(end) - pd.DateOffset(months=n) + pd.Timedelta(days=1)).date()) for n in (6, 12, 18)}
    W = {f"{n}m": day >= cut[n] for n in cut}
    past12, last6 = (day >= cut[18]) & (day < cut[6]), day >= cut[6]
    print(f"NQ {len(day)} sessions {day[0]} to {day[-1]}; last 6 / 12 / 18 months: " + " / ".join(str(int(q.sum())) for q in W.values()))
    tab = [chances(T, q, bs).assign(period=n) for n, q in (("18 months", W["18m"]), ("all", day > "")) for bs in (False, True)]
    c = pd.concat(tab, ignore_index=True)
    c.round(4).to_csv(out / "chances.csv", index=False)
    for n in ("18 months", "all"):
        print(f"\nchance of a retest, chance the trade needs to break even (to VWAP, no stop, out at the mark), average $ per trade: {n}")
        print(c[c.period == n].drop(columns="period").round(2).to_string(index=False))

    G = k.grid()
    R = [T.run(g) for g in G]
    P, C = np.stack([r[0] for r in R]), np.stack([r[1] for r in R])
    ts = lambda q: P[:, q].mean(1) / np.maximum(P[:, q].std(1, ddof=1), 1e-9) * np.sqrt(q.sum())
    g = pd.DataFrame([dict(at=r.at, by=r.by, chance=r.chance, edge=r.edge, stop=r.stop, target=r.target, lookback=r.lookback, by_side=r.by_side, rules=r.words()) for r in G])
    for n, q in {**W, "all": day > ""}.items():
        g[f"trades_{n}"], g[f"net_{n}"], g[f"t_{n}"] = C[:, q].sum(1), P[:, q].sum(1), ts(q)
    g["win_18m"] = [(p[W["18m"]] > 0).sum() / max(o[W["18m"]].sum(), 1) for p, o in zip(P, C)]
    g["dd_18m"] = [A.dd(p[W["18m"]]) for p in P]
    g["first12"], g["t_first12"], g["n_first12"] = P[:, past12].sum(1), ts(past12), C[:, past12].sum(1)
    for y in sorted(set(yr)):
        g[f"net_{y}"] = P[:, yr == y].sum(1)
    g.round(3).to_csv(out / "grid.csv", index=False)
    ok = g.trades_18m >= 40
    print(f"\n{len(G):,} settings, {int(ok.sum()):,} with 40 trades in 18 months; share with a profit: " + ", ".join(f"{n} {(g[ok][f'net_{n}'] > 0).mean():.0%}" for n in (*W, "all")))
    for col in ("at", "by", "chance", "edge", "stop", "target", "lookback", "by_side"):
        u = g[ok].groupby(col)
        print(pd.DataFrame(dict(settings=u.size(), up_18m=u.net_18m.apply(lambda s: (s > 0).mean()), median_18m=u.net_18m.median(), median_6m=u.net_6m.median(), median_all=u.net_all.median())).round(2).to_string())
    show = ["rules", "trades_18m", "win_18m", "net_6m", "net_12m", "net_18m", "t_18m", "dd_18m", "net_all", "t_all"]
    def top(order, m=8):
        keep = []
        for j in order:
            if all(np.corrcoef(P[j], P[i])[0, 1] < .8 for i in keep):
                keep.append(j)
            if len(keep) == m:
                break
        return keep
    ix = lambda col, mask: list(g[mask].sort_values(col, ascending=False).index[:600])
    print("\nbest over the 18 months (in-sample)"); print(g.loc[top(ix("t_18m", ok)), show].round(2).to_string(index=False))
    js = top(ix("t_first12", ok & (g.n_first12 >= 30)))
    print("\nbest on the first 12 of the 18 months, then the last 6 untouched"); print(g.loc[js, ["rules", "n_first12", "first12", "t_first12", "trades_6m", "net_6m", "net_all", "t_all"]].round(2).to_string(index=False))
    print(f"equal mix of those: first 12 months {P[js][:, past12].mean(0).sum():,.0f}, last 6 {P[js][:, last6].mean(0).sum():,.0f}")
    rng = np.random.default_rng(0)
    Z = P[ok.to_numpy()][:, W["18m"]]
    Z = Z - Z.mean(1, keepdims=True)
    sd = np.maximum(Z.std(1, ddof=1), 1e-9)
    null = np.array([((Z @ rng.choice((-1., 1.), Z.shape[1])) / sd).max() / np.sqrt(Z.shape[1]) for _ in range(300)])
    best = g[ok].t_18m.max()
    print(f"luck check on 18 months: best t {best:.2f}; with no edge the best reaches a median {np.median(null):.2f}, 95th pct {np.quantile(null, .95):.2f}; p = {np.mean(null >= best):.2f}")
    if (yr < "2025").any():
        print("\nbest over the whole history"); print(g.loc[top(ix("t_all", ok)), show + [f"net_{y}" for y in sorted(set(yr))]].round(1).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
