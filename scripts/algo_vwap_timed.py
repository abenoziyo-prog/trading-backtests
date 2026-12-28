"""Time-based VWAP entries on NQ, comprehensively (quant.live.vwap_timed).

    python scripts/algo_vwap_timed.py --bars FILE [FILE ...] --volume-from NQ_FILE [--start 2018-01-01] [--end 2026-12-23] [--out DIR]

Prints what a retest pays against what a miss costs, then every combination of entry time, entry price, stop, target,
clock exit and day filter for the last 6, 12 and 18 months. Settings are also chosen on earlier days only and followed
on later ones: first 12 months -> last 6, all days before -> last 18 months, and a quarterly walk-forward.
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
from quant.live import vwap_retest as v  # noqa: E402
from quant.live import vwap_timed as t  # noqa: E402


def payoff(T: t.Timed, q: np.ndarray) -> pd.DataFrame:
    """10:00 entry, target VWAP, no stop, out at the clock: the raw trade behind the retest statistic."""
    rows = []
    for sn, tn, en, flip, usd, on, won in T.paths(0, "now"):
        if sn != "none" or tn != "vwap" or flip:
            continue
        for name, s in (("above", T.side > 0), ("below", T.side < 0), ("both", T.side != 0)):
            m = q & on & s
            g, b = usd[m & won], usd[m & ~won]
            rows.append({"out by": en, "side": name, "days": int(m.sum()), "retested": len(g) / m.sum(), "avg_if_retested": g.mean(), "retests_that_lost": (g <= 0).mean(),
                         "avg_if_missed": b.mean(), "needs": -b.mean() / (g.mean() - b.mean()), "net": usd[m].sum()})
    return pd.DataFrame(rows).sort_values(["side", "days"], kind="stable")


class Search:
    """Every path x every filter. stat(days) gives (net, sum of squares, trades) for all of them."""

    def __init__(self, T: t.Timed):
        self.G, self.meta = [], []
        for at in t.AT:
            P, C = [], []
            for e in t.ENTRIES:
                for sn, tn, en, flip, usd, on, _ in T.paths(at, e):
                    P.append(usd.astype(np.float32)); C.append(on.astype(np.float32)); self.meta.append((at, e, sn, tn, en, flip))
            self.G.append((np.stack(P), np.stack(C), T.filters(at).astype(np.float32)))
        self.nf = len(t.FILTERS)
        self.start = np.cumsum([0] + [len(g[0]) for g in self.G])

    def stat(self, q):
        r = []
        for P, C, F in self.G:
            f = F[q]
            r.append((P[:, q] @ f, (P[:, q] ** 2) @ f, C[:, q] @ f))
        return [np.concatenate([x[k] for x in r]) for k in range(3)]

    def days(self, i: int, j: int) -> np.ndarray:
        k = int(np.searchsorted(self.start, i, "right") - 1)
        P, _, F = self.G[k]
        return P[i - self.start[k]] * F[:, j]

    def words(self, i, j):
        return t.words(*self.meta[i], t.FILTERS[j])


def tstat(s, sq, n_days):
    return s / np.sqrt(np.maximum(sq - s * s / n_days, 1e-6))


def top(S: Search, score: np.ndarray, ok: np.ndarray, q: np.ndarray, m: int, corr: float = .7, pool: int = 3000):
    """The m best by score whose daily results on q differ."""
    x = np.where(ok, score, -np.inf).ravel()
    pool = min(pool, int(np.isfinite(x).sum()))
    keep, Z = [], []
    if pool < 1:
        return keep
    idx = np.argpartition(-x, pool - 1)[:pool]
    for k in idx[np.argsort(-x[idx])]:
        i, j = divmod(int(k), S.nf)
        z = S.days(i, j)[q]
        z = z - z.mean()
        z = z / max(np.linalg.norm(z), 1e-9)
        if all(z @ y < corr for y in Z):
            keep.append((i, j)); Z.append(z)
        if len(keep) == m:
            break
    return keep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bars", nargs="+", required=True)
    ap.add_argument("--volume-from", nargs="+", required=True)
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default="2026-12-23")
    ap.add_argument("--out", default="reports/algo/vwap_timed")
    a = ap.parse_args(argv)
    b = A.with_volume(A.read(a.bars), A.read(a.volume_from))
    report([d for d in v.make_days(b) if a.start <= d.day <= a.end], a.end, Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out)
    return 0


def report(days, end: str, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 300, "display.max_colwidth", 230)
    T = t.Timed(days)
    day = T.day
    cut = {n: str((pd.Timestamp(end) - pd.DateOffset(months=n) + pd.Timedelta(days=1)).date()) for n in (6, 12, 18)}
    W = {"6m": day >= cut[6], "12m": day >= cut[12], "18m": day >= cut[18], "before": day < cut[18]}
    past12, old = W["18m"] & ~W["6m"], W["before"].sum() > 250
    print(f"NQ {len(day)} sessions {day[0]} to {day[-1]}; last 6 / 12 / 18 months: " + " / ".join(str(int(W[n].sum())) for n in ("6m", "12m", "18m")))
    for n in ("18m", "before") if old else ("18m",):
        print(f"\nwhat the retest pays, 10:00 entry, target VWAP, no stop: {n}"); print(payoff(T, W[n]).round(3).to_string(index=False))

    S = Search(T)
    R = {n: S.stat(q) for n, q in {**W, "first12": past12, "h1": W["18m"] & ~W["12m"], "h2": W["12m"] & ~W["6m"]}.items()}
    ts = {n: tstat(R[n][0], R[n][1], q.sum()) for n, q in {**W, "first12": past12}.items() if q.any()}
    ok = R["18m"][2] >= 60
    net = {n: R[n][0] for n in W}
    print(f"\n{ok.size:,} settings, {int(ok.sum()):,} with 60 trades in 18 months; share that made money: " + ", ".join(f"{n} {(net[n][ok] > 0).mean():.0%}" for n in W if W[n].any()))
    M = pd.DataFrame(S.meta, columns=["at", "entry", "stop", "target", "end", "flip"])
    for c in M:
        rows = {}
        for x in dict.fromkeys(M[c]):
            k = (M[c] == x).to_numpy()[:, None] & ok
            rows[x] = {"settings": int(k.sum()), **{f"up_{n}": (net[n][k] > 0).mean() for n in W if W[n].any()}, **{f"median_{n}": np.median(net[n][k]) for n in W if W[n].any()}} if k.any() else {"settings": 0}
        print(f"\n{c}"); print(pd.DataFrame(rows).T.round(2).to_string())
    F = np.array(t.FILTERS, dtype=object)
    for c, name in enumerate(("side", "stretch", "VWAP slope", "opening range", "last 5 min")):
        rows = {}
        for x in dict.fromkeys(F[:, c]):
            k = ok & (F[:, c] == x)[None]
            rows[x] = {"settings": int(k.sum()), **{f"up_{n}": (net[n][k] > 0).mean() for n in W if W[n].any()}, **{f"median_{n}": np.median(net[n][k]) for n in W if W[n].any()}} if k.any() else {"settings": 0}
        print(f"\n{name}"); print(pd.DataFrame(rows).T.round(2).to_string())

    yr = np.array([d[:4] for d in day])
    def table(keys):
        rows = []
        for i, j in keys:
            x, q = S.days(i, j), W["18m"]
            r = {"rules": S.words(i, j), "n_18m": int(R["18m"][2][i, j]), "win_18m": (x[q] > 0).sum() / max(R["18m"][2][i, j], 1), **{f"net_{n}": net[n][i, j] for n in W}, "dd_18m": A.dd(x[q]), "t_18m": ts["18m"][i, j]}
            if old:
                r |= {"n_before": int(R["before"][2][i, j]), "t_before": ts["before"][i, j], "years_up": sum(x[yr == y].sum() > 0 for y in np.unique(yr)), "dd_all": A.dd(x)}
            rows.append(r)
        return pd.DataFrame(rows)
    def show(title, keys):
        k = table(keys)
        print(f"\n{title}"); print(k.round(2).to_string(index=False) if len(k) else "none")
        k.assign(list=title).to_csv(out / f"{title.split(':')[0].replace(' ', '_')}.csv", index=False)
        return keys
    halves = ok & (R["h1"][0] > 0) & (R["h2"][0] > 0) & (R["6m"][0] > 0)
    print(f"\n{int(halves.sum()):,} settings made money in each of the three half-years" + (f", {int((halves & (net['before'] > 0)).sum()):,} of them also before" if old else ""))
    show("best over 18 months: in-sample", top(S, ts["18m"], ok, W["18m"], 10))
    js = show("picked on the first 12 months: then the last 6", top(S, ts["first12"], R["first12"][2] >= 40, past12, 10))
    mix = np.mean([S.days(*k) for k in js], 0)
    print(f"equal mix: first 12 months {mix[past12].sum():,.0f}, last 6 {mix[W['6m']].sum():,.0f}")
    if old:
        js = show("picked before the 18 months: then the 18 months", top(S, ts["before"], R["before"][2] >= 200, W["before"], 10))
        mix = np.mean([S.days(*k) for k in js], 0)
        print("equal mix: before {:,.0f}; then 6 / 12 / 18 months ".format(mix[W["before"]].sum()) + " / ".join(f"{mix[W[n]].sum():,.0f}" for n in ("6m", "12m", "18m")) + f", drawdown {A.dd(mix[W['18m']]):,.0f}")
        show("best in both periods: lower of the two t values", top(S, np.minimum(ts["before"], ts["18m"]), ok & (R["before"][2] >= 200), day > "", 10))
        walk(S, day, W)
        check(S, day, W, R, ok)
    named(S, day, W)
    rng = np.random.default_rng(0)
    q, null = W["18m"], []
    root = np.sqrt(np.maximum(R["18m"][1], 1.0))
    for _ in range(60):
        f = rng.choice(np.float32([-1, 1]), int(q.sum()))[:, None]
        s = np.concatenate([P[:, q] @ (Fl[q] * f) for P, _, Fl in S.G])
        null.append((s / root)[ok].max())
    best = float((R["18m"][0] / root)[ok].max())
    print(f"\nluck check over all settings: best {best:.2f}; with no edge the best reaches a median {np.median(null):.2f}, 95th pct {np.quantile(null, .95):.2f}; p = {np.mean(np.array(null) >= best):.2f}")


FADE_THEN_JOIN = [  # good on both periods; named for the report
    ((0, "now", "or0.5", "half", "10:30", True), ("above", ">=0.5", "with", "narrow", "any")),
    ((0, "now", "none", "past", "10:30", True), ("above", "any", "any", "narrow", "stretching")),
    ((5, "now", "or1", "far", "10:30", True), ("both", "1-2", "any", "narrow", "any")),
]


def check(S: Search, day: np.ndarray, W: dict, R: dict, ok: np.ndarray, reps: int = 60) -> None:
    """Is "good before AND in the 18 months" more than the best of many tries, and do the neighbours agree?"""
    a, b = W["before"], W["18m"]
    both = ok & (R["before"][2] >= 200)
    r1, r2 = (np.sqrt(np.maximum(R[n][1], 1.0)) for n in ("before", "18m"))
    best, rng, null = float(np.minimum(R["before"][0] / r1, R["18m"][0] / r2)[both].max()), np.random.default_rng(1), []
    n_real, n_null = int((both & (R["before"][0] > r1) & (R["18m"][0] > r2)).sum()), []
    for _ in range(reps):
        f = rng.choice(np.float32([-1, 1]), len(day))[:, None]
        x, y = (np.concatenate([P[:, q] @ (F[q] * f[q]) for P, _, F in S.G]) for q in (a, b))
        x, y = x / r1, y / r2
        null.append(np.minimum(x, y)[both].max()); n_null.append(int((both & (x > 1) & (y > 1)).sum()))
    print(f"\nluck check, good in both periods: best lower t {best:.2f}; with no edge median {np.median(null):.2f}, 95th pct {np.quantile(null, .95):.2f}; p = {np.mean(np.array(null) >= best):.2f}")
    print(f"settings with t above 1 in both periods: {n_real:,}; with no edge median {np.median(n_null):,.0f}, 95th pct {np.quantile(n_null, .95):,.0f}; p = {np.mean(np.array(n_null) >= n_real):.2f}")
    M, F = pd.DataFrame(S.meta, columns=["at", "entry", "stop", "target", "end", "flip"]), pd.DataFrame(t.FILTERS, columns=["side", "z", "slope", "range", "last5"])
    rows = []
    for side in t.SIDE:
        for rg in t.RANGE:
            for en in ("10:30", "11:00", "12:00"):
                for fl in (False, True):
                    k = ((M.end == en) & (M.flip == fl) & M.entry.isin(["now", "turn"])).to_numpy()[:, None] & ((F.side == side) & (F.range == rg)).to_numpy()[None] & both
                    if k.any():
                        x, y = R["before"][0][k], R["18m"][0][k]
                        rows.append({"side": side, "range": rg, "end": en, "then join": fl, "settings": int(k.sum()), "up_before": (x > 0).mean(), "up_18m": (y > 0).mean(), "up_both": ((x > 0) & (y > 0)).mean(), "median_before": np.median(x), "median_18m": np.median(y)})
    print(pd.DataFrame(rows).round(2).to_string(index=False))


def named(S: Search, day: np.ndarray, W: dict) -> None:
    yr = np.array([d[:4] for d in day])
    for meta, flt in FADE_THEN_JOIN:
        i, j = S.meta.index(meta), t.FILTERS.index(flt)
        x = S.days(i, j)
        on = x != 0
        q = W["18m"]
        print(f"\n{S.words(i, j)}\n  trades 18m {int((on & q).sum())}, win {(x[q] > 0).sum() / max((on & q).sum(), 1):.0%}, " + ", ".join(f"{n} {x[k].sum():,.0f}" for n, k in W.items()) +
              f", drawdown 18m {A.dd(x[q]):,.0f}, all {A.dd(x):,.0f}, worst day {x.min():,.0f}, avg win {x[on & q & (x > 0)].mean():,.0f}, avg loss {x[on & q & (x < 0)].mean():,.0f}, without best 5 days 18m {np.sort(x[q])[:-5].sum():,.0f}")
        print("  by year " + ", ".join(f"{y} {x[yr == y].sum():,.0f} ({int(on[yr == y].sum())})" for y in np.unique(yr)))


def walk(S: Search, day: np.ndarray, W: dict) -> None:
    """Every quarter: the ten best different settings of the last 6, 12 or 24 months, equal mix, traded for the next one."""
    per = pd.PeriodIndex(day, freq="Q")
    print("\nwalk-forward by quarter, ten best of the lookback in equal mix, net on one NQ")
    rows = []
    for back in (6, 12, 24):
        x = np.zeros(len(day))
        for p in sorted(set(per)):
            s = p.start_time
            past = (day >= str((s - pd.DateOffset(months=back)).date())) & (day < str(s.date()))
            if day[0] > str((s - pd.DateOffset(months=24) + pd.Timedelta(days=10)).date()) or past.sum() < 60:
                continue
            a, b, n = S.stat(past)
            js = top(S, tstat(a, b, past.sum()), n >= max(past.sum() * .16, 20), past, 10)
            q = per == p
            for k in js:
                x[q] += S.days(*k)[q] / len(js)
        yr = np.array([d[:4] for d in day])
        rows.append({"lookback": f"{back}m", **{y: x[yr == y].sum() for y in np.unique(yr)}, **{n: x[W[n]].sum() for n in ("6m", "12m", "18m")}, "total": x.sum(), "dd": A.dd(x), "t": x.mean() / max(x.std(), 1e-9) * np.sqrt((x != 0).sum())})
    print(pd.DataFrame(rows).round(1).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
