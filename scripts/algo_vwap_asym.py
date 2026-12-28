"""ari's asymmetric risk model on NQ VWAP entries (quant.live.vwap_asym): as written, one change at a time, on our best
entries, and as a search over entries, stops, exits and day filters. Results in R, plus an account that sizes in micros.

    python scripts/algo_vwap_asym.py --bars FILE [FILE ...] --volume-from NQ_FILE [--start 2018-01-01] [--end 2026-12-23] [--out DIR] [--procs 4]
"""
from __future__ import annotations

import argparse
import sys
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import algo_vwap as A  # noqa: E402
import algo_vwap_timed as K  # noqa: E402
from quant.live import vwap_asym as a  # noqa: E402
from quant.live import vwap_retest as v  # noqa: E402
from quant.live import vwap_timed as t  # noqa: E402

_X = None
BEST = {                                                      # found by the search over both periods, with their own exits
    "10:00 join, 15-min swing stop": (0, "now", "join", ("both", ">=1", "any", "wide", "stretching"), ("swing", False, False, "1.1R half", "atr")),
    "10:30 fade after a turn": (30, "turn", "fade", ("both", "any", "any", "wide", "any"), ("swing", False, True, "vwap half", "low30")),
}
ANY = ("both", "any", "any", "any", "any")
ENTRIES = {                                                   # our entries, with the new exits
    "every day, 10:00": (0, "now", "fade", ANY), "every day, 10:15": (15, "now", "fade", ANY), "every day, 10:30": (30, "now", "fade", ANY),
    "10:00 fade from 1 SD": (0, "now", "fade", ("both", ">=1", "any", "any", "any")),
    "10:15 short from 1 SD": (15, "now", "fade", ("above", ">=1", "any", "any", "any")),
    "10:30, 1 to 2 SD": (30, "now", "fade", ("both", "1-2", "any", "any", "any")),
    "model A entry": (0, "now", "fade", ("above", ">=0.5", "with", "narrow", "any")),
    "model B entry": (0, "now", "fade", ("above", "any", "any", "narrow", "stretching")),
}


def _run(k):
    return _X.run(*k)


class Search(K.Search):
    def __init__(self, X: a.Asym, procs: int):
        keys = [(at, s, w) for at in a.AT for s, w in product(a.STYLE, a.WAY)]
        with get_context("fork").Pool(procs) as p:
            res = p.map(_run, keys, chunksize=1)
        self.raw = dict(zip(keys, res))
        no_vwap = [i for i, p in enumerate(a.PATHS) if p[3] == "vwap half"]
        for k, (R, _, on) in self.raw.items():                  # VWAP is behind a trade that moves away from it
            if k[2] == "join":
                R[no_vwap], on[no_vwap] = 0.0, False
        self.meta = [(*k, *p) for k in keys for p in a.PATHS]
        self.G = []
        for at in a.AT:
            r = [self.raw[k] for k in keys if k[0] == at]
            self.G.append((np.concatenate([x[0] for x in r]), np.concatenate([x[2] for x in r]).astype(np.float32), X.T.filters(at).astype(np.float32)))
        self.nf = len(t.FILTERS)
        self.start = np.cumsum([0] + [len(g[0]) for g in self.G])
        self.F = {at: g[2] for at, g in zip(a.AT, self.G)}

    def words(self, i, j):
        m = self.meta[i]
        return a.words(*m[:3], m[3:], t.FILTERS[j])

    def one(self, at, style, way, flt, path):
        R, D, on = (x[a.PATHS.index(path)] for x in self.raw[at, style, way])
        f = self.F[at][:, t.FILTERS.index(flt)] > 0
        return np.where(f, R, 0.0), D, on & f


def own_exits(X: a.Asym) -> tuple:
    """Model A with the exits it was found with, in R: 1R = half the opening range (scripts/algo_vwap_timed.py)."""
    (at, entry, *want), flt = K.FADE_THEN_JOIN[0]
    usd, on = next((x[4], x[5]) for x in X.T.paths(at, entry) if list(x[:4]) == want)
    f = X.T.filters(at)[:, t.FILTERS.index(flt)] & on
    d = np.where(f, np.maximum(.5 * X.T.OR, a.MIN_STOP), 1.0)
    return np.where(f, usd, 0.0) / (d * 20), np.where(f, d, 0.0), f


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bars", nargs="+", required=True)
    ap.add_argument("--volume-from", nargs="+", required=True)
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default="2026-12-23")
    ap.add_argument("--out", default="reports/algo/vwap_asym")
    ap.add_argument("--procs", type=int, default=4)
    x = ap.parse_args(argv)
    b = A.with_volume(A.read(x.bars), A.read(x.volume_from))
    report([d for d in v.make_days(b) if x.start <= d.day <= x.end], x.end, Path(x.out) if Path(x.out).is_absolute() else ROOT / x.out, x.procs)
    return 0


def report(days, end: str, out: Path, procs: int = 4):
    global _X
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 280, "display.max_columns", 40, "display.max_rows", 300, "display.max_colwidth", 230)
    X = _X = a.Asym(days)
    day = X.day
    cut = {n: str((pd.Timestamp(end) - pd.DateOffset(months=n) + pd.Timedelta(days=1)).date()) for n in (6, 12, 18)}
    W = {"6m": day >= cut[6], "12m": day >= cut[12], "18m": day >= cut[18], "before": day < cut[18]}
    past12, old = W["18m"] & ~W["6m"], W["before"].sum() > 250
    print(f"NQ {len(day)} sessions {day[0]} to {day[-1]}; last 6 / 12 / 18 months: " + " / ".join(str(int(W[n].sum())) for n in ("6m", "12m", "18m")))
    S = Search(X, procs)

    def row(name, r, d, on):
        q = on & W["18m"]
        w, lo = r[q][r[q] > 0], r[q][r[q] <= 0]
        z = {"name": name, "n": int(q.sum()), "win": len(w) / max(q.sum(), 1), "avg_win_R": w.mean() if len(w) else np.nan, "avg_loss_R": lo.mean() if len(lo) else np.nan, "exp_R": r[q].mean(),
             **{f"R_{n}": r[k].sum() for n, k in W.items()}, "dd_R": A.dd(r[W["18m"]]), "stop_pts": np.median(d[q]), **{f"nq_{n}": (r * d * 20)[k].sum() for n, k in W.items()}}
        if old:
            p = on & W["before"]
            z |= {"exp_R_before": r[p].mean(), "win_before": (r[p] > 0).mean()}
        return z

    def money(name, r, d, on):
        z = {"name": name}
        for start in (100_000, 25_000):
            for n in ("6m", "12m", "18m"):
                x = a.account(day, r, d, on & W[n], start)
                z[f"{start // 1000}k_{n}"] = x.usd.sum()
            curve = np.r_[start, start + x.usd.cumsum()]
            z[f"{start // 1000}k_dd%"] = (curve / np.maximum.accumulate(curve) - 1).min() * 100
            z[f"{start // 1000}k_micros"] = x.micros.median()
        x = a.account(day, r, d, on & W["18m"], 100_000, a.Rules(unit=10))
        z["100k_whole_NQ_18m"], z["no_size"] = x.usd.sum(), (x.micros == 0).mean()
        if old:
            z["100k_all"] = a.account(day, r, d, on, 100_000).usd.sum()
        return z

    def block(title, items):
        print(f"\n{title}")
        k = pd.DataFrame([row(n, *q) for n, q in items]); m = pd.DataFrame([money(n, *q) for n, q in items])
        print(k.round(2).to_string(index=False)); print(m.round(1).to_string(index=False))
        k.merge(m, on="name").to_csv(out / f"{title.split(':')[0].replace(' ', '_')}.csv", index=False)

    W0 = a.AS_WRITTEN
    block("as written: our entries with the exits of the text", [(n, S.one(*e, W0)) for n, e in ENTRIES.items()] + [("model A, its own exits", own_exits(X))])
    block("best in both periods: the leads", [(n, S.one(*e)) for n, e in BEST.items()])
    ch = [("as written", W0)] + [(f"1R = {s}", (s, *W0[1:])) for s in a.STOPS if s != W0[0]] + [("no time stop", (W0[0], False, *W0[2:])), ("no soft exit", (*W0[:2], False, *W0[3:]))]
    ch += [(f, (*W0[:3], f, W0[4])) for f in a.FIRST[1:]] + [(f"trail {q}", (*W0[:4], q)) for q in a.TRAIL[1:]]
    for n in ("every day, 10:00", "model A entry"):
        print(f"\none change at a time, {n}")
        print(pd.DataFrame([row(c, *S.one(*ENTRIES[n], p)) for c, p in ch]).drop(columns=[f"nq_{k}" for k in W]).round(2).to_string(index=False))
    rows = []
    for at in a.AT:                                             # the same exits with the direction picked by a coin
        f, g = S.one(at, "now", "fade", ANY, W0), S.one(at, "now", "join", ANY, (W0[0], True, True, "1.1R half", W0[4]))
        for n in ("18m", "before") if old else ("18m",):
            q = f[2] & W[n]
            rows.append({"at": f"10:{at:02d}", "period": n, "days": int(q.sum()), "fade": f[0][q].mean(), "join": g[0][q].mean(), "coin": (f[0][q].mean() + g[0][q].mean()) / 2})
    print("\nexpectancy in R of the same exits by direction; coin = average of both"); print(pd.DataFrame(rows).round(3).to_string(index=False))

    R = {n: S.stat(q) for n, q in {**W, "first12": past12}.items() if q.any()}
    ts = {n: K.tstat(R[n][0], R[n][1], q.sum()) for n, q in {**W, "first12": past12}.items() if q.any()}
    ok = R["18m"][2] >= 60
    pos = {n: R[n][0] for n in R}
    print(f"\n{ok.size:,} settings, {int(ok.sum()):,} with 60 trades in 18 months; share above zero: " + ", ".join(f"{n} {(pos[n][ok] > 0).mean():.0%}" for n in W if n in R))
    M = pd.DataFrame(S.meta, columns=["at", "style", "way", "stop", "time", "soft", "first", "trail"])
    for c in M:
        q = {}
        for x in dict.fromkeys(M[c]):
            k = (M[c] == x).to_numpy()[:, None] & ok
            q[x] = {"settings": int(k.sum()), **{f"up_{n}": (pos[n][k] > 0).mean() for n in W if n in R}, **{f"expR_{n}": np.median(pos[n][k] / np.maximum(R[n][2][k], 1)) for n in W if n in R}}
        print(f"\n{c}"); print(pd.DataFrame(q).T.round(3).to_string())

    def show(title, js):
        print(f"\n{title}")
        k = []
        for i, j in js:
            m = S.meta[i]
            q = S.one(*m[:3], t.FILTERS[j], m[3:])
            y = np.array([d[:4] for d in day])
            k.append(row(S.words(i, j), *q) | ({"years_up": sum(q[0][y == u].sum() > 0 for u in np.unique(y))} if old else {}) | {"100k_18m": a.account(day, *q[:2], q[2] & W["18m"]).usd.sum()})
        print(pd.DataFrame(k).round(2).to_string(index=False) if k else "none")
        pd.DataFrame(k).to_csv(out / f"{title.split(':')[0].replace(' ', '_')}.csv", index=False)
        return js
    show("best over 18 months: in-sample", K.top(S, ts["18m"], ok, W["18m"], 8))
    js = show("picked on the first 12 months: then the last 6", K.top(S, ts["first12"], R["first12"][2] >= 40, past12, 10))
    mix = np.mean([S.days(*k) for k in js], 0)
    print(f"equal mix in R: first 12 months {mix[past12].sum():.1f}, last 6 {mix[W['6m']].sum():.1f}")
    null = {"18m": [], "both": []}
    rng, best = np.random.default_rng(0), {"18m": float((R["18m"][0] / np.sqrt(np.maximum(R["18m"][1], 1e-6)))[ok].max())}
    if old:
        js = show("picked before the 18 months: then the 18 months", K.top(S, ts["before"], R["before"][2] >= 200, W["before"], 10))
        mix = np.mean([S.days(*k) for k in js], 0)
        print("equal mix in R: before {:.1f}; then 6 / 12 / 18 months ".format(mix[W["before"]].sum()) + " / ".join(f"{mix[W[n]].sum():.1f}" for n in ("6m", "12m", "18m")))
        both = ok & (R["before"][2] >= 200)
        show("best in both periods: lower of the two t values", K.top(S, np.minimum(ts["before"], ts["18m"]), both, day > "", 8))
        best["both"] = float(np.minimum(*(R[n][0] / np.sqrt(np.maximum(R[n][1], 1e-6)) for n in ("before", "18m")))[both].max())
    for _ in range(40):
        f = rng.choice(np.float32([-1, 1]), len(day))[:, None]
        z = {n: np.concatenate([P[:, W[n]] @ (F[W[n]] * f[W[n]]) for P, _, F in S.G]) / np.sqrt(np.maximum(R[n][1], 1e-6)) for n in (("18m", "before") if old else ("18m",))}
        null["18m"].append(z["18m"][ok].max())
        if old:
            null["both"].append(np.minimum(z["18m"], z["before"])[both].max())
    for n, b in best.items():
        print(f"luck check {n}: best t {b:.2f}; with no edge median {np.median(null[n]):.2f}, 95th pct {np.quantile(null[n], .95):.2f}; p = {np.mean(np.array(null[n]) >= b):.2f}")


if __name__ == "__main__":
    sys.exit(main())
