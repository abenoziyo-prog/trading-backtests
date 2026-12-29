"""Improved versions of the seven Edgeful strategies: every setting on the last 12 months AND on the Nasdaq 100 since 2018.

    python scripts/edgeful_improve.py --search 1 2 3 4 5 6 7   # 87M settings, needs numba; about 5 minutes in all
    python scripts/edgeful_improve.py --library                # envs/edgeful-orb-library/improved.csv.gz, rerun with the engine
    python scripts/edgeful_improve.py --table                  # the seven picks (E.IMPROVED) against the first two tables

Data: scripts/edgeful_orb.py --download --start 2025-11-04, plus a Nasdaq 100 1-minute history (NSXUSD, --history FILE). The index
feed equals the Dukascopy one; for ES strategies it is a sister market, because no free ES history was available.

A setting is kept when, over the 12 months, it beats both earlier results of its strategy on net, win rate and drawdown, made
money in both halves, and made money on the Nasdaq history in 2018-21 and in 2022-25. The reverse check ranks settings on
2018-2025 alone and then looks at the 12 months.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edgeful_orb as S  # noqa: E402
from edgeful_orb import E  # noqa: E402

HISTORY = S.ROOT / "data" / "free" / "NSXUSD_1min_ny.parquet"
OLD_END = "2025-12-26"
TP = [.1, .15, .2, .25, .3, .4, .5, .625, .75, 1, 1.25, 1.5, 2]
SL = [.25, .5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5]
BE = [(-1, 0), (.3, 0), (.5, 0), (.75, 0), (.5, .25), (.75, .25), (.75, .5), (.9, .5)]
ORB_EXITS = np.array([(a, b, *c) for a in TP for b in SL for c in BE], float)
IB_EXITS = np.array([(a, b, s, *c) for a in (.1, .15, .25, .35, .5, .75) for b in (.25, .5, .7, .95, 1.25, 1.5)
                     for s in (.7, .85, 1, 1.25, 1.5, 2)
                     for c in ((-1, 0), (.5, 0), (.75, 0), (1, 0), (.75, .5), (.5, .25)) if b >= a], float)
ORB_ENTRY = [(m, t) for m in (5, 10, 15, 30, 60) for t in (1, 5, 15) if t <= m or t == 15]
IB_ENTRY = [(m, t, x, c) for m in (15, 30, 60) for t in (5, 15) for x in (0, .1, .2, .3, .4, .5) for c in (0, 1)]
RANGES = [None, ("pct", .25), ("pct", .5), ("pct", .75), ("pct", 1.0),
          ("rel", (0, 1.0)), ("rel", (0, 1.5)), ("rel", (.7, 99)), ("rel", (.7, 1.5)), ("rel", (1.0, 99))]
TRENDS = [None] + [(d, s) for d in (1, 5, 20) for s in (1, -1)]
# market, session, kind, contracts, then the bar to beat: the better of the first table (PR 78) and the corrected one (PR 79)
GOAL = {1: ("NQ", "asia", "orb", 1, 5461, .57, 1585), 2: ("NQ", "asia", "orb", 2, 7758, .574, 2883),
        3: ("ES", "london", "ib", 2, 2846, .52, 8443), 4: ("NQ", "london", "orb", 1, 4243, .73, 13414),
        5: ("ES", "ny", "orb", 1, 3508, .73, 10568), 6: ("ES", "ny", "ib", 2, 16866, .71, 8370),
        7: ("ES", "asia", "orb", 1, 0, .77, 2965)}
FIRST = {1: (5071, .57, -1715), 2: (7138, .57, -2953), 3: (-8039, .52, -17786), 4: (4243, .73, -13414),
         5: (-5099, .73, -10568), 6: (16866, .71, -8370), 7: (-2022, .77, -2965)}


@lru_cache(None)
def bars(src: str, history: Path = HISTORY) -> pd.DataFrame:
    """NQ / ES: the 12 months with the weeks before them (the day filters look back 20 sessions). OLD: Nasdaq history."""
    if src != "ES":
        h = pd.read_parquet(history)[["open", "high", "low", "close"]]
        h.index = h.index.tz_convert(E.NY)
        if src == "OLD":
            return h[h.index < pd.Timestamp(OLD_END, tz=E.NY) + pd.Timedelta(days=1)]
    b = S.bars(src)
    return b if src == "ES" else pd.concat([h[(h.index >= "2025-09-01") & (h.index < b.index[0])], b])


@E.njit(cache=True)
def score(pl, ps, wl, ws, side, part, scale, cost, last):
    """Per exit setting and period (0 / 1): trades, net, sum of squares; over both: wins, gains, deepest drawdown."""
    k = pl.shape[1]
    n, x, q = np.zeros((2, k)), np.zeros((2, k)), np.zeros((2, k))
    w, g, eq, top, dd = np.zeros(k), np.zeros(k), np.zeros(k), np.zeros(k), np.zeros(k)
    for i in range(len(side)):
        if side[i] == 0:
            continue
        p, when, z = (pl, wl, part[i]) if side[i] > 0 else (ps, ws, part[i])
        for j in range(k):
            if when[i, j] >= last:
                continue
            v = p[i, j] * scale - cost
            n[z, j] += 1
            x[z, j] += v
            q[z, j] += v * v
            if v > 0:
                w[j] += 1
                g[j] += v
            eq[j] += v
            top[j] = max(top[j], eq[j])
            dd[j] = min(dd[j], eq[j] - top[j])
    return n, x, q, w, g, dd


def tstat(n, x, q):
    n1 = np.maximum(n, 1)
    return x / n1 / np.sqrt(np.maximum((q - x * x / n1) / np.maximum(n - 1, 1), 1e-9)) * np.sqrt(n1)


def table(src, sess, kind, p):
    """Points and fill minute of every exit setting on both sides, with the day filters, for one entry setting."""
    b = bars(src)
    o, h, l, c = (b[k].values.astype(float) for k in ("open", "high", "low", "close"))
    el, ss = E.minutes(b, sess), [s for s in E.sessions(b, sess) if s[1] < 5]
    e = E.orb_entries(b, ss, p[0], p[1], .25, sess) if kind == "orb" else E.ib_breaks(b, ss, p[0], p[1], sess)
    ratio = E.day_filters(e, c, True, None)[0]
    way = {d: E.day_filters(e, c, False, d)[1] for d in (1, 5, 20)}
    day = e.day.astype(str).to_numpy()
    keep = np.ones(len(e), bool) if src == "OLD" else (day >= S.START) & (day <= S.END)
    e, ratio, way, day = e[keep].reset_index(drop=True), ratio[keep], {k: v[keep] for k, v in way.items()}, day[keep]
    R, i1, out = e.R.values.astype(float), e.i1.values.astype(np.int64), {}
    for s in (1, -1):
        st, sd = e[f"st{s}"].values.astype(np.int64), np.full(len(e), s, np.int64)
        if kind == "orb":
            pts = E.orb_grid(o, h, l, c, el, st, i1, sd, e[f"px{s}"].fillna(0).values.astype(float), R, p[1], .25, ORB_EXITS)
            when = np.zeros_like(pts)
        else:
            edge = (e.orh if s == 1 else e.orl).values.astype(float)
            pts, when = E.ib_grid(o, h, l, c, el, e[f"br{s}"].values.astype(np.int64), st, i1, sd, edge, R, p[2], bool(p[3]), p[1],
                                  .25, IB_EXITS)
        out[s] = (pts, when)
    up, dn = e.t1.values.astype(float), e["t-1"].values.astype(float)
    side = {m: np.array([E.pick_side(m, a, z) for a, z in zip(up, dn)], np.int64) for m in E.MODES}
    return dict(day=day, pct=R / e.mid.values.astype(float) * 100, ratio=ratio, way=way, side=side, pts=out)


def sides(t, mode, rng, trend):
    s = t["side"][mode].copy()
    if rng is not None:
        s[~(t["pct"] < rng[1] if rng[0] == "pct" else np.isnan(t["ratio"]) | ((t["ratio"] >= rng[1][0]) & (t["ratio"] < rng[1][1])))] = 0
    if trend is not None:
        s[t["way"][trend[0]] * s != trend[1]] = 0
    return s


def search_entry(job):
    ks, p = job
    mk, sess, kind = GOAL[ks[0]][:3]
    new, old, pv, cost = table(mk, sess, kind, p), table("OLD", sess, kind, p), E.MARKETS[mk]["pv"], 2.0 * (2 if kind == "ib" else 1)
    half, era = (new["day"] > str(S.TRAIN_END)).astype(np.int64), (old["day"] >= "2022").astype(np.int64)
    tested, up, rows, rev = 0, 0, [], []
    for mode, rng, trend in itertools.product(E.MODES, RANGES, TRENDS):
        a, z = sides(new, mode, rng, trend), sides(old, mode, rng, trend)
        if (a != 0).sum() < 40:
            continue
        for cut in ((60, 120, None) if kind == "ib" else (None,)):
            last = 1e8 if cut is None else float(p[0] + cut)
            n, x, q, w, g, dd = score(new["pts"][1][0], new["pts"][-1][0], new["pts"][1][1], new["pts"][-1][1], a, half, pv, cost, last)
            nt, net = n.sum(0), x.sum(0)
            ok = nt >= 40
            tested, up = tested + int(ok.sum()), up + int((ok & (net > 0)).sum())
            if not ok.any():
                continue
            m, y, r = score(old["pts"][1][0], old["pts"][-1][0], old["pts"][1][1], old["pts"][-1][1], z, era, 20.0, cost, last)[:3]
            t, to = tstat(nt, net, q.sum(0)), tstat(m, y, r)
            f = dict(entry=p, mode=mode, rng=rng, trend=trend, cut=cut)
            col = lambda j: dict(f, j=int(j), n=nt[j], net=net[j], win=w[j] / nt[j], dd=dd[j], pf=g[j] / max(g[j] - net[j], 1e-9), t=t[j],  # noqa: E731
                                 h1=x[0, j], h2=x[1, j], n_a=m[0, j], net_a=y[0, j], t_a=to[0, j], n_b=m[1, j], net_b=y[1, j], t_b=to[1, j])
            for k in ks:
                c, gn, gw, gd = GOAL[k][3:]
                c = c if kind == "orb" else 1
                good = ok & (net * c > gn) & (w / np.maximum(nt, 1) > gw) & (-dd * c < gd) & (x > 0).all(0) & (y > 0).all(0) & (m >= 20).all(0)
                rows += [dict(k=k, **col(j)) for j in np.flatnonzero(good)]
            s = np.where(ok & (m >= 60).all(0), to.min(0), -9)
            rev += [dict(col(j), score=s[j]) for j in np.argsort(-s)[:15] if s[j] > .5]
    return tested, up, rows, rev


def search(which):
    S.OUT.mkdir(parents=True, exist_ok=True)
    groups = {}
    for k in which:
        groups.setdefault(GOAL[k][:3], []).append(k)
    for (mk, sess, kind), ks in groups.items():
        with Pool(3) as pool:
            res = pool.map(search_entry, [(ks, p) for p in (ORB_ENTRY if kind == "orb" else IB_ENTRY)], chunksize=1)
        T, U = sum(r[0] for r in res), sum(r[1] for r in res)
        L, V = pd.DataFrame([x for r in res for x in r[2]]), pd.DataFrame([x for r in res for x in r[3]]).sort_values("score", ascending=False)
        for k in ks:
            q = L[L.k == k].reset_index(drop=True)
            q.to_pickle(S.OUT / f"improve_{k}.pkl")
            print(f"{k} {mk} {sess} {kind}: {T:,} settings, {U / T:.0%} made money, {len(q):,} beat both tables and were up in 2018-21 and 2022-25")
        print("   reverse check, ranked on 2018-25 only: " + ", ".join(
            f"top {z}: {(V.head(z).net > 0).mean():.0%} up in the 12 months, median ${V.head(z).net.median():,.0f}" for z in (10, 100, 1000)), flush=True)


def spec(k, r) -> E.Spec:
    mk, sess, kind, c = GOAL[k][:4]
    x = (ORB_EXITS if kind == "orb" else IB_EXITS)[r.j]
    kw = dict(or_min=r.entry[0]) if kind == "orb" else dict(ib_min=r.entry[0], ext=r.entry[2], cancel_at_tp1=bool(r.entry[3]), tp2=x[1],
                                                         cutoff_min=None if r.cut is None or r.cut != r.cut else int(r.entry[0] + r.cut))
    if kind == "orb" and c == 2:
        kw["tp2"] = x[0]
    sl, tr, off = x[-3:]
    if r.rng is not None:
        kw["max_range_pct" if r.rng[0] == "pct" else "rel_range"] = r.rng[1]
    return E.Spec(mk, sess, kind, tp1=x[0], sl=sl, mode=r["mode"], tf=r.entry[1], be_trigger=None if tr < 0 else tr,
                  be_offset=None if tr < 0 else off, contracts=c, trend=r.trend, **kw)


def measure(job):
    """One library row, rerun with the engine that a live test would use."""
    k, js, pick = job
    s = E.Spec.from_json(js)
    b, old = bars(s.market), bars("OLD")
    a, h = E.run(b, s, S.START, S.END, cache=CACHE), E.run(old, E.replace(s, market="NQ"), cache=CACHE)
    if len(CACHE) > 12:
        CACHE.clear()
    if len(a) < 40 or not len(h):
        return None
    st, d, y = E.stats(a), a.day.astype(str), h.day.astype(str)
    mk, t = E.MARKETS[s.market], lambda u: u.mean() / u.std() * len(u) ** .5
    A, Z = h.usd[y < "2022"], h.usd[y >= "2022"]
    return dict(strategy=k, pick=pick, trades_12m=st["trades"], win_12m=st["win"], net_12m=st["net"], pf_12m=st["pf"], max_dd_12m=st["max_dd"],
                t_12m=t(a.usd), net_first_6m=a.usd[d <= str(S.TRAIN_END)].sum(), net_last_6m=a.usd[d > str(S.TRAIN_END)].sum(),
                net_12m_higher_costs=a.usd.sum() - len(a) * s.contracts * (2 * mk["tick"] * mk["pv"] + 3),
                trades_2018_25_nq=len(h), win_2018_25_nq=(h.usd > 0).mean(), net_2018_21_nq=A.sum(), t_2018_21_nq=t(A),
                net_2022_25_nq=Z.sum(), t_2022_25_nq=t(Z), max_dd_2018_25_nq=E.stats(h)["max_dd"], rules=S.rules(E.asdict(s)), spec=js)


CACHE: dict = {}


def dumps(s: E.Spec) -> str:
    return json.dumps({k: v for k, v in E.asdict(s).items() if k != "days"}, sort_keys=True)


def library(min_t=1.0, top=1500):
    """Settings with t >= min_t in all three periods, one per distinct result, the `top` steadiest per strategy, rerun trade by
    trade with the engine; those that still pass are kept."""
    jobs = [(int(n[3]), dumps(s), n) for n, s in E.IMPROVED.items()]
    for k in GOAL:
        q = pd.read_pickle(S.OUT / f"improve_{k}.pkl")
        q["low"] = q[["t", "t_a", "t_b"]].min(axis=1)
        q = q[q.low >= min_t].drop_duplicates(["n", "net", "win", "dd", "net_a", "net_b"])
        q = q.nlargest(top, "low").sort_values("entry", key=lambda x: x.map(str))
        jobs += [(k, dumps(spec(k, r)), None) for _, r in q.iterrows()]
        if k == 2:                            # two different targets around the pick
            for t1, t2, sl, be in itertools.product((.4, .5, .625, .75, 1.0), (1.0, 1.25, 1.5, 2.0), (.75, 1.0, 1.25),
                                                    ((None, None), (.5, .25), (.75, .25), (.75, .5), (1.0, 0.0), (1.0, .25))):
                if t2 > t1:
                    jobs.append((2, dumps(E.replace(E.IMPROVED["EDG2-IMPROVED"], tp1=t1, tp2=t2, sl=sl, be_trigger=be[0], be_offset=be[1])), None))
    seen = set()
    jobs = [j for j in jobs if (j[0], j[1]) not in seen and not seen.add((j[0], j[1]))]
    print(f"{len(jobs):,} settings to rerun", flush=True)
    with Pool(3) as pool:
        L = pd.DataFrame([r for r in pool.imap(measure, jobs, chunksize=40) if r])
    L.to_pickle(S.OUT / "improve_rerun.pkl")
    g = [L.strategy.map({k: v[4 + i] for k, v in GOAL.items()}) for i in range(3)]
    ok = (L.net_12m > g[0]) & (L.win_12m > g[1]) & (-L.max_dd_12m < g[2]) & (L.net_first_6m > 0) & (L.net_last_6m > 0) & (
        L.net_2018_21_nq > 0) & (L.net_2022_25_nq > 0)
    L = L[ok].copy()
    L["score"] = L[["t_12m", "t_2018_21_nq", "t_2022_25_nq"]].min(axis=1)
    L = L.sort_values(["strategy", "score"], ascending=[True, False]).round(3)
    L.insert(0, "library_id", ["OI-" + hashlib.sha1(x.encode()).hexdigest()[:12] for x in L.spec])
    L.to_csv(E.IMPROVED_LIBRARY, index=False)
    print(f"{len(L):,} kept -> {E.IMPROVED_LIBRARY}\n", L.groupby("strategy").size().to_dict(), "picks:", L.pick.dropna().tolist())


def show():
    for n, s in E.IMPROVED.items():
        r, f = measure((int(n[3]), dumps(s), n)), FIRST[int(n[3])]
        print(f"{n}: {r['trades_12m']} trades, net {r['net_12m']:+,.0f} (first table {f[0]:+,}), win {r['win_12m']:.0%} ({f[1]:.0%}), max DD {r['max_dd_12m']:,.0f} "
              f"({f[2]:,}), PF {r['pf_12m']}, higher costs {r['net_12m_higher_costs']:+,.0f} | NQ 2018-21 {r['net_2018_21_nq']:+,.0f}, 2022-25 "
              f"{r['net_2022_25_nq']:+,.0f}\n    {r['rules']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--search", nargs="*", type=int)
    ap.add_argument("--library", action="store_true")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args(argv)
    if a.search is not None:
        search(a.search or list(GOAL))
    if a.library:
        library()
    if a.table:
        show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
