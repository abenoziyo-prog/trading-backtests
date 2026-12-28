"""Search the VWAP / band / EMA / volume models (quant.live.vwap_models) on NQ.

    python scripts/algo_vwap_models.py --bars FILE [FILE ...] --volume-from NQ_FILE [--start 2018-01-01] [--market NQ]
                                       [--volume-series FILE] [--b01942 b01942.csv] [--out DIR]

The history is split once: settings are searched on --start..2023, confirmed on 2024-2025, and only the frozen picks are
scored on 2026. A pick must also have good neighbours (settings that differ in one parameter), so a lone lucky cell
does not win. --volume-series: real volume from another product on the same underlying (for example QQQ), used for VWAP
weights and the volume condition; without it volume is estimated as in scripts/algo_vwap.py.

Prints and writes to reports/algo/vwap_models/: families.csv, picks.csv (the frozen picks with all three periods),
survivors.csv, daily.csv (daily net $ of the picks and the equal-weight mix), walk_forward.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import algo_vwap as A  # noqa: E402
from quant.live import vwap_models as m  # noqa: E402
from quant.live import vwap_retest as v  # noqa: E402

FORK = get_context("fork")
SIDES = ("long", "short", "both")
_BARS: m.Bars | None = None
_MK = v.NQ


def _one(r: m.Spec):
    return [np.stack(m.run_side(w, r, _MK)).astype(np.float32) for w in (_BARS.long, _BARS.short)]


def tstats(P: np.ndarray) -> np.ndarray:
    return P.mean(1) / np.maximum(P.std(1, ddof=1), 1e-9) * np.sqrt(P.shape[1])


def score(G, P, C, n_side: int, min_trades: int):
    """Own t and neighbours' mean t (per side block); settings with too few trades get no score."""
    t = tstats(P)
    t[C.sum(1) < min_trades] = np.nan
    nb = np.concatenate([m.neighbour_mean(G, np.nan_to_num(t[k * n_side:(k + 1) * n_side])) for k in range(3)])
    return t, nb


def pick(order, P, fam, k: int, corr: float, per_family: int = 99) -> list[int]:
    """Best first, skipping settings whose daily results move with one already taken."""
    out, used = [], {}
    for j in order:
        if used.get(fam[j], 0) >= per_family:
            continue
        if all(np.corrcoef(P[j], P[q])[0, 1] < corr for q in out):
            out.append(int(j))
            used[fam[j]] = used.get(fam[j], 0) + 1
            if len(out) == k:
                break
    return out


def main(argv=None) -> int:
    global _BARS, _MK
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bars", nargs="+", required=True)
    ap.add_argument("--volume-from", nargs="+", required=True)
    ap.add_argument("--volume-series")
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--train-end", default="2023-12-31")
    ap.add_argument("--confirm-end", default="2025-12-31")
    ap.add_argument("--market", choices=["NQ", "ES"], default="NQ")
    ap.add_argument("--b01942")
    ap.add_argument("--picks", type=int, default=8)
    ap.add_argument("--out", default="reports/algo/vwap_models")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--score-only", help="picks.csv of an earlier run: score those settings on these bars, no search")
    a = ap.parse_args(argv)
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200, "display.max_colwidth", 230)
    _MK = getattr(v, a.market)
    b = A.with_volume(A.read(a.bars), A.read(a.volume_from))
    if a.volume_series:
        s = A.read([a.volume_series]).volume.reindex(b.index)
        day = b.index.normalize()
        good = (s > 0).groupby(day).transform("sum") >= 380      # whole sessions only
        b["volume"] = np.where(good, s.fillna(0), b.volume)
        print(f"real volume series used on {day[good].nunique()} sessions")
    b = b[b.index >= pd.Timestamp(a.start, tz=v.NY) - pd.Timedelta(days=45)]
    _BARS = m.Bars(b, a.start)
    day = _BARS.day
    year = pd.Series(day).str[:4].to_numpy()

    if a.score_only:
        p = pd.read_csv(a.score_only)
        rows = []
        for x in p.itertuples():
            r = m.Spec(**json.loads(x.spec))
            L, S = _one(r)
            y = {"long": L, "short": S, "both": L + S}[x.side]
            rows.append(dict(rules=x.rules, trades=int(y[1].sum()), net=y[0].sum(), t=tstats(y[:1])[0], **{f"net_{q}": y[0][year == q].sum() for q in sorted(set(year))}))
        z = pd.DataFrame(rows)
        z.round(2).to_csv(out / f"picks_on_{a.market}.csv", index=False)
        print(f"the picks on {a.market}, {day[0]} to {day[-1]}")
        print(z.round(2).to_string(index=False))
        return 0

    G = m.grid()
    n = len(G)
    # settings x days; long, short, both. Small types: this is 50,000 settings times years of days
    P = np.zeros((3 * n, len(day)), np.float32)
    C, Wn = np.zeros(P.shape, np.int8), np.zeros(P.shape, np.int8)
    with FORK.Pool(a.procs) as p:
        for j, (L, S) in enumerate(p.imap(_one, G, chunksize=32)):
            for k, x in enumerate((L, S, L + S)):
                P[k * n + j], C[k * n + j], Wn[k * n + j] = x
    fam = np.array([r.family for r in G] * 3)
    side = np.repeat(SIDES, n)
    tr, cf = day <= a.train_end, (day > a.train_end) & (day <= a.confirm_end)
    fi = day > a.confirm_end
    print(f"{a.market}: {len(day)} sessions {day[0]} to {day[-1]}: search {tr.sum()}, confirm {cf.sum()}, final {fi.sum()}; {3 * n:,} settings (long, short, both)")

    t1, nb1 = score(G, P[:, tr], C[:, tr], n, 100)
    ok = ~np.isnan(t1)
    # luck: whole days get random signs, the overlap between settings is kept
    rng = np.random.default_rng(0)
    Z = P[ok][:, tr]
    Z = (Z - Z.mean(1, keepdims=True)) / np.maximum(Z.std(1, ddof=1, keepdims=True), 1e-9)
    null = np.array([(Z @ rng.choice((-1, 1), Z.shape[1]).astype(np.float32)).max() / np.sqrt(Z.shape[1]) for _ in range(200)])
    best = np.nanmax(t1)
    print(f"search period: best t {best:.2f}; with no edge the best of {ok.sum():,} settings reaches a median {np.median(null):.2f}, 95th pct {np.quantile(null, .95):.2f}; p = {np.mean(null >= best):.3f}")

    t2 = tstats(P[:, cf])
    score1 = np.where(ok, np.minimum(t1, 2 * nb1), -9)             # a high t only counts with good neighbours
    cand = ok & (t1 >= 2) & (nb1 >= 1)
    surv = cand & (t2 >= 1)
    rows = []
    for f in dict.fromkeys(fam):
        for s in SIDES:
            q = (fam == f) & (side == s) & ok
            c, u = q & cand, q & surv
            rows.append(dict(family=f, side=s, settings=q.sum(), profitable_search=(P[q][:, tr].sum(1) > 0).mean(), profitable_confirm=(P[q][:, cf].sum(1) > 0).mean(),
                             best_t=t1[q].max() if q.any() else np.nan, candidates=c.sum(),
                             candidates_up_in_confirm=(P[c][:, cf].sum(1) > 0).mean() if c.any() else np.nan, survivors=u.sum()))
    fm = pd.DataFrame(rows)
    fm.round(3).to_csv(out / "families.csv", index=False)
    print(fm.round(2).to_string(index=False))

    # frozen here: nothing below feeds back into the choice
    order = np.flatnonzero(surv)
    order = order[np.argsort(-(score1[order] + t2[order]))]
    keep = pick(order, P[:, tr | cf], fam, a.picks, 0.5, per_family=3)
    if not keep:
        print("no setting passed the search and the confirmation")
        return 0
    def full(j):
        g = G[j % n]
        d = dict(rules=m.words(g, side[j]), side=side[j], family=fam[j], trades=int(C[j].sum()), win=Wn[j].sum() / max(C[j].sum(), 1), per_trade=P[j].sum() / max(C[j].sum(), 1))
        for name, q in (("search", tr), ("confirm", cf), ("final", fi)):
            d |= {f"net_{name}": P[j][q].sum(), f"t_{name}": float(tstats(P[j:j + 1][:, q])[0]) if q.sum() > 2 else np.nan}
        d |= dict(trades_final=int(C[j][fi].sum()), max_dd=A.dd(P[j]), neighbours_t=nb1[j], **{f"net_{y}": P[j][year == y].sum() for y in sorted(set(year))})
        return d | dict(spec=json.dumps(asdict(g)))
    pk = pd.DataFrame([full(j) for j in keep])
    pk.round(3).to_csv(out / "picks.csv", index=False)
    print("\nfrozen picks"); print(pk.drop(columns=["spec", "side", "family"]).round(2).to_string(index=False))
    sv = pd.DataFrame([dict(rules=m.words(G[j % n], side[j]), t_search=t1[j], neighbours_t=nb1[j], t_confirm=t2[j], net_final=P[j][fi].sum(), trades_final=int(C[j][fi].sum())) for j in order])
    sv.round(3).to_csv(out / "survivors.csv", index=False)
    if fi.any():
        print(f"\n{len(order)} survivors: {np.mean(sv.net_final > 0):.0%} up in the final period, median {sv.net_final.median():,.0f}; "
              f"all settings: {(P[ok][:, fi].sum(1) > 0).mean():.0%} up, median {np.median(P[ok][:, fi].sum(1)):,.0f}")

    D = pd.DataFrame(P[keep].T, index=day, columns=[f"P{i + 1}" for i in range(len(keep))])
    D["mix"] = D.mean(axis=1)
    if a.b01942:
        q = pd.read_csv(a.b01942)
        D["B01942"] = q.groupby("day").usd.sum().reindex(day).fillna(0)
    D.round(2).to_csv(out / "daily.csv")
    def line(name, x):
        d = dict(what=name)
        for nm, q in (("search", tr), ("confirm", cf), ("final", fi), ("all", tr | cf | fi)):
            y = x[q]
            d |= {f"net_{nm}": y.sum(), f"t_{nm}": A.tstat(y), f"dd_{nm}": A.dd(y)}
        return d
    print("\nequal-weight mix (one contract split across the picks), and B01942|E07")
    print(pd.DataFrame([line(c, D[c].to_numpy(float)) for c in D if c in ("mix", "B01942")]).round(2).to_string(index=False))
    print("correlation of daily results"); print(D.corr().round(2).to_string())
    top = np.sort(D.mix.to_numpy())[::-1]
    print("mix without its best 5 / 10 / 20 days:", *(f"{D.mix.sum() - top[:k].sum():,.0f}" for k in (5, 10, 20)))

    # the same procedure repeated each year on the past only
    rows, wf = [], []
    ys = sorted(set(year))
    for y in ys[2:]:
        past, now = year < y, year == y
        t, nb = score(G, P[:, past], C[:, past], n, 80)
        s = np.where(np.isnan(t), -9, np.minimum(t, 2 * nb))
        ks = pick(np.argsort(-s)[:3000], P[:, past], fam, a.picks, 0.5, per_family=3)
        z = P[ks][:, now].mean(0)
        wf.append(z)
        rows.append(dict(year=y, net=z.sum(), t=A.tstat(z), max_dd=A.dd(z), picks_up=int((P[ks][:, now].sum(1) > 0).sum()), picks=len(ks), trades=int(C[ks][:, now].sum())))
    if not wf:
        return 0
    w = np.concatenate(wf)
    rows.append(dict(year="all", net=w.sum(), t=A.tstat(w), max_dd=A.dd(w)))
    wd = pd.DataFrame(rows)
    wd.round(2).to_csv(out / "walk_forward.csv", index=False)
    print("\nwalk-forward: each year trades the mix chosen on the years before it"); print(wd.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
