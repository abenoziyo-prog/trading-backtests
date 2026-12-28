"""Test of the VWAP retest rules (quant.live.vwap_retest) on NQ.

    python scripts/algo_vwap.py --bars FILE [FILE ...] --volume-from NQ_FILE [NQ_FILE ...] [--start 2024-01-01] [--market NQ]

--bars: 1-minute parquet files (bar START, any timezone, columns open/high/low/close). Each later file is only used after
the last bar of the ones before it, so two feeds at different price levels are never mixed inside a day. Volume is estimated from the minute of the day and the bar's range, fitted on the real futures files given in
--volume-from (scripts/algo_sizing_trades.fit_volume), and the real volume is used wherever those files have it.

Writes to reports/algo/vwap/: article.csv (the article's numbers and the coin-flip benchmark), grid.csv (every setting,
by period), holdout.csv (best
settings before the article's period, scored on it), walk_forward.csv (best setting of each family chosen on the past, scored on the next quarter),
b01942.csv (B01942|E07 on the same bars, split by the article's conditions).
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import algo_sizing_trades as T  # noqa: E402
from quant.live import algo_models as am  # noqa: E402
from quant.live import levels as lv  # noqa: E402
from quant.live import soft_lock as sl  # noqa: E402
from quant.live import vwap_retest as v  # noqa: E402

FORK = get_context("fork")          # the workers read the bars from this process; macOS would start them empty
ARTICLE = ("2025-12-26", "2026-12-24")
_D: list = []
_B: pd.DataFrame | None = None
_MK = v.NQ


def read(files: list[str]) -> pd.DataFrame:
    """1-minute bars indexed by bar END (New York)."""
    parts = []
    for f in files:
        x = pd.read_parquet(f)
        x.columns = [str(c).lower() for c in x.columns]
        if "volume" not in x:
            x["volume"] = np.nan
        x = x[["open", "high", "low", "close", "volume"]]
        x.index = pd.DatetimeIndex(x.index)
        x.index = x.index.tz_localize(v.NY) if x.index.tz is None else x.index.tz_convert(v.NY)
        if parts:                                         # start on the first whole day after the earlier file
            x = x[x.index >= max(q.index.max() for q in parts).normalize() + pd.Timedelta(days=1)]
        parts.append(x)
    b = pd.concat(parts)
    b = b[~b.index.duplicated(keep="first")].sort_index()
    b.index = b.index + pd.Timedelta(minutes=1)
    return b


def with_volume(b: pd.DataFrame, real: pd.DataFrame) -> pd.DataFrame:
    fit = T.fit_volume(real.dropna(subset=["volume"]))
    print(f"volume model: beta {fit['beta']:.2f}, explains {fit['r2']:.0%} around the time-of-day average")
    est = pd.Series(T.proxy_volume(b, fit), index=b.index)
    # a session uses real volume only when all of it is real: mixing the two would tilt that day's VWAP
    day = b.index.strftime("%Y-%m-%d")
    hm = b.index.hour * 60 + b.index.minute
    cash = (hm > 570) & (hm <= 960)
    ok = pd.Series((b.volume > 0).to_numpy()[cash], index=day[cash]).groupby(level=0).agg(["mean", "size"])
    real_days = set(ok.index[(ok["mean"] > 0.98) & (ok["size"] >= 200)])
    print(f"{len(real_days)} sessions with real volume")
    return b.assign(volume=np.where(np.isin(day, list(real_days)), b.volume.fillna(0), est))


def _grid(r: v.Rule):
    pnl, n, w = np.zeros(len(_D)), np.zeros(len(_D), int), 0
    for i, d in enumerate(_D):
        for _, _, usd in v.run_day(d, r, _MK):
            pnl[i] += usd
            n[i] += 1
            w += usd > 0
    return pnl, n, w


def dd(x: np.ndarray) -> float:
    e = np.r_[0.0, np.cumsum(x)]
    return float((e - np.maximum.accumulate(e)).min())


def tstat(x: np.ndarray) -> float:
    s = x.std(ddof=1) if len(x) > 1 else 0
    return float(x.mean() / s * np.sqrt(len(x))) if s > 0 else 0.0


def walk_forward(P: np.ndarray, C: np.ndarray, fam: np.ndarray, q: np.ndarray, first: int = 4, min_trades: int = 40):
    """For each quarter after the first `first`, the setting with the best t-statistic on ALL earlier days."""
    rows, pnl = [], {}
    quarters = sorted(set(q))
    for f in [*dict.fromkeys(fam), "any family"]:
        idx = np.flatnonzero(fam == f) if f != "any family" else np.arange(len(fam))
        pnl[f] = np.zeros(P.shape[1])
        for k in quarters[first:]:
            tr, te = q < k, q == k
            x = P[idx][:, tr]
            t = x.mean(1) / np.maximum(x.std(1, ddof=1), 1e-9) * np.sqrt(tr.sum())
            t[C[idx][:, tr].sum(1) < min_trades] = -99
            j = idx[int(np.argmax(t))]
            pnl[f][te] = P[j, te]
            rows.append(dict(family=f, quarter=k, setting=int(j), t_before=t.max(), net=P[j, te].sum(), trades=int(C[j, te].sum())))
    return pd.DataFrame(rows), pnl


def _b1942(day: str):
    t = pd.Timestamp(day, tz=v.NY)
    b = _B.loc[t - pd.Timedelta(days=6):t + pd.Timedelta(hours=16)]
    m = sl.load()["B01942|E07"]["model"]
    _, tr = am.sweep(b, day, greeks=lv.frame(b, day, None), models=[m], ids=["B01942|E07"])
    return tr.assign(day=day) if len(tr) else None


def b01942(days: list[str], pool_n: int, mk: v.Market) -> pd.DataFrame:
    """B01942|E07's trades on these bars, re-priced for the market, with the article's conditions at each entry."""
    with FORK.Pool(pool_n) as p:
        out = [x for x in p.map(_b1942, days, chunksize=8) if x is not None]
    t = pd.concat(out, ignore_index=True)
    t["usd"] = t.pts * mk.point - 2 * mk.commission
    D = {d.day: d for d in _D}
    et = pd.to_datetime(t.entry_t)
    i = (et.dt.hour * 60 + et.dt.minute - 571).to_numpy()            # the entry bar; what is known is bar i - 1
    s = np.where(t.side == "long", 1, -1)
    d = [D[x] for x in t.day]
    t["when"] = np.select([i <= v.TEN, [a.hit < k for a, k in zip(d, i)]], ["before 10:00", "after the first retest"], "before the first retest")
    t["with_10_side"] = [k > v.TEN and a.side == x for a, k, x in zip(d, i, s)]
    t["dist_sd"] = [abs(a.c[k - 1] - a.vw[k - 1]) / max(a.sd[k - 1], 1e-9) if k > 0 else 0 for a, k in zip(d, i)]
    return t


def main(argv=None) -> int:
    global _D, _B, _MK
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bars", nargs="+", required=True)
    ap.add_argument("--volume-from", nargs="+", required=True)
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--market", choices=["NQ", "ES"], default="NQ")
    ap.add_argument("--out", default="reports/algo/vwap")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args(argv)
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 230, "display.max_rows", 200, "display.max_colwidth", 130)
    _MK = getattr(v, a.market)
    _B = with_volume(read(a.bars), read(a.volume_from))
    _B = _B[_B.index >= pd.Timestamp(a.start, tz=v.NY) - pd.Timedelta(days=10)]
    _D = [d for d in v.make_days(_B) if d.day >= a.start]
    day = np.array([d.day for d in _D])
    print(f"{a.market}: {len(_D)} full sessions {day[0]} to {day[-1]}; per year {pd.Series(day).str[:4].value_counts().sort_index().to_dict()}")

    art = (day >= ARTICLE[0]) & (day <= ARTICLE[1])
    A, B = [d for d, k in zip(_D, art) if k], [d for d, k in zip(_D, art) if not k]
    sa, sb = v.stats(A), v.stats(B)
    x = pd.DataFrame([dict(item=k, article_period=sa[k][0], n=sa[k][1], other_period=sb[k][0], n_other=sb[k][1]) for k in sa])
    x.loc[len(x)] = ["coin flip after 10:00", v.coin_flip_rate(A, 20), len(A), v.coin_flip_rate(B[-250:], 20), len(B[-250:])]
    x.to_csv(out / "article.csv", index=False)
    print(x.round(3).to_string(index=False))
    # how far price runs away first, in multiples of the 10:00 distance
    away = []
    for d in _D:
        if d.hit < v.N and d.hit > v.TEN + 1:
            seg = slice(v.TEN + 1, d.hit)
            far = (d.h[seg].max() - d.c[v.TEN]) if d.side > 0 else (d.c[v.TEN] - d.l[seg].min())
            away.append((far / max(abs(d.c[v.TEN] - d.vw[v.TEN]), .25), abs(d.vw[d.hit] - d.c[v.TEN]) / max(abs(d.c[v.TEN] - d.vw[v.TEN]), .25)))
    aw = np.array(away)
    print(f"on days it came back: ran away first by a median {np.median(aw[:, 0]):.2f}x the 10:00 distance "
          f"(over 1x on {np.mean(aw[:, 0] > 1):.0%}); VWAP was then a median {np.median(aw[:, 1]):.2f}x that distance away")

    G = v.grid()
    with FORK.Pool(a.procs) as p:
        res = p.map(_grid, G, chunksize=16)
    P, C = np.stack([r[0] for r in res]), np.stack([r[1] for r in res])
    wins = np.array([r[2] for r in res])
    fam, yr = np.array([r.family for r in G]), pd.Series(day).str[:4].to_numpy()
    g = pd.DataFrame([dict(setting=j, family=r.family, rules=r.words(), trades=C[j].sum(), win=wins[j] / max(C[j].sum(), 1), net=P[j].sum(),
                           per_trade=P[j].sum() / max(C[j].sum(), 1), t=tstat(P[j]), max_dd=dd(P[j]),
                           **{f"net_{y}": P[j][yr == y].sum() for y in sorted(set(yr))}) for j, r in enumerate(G)])
    g.round(3).to_csv(out / "grid.csv", index=False)
    pd.to_pickle((day, P, C, [asdict(r) for r in G]), out / "grid.pkl")
    yc = [c for c in g if c.startswith("net_")]
    s = g.groupby("family", sort=False)
    print(pd.DataFrame(dict(settings=s.size(), profitable=s.net.apply(lambda q: (q > 0).mean()), median_net=s.net.median(), best=s.net.max(), best_t=s.t.max(),
                            up_every_year=g.assign(k=(g[yc] > 0).all(axis=1)).groupby("family", sort=False).k.sum())).round(2).to_string())
    print(g[g.trades >= 40].sort_values("t", ascending=False).groupby("family", sort=False).head(5).round(2).to_string(index=False))
    # luck: flip the sign of whole days at random around each setting's own mean (the overlap between settings is kept)
    rng = np.random.default_rng(0)
    use = C.sum(1) >= 40
    Z = P[use] - P[use].mean(1, keepdims=True)
    sd = np.maximum(Z.std(1, ddof=1), 1e-9)
    null = [((Z * rng.choice((-1, 1), Z.shape[1])).mean(1) / sd * np.sqrt(Z.shape[1])).max() for _ in range(300)]
    best = g[use].t.max()
    print(f"luck check: best t {best:.2f}; with no edge the best of these {use.sum()} settings reaches a median {np.median(null):.2f}, "
          f"95th pct {np.quantile(null, .95):.2f}; p = {np.mean(np.array(null) >= best):.2f}")

    # chosen on everything before the article's period, scored on it
    pre, rows = day < ARTICLE[0], []
    for f in dict.fromkeys(fam):
        idx = np.flatnonzero((fam == f) & (C[:, pre].sum(1) >= 40))
        tp = np.array([tstat(P[j][pre]) for j in idx])
        for rank, j in enumerate(idx[np.argsort(-tp)[:3]], 1):
            rows.append(dict(family=f, rank=rank, rules=G[j].words(), trades_before=C[j][pre].sum(), net_before=P[j][pre].sum(), t_before=tstat(P[j][pre]),
                             trades_after=C[j][art].sum(), net_after=P[j][art].sum(), t_after=tstat(P[j][art]), dd_after=dd(P[j][art])))
        aft = np.array([tstat(P[j][art]) for j in idx])
        print(f"{f}: rank correlation of settings before vs in the article's period {pd.Series(tp).rank().corr(pd.Series(aft).rank()):.2f}")
    ho = pd.DataFrame(rows)
    ho.round(2).to_csv(out / "holdout.csv", index=False)
    print(ho.round(2).to_string(index=False))

    q = pd.PeriodIndex(day, freq="Q").astype(str).to_numpy()
    wf, wp = walk_forward(P, C, fam, q)
    wf["rules"] = [G[j].words() for j in wf.setting]
    wf.to_csv(out / "walk_forward.csv", index=False)
    live = q >= sorted(set(q))[4]
    print("walk-forward from", day[live][0])
    print(pd.DataFrame([dict(family=f, days=live.sum(), net=x[live].sum(), t=tstat(x[live]), max_dd=dd(x[live]), quarters_up=int((wf[wf.family == f].net > 0).sum()),
                             quarters=int((wf.family == f).sum())) for f, x in wp.items()]).round(2).to_string(index=False))

    t = b01942([d.day for d in _D], a.procs, _MK)
    t.to_csv(out / "b01942.csv", index=False)
    yt = t.day.str[:4]
    def line(name, m):
        k = t[m]
        dly = k.groupby("day").usd.sum().reindex(day).fillna(0).to_numpy()
        return dict(filter=name, trades=len(k), net=k.usd.sum(), per_trade=k.usd.mean(), t=tstat(dly), max_dd=dd(dly),
                    **{f"net_{y}": k.usd[yt[m] == y].sum() for y in sorted(set(yr))})
    rows = [line("plain", np.ones(len(t), bool))] + [line(n, t.when == n) for n in ("before 10:00", "before the first retest", "after the first retest")]
    rows += [line("after 10:00, with the 10:00 side", t.with_10_side), line("after 10:00, against the 10:00 side", (t.when != "before 10:00") & ~t.with_10_side),
             line("entered within 1 SD of VWAP", t.dist_sd < 1), line("entered 1 SD or more from VWAP", t.dist_sd >= 1)]
    bt = pd.DataFrame(rows)
    bt.round(2).to_csv(out / "b01942_filters.csv", index=False)
    print("B01942|E07 on", a.market)
    print(bt.round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
