"""All VWAP models on the last 18 months only, broken down by the last 6, 12 and 18 months.

    python scripts/algo_vwap_recent.py --bars FILE [FILE ...] --volume-from FILE [...] [--volume-series FILE] [--end 2026-12-23] [--out DIR]

Covers both searches: scripts/algo_vwap.py (3,312 retest settings) and scripts/algo_vwap_models.py (52,596 settings), plus
the eight models picked there and B01942|E07. Two rankings: the best over all 18 months (in-sample, so flattering), and
the honest one, where settings are picked on the first 12 months and only then scored on the last 6.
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
import algo_vwap_models as S  # noqa: E402
from quant.live import vwap_models as m  # noqa: E402
from quant.live import vwap_retest as v  # noqa: E402

R = m.Spec
EARLIER = [("band trend, 1 SD (leader)", R("ride", level=1., ema="5m", vol="falling", stop=2., target="r2"), "both"),
           ("pullback to 1 SD band", R("pullback", level=1., trigger="ema9", size=.35, ema="1m", vol="rising", stop=1., target="r2"), "both"),
           ("band trend, 1.5 SD", R("ride", level=1.5, ema="1m", vol="rising", stop=1., target="r2"), "both"),
           ("band trend, rising volume", R("ride", level=1., ema="5m", vol="rising", stop=1., target="r2"), "both"),
           ("pullback, short, morning", R("pullback", level=1., trigger="ema9", size=.35, ema="5m", vol="rising", slope="with", stop=1., target="r2", window="09:45-11:30"), "short"),
           ("pullback, morning", R("pullback", level=1., trigger="ema9", size=.1, ema="1m", vol="rising", slope="with", stop=1., target="r3", window="09:45-11:30"), "both"),
           ("tight range break", R("squeeze", size=1., look=30, vol="rising", stop=1., target="close"), "both"),
           ("VWAP reclaim", R("reclaim", size=60, stop=.25, target="trail", window="09:45-11:30"), "both")]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bars", nargs="+", required=True)
    ap.add_argument("--volume-from", nargs="+", required=True)
    ap.add_argument("--volume-series")
    ap.add_argument("--end", default="2026-12-23")
    ap.add_argument("--min-trades", type=int, default=60)
    ap.add_argument("--out", default="reports/algo/vwap_recent")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args(argv)
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200, "display.max_colwidth", 200)
    end = pd.Timestamp(a.end)
    cut = {k: str((end - pd.DateOffset(months=k) + pd.Timedelta(days=1)).date()) for k in (6, 12, 18)}
    b = A.with_volume(A.read(a.bars), A.read(a.volume_from))
    if a.volume_series:
        s = A.read([a.volume_series]).volume.reindex(b.index)
        good = (s > 0).groupby(b.index.normalize()).transform("sum") >= 380
        b["volume"] = np.where(good, s.fillna(0), b.volume)
        print(f"real volume series used on {b.index.normalize()[good].nunique()} sessions")
    b = b[(b.index >= pd.Timestamp(cut[18], tz=v.NY) - pd.Timedelta(days=45)) & (b.index < end.tz_localize(v.NY) + pd.Timedelta(days=1))]
    S._BARS = B = m.Bars(b, cut[18])
    S._MK = v.NQ
    day = B.day
    A._D, A._B, A._MK = [d for d in v.make_days(b) if d.day in set(day)], b, v.NQ
    assert [d.day for d in A._D] == list(day)
    W = {"6m": day >= cut[6], "12m": day >= cut[12], "18m": day >= cut[18]}
    blocks = {"months 1-6": (day < cut[12]), "months 7-12": (day >= cut[12]) & (day < cut[6]), "months 13-18": day >= cut[6]}
    print("sessions:", {k: int(q.sum()) for k, q in W.items()}, "from", {k: str(day[q][0]) for k, q in W.items()}, "to", day[-1])

    def line(name, x, n, extra=None):
        d = dict(model=name)
        for k, q in W.items():
            d |= {f"trades_{k}": int(n[q].sum()), f"net_{k}": round(float(x[q].sum())), f"t_{k}": round(A.tstat(x[q]), 2), f"dd_{k}": round(A.dd(x[q]))}
        return d | {k: round(float(x[q].sum())) for k, q in blocks.items()} | (extra or {})

    rows = []
    for name, r, side in EARLIER:
        L, Q = S._one(r)
        y = {"long": L, "short": Q, "both": L + Q}[side]
        rows.append(line(name, y[0], y[1]))
    t = A.b01942([str(d) for d in day], a.procs, v.NQ)
    g = t.groupby("day").usd
    rows.append(line("B01942|E07", g.sum().reindex(day).fillna(0).to_numpy(), g.size().reindex(day).fillna(0).to_numpy()))
    e = pd.DataFrame(rows)
    e.to_csv(out / "earlier_models.csv", index=False)
    print("\nearlier models"); print(e.to_string(index=False))

    G, H = m.grid(), v.grid()
    n = len(G)
    P = np.zeros((3 * n + len(H), len(day)), np.float32)
    C, wn = np.zeros(P.shape, np.int8), np.zeros(len(P))
    with S.FORK.Pool(a.procs) as p:
        for j, (L, Q) in enumerate(p.imap(S._one, G, chunksize=32)):
            for k, x in enumerate((L, Q, L + Q)):
                P[k * n + j], C[k * n + j], wn[k * n + j] = x[0], x[1], x[2].sum()
        for j, (x, c, w) in enumerate(p.imap(A._grid, H, chunksize=16), 3 * n):
            P[j], C[j], wn[j] = x, c, w
    fam = np.array([r.family for r in G] * 3 + ["first study: " + r.family for r in H])
    side = np.r_[np.repeat(S.SIDES, n), np.full(len(H), "")]
    words = lambda j: m.words(G[j % n], side[j]) if j < 3 * n else H[j - 3 * n].words()
    # the first study's bands are one tuple field, so its neighbours are compared through the same helper only for G
    def neighbours(t):
        t = np.nan_to_num(t)
        return np.r_[np.concatenate([m.neighbour_mean(G, t[k * n:(k + 1) * n]) for k in range(3)]), np.full(len(H), np.nan)]

    enough = C.sum(1) >= a.min_trades
    net = {k: P[:, q].sum(1) for k, q in {**W, **blocks}.items()}
    f = pd.DataFrame([dict(family=k, settings=int(q.sum()), **{f"up_{w}": (net[w][q] > 0).mean() for w in W}, **{f"median_{w}": np.median(net[w][q]) for w in W},
                           up_all_blocks=np.mean(np.all([net[w][q] > 0 for w in blocks], axis=0))) for k in dict.fromkeys(fam) for q in [(fam == k) & enough]])
    f.round(3).to_csv(out / "families.csv", index=False)
    print(f"\nfamilies: share of settings with a profit (at least {a.min_trades} trades)"); print(f.round(2).to_string(index=False))

    ts = S.tstats(P)
    ts[~enough] = np.nan
    nb = neighbours(ts)
    rng = np.random.default_rng(0)
    Z = P[enough] - P[enough].mean(1, keepdims=True)
    Z /= np.maximum(Z.std(1, ddof=1, keepdims=True), 1e-9)
    null = np.array([(Z @ rng.choice((-1, 1), len(day)).astype(np.float32)).max() / np.sqrt(len(day)) for _ in range(300)])
    print(f"\nluck check on 18 months: best t {np.nanmax(ts):.2f}; with no edge the best of {enough.sum():,} settings reaches a median {np.median(null):.2f}, 95th pct {np.quantile(null, .95):.2f}; p = {np.mean(null >= np.nanmax(ts)):.3f}")
    def table(js, title, name):
        d = pd.DataFrame([line(words(j), P[j], C[j], dict(win=round(wn[j] / max(C[j].sum(), 1), 2), neighbours_t=round(float(nb[j]), 2))) for j in js])
        d.to_csv(out / name, index=False)
        print("\n" + title); print(d.drop(columns=[c for c in d if c.startswith("dd_") and c != "dd_18m"]).to_string(index=False))
    order = np.argsort(-np.nan_to_num(ts, nan=-9))
    table(S.pick(order[:3000], P, fam, 10, .5), "best t over 18 months (in-sample)", "best_18m.csv")
    solid = np.where(np.isnan(ts) | np.isnan(nb), -9, np.minimum(ts, 2 * nb))
    solid[~np.all([net[w] > 0 for w in blocks], axis=0)] = -9
    table(S.pick(np.argsort(-solid)[:3000], P, fam, 10, .5, 3), "best with good neighbours and up in every 6-month block (in-sample)", "best_18m_neighbours.csv")

    past, last = day < cut[6], day >= cut[6]
    t1 = S.tstats(P[:, past])
    t1[C[:, past].sum(1) < a.min_trades * 2 // 3] = np.nan
    n1 = neighbours(t1)
    s1 = np.where(np.isnan(t1) | np.isnan(n1), -9, np.minimum(t1, 2 * n1))
    js = S.pick(np.argsort(-s1)[:3000], P[:, past], fam, 10, .5, 3)
    table(js, "picked on the first 12 months, last 6 months untouched", "picked_12m.csv")
    x = P[js].mean(0)
    print(f"equal mix of those: first 12 months {x[past].sum():,.0f}, last 6 months {x[last].sum():,.0f} (t {A.tstat(x[last]):.2f}); {np.sum(P[js][:, last].sum(1) > 0)} of {len(js)} up; "
          f"all settings up in the last 6 months: {(net['6m'][enough] > 0).mean():.0%}")
    top = np.argsort(-s1)[:300]
    print(f"top 300 of the first 12 months: {np.mean(P[top][:, last].sum(1) > 0):.0%} up in the last 6; rank correlation of all settings "
          f"{pd.Series(t1).rank().corr(pd.Series(np.where(enough, S.tstats(P[:, last]), np.nan)).rank()):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
