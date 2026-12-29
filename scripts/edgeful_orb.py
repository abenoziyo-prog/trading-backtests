"""The seven Edgeful ORB / IB templates on ES and NQ: as printed, a full settings sweep, and the library of profitable settings.

    python scripts/edgeful_orb.py --download            # Dukascopy 1-min S&P 500 + Nasdaq 100 CFD bars (24h proxy for ES/NQ)
    python scripts/edgeful_orb.py --replicate           # the seven pages as printed 
    python scripts/edgeful_orb.py --check DIR           # proxy vs real futures bars (DIR/ES_1min.parquet, DIR/NQ_1min.parquet)
    python scripts/edgeful_orb.py --sweep               # ~5.8M settings, needs numba; writes reports/edgeful_orb/sweep_*.parquet
    python scripts/edgeful_orb.py --library             # builds envs/edgeful-orb-library/library.csv.gz from the sweep

Window: the last 12 months (2025-12-28 .. 2026-12-24). First 6 months (to 2026-06-26) vs last 6 is the walk-forward split.
Costs as on the Edgeful pages: 1 tick slippage on market and stop fills, $1 per contract per side. See src/quant/live/edgeful_orb.py for the rules.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quant.live import edgeful_orb as E  # noqa: E402

DATA = ROOT / "data" / "free" / "dukascopy"
OUT = ROOT / "reports" / "edgeful_orb"
START, END = "2025-12-28", "2026-12-24"
TRAIN_END = pd.Timestamp("2026-06-26").date()
PAGE = (pd.Timestamp("2026-06-17").date(), pd.Timestamp("2026-12-17").date())
PAPER = {  # what the Edgeful pages report for Jun 17 - Dec 17 2026: trades, win rate, net, profit factor, max drawdown
    "EDG1-NQ-ASIA-ORB15": (68, .735, 6734, 2.70, -879), "EDG2-NQ-ASIA-ORB15-2T": (51, .725, 8916, 2.43, -1758),
    "EDG3-ES-LONDON-IB15": (69, .725, 10162, 2.72, -962), "EDG4-NQ-LONDON-ORB15": (81, .716, 14858, 2.58, -2853),
    "EDG5-ES-NY-ORB10": (79, .696, 14217, 2.37, -2340), "EDG6-ES-NY-IB60": (39, .692, 17232, 2.54, -1933),
    "EDG7-ES-ASIA-ORB10": (76, .684, 4173, 2.99, -427)}


# ----------------------------------------------------------------------------------------------------------- data
def download(start="2025-12-20", end=END, workers=8):
    from quant.iv_range import fetch_dukascopy_day
    DATA.mkdir(parents=True, exist_ok=True)

    def one(args):
        inst, day = args
        f = DATA / f"{inst}_{day:%Y%m%d}.parquet"
        if f.exists():
            return
        try:
            df = fetch_dukascopy_day(day, inst)     # Sundays too: the Asia session opens on Sunday evening
        except RuntimeError as e:
            print("  skipped", e)
            return
        df.to_parquet(f)

    jobs = [(m["inst"], d) for m in E.MARKETS.values() for d in pd.date_range(start, end)]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))


def bars(market: str) -> pd.DataFrame:
    fs = sorted(DATA.glob(E.MARKETS[market]["inst"] + "_*.parquet"))
    b = pd.concat([pd.read_parquet(f) for f in fs]).sort_index()
    b = b[~b.index.duplicated()]
    b.index = b.index.tz_convert(E.NY)
    return b[["open", "high", "low", "close"]]


# ------------------------------------------------------------------------------------------------------ replicate
def replicate():
    OUT.mkdir(parents=True, exist_ok=True)
    B = {m: bars(m) for m in E.MARKETS}
    rows = []
    for k, s in E.TEMPLATES.items():
        tr = E.run(B[s.market], s, START, END)
        pg, before = tr[(tr.day >= PAGE[0]) & (tr.day <= PAGE[1])], tr[tr.day < PAGE[0]]
        rows.append({"template": k, **dict(zip(("edgeful_trades", "edgeful_win", "edgeful_net", "edgeful_pf", "edgeful_max_dd"), PAPER[k])),
                     **{f"page_{a}": v for a, v in E.stats(pg).items()}, **{f"before_{a}": v for a, v in E.stats(before).items()},
                     **{f"12m_{a}": v for a, v in E.stats(tr).items()}})
        tr.to_csv(OUT / f"trades_{k}.csv", index=False)
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "as_printed.csv", index=False)
    print(a.T.to_string())


def check(folder: Path):
    B = {m: bars(m) for m in E.MARKETS}
    for m in E.MARKETS:
        f = folder / f"{m}_1min.parquet"
        if not f.exists():
            continue
        real = pd.read_parquet(f)[["open", "high", "low", "close"]]
        real.index = real.index.tz_convert(E.NY)
        a, z = real.index[0] + pd.Timedelta(days=1), real.index[-1] - pd.Timedelta(days=1)
        for k, s in E.TEMPLATES.items():
            if s.market != m:
                continue
            tr, tp = E.run(real, s, a, z), E.run(B[m], s, a, z)
            j = tr.set_index("day").join(tp.set_index("day"), lsuffix="_real", rsuffix="_proxy", how="outer")
            print(k, f"real {len(tr)} trades ${tr.usd.sum():,.0f} | proxy {len(tp)} trades ${tp.usd.sum():,.0f} | "
                     f"same day+side {(j.side_real == j.side_proxy).sum()}")


# ---------------------------------------------------------------------------------------------------------- sweep
TP = [.1, .15, .2, .25, .3, .4, .5, .625, .75, 1, 1.25, 1.5, 2]
SL = [.1, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2]
BE = [(-1, 0), (.3, 0), (.5, 0), (.75, 0), (.5, .25), (.75, .25), (.75, .5), (.9, .5)]     # shares of the distance to target 1
ORB_EXITS = np.array([(tp, sl, tr, of) for tp in TP for sl in SL for tr, of in BE], float)
IB_EXITS = np.array([(t1, t2, sl, tr, of) for t1 in (.15, .25, .35, .5) for t2 in (.5, .7, .95, 1.25, 1.5) for sl in (.7, .85, 1, 1.5)
                     for tr, of in ((-1, 0), (.5, 0), (.75, 0), (1, 0), (.75, .5)) if t2 > t1], float)
ORB_ENTRY = [dict(or_min=m, tf=f) for m in (5, 10, 15, 30, 60) for f in (1, 5, 15)]
IB_ENTRY = [dict(ib_min=m, tf=5, ext=e, cancel_at_tp1=c) for m in (15, 30, 60) for e in (0, .1, .2, .3, .4, .5) for c in (False, True)]
IB_CUTS = [60, 120, None]                  # minutes after the balance
CAPS = dict(orb=[None, .25, .5, .75, 1.0], ib=[None, .5, 1.0])      # skip ranges of this % of price or more


def sweep_one(b, market, sess, kind):
    mk = E.MARKETS[market]
    tick, pv = mk["tick"], mk["pv"]
    o, h, l, c = (b[k].values.astype(np.float64) for k in ("open", "high", "low", "close"))
    el = E.minutes(b, sess)
    ss = [s for s in E.sessions(b, sess) if pd.Timestamp(START).date() <= s[0] <= pd.Timestamp(END).date()]
    exits, cts = (ORB_EXITS, 1) if kind == "orb" else (IB_EXITS, 2)
    parts, keep = [], {}
    cal = {s[0]: i for i, s in enumerate(ss)}
    for ec in (ORB_ENTRY if kind == "orb" else IB_ENTRY):
        e = (E.orb_entries(b, ss, ec["or_min"], ec["tf"], tick, sess) if kind == "orb"
             else E.ib_breaks(b, ss, ec["ib_min"], ec["tf"], sess))
        if not len(e):
            continue
        n, R, mid, days = len(e), e.R.values.astype(float), e.mid.values, e.day.values
        pos, i1 = np.array([cal[d] for d in days]), e.i1.values.astype(np.int64)
        res = {}
        for side in (1, -1):
            st, sd = e[f"st{side}"].values.astype(np.int64), np.full(n, side, np.int64)
            if kind == "orb":
                pts = E.orb_grid(o, h, l, c, el, st, i1, sd, e[f"px{side}"].fillna(0).values, R, ec["tf"], tick, exits)
                when = np.where(st[:, None] >= 0, 0.0, 1e9)
            else:
                edge = (e.orh if side == 1 else e.orl).values.astype(float)
                pts, when = E.ib_grid(o, h, l, c, el, e[f"br{side}"].values.astype(np.int64), st, i1, sd, edge, R, ec["ext"],
                                      ec["cancel_at_tp1"], ec["tf"], tick, exits)
            res[side] = (pts * pv - 2 * E.COMMISSION * cts, when)
        trm = days <= TRAIN_END
        pgm = (days >= PAGE[0]) & (days <= PAGE[1])
        for cut in (IB_CUTS if kind == "ib" else [None]):
            lim = ec["ib_min"] + cut if cut is not None else 1e9
            for cap in CAPS[kind]:
                capm = np.ones(n, bool) if cap is None else (R / mid * 100 < cap)
                for mode in E.MODES:
                    sides = np.array([E.pick_side(mode, a, z) for a, z in zip(e.t1.values, e["t-1"].values)]) * capm
                    P, T = np.zeros((n, len(exits))), np.zeros((n, len(exits)), bool)
                    for side in (1, -1):
                        m = (sides == side)[:, None] & (res[side][1] < lim)
                        P += np.where(m, res[side][0], 0)
                        T |= m
                    nt = T.sum(0)
                    ok = np.flatnonzero(nt >= 10)
                    if not len(ok):
                        continue
                    net, gain, npg = P.sum(0), np.where(P > 0, P, 0).sum(0), T[pgm].sum(0)
                    loss = gain - net
                    eq = np.vstack([np.zeros((1, len(exits))), np.cumsum(P, 0)])
                    dd = (eq - np.maximum.accumulate(eq, 0)).min(0)
                    sd = np.sqrt(np.maximum(((P ** 2).sum(0) - net ** 2 / np.maximum(nt, 1)) / np.maximum(nt - 1, 1), 1e-9))
                    base = dict(market=market, session=sess, kind=kind, **ec, cutoff_min=None if cut is None else lim, max_range_pct=cap,
                                mode=mode, contracts=cts)
                    specs = []
                    for j in ok:
                        x = exits[j]
                        tp1, tp2, sl, tr, off = (x[0], None, *x[1:]) if kind == "orb" else x
                        specs.append(json.dumps({**base, "tp1": tp1, "tp2": tp2, "sl": sl, "be_trigger": None if tr < 0 else tr,
                                                 "be_offset": None if tr < 0 else off}, sort_keys=True))
                    parts.append(pd.DataFrame(dict(
                        spec=specs, trades=nt[ok], trades_first_6m=T[trm].sum(0)[ok], win=((P > 0).sum(0) / np.maximum(nt, 1))[ok],
                        net=net[ok], net_first_6m=P[trm].sum(0)[ok], net_last_6m=P[~trm].sum(0)[ok], net_page=P[pgm].sum(0)[ok],
                        trades_page=npg[ok], win_page=((P[pgm] > 0).sum(0) / np.maximum(npg, 1))[ok],
                        pf=np.where(loss > 0, gain / np.maximum(loss, 1e-9), 99.0)[ok], max_dd=dd[ok],
                        t=(net / np.maximum(nt, 1) / sd * np.sqrt(nt))[ok])))
                    for q, j in enumerate(ok):
                        if net[j] > 0 and nt[j] >= 40:
                            v = np.zeros(len(ss), np.float32)
                            v[pos] = np.round(P[:, j], 2)
                            hh = hashlib.sha1(v.tobytes()).hexdigest()[:16]
                            keep.setdefault(hh, [specs[q], v, 0])[2] += 1
        print(f"  {market} {sess} {kind} {ec}: {sum(map(len, parts)):,} settings", flush=True)
    df = pd.concat(parts, ignore_index=True)
    df["trades_last_6m"] = df.trades - df.trades_first_6m
    return df, keep, [str(s[0]) for s in ss]


def sweep(only=None):
    OUT.mkdir(parents=True, exist_ok=True)
    for m in E.MARKETS:
        b = None
        for sess in E.SESSIONS:
            for kind in ("orb", "ib"):
                if only and f"{m}_{sess}_{kind}" not in only:
                    continue
                b = bars(m) if b is None else b
                df, keep, days = sweep_one(b, m, sess, kind)
                tag = f"{m}_{sess}_{kind}"
                df.to_parquet(OUT / f"sweep_{tag}.parquet")
                hs = list(keep)
                np.save(OUT / f"pnl_{tag}.npy", np.vstack([keep[x][1] for x in hs]) if hs else np.zeros((0, len(days))))
                pd.DataFrame({"hash": hs, "spec": [keep[x][0] for x in hs], "same_results": [keep[x][2] for x in hs]}).to_parquet(OUT / f"keep_{tag}.parquet")
                pd.Series(days).to_csv(OUT / f"days_{tag}.csv", index=False)
                print(tag, f"{len(df):,} settings, {(df.net > 0).mean():.1%} profitable, {len(hs):,} distinct kept")


# -------------------------------------------------------------------------------------------------------- library
def rules(s: dict) -> str:
    S = {"asia": "Asia 19:00-04:00", "london": "London 03:00-11:00", "ny": "New York 09:30-16:00"}[s["session"]]
    md = {"both_first": "first break either way", "long_first": "long only if the first break is up",
          "short_first": "short only if the first break is down", "long_any": "first upside break",
          "short_any": "first downside break"}[s["mode"]]
    if s["kind"] == "orb":
        e = f"{s['or_min']}m opening range, {s['tf']}m candle close outside it, {md}"
        two = f" and {s['tp2'] * 100:g}% (2 contracts)" if s.get("tp2") and s["tp2"] != s["tp1"] else ""
        x = f"target {s['tp1'] * 100:g}%{two} of range, stop {s['sl'] * 100:g}%, both from entry"
    else:
        e = f"{s['ib_min']}m initial balance, after a break limit entry {s['ext'] * 100:g}% back inside the range, {md}" + (
            f", fills until {s['cutoff_min']}m after the session start" if s.get("cutoff_min") else "") + (
            ", cancelled if target 1 trades first" if s.get("cancel_at_tp1") else "")
        x = f"2 contracts: targets {s['tp1'] * 100:g}% / {s['tp2'] * 100:g}% beyond the edge, stop {s['sl'] * 100:g}% inside it"
    bt = s.get("be_trigger")
    be = "" if bt is None else f"; at {bt * 100:g}% of the way to {'target' if s['kind'] == 'orb' else 'target 1'} the stop moves to entry" + (
        f" +{s['be_offset'] * 100:g}% of that distance" if s.get("be_offset") else "")
    cap = "" if s.get("max_range_pct") is None else f"; skip ranges of {s['max_range_pct']:g}% of price or more"
    rr, tr = s.get("rel_range"), s.get("trend")
    if rr:
        lo, hi = rr
        cap += "; only when the range is " + (f"{lo:g} to {hi:g} times" if lo and hi < 90 else f"at least {lo:g} times" if lo else f"under {hi:g} times"
                                              ) + " the median of the last 20 sessions"
    if tr:
        cap += f"; only {'with' if tr[1] > 0 else 'against'} the {tr[0]}-day trend (price before the session vs its {tr[0]}-day average)"
    return f"{s['market']} {S}: {e}; {x}{be}{cap}; out at session end"


def library(min_t=2.0):
    """Full list: every distinct profitable setting with >= 40 trades (reports/edgeful_orb/library_full.parquet).
    Library file: those also up in both halves with t >= min_t, clustered on daily PnL (corr 0.7, leader = best ratio)."""
    parts, X, cal = [], [], set()
    for f in sorted(OUT.glob("keep_*.parquet")):
        tag = f.stem[5:]
        k = pd.read_parquet(f)
        d = pd.read_parquet(OUT / f"sweep_{tag}.parquet")
        m = k.merge(d, on="spec")
        M = np.load(OUT / f"pnl_{tag}.npy")
        days = pd.read_csv(OUT / f"days_{tag}.csv").iloc[:, 0].astype(str).values
        m["family"] = tag.replace("_", " ")
        parts.append(m)
        X.append((M, days))
        cal |= set(days)
    L = pd.concat(parts, ignore_index=True)
    L["library_id"] = "O-" + L.spec.map(lambda s: hashlib.sha1(s.encode()).hexdigest()[:12])
    L["market"] = L.family.str[:2]
    L["rules"] = L.spec.map(lambda s: rules(json.loads(s)))
    L["side"] = L.spec.map(lambda s: json.loads(s)["mode"])
    L["ratio"] = L.net / np.maximum(-L.max_dd, 250)
    L["up_both_halves"] = (L.net_first_6m > 0) & (L.net_last_6m > 0)
    L["picked_through"] = END
    L["net_at_2_50_a_side"] = L.net - 2 * 1.5 * L.trades * L.family.str.endswith("ib").map({True: 2, False: 1})
    full_cols = ["library_id", "market", "family", "side", "trades", "win", "net_first_6m", "net_last_6m", "net", "net_at_2_50_a_side", "pf", "t",
                 "max_dd", "ratio", "up_both_halves", "same_results", "trades_page", "net_page", "win_page", "picked_through", "rules", "spec"]
    L[full_cols].round(3).to_parquet(OUT / "library_full.parquet")
    cal = sorted(cal)
    ci = {d: i for i, d in enumerate(cal)}
    D = np.zeros((len(L), len(cal)), np.float32)
    off = 0
    for (M, days), p in zip(X, parts):
        D[off:off + len(p)][:, [ci[d] for d in days]] = M
        off += len(p)
    core = L.up_both_halves & (L.t >= min_t)
    C, DC = L[core].reset_index(drop=True), D[core.values]
    Z = DC - DC.mean(1, keepdims=True)
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
    leaders, cl = [], np.zeros(len(C), int)
    LZ = np.zeros((0, len(cal)), np.float32)
    for i in np.argsort(-C.ratio.values):
        if len(leaders):
            cc = LZ @ Z[i]
            j = int(np.argmax(cc))
            if cc[j] >= 0.7:
                cl[i] = j + 1
                continue
        leaders.append(i)
        cl[i] = len(leaders)
        LZ = np.vstack([LZ, Z[i][None]])
    C["cluster"], C["leader"] = cl, False
    C.loc[leaders, "leader"] = True
    lib = C[full_cols[:15] + ["cluster", "leader"] + full_cols[15:]].rename(columns={
        "trades": "trades_12m", "win": "win_12m", "net": "net_12m", "t": "t_12m", "max_dd": "max_dd_12m",
        "trades_page": "trades_jun17_dec17", "net_page": "net_jun17_dec17", "win_page": "win_jun17_dec17"})
    E.LIBRARY.parent.mkdir(parents=True, exist_ok=True)
    lib.sort_values("ratio", ascending=False).round(3).to_csv(E.LIBRARY, index=False)
    print(f"full list {len(L):,}; library {len(lib):,} models in {len(leaders):,} clusters -> {E.LIBRARY}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--start", default="2025-12-20", help="first day for --download")
    ap.add_argument("--replicate", action="store_true")
    ap.add_argument("--check", type=Path)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--only", nargs="*", help="sweep only these MARKET_SESSION_KIND parts, e.g. ES_ny_ib")
    ap.add_argument("--library", action="store_true")
    a = ap.parse_args(argv)
    if a.download:
        download(a.start)
    if a.replicate:
        replicate()
    if a.check:
        check(a.check)
    if a.sweep:
        sweep(a.only)
    if a.library:
        library()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
