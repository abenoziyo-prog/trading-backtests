"""The seven Edgeful ORB / IB templates on ES and NQ: as printed, a full settings sweep, and the library of profitable settings.

    python scripts/edgeful_orb.py --download            # Dukascopy 1-min S&P 500 + Nasdaq 100 CFD bars (24h proxy for ES/NQ)
    python scripts/edgeful_orb.py --replicate           # the seven pages as printed (+ every corner of the printed ranges)
    python scripts/edgeful_orb.py --check DIR           # proxy vs real futures bars (DIR/ES_1min.parquet, DIR/NQ_1min.parquet)
    python scripts/edgeful_orb.py --sweep               # ~5.4M settings, needs numba; writes reports/edgeful_orb/sweep_*.parquet
    python scripts/edgeful_orb.py --library             # builds envs/edgeful-orb-library/library.csv.gz from the sweep

Window: the last 12 months (2025-12-28 .. 2026-12-24). First 6 months (to 2026-06-26) vs last 6 is the walk-forward split.
Costs as on the Edgeful pages: 1 tick slippage per fill, $1 per contract per side. See src/quant/live/edgeful_orb.py for the rules.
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
PAPER = {  # what the Edgeful pages report for Jun 17 - Dec 17 2026
    "EDG1-NQ-ASIA-ORB15": (68, .735, 6734, 2.70), "EDG2-NQ-ASIA-ORB15-2T": (51, .725, 8916, 2.43),
    "EDG3-ES-LONDON-IB": (69, .725, 10162, 2.72), "EDG4-NQ-LONDON-ORB15": (81, .716, 14858, 2.58),
    "EDG5-ES-NY-ORB10": (79, .696, 14217, 2.37), "EDG6-ES-NY-IB": (39, .692, 17232, 2.54),
    "EDG7-ES-ASIA-ORB10": (76, .684, 4173, 2.99)}
# printed ranges per template (low, high) for the corner runs
RANGES = {
    "EDG3-ES-LONDON-IB": dict(ext=(.10, .45), tp1=(.25, .35), tp2=(.70, .95), sl=(.70, 1.0), be_trigger=(.55, .95)),
    "EDG4-NQ-LONDON-ORB15": dict(tp1=(.50, .75), sl=(1.45, 2.0), be_trigger=(.45, .65), be_offset=(0, .5)),
    "EDG5-ES-NY-ORB10": dict(tp1=(.45, .65), sl=(1.90, 2.0), be_trigger=(.50, .80), be_offset=(0, .05), max_range_pct=(1, 5)),
    "EDG6-ES-NY-IB": dict(ext=(.30, .55), tp1=(.25, .35), tp2=(.75, 1.0), sl=(.75, 1.0)),
    "EDG7-ES-ASIA-ORB10": dict(tp1=(.50, .75), sl=(1.75, 1.95), be_trigger=(.30, .85), be_offset=(.20, .75), max_range_pct=(.5, 1.25)),
}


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
    rows, corners, cache = [], [], {}
    for k, s in E.TEMPLATES.items():
        tr = E.run(B[s.market], s, START, END)
        pg = tr[(tr.day >= PAGE[0]) & (tr.day <= PAGE[1])]
        p = PAPER[k]
        rows.append({"template": k, **{f"12m_{a}": v for a, v in E.stats(tr).items()},
                     **{f"page_{a}": v for a, v in E.stats(pg).items()},
                     "edgeful_trades": p[0], "edgeful_win": p[1], "edgeful_net": p[2], "edgeful_pf": p[3]})
        tr.to_csv(OUT / f"trades_{k}.csv", index=False)
        rg = RANGES.get(k, {})
        for combo in itertools.product(*[(lo, (lo + hi) / 2, hi) for lo, hi in rg.values()]):
            kw = dict(zip(rg, combo))
            c = E.Spec(**{**{f: getattr(s, f) for f in E.Spec.__dataclass_fields__}, **kw})
            corners.append({"template": k, **kw, **E.stats(E.run(B[s.market], c, START, END, cache))})
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "as_printed.csv", index=False)
    c = pd.DataFrame(corners)
    c.to_csv(OUT / "corners.csv", index=False)
    print(a.to_string())
    print(c.groupby("template").net.describe().round(0))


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
BE = [(-1, 0), (.3, 0), (.5, 0), (.75, 0), (.5, .25), (.75, .25), (.9, .5)]
ORB_EXITS = np.array([(tp, 0, sl, tr, of) for tp in TP for sl in SL for tr, of in BE if tr < tp], float)
IB_EXITS = np.array([(t1, t2, sl, tr, 0) for t1 in (.15, .25, .35, .5) for t2 in (.5, .7, .95, 1.25, 1.5)
                     for sl in (.5, .7, .85, 1, 1.5) for tr in (-1, -2, .55, .75, .95) if t2 > t1], float)
ORB_ENTRY = [dict(or_min=m, tf=f, ref=r) for m in (5, 10, 15, 30, 60) for f in (1, 5, 15) for r in ("entry", "edge")]
IB_ENTRY = [dict(ib_min=m, ext=e) for m in (30, 60) for e in (0, .1, .2, .3, .45, .55)]
IB_CUTS = [30, 60, 120, None]
CAPS = [None, .25, .5, .75, 1.0]           # skip ranges wider than this % of price


def sweep_one(b, market, sess, kind):
    mk = E.MARKETS[market]
    tick, pv = mk["tick"], mk["pv"]
    o, h, l, c = (b[k].values.astype(np.float64) for k in ("open", "high", "low", "close"))
    ss = [s for s in E.sessions(b, sess) if pd.Timestamp(START).date() <= s[0] <= pd.Timestamp(END).date()]
    raw = ORB_EXITS if kind == "orb" else IB_EXITS
    exits = raw.copy()
    if kind == "ib":
        exits[:, 3] = np.where(exits[:, 3] == -2, exits[:, 0], exits[:, 3])   # breakeven after target 1
    cts = 1 if kind == "orb" else 2
    rows, keep = [], {}
    cal = {s[0]: i for i, s in enumerate(ss)}
    for ec in (ORB_ENTRY if kind == "orb" else IB_ENTRY):
        e = (E.orb_entries(b, ss, ec["or_min"], ec["tf"], tick, sess) if kind == "orb"
             else E.ib_entries(b, ss, ec["ib_min"], ec["ext"], tick, sess))
        if not len(e):
            continue
        n, R, mid, days = len(e), e.R.values, e.mid.values, e.day.values
        pos = np.array([cal[d] for d in days])
        res = {}
        for side in (1, -1):
            st = e[f"st{side}"].values.astype(np.int64)
            px = e[f"px{side}"].fillna(0).values
            if kind == "orb":
                ref = px if ec["ref"] == "entry" else (e.orh.values if side == 1 else e.orl.values)
            else:
                ref = e[f"ref{side}"].fillna(0).values
            legs = E.grid_sim(o, h, l, c, st, e.i1.values.astype(np.int64), np.full(n, side, np.int64), px,
                              np.asarray(ref, float), R.astype(float), tick, exits, kind == "ib")
            usd = (legs[:, :, 0] + (legs[:, :, 1] if cts == 2 else 0)) * pv - 2 * E.COMMISSION * cts
            usd[st < 0] = 0
            res[side] = (usd, st >= 0)
        for cut in (IB_CUTS if kind == "ib" else [None]):
            lim = ec["ib_min"] + cut if cut is not None else 1e9
            tl = np.where(res[1][1] & (e.t1.values < lim), e.t1.values, 1e9)
            ts = np.where(res[-1][1] & (e["t-1"].values < lim), e["t-1"].values, 1e9)
            z = np.zeros(n, bool)
            masks = {"both_first": ((tl < ts), (ts < tl)), "long_first": ((tl < ts), z), "short_first": (z, (ts < tl)),
                     "long_any": ((tl < 1e9), z), "short_any": (z, (ts < 1e9))}
            for cap in CAPS:
                capm = np.ones(n, bool) if cap is None else (R / mid * 100 <= cap)
                for mode, (ml, ms) in masks.items():
                    ml2, ms2 = ml & capm, ms & capm
                    P = res[1][0] * ml2[:, None] + res[-1][0] * ms2[:, None]
                    tm = ml2 | ms2
                    nt = int(tm.sum())
                    if nt < 10:
                        continue
                    Pt, dt = P[tm], days[tm]
                    trm, pgm = dt <= TRAIN_END, (dt >= PAGE[0]) & (dt <= PAGE[1])
                    net = Pt.sum(0)
                    gl = -np.where(Pt < 0, Pt, 0).sum(0)
                    eq = np.cumsum(Pt, 0)
                    dd = (eq - np.maximum.accumulate(np.vstack([np.zeros((1, eq.shape[1])), eq]), 0)[1:]).min(0)
                    sd = Pt.std(0, ddof=1)
                    t = np.where(sd > 0, Pt.mean(0) / np.where(sd > 0, sd, 1) * np.sqrt(nt), 0)
                    base = dict(market=market, session=sess, kind=kind, **ec, cutoff_after_ib=cut, max_range_pct=cap, mode=mode,
                                contracts=cts)
                    for j in range(len(exits)):
                        tp1, tp2, sl, _, off = exits[j]
                        tr_ = raw[j, 3]
                        spec = {**base, "tp1": tp1, "tp2": tp2 if tp2 > 0 else None, "sl": sl,
                                "be_trigger": None if tr_ == -1 else ("tp1" if tr_ == -2 else tr_),
                                "be_offset": off if tr_ != -1 else None}
                        rows.append((json.dumps(spec, sort_keys=True), nt, int(trm.sum()), (Pt[:, j] > 0).mean(), net[j],
                                     Pt[trm, j].sum(), Pt[~trm, j].sum(), Pt[pgm, j].sum(), int(pgm.sum()),
                                     (Pt[pgm, j] > 0).mean() if pgm.any() else np.nan,
                                     float(np.where(Pt[:, j] > 0, Pt[:, j], 0).sum() / gl[j]) if gl[j] > 0 else 99.0,
                                     dd[j], t[j]))
                        if net[j] > 0 and nt >= 40:
                            v = np.zeros(len(ss), np.float32)
                            v[pos] = np.round(P[:, j], 2)
                            hh = hashlib.sha1(v.tobytes()).hexdigest()[:16]
                            keep.setdefault(hh, [rows[-1][0], v, 0])[2] += 1
        print(f"  {market} {sess} {kind} {ec}: {len(rows):,} settings", flush=True)
    cols = ["spec", "trades", "trades_first_6m", "win", "net", "net_first_6m", "net_last_6m", "net_page", "trades_page",
            "win_page", "pf", "max_dd", "t"]
    df = pd.DataFrame(rows, columns=cols)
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
        e = f"{s['or_min']}m opening range, {s['tf']}m candle close outside it, {md}; levels from {'entry' if s['ref'] == 'entry' else 'range edge'}"
        x = f"target {s['tp1'] * 100:g}% of range, stop {s['sl'] * 100:g}%"
    else:
        e = f"{s['ib_min']}m initial balance, stop entry {s['ext'] * 100:g}% beyond the edge, {md}" + (
            f", entries until {s['cutoff_after_ib']}m after the IB" if s.get("cutoff_after_ib") else "")
        x = f"2 contracts: targets {s['tp1'] * 100:g}% / {s['tp2'] * 100:g}%, stop {s['sl'] * 100:g}%"
    bt = s.get("be_trigger")
    be = "" if bt is None else ("; breakeven after target 1" if bt == "tp1" else
                                f"; stop to entry{'+' + format(s['be_offset'] * 100, 'g') + '%' if s.get('be_offset') else ''} after {bt * 100:g}%")
    cap = "" if s.get("max_range_pct") is None else f"; skip ranges over {s['max_range_pct']:g}% of price"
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
    L["library_id"] = "O-" + L.spec.map(lambda s: hashlib.sha1(s.encode()).hexdigest()[:8])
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
    ap.add_argument("--replicate", action="store_true")
    ap.add_argument("--check", type=Path)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--only", nargs="*", help="sweep only these MARKET_SESSION_KIND parts, e.g. ES_ny_ib")
    ap.add_argument("--library", action="store_true")
    a = ap.parse_args(argv)
    if a.download:
        download()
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
