"""Do implied-volatility expected ranges mark intraday turning points in the S&P? (ari's IV-range thesis, 2026-12-23)

    python scripts/iv_range_test.py                       # last 12 months, downloads/caches the data
    python scripts/iv_range_test.py --start 2025-12-22 --end 2026-12-22 --es data/schwab/ES_1min.parquet

Each cash session: anchor = 09:30 price; sigma = anchor x IV/100 / sqrt(252) from VIX1D (or VIX9D / VIX);
band = anchor +/- k sigma. Fade the first touch of each edge (fill next bar's open), stop `stop` sigma beyond the
fill, target back to the open (or halfway / 1:1), flat at 15:55. Costs 0.5 ES points round trip.

Parts:
  1. calibration: cash-session range in sigmas; for each k, how often an edge is touched, how often price then
     came back to the open, and how often it closed beyond the edge (trend days)
  2. the full parameter grid over 12 months (in-sample, for orientation only)
  3. walk-forward: pick the best setting on the first 6 months, report it unchanged on the last 6
  4. the same rule on real ES 1-min bars where you have them (--es), to check the CFD proxy
Writes reports/iv_range/IV_RANGE.md and trades CSVs.

Data: Cboe daily index CSVs, Dukascopy USA500IDXUSD 1-minute bars (an S&P 500 CFD, no volume, offset to ES).
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quant import iv_range as ivr  # noqa: E402

FREE = ROOT / "data" / "free"
OUT = ROOT / "reports" / "iv_range"
IVS = ["VIX1D", "VIX9D", "VIX"]
GRID = dict(k=[0.5, 0.75, 1.0, 1.25, 1.5], stop=[0.25, 0.5, 0.75], target=["open", "half", "1to1"])


def load_iv(refresh: bool) -> dict[str, pd.DataFrame]:
    out = {}
    for n in IVS:
        f = FREE / f"cboe_{n}_daily.csv"
        if refresh or not f.exists():
            d = ivr.fetch_cboe(n)
            d.to_csv(f)
        out[n] = pd.read_csv(f, index_col=0, parse_dates=True)
    return out


def load_es(path: Path) -> pd.DataFrame:
    d = pd.read_parquet(path)
    if not isinstance(d.index, pd.DatetimeIndex):
        tcol = next(c for c in d.columns if "time" in c.lower() or "date" in c.lower())
        d = d.set_index(pd.to_datetime(d[tcol]))
    d.index = d.index.tz_localize(ivr.NY) if d.index.tz is None else d.index.tz_convert(ivr.NY)
    return d[["open", "high", "low", "close"]].sort_index()


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for i, r in df.iterrows():
        lines.append("| " + " | ".join([str(i)] + [str(x) for x in r.tolist()]) + " |")
    return "\n".join(lines)


def calib_table(cal: pd.DataFrame, ks) -> pd.DataFrame:
    rows = {}
    for k in ks:
        t = pd.concat([cal[f"tup{k}"], cal[f"tdn{k}"]])
        b = pd.concat([cal[f"bup{k}"], cal[f"bdn{k}"]])
        x = pd.concat([cal[f"xup{k}"], cal[f"xdn{k}"]])
        rows[f"±{k}σ"] = {"edge touched (% of edges)": round(100 * t.mean(), 1),
                          "back to open after touch (%)": round(100 * b[t].mean(), 1) if t.any() else np.nan,
                          "closed beyond edge after touch (%)": round(100 * x[t].mean(), 1) if t.any() else np.nan}
    out = pd.DataFrame(rows).T
    out.index.name = "band"
    return out


def grid(days, iv, when, params_base) -> pd.DataFrame:
    rows = []
    for k, stop, tgt in itertools.product(GRID["k"], GRID["stop"], GRID["target"]):
        p = ivr.Params(k=k, stop=stop, target=tgt, **params_base)
        s = ivr.summary(ivr.run(days, iv, when, p))
        rows.append({"k": k, "stop": stop, "target": tgt, **s})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-12-22")
    ap.add_argument("--end", default="2026-12-22")
    ap.add_argument("--refresh", action="store_true", help="re-download the Cboe CSVs")
    ap.add_argument("--es", nargs="*", default=[], help="ES 1-min parquet(s) for the proxy check")
    ap.add_argument("--min-trades", type=int, default=40)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    iv = load_iv(a.refresh)
    bars = ivr.fetch_dukascopy(pd.Timestamp(a.start) - pd.Timedelta(days=3), a.end, FREE / "dukascopy")
    bars = bars[(bars.index >= pd.Timestamp(a.start, tz=ivr.NY)) & (bars.index < pd.Timestamp(a.end, tz=ivr.NY) + pd.Timedelta(days=1))]
    days = ivr.rth_days(bars)
    dl = sorted(days)
    half = dl[len(dl) // 2]
    is_days = {d: g for d, g in days.items() if d < half}
    oos_days = {d: g for d, g in days.items() if d >= half}
    rep = [f"# IV expected-range fade test\n",
           f"S&P 500 1-min bars (Dukascopy USA500 CFD), {dl[0]:%Y-%m-%d} to {dl[-1]:%Y-%m-%d}, {len(dl)} cash sessions. "
           f"Band = 09:30 price ± k·σ, σ = price × IV / √252. Costs 0.5 pt round trip. Fill = next bar open; stop checked "
           f"before target inside a bar.\n"]

    # 1. calibration
    ks = GRID["k"]
    rep.append("## 1. Calibration: what the cash session does relative to the implied move\n")
    cal_all = {}
    for n in IVS:
        for when in (["prev_close", "open"] if n == "VIX1D" else ["prev_close"]):
            cal = ivr.calibration(days, iv[n], when, ks)
            cal_all[(n, when)] = cal
            rep.append(f"**{n} ({when})**: median cash range = {cal.range_sig.median():.2f} σ, "
                       f"mean = {cal.range_sig.mean():.2f} σ; |close − open| median {cal.close_sig.abs().median():.2f} σ; "
                       f"close within ±1σ of open on {100 * (cal.close_sig.abs() <= 1).mean():.0f}% of days.\n")
            rep.append(md_table(calib_table(cal, ks)) + "\n")

    # 2 + 3. grid and walk-forward
    rep.append("## 2–3. Fade the edge: in-sample grid and walk-forward\n")
    rep.append(f"In-sample = first half ({dl[0]:%Y-%m-%d} to {half - pd.Timedelta(days=1):%Y-%m-%d}); out-of-sample = "
               f"{half:%Y-%m-%d} to {dl[-1]:%Y-%m-%d}. Best setting chosen on in-sample avg R with at least "
               f"{a.min_trades // 2} trades, then run unchanged out-of-sample.\n")
    wf_rows = []
    for n in IVS:
        for when in (["prev_close", "open"] if n == "VIX1D" else ["prev_close"]):
            base = dict(first_entry="09:45" if when == "open" else "09:35")
            full = grid(days, iv[n], when, base)
            full.to_csv(OUT / f"grid_{n}_{when}.csv", index=False)
            ins = grid(is_days, iv[n], when, base)
            ok = ins[ins.trades >= a.min_trades // 2].sort_values("avg_R", ascending=False)
            if not len(ok):
                continue
            best = ok.iloc[0]
            p = ivr.Params(k=best.k, stop=best.stop, target=best.target, **base)
            oos_tr = ivr.run(oos_days, iv[n], when, p)
            oos_tr.to_csv(OUT / f"trades_oos_{n}_{when}.csv", index=False)
            so = ivr.summary(oos_tr)
            pos = (full.avg_R > 0).mean()
            wf_rows.append({"IV": f"{n} {when}", "best k": best.k, "stop σ": best.stop, "target": best.target,
                            "IS trades": int(best.trades), "IS avg R": best.avg_R, "IS net pts": best.net_pts,
                            "OOS trades": so.get("trades", 0), "OOS win%": so.get("win%"), "OOS avg R": so.get("avg_R"),
                            "OOS net pts": so.get("net_pts"), "OOS PF": so.get("pf"), "OOS max DD": so.get("max_dd_pts"),
                            "grid cells with avg R > 0 (12m)": f"{100 * pos:.0f}%"})
            top = full[full.trades >= a.min_trades].sort_values("avg_R", ascending=False).head(5)
            rep.append(f"**{n} ({when}), 12-month grid, top 5 by avg R (in-sample, orientation only):**\n")
            rep.append(md_table(top.set_index("k")) + "\n")
    wf = pd.DataFrame(wf_rows).set_index("IV")
    rep.append("### Walk-forward summary\n")
    rep.append(md_table(wf) + "\n")
    wf.to_csv(OUT / "walkforward.csv")

    # 4. ES proxy check
    if a.es:
        es = pd.concat([load_es(Path(f)) for f in a.es]).sort_index()
        es = es[~es.index.duplicated(keep="last")]
        es_days = ivr.rth_days(es)
        common = sorted(set(es_days) & set(days))
        rep.append(f"## 4. Proxy check against real ES 1-min bars ({len(common)} common sessions)\n")
        if common:
            j = pd.concat([days[d].close.rename("cfd") for d in common]).to_frame().join(
                pd.concat([es_days[d].close.rename("es") for d in common]), how="inner")
            r = j.diff().dropna()
            rng = pd.DataFrame({d: {"cfd": days[d].high.max() - days[d].low.min(),
                                    "es": es_days[d].high.max() - es_days[d].low.min()} for d in common}).T
            rep.append(f"1-min change correlation {r.cfd.corr(r.es):.3f}; mean ES − CFD offset {(j.es - j.cfd).mean():.1f} pts "
                       f"(sd {(j.es - j.cfd).std():.1f}); cash range ES / CFD = {(rng.es / rng.cfd).mean():.3f}.\n")
            for n in ["VIX1D"]:
                best = wf.loc[f"{n} prev_close"] if f"{n} prev_close" in wf.index else None
                if best is not None:
                    p = ivr.Params(k=best["best k"], stop=best["stop σ"], target=best["target"], first_entry="09:35")
                    a1 = ivr.summary(ivr.run({d: days[d] for d in common}, iv[n], "prev_close", p))
                    a2 = ivr.summary(ivr.run({d: es_days[d] for d in common}, iv[n], "prev_close", p))
                    rep.append(md_table(pd.DataFrame({"CFD": a1, "ES": a2}).T.rename_axis("bars")) + "\n")
    (OUT / "IV_RANGE.md").write_text("\n".join(rep))
    print("\n".join(rep))
    print(f"\nwrote {OUT / 'IV_RANGE.md'}")


if __name__ == "__main__":
    main()
