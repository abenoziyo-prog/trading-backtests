"""Build the model library: every profitable model of the analyses, one per distinct list of trades, clustered by the
correlation of their PnL, and stacks of the cluster leaders (quant.live.model_library).

    python scripts/build_library.py --days 2026-12-14 2026-12-15 --archive data/schwab --root data/schwab/gex_cloud/rec
    python scripts/build_library.py --demo                    # SYNTHETIC data, a small pool

Writes reports/algo/library/ (or --out):
  library.csv                    THE LIBRARY (read by scripts/algo_track.py --library): one row per model with its
                                 settings (spec), stats, cluster and picked_through date. A model already in the file
                                 keeps its picked_through date, so its out-of-sample record is not reset by a rebuild.
  library_<first>_<last>.csv     for Google Sheets: SUMMARY, POINTS, STACKS, CLUSTERS, LEADER CORRELATIONS, SOURCES,
                                 LIBRARY (every model), EQUITY of the stacks (every 5 min)
  library_<first>_<last>.html    equity curves of the stacks vs the best single model and short-and-hold
IN-SAMPLE: the models are picked and scored on the same days (12-14 / 12-15: two trend-down days, nearly all shorts,
so the correlations mostly measure how much the models overlap in time).
"""
from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from quant.live import algo_models as am  # noqa: E402
from quant.live import algo_twoday as tw  # noqa: E402
from quant.live import levels as lv  # noqa: E402
from quant.live import model_library as ml  # noqa: E402
from algo_two_day import svg_equity, table_html, write_sections  # noqa: E402


def load(days, archive, root):
    bars, greeks = {}, {}
    for d in days:
        bars[d] = am.load_bars(d, archive, rec=root)
        g = am.load_greeks(d, root)
        greeks[d] = lv.with_levels(g if g is not None and len(g) else None, lv.frame(bars[d], d, root))
        print(f"{d}: greeks {'NONE' if g is None or not len(g) else f'{len(g)} minutes'}; levels "
              + ", ".join(c for c in lv.ALL_LEVELS if greeks[d][c].notna().any()))
    return bars, greeks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", nargs="+", default=["2026-12-14", "2026-12-15"])
    ap.add_argument("--archive", default="data/schwab")
    ap.add_argument("--root", default="data/schwab/gex_cloud/rec")
    ap.add_argument("--corr", type=float, default=ml.CORR_THRESHOLD, help="correlation at which a model joins a leader's cluster")
    ap.add_argument("--account", type=float, default=25_000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args(argv)
    days = sorted(a.days)
    costs = am.Costs()
    pool = ml.pool()
    if a.demo:
        b0, g0 = tw.synthetic_runs(tuple(days))
        bars = b0
        greeks = {d: lv.with_levels(g0[d], lv.frame(b0[d], d, None)) for d in days}
        keys = list(pool)
        pool = {k: pool[k] for k in keys[:20] + keys[-60::3]}      # a small pool: candidates, bases, some level entries
    else:
        root = Path(a.root) if Path(a.root).is_absolute() else ROOT / a.root
        arch = Path(a.archive) if Path(a.archive).is_absolute() else ROOT / a.archive
        try:
            bars, greeks = load(days, arch, root)
        except FileNotFoundError as exc:
            print(exc)
            return 1
    print(f"running {len(pool):,} models on {len(days)} days ...", flush=True)
    lib_all, flows, eq, runs = ml.evaluate(days, bars, greeks, pool, costs)
    prof = ml.keep_profitable(lib_all)
    if prof.empty:
        print("no profitable model: nothing to write")
        return 1
    lib, corr = ml.cluster(prof, flows, a.corr)
    st = ml.stacks(lib, eq, corr, days)
    ct = ml.cluster_table(lib)

    out = Path(a.out) if a.out else ROOT / "reports" / "algo" / ("library-DEMO" if a.demo else "library")
    out.mkdir(parents=True, exist_ok=True)
    lp = out / "library.csv"
    old = pd.read_csv(lp) if lp.exists() else None
    keep_cols = ["library_id", "source_id", "source", "rule", "family", "timeframe", "side", "cluster", "leader",
                 "corr_with_leader", "cluster_size", "trades", "trades_2_contracts", "total_usd", "max_dd_usd", "ratio"] + \
                [f"pnl_{d}" for d in days] + ["days_up", "worst_day_usd", "same_trades", "rules", "spec"]
    library = ml.merge_library(old, lib[keep_cols].assign(built_on=" ".join(days)), days[-1])
    library.to_csv(lp, index=False)

    # sources: how many models each analysis produced, how many were profitable, how many distinct
    src = lib_all.groupby("source").agg(models=("source_id", "size"), profitable=("total_usd", lambda x: int((x > 0).sum())))
    src["distinct_profitable_in_library"] = lib.groupby("source").size()
    src["cluster_leaders"] = lib[lib.leader].groupby("source").size()
    src = src.fillna(0).astype(int).reset_index()
    leaders = lib[lib.leader]
    tr = pd.concat([r["trades"] for r in runs.values() if len(r["trades"])], ignore_index=True)
    tr = tr[tr.model_id.isin(set(lib.source_id))] if len(tr) else tr
    short_share = float((tr.side == "short").mean()) if len(tr) else float("nan")
    best_stack = st[st.portfolio.str.contains("scaled")].sort_values("ratio", ascending=False).iloc[0] if (st.portfolio.str.contains("scaled")).any() else None
    single = st[st.portfolio.str.startswith("best single model by PnL (")].iloc[0] if (st.portfolio.str.startswith("best single model by PnL (")).any() else None
    sh = st[st.portfolio == "short the open, hold to the close"].iloc[0] if (st.portfolio == "short the open, hold to the close").any() else None
    off = corr.to_numpy()[~np.eye(len(corr), dtype=bool)] if len(corr) > 1 else np.array([np.nan])
    pts = [
        f"{len(pool):,} models from the analyses; {int((lib_all.total_usd > 0).sum()):,} profitable over the days; "
        f"{len(lib):,} distinct (one per list of trades) are in the library.",
        f"{len(leaders)} clusters at correlation {a.corr:g}: the leaders' average pairwise correlation is "
        f"{np.nanmean(off):.2f} (5-minute PnL). Leaders by family: "
        + "; ".join(f"{f} {n}" for f, n in leaders.family.value_counts().items()) + ".",
        f"{short_share:.0%} of the library models' trades were shorts and {int((lib.side == 'short').sum())} of "
        f"{len(lib)} models are short-only: on two trend-down days the models overlap heavily, so the clusters are few "
        "and the correlations high. Long and chop days will split them further.",
    ]
    if best_stack is not None and single is not None:
        pts.append(f"Best stack per $ of drawdown, sized to 1 contract in total: {best_stack.portfolio} - {best_stack.total_usd:,.0f} $, "
                   f"max drawdown {best_stack.max_dd_usd:,.0f} $ (ratio {best_stack.ratio:.2f}), against the best single model "
                   f"{single.total_usd:,.0f} $ / {single.max_dd_usd:,.0f} $ (ratio {single.ratio:.2f})"
                   + (f" and short-and-hold {sh.total_usd:,.0f} $ / {sh.max_dd_usd:,.0f} $." if sh is not None else "."))
    pts.append("Every number here is in-sample. scripts/algo_track.py --library follows every library model day by day from "
               "the day after its picked_through date: that is the record to judge them by.")
    summ = pd.DataFrame([
        ("Days", ", ".join(days)), ("Sample", "IN-SAMPLE: picked and scored on the same days"), ("Costs", costs.label),
        ("Account $", f"{a.account:,.0f}"), ("Models run", f"{len(pool):,}"),
        ("Profitable", f"{int((lib_all.total_usd > 0).sum()):,}"), ("Distinct profitable (the library)", f"{len(lib):,}"),
        ("Clusters (leaders)", f"{len(leaders)} at correlation >= {a.corr:g}"),
        ("Library file", str(lp)), ("Synthetic", "YES - demo data" if a.demo else "no")], columns=["Item", "Value"])

    stack_ids = {}
    for name in st.portfolio:
        ids = st.loc[st.portfolio == name, "model_ids"].iloc[0].split()
        scale = 1.0 / len(ids) if "scaled" in name else 1.0
        stack_ids[name] = (ids, scale)
    pick = [n for n in st.portfolio if "scaled" in n][:3] + [n for n in st.portfolio if n.startswith("best single") or n.startswith("short")]
    curves = pd.DataFrame({"time": eq.time})
    for n in pick:
        ids, scale = stack_ids[n]
        curves[n] = (eq[ids].sum(axis=1) * scale).round(2)
    ev5 = curves[eq.minute % 5 == 4]
    show = lib.copy()
    show.insert(0, "rank_by_ratio", np.arange(1, len(show) + 1))
    write_sections(out / f"library_{days[0]}_{days[-1]}.csv", [
        ("SUMMARY", summ),
        ("POINTS", pts),
        ("STACKS of the cluster leaders (best leaders by PnL per $ of drawdown; drawdown on the minute equity; "
         "'scaled' = each model at 1/N so the stack trades about 1 contract in total)", st),
        ("CLUSTERS (leader = best PnL per $ of drawdown; members correlate >= the threshold with it)", ct),
        ("LEADER CORRELATIONS (5-minute PnL over the days)", corr.reset_index().rename(columns={"index": "leader"})),
        ("SOURCES: models run, profitable, distinct in the library, cluster leaders", src),
        ("LIBRARY: every distinct profitable model (ranked by PnL per $ of drawdown)",
         show.drop(columns=["trade_key", "spec"], errors="ignore")),
        ("EQUITY every 5 minutes ($, after costs, days joined): stacks vs the best single model and short-and-hold", ev5),
    ])
    colors = ("#2563eb", "#16a34a", "#d97706", "#9333ea", "#111827")
    series_names = list(curves.columns[1:])
    eqc = curves.assign(day=eq.day, minute=eq.minute)
    rn = {n: f"S{k + 1}" for k, n in enumerate(series_names)}
    eqc = eqc.rename(columns=rn)
    series = [(rn[n], colors[k % len(colors)]) for k, n in enumerate(series_names)]
    legend = "".join(f'<div style="color:{c}">&#9632; {html.escape(rn[n])}: {html.escape(n)} ({curves[n].iloc[-1]:,.0f} $)</div>'
                     for (_, c), n in zip(series, series_names))
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Model library {', '.join(days)}</title>
<style>body{{font:14px -apple-system,Segoe UI,sans-serif;margin:24px;color:#111827;max-width:1100px}}
table{{border-collapse:collapse;font-size:12px;margin:8px 0 20px}}td,th{{border:1px solid #e5e7eb;padding:4px 6px;text-align:right}}
th{{background:#f9fafb}}td:first-child{{text-align:left}}li{{margin:6px 0}}</style></head><body>
<h1>Model library: {', '.join(days)}</h1><p>IN-SAMPLE. {html.escape(costs.label)}.{' <b>SYNTHETIC DEMO DATA.</b>' if a.demo else ''}</p>
<h2>Stacks vs single model (minute mark-to-market, after costs)</h2>{legend}{svg_equity(eqc, series, days)}
<h2>Points</h2><ul>{''.join(f'<li>{html.escape(p)}</li>' for p in pts)}</ul>
<h2>Stacks</h2>{table_html(st.drop(columns='model_ids'))}
<h2>Clusters</h2>{table_html(ct.drop(columns='leader_rules').head(30))}
<p>Details: library_{days[0]}_{days[-1]}.csv; the library itself: library.csv</p></body></html>"""
    (out / f"library_{days[0]}_{days[-1]}.html").write_text(page)
    pd.set_option("display.width", 200)
    print("\n".join(pts))
    print(st.drop(columns="model_ids").to_string(index=False))
    print(f"\nfiles: {lp}\n       {out / f'library_{days[0]}_{days[-1]}.csv'} (.html)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
