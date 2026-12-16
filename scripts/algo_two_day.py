"""Two (or more) days of the algo models together: a combined equity curve with the top 10 trades, and an analysis of
the entry signals against the rate of change of the dealer greeks.

    python scripts/algo_two_day.py --days 2026-12-14 2026-12-15 --archive data/schwab --root data/schwab/gex_cloud/rec
    python scripts/algo_two_day.py --demo                       # SYNTHETIC data, to see the output

The models are the settings in --models (default: the first day's top_models.csv), run unchanged on every day: the
first day is in-sample for them (they were picked on it), the later days are out-of-sample.

Writes to reports/algo/two_day_<first>_<last>/ (or --out):
  summary_<first>_<last>.html   equity curve (minute mark-to-market, the days joined end to end) of the best models
                                and of "short the open, hold to the close"; per-model table; top 10 trades; the
                                greek findings in plain words
  summary_<first>_<last>.csv    the same for Google Sheets: SUMMARY, MODELS, TOP 10 TRADES, EQUITY (every 5 min)
  greek_entries_<first>_<last>.csv   the greek analysis: LEAD / LAG, CORRELATIONS, BUCKETS, CANDIDATE FILTERS,
                                ENTRIES, and the SUMMARY with points of improvement at the end
"""
from __future__ import annotations

import argparse
import csv
import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant.live import algo_models as am  # noqa: E402
from quant.live import algo_twoday as tw  # noqa: E402

COLORS = ("#2563eb", "#16a34a", "#d97706", "#9333ea", "#0891b2", "#db2777", "#4d7c0f", "#b91c1c")


def write_sections(path: Path, sections) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        for i, (title, df) in enumerate(sections):
            if i:
                w.writerow([])
            w.writerow([title])
            if isinstance(df, list):
                for line in df:
                    w.writerow([line])
                continue
            if df is None or df.empty:
                w.writerow(["(none)"])
                continue
            w.writerow(list(df.columns))
            for row in df.itertuples(index=False):
                w.writerow(["" if (isinstance(v, float) and np.isnan(v)) else v for v in row])


def svg_equity(eq: pd.DataFrame, series: list[tuple[str, str]], days: list[str], w: int = 1000, h: int = 380) -> str:
    """A plain SVG line chart: x = session minutes of all days in a row, y = $ equity; a dashed line between days."""
    pad_l, pad_r, pad_t, pad_b = 70, 20, 20, 40
    n = len(eq)
    ys = np.concatenate([eq[c].to_numpy(float) for c, _ in series] + [np.zeros(1)])
    lo, hi = float(np.nanmin(ys)), float(np.nanmax(ys))
    span = (hi - lo) or 1.0
    lo, hi = lo - 0.05 * span, hi + 0.05 * span
    X = lambda i: pad_l + (w - pad_l - pad_r) * i / max(n - 1, 1)  # noqa: E731
    Y = lambda v: pad_t + (h - pad_t - pad_b) * (hi - v) / (hi - lo)  # noqa: E731
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;font:12px sans-serif">']
    for k in range(6):
        v = lo + (hi - lo) * k / 5
        out.append(f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#e5e7eb"/>'
                   f'<text x="{pad_l - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#6b7280">{v:,.0f}</text>')
    out.append(f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="#9ca3af"/>')
    for j, d in enumerate(days):
        i0 = int(eq.index[eq.day == d][0]) if (eq.day == d).any() else 0
        if j:
            out.append(f'<line x1="{X(i0):.1f}" x2="{X(i0):.1f}" y1="{pad_t}" y2="{h - pad_b}" stroke="#6b7280" stroke-dasharray="4 4"/>')
        out.append(f'<text x="{X(i0) + 4:.1f}" y="{h - pad_b + 16}" fill="#374151">{d} 09:30</text>')
    for (c, color) in series:
        v = eq[c].to_numpy(float)
        pts = " ".join(f"{X(i):.1f},{Y(x):.1f}" for i, x in enumerate(v) if np.isfinite(x))
        dash = ' stroke-dasharray="6 3"' if c == "SHORT_HOLD" else ""
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.8"{dash} points="{pts}"/>')
    out.append("</svg>")
    return "".join(out)


def table_html(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "<p>(none)</p>"
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{html.escape('' if (isinstance(v, float) and np.isnan(v)) else (f'{v:,.2f}' if isinstance(v, float) else str(v)))}</td>"
                                     for v in r) + "</tr>" for r in df.itertuples(index=False))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", nargs="+", default=["2026-12-14", "2026-12-15"])
    ap.add_argument("--models", default=None, help="top_models.csv with a spec column (default: the first day's)")
    ap.add_argument("--archive", default="data/schwab", help="folder with ES_1min.parquet (fills minutes not recorded)")
    ap.add_argument("--root", default="data/schwab/gex_cloud/rec", help="recorder folder: greeks and recorded ES bars")
    ap.add_argument("--curves", type=int, default=5, help="models drawn on the equity curve")
    ap.add_argument("--account", type=float, default=25_000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args(argv)
    days = sorted(a.days)
    costs = am.Costs()

    if a.demo:
        bars, greeks = tw.synthetic_runs(tuple(days))
        models = {"D1": am.Model("swing", tf=5, ma="wma", lens=(5, 13, 34), side="both", exit="fast_mid"),
                  "D2": am.Model("pullback", lens=(5, 13, 34), side="both", level="mid", tp_sd=3.0, stop="vwap", exit="none"),
                  "D3": am.Model("pullback", lens=(5, 10, 20), side="both", level="mid", tp_sd=3.0, stop="pts:10", exit="none"),
                  "D4": am.Model("stack_vwap", lens=(9, 21, 50), exit="bull_stack"),
                  "D5": am.Model("regime_cross", lens=(5, 13, 34), exit="fast_mid", tp_sd=3.0),
                  "D6": am.Model("orb_vwap", k=600.0)}          # never trades (a 600-minute range): a model with no trades
    else:
        root = Path(a.root) if Path(a.root).is_absolute() else ROOT / a.root
        arch = Path(a.archive) if Path(a.archive).is_absolute() else ROOT / a.archive
        mp = Path(a.models) if a.models else ROOT / "reports" / "algo" / days[0] / "top_models.csv"
        mp = mp if mp.is_absolute() else ROOT / mp
        src = pd.read_csv(mp)
        if "spec" not in src:
            print(f"{mp} has no spec column: re-run scripts/algo_sweep.py for {days[0]} first")
            return 1
        models = {r.model_id: am.from_spec(r.spec) for r in src[src.spec.notna()].itertuples()}
        bars, greeks = {}, {}
        for d in days:
            try:
                bars[d] = am.load_bars(d, arch, rec=root)
            except FileNotFoundError as exc:
                print(exc)
                return 1
            g = am.load_greeks(d, root)
            greeks[d] = g if g is not None and len(g) else None
            print(f"{d}: {len(bars[d]):,} bars, greeks {'none' if greeks[d] is None else f'{len(greeks[d])} minutes'}")
    print(f"running {len(models)} models on {len(days)} days ...")
    runs = tw.run_days(days, bars, greeks, models, costs)
    ids = list(models)
    eq = tw.equity(runs, ids + ["SHORT_HOLD"], costs)
    stats = tw.equity_stats(eq, ids + ["SHORT_HOLD"])
    # one row per distinct trade list (many settings take the very same trades)
    keys = {i: [] for i in ids}
    for r in runs.values():
        t = r["trades"]
        for row in (t.itertuples() if len(t) else []):
            keys[row.model_id].append(f"{row.side}{row.entry_t}{row.exit_t}")
    keys = {i: "|".join(v) for i, v in keys.items()}
    stats["trade_list"] = stats.model_id.map(keys).fillna("benchmark")
    dist = stats.drop_duplicates("trade_list").reset_index(drop=True)
    desc = {i: am.describe(m) for i, m in models.items()}
    desc["SHORT_HOLD"] = "Benchmark: short at the 09:30 open, cover at the 16:00 close, every day"
    ntr = {i: sum(int((r["trades"].model_id == i).sum()) for r in runs.values() if len(r["trades"])) for i in ids}
    top_ids = [i for i in dist.model_id if i != "SHORT_HOLD"][: a.curves]
    mt = dist.drop(columns="trade_list").head(30).copy()
    mt.insert(1, "trades", mt.model_id.map(ntr).astype("Int64"))
    mt["return_pct_of_account"] = (mt.total_usd / a.account * 100).round(2)
    mt["rules"] = mt.model_id.map(desc)
    tt = tw.top_trades(runs, 10, ids)
    tt_out = pd.DataFrame({"#": range(1, len(tt) + 1), "Day": tt.day, "Model ID": tt.model_id, "Side": tt.side,
                           "Entry time": tt.entry_t, "Entry price": tt.entry.round(2), "Exit time": tt.exit_t,
                           "Exit price": tt.exit.round(2), "Exit reason": tt.why, "Points": tt.pts.round(2),
                           "PnL $": tt.usd.round(2), "PnL % of account": (tt.usd / a.account * 100).round(2),
                           "Model": tt.model_id.map(desc)}) if len(tt) else pd.DataFrame()

    ev = tw.entry_events(runs, bars, greeks)
    tables = tw.greek_entry_tables(ev)
    ll = tw.lead_lag(bars, greeks, days)
    pts = tw.summary_points(ev, tables, ll, days)

    tag = f"{days[0]}_{days[-1]}" + ("-DEMO" if a.demo else "")
    out = Path(a.out) if a.out else ROOT / "reports" / "algo" / f"two_day_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    best = dist[dist.model_id != "SHORT_HOLD"].iloc[0] if (dist.model_id != "SHORT_HOLD").any() else None
    sh = stats[stats.model_id == "SHORT_HOLD"].iloc[0]
    summ = pd.DataFrame([("Days", ", ".join(days)), ("Models", f"{len(models)} settings from the first day's list, unchanged"),
                         ("Sample", f"{days[0]} in-sample (the models were picked on it); {', '.join(days[1:])} out-of-sample"),
                         ("Account $", f"{a.account:,.0f}"), ("Costs", costs.label),
                         ("Best model over the days", "" if best is None else f"{best.model_id}: {best.total_usd:,.2f} $, max drawdown {best.max_dd_usd:,.2f} $"),
                         ("Short the open, hold to the close", f"{sh.total_usd:,.2f} $, max drawdown {sh.max_dd_usd:,.2f} $"),
                         ("Models profitable over the days", f"{int((stats[stats.model_id != 'SHORT_HOLD'].total_usd > 0).sum())} of {len(ids)}"),
                         ("Synthetic", "YES - demo data" if a.demo else "no")], columns=["Item", "Value"])
    ev5 = eq[eq.minute % 5 == 4][["time"] + top_ids + ["SHORT_HOLD"]].round(2)
    write_sections(out / f"summary_{tag}.csv", [
        ("SUMMARY", summ),
        (f"MODELS over {len(days)} days (one row per distinct list of trades; max drawdown on the minute equity)", mt),
        (f"TOP 10 TRADES over {len(days)} days (each trade once)", tt_out),
        ("EQUITY every 5 minutes ($, after costs; days joined end to end): chart these columns", ev5),
    ])
    write_sections(out / f"greek_entries_{tag}.csv", [
        ("SAMPLE", pd.DataFrame([("Days", ", ".join(days)), ("Distinct entries", len(ev)),
                                  ("Features", "raw z of the 1/5/15-min change; residual z of the 5-min change after ES's move; "
                                               "signed: > 0 = the greek moved the trade's way (falling for a short)"),
                                  ("Outcomes", "average PnL of the entry over the models that took it; ES move in the trade's "
                                               "direction 15/30/60 min after the signal; best/worst excursion in 30 min")],
                                 columns=["Item", "Value"])),
        ("LEAD / LAG over every session minute: correlation with ES's past 5 min vs next 15 min (mirror vs lead)", ll),
        ("CORRELATIONS of each greek feature with the entries' outcomes (Spearman; per day and pooled)", tables["corr"]),
        ("BUCKETS: entries where the greek moved with / against the trade", tables["buckets"]),
        ("CANDIDATE FILTERS: skip entries against the greek, or take only entries with it (removing the entries, not "
         "re-simulating; ranked: helped on every day first)", tables["filters"]),
        ("ENTRIES (one row per distinct entry, features signed by the trade's direction)", ev.round(3) if len(ev) else ev),
        ("SUMMARY AND POINTS OF IMPROVEMENT", pts),
    ])
    series = [(i, COLORS[k % len(COLORS)]) for k, i in enumerate(top_ids)] + [("SHORT_HOLD", "#111827")]
    legend = "".join(f'<span style="color:{c};margin-right:14px">&#9632; {html.escape(i)} ({stats.set_index("model_id").total_usd[i]:,.0f} $)</span>'
                     for i, c in series)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Algo models {', '.join(days)}</title>
<style>body{{font:14px -apple-system,Segoe UI,sans-serif;margin:24px;color:#111827;max-width:1100px}}
table{{border-collapse:collapse;font-size:12px;margin:8px 0 20px}}td,th{{border:1px solid #e5e7eb;padding:4px 6px;text-align:right}}
th{{background:#f9fafb}}td:last-child{{text-align:left}}h2{{margin-top:28px}}li{{margin:6px 0}}</style></head><body>
<h1>Algo models over {len(days)} days: {', '.join(days)}</h1>
<p>{html.escape(summ.Value[2])}. {html.escape(costs.label)}. Account ${a.account:,.0f}.{' <b>SYNTHETIC DEMO DATA.</b>' if a.demo else ''}</p>
<h2>Equity curve (minute mark-to-market, after costs)</h2><div>{legend}</div>{svg_equity(eq, series, days)}
<p style="color:#6b7280">Dashed black: short the 09:30 open, cover at 16:00, every day. Dashed grey line: next day's open.</p>
<h2>Models</h2>{table_html(mt.drop(columns='rules').head(15))}
<h2>Top 10 trades</h2>{table_html(tt_out.drop(columns='Model') if len(tt_out) else tt_out)}
<h2>Greeks at the entry signals: summary</h2><ul>{''.join(f'<li>{html.escape(p)}</li>' for p in pts)}</ul>
<p>Details: greek_entries_{tag}.csv</p></body></html>"""
    (out / f"summary_{tag}.html").write_text(page)
    print(stats.head(8)[["model_id", "total_usd", "max_dd_usd"]].to_string(index=False))
    print("\n".join(pts))
    print(f"\nfiles: {out}/summary_{tag}.html, summary_{tag}.csv, greek_entries_{tag}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
