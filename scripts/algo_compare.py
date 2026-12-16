"""Two versions of the algo sweep over the same days, side by side:

  WITHOUT greek filters   the base settings, plus charm sizing and charm exits (no greek entry filters, no greek exits)
  WITH greek filters      the same, plus every greek entry filter and greek exit of the sweep on the same settings

    python scripts/algo_compare.py --days 2026-12-14 2026-12-15 --archive data/schwab --root data/schwab/gex_cloud/rec
    python scripts/algo_compare.py --demo                     # SYNTHETIC data, to see the output

How: every base setting of the sweep runs on every day; the best --top settings by their total over all the days
(one per distinct result) get the charm sizing / exits and the greek filters / exits; everything runs on every day.
Both versions are therefore picked on the same days they are scored on (IN-SAMPLE). The "with" version tries many more
variants, so its best row is lifted by choice alone: read the per-setting tables (median change, share improved on
every day) before the best rows.

Writes reports/algo/compare_<first>_<last>/ (or --out):
  compare_<first>_<last>.csv    for Google Sheets: SUMMARY, POINTS, TOP 20 MODELS of each version, CHARM SIZING AND
                                EXITS, GREEK FILTERS AND EXITS, PER BASE SETTING, TOP 10 TRADES of each version,
                                EQUITY every 5 min
  compare_<first>_<last>.html   the equity curve of the best model of each version and of short-and-hold, the summary
"""
from __future__ import annotations

import argparse
import html
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from quant.live import algo_models as am  # noqa: E402
from quant.live import algo_twoday as tw  # noqa: E402
from algo_two_day import svg_equity, table_html, write_sections  # noqa: E402

V_NO, V_WITH = "WITHOUT greek filters", "WITH greek filters"


def _sweep_day(args):
    bars, day, greeks, models, ids, costs = args
    res, tr = am.sweep(bars, day, greeks=greeks, models=models, ids=ids, costs=costs)
    return day, res, tr


def run_all(days, bars, greeks, models: dict, costs, workers: int):
    """{day: (res, trades)} of `models` on every day (one process per day)."""
    ids = list(models)
    jobs = [(bars[d], d, greeks.get(d), [models[i] for i in ids], ids, costs) for d in days]
    if workers > 1 and len(days) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(days))) as ex:
            out = list(ex.map(_sweep_day, jobs))
    else:
        out = [_sweep_day(j) for j in jobs]
    return {d: (r, t) for d, r, t in out}


def wide(days, per_day: dict) -> pd.DataFrame:
    """One row per model: net $ and trades per day, total, worst day."""
    parts = []
    for d in days:
        r = per_day[d][0][["model_id", "net_usd", "trades"]].rename(columns={"net_usd": f"pnl_{d}", "trades": f"trades_{d}"})
        parts.append(r.set_index("model_id"))
    w = pd.concat(parts, axis=1)
    pnl = w[[f"pnl_{d}" for d in days]]
    w["total_usd"] = pnl.sum(axis=1).round(2)
    w["trades"] = w[[f"trades_{d}" for d in days]].sum(axis=1)
    w["worst_day_usd"] = pnl.min(axis=1)
    w["days_up"] = (pnl > 0).sum(axis=1)
    return w.reset_index()


def pick_top(w: pd.DataFrame, days, n: int) -> list[str]:
    """The best n settings by total, one per distinct result (same PnL and trades on every day)."""
    key = w[[f"pnl_{d}" for d in days] + [f"trades_{d}" for d in days]].round(2).astype(str).agg("|".join, axis=1)
    w = w.assign(_k=key)
    w = w[w.trades > 0].sort_values("total_usd", ascending=False, kind="stable").drop_duplicates("_k")
    return list(w.model_id.head(n))


def effect_table(w: pd.DataFrame, days, by: list[str], words) -> pd.DataFrame:
    """Each variant against its own base setting: share improved over the days and on every day, median change."""
    g = w[w.base_total.notna()].copy()
    if g.empty:
        return pd.DataFrame()
    g["chg"] = g.total_usd - g.base_total
    for d in days:
        g[f"chg_{d}"] = g[f"pnl_{d}"] - g[f"base_{d}"]
    g["both"] = np.all([g[f"chg_{d}"] > 0 for d in days], axis=0)
    agg = dict(settings=("chg", "size"), share_improved=("chg", lambda x: round(float((x > 0).mean()), 3)),
               share_improved_every_day=("both", lambda x: round(float(x.mean()), 3)),
               median_change_usd=("chg", "median"), **{f"median_change_{d}": (f"chg_{d}", "median") for d in days},
               median_total_usd=("total_usd", "median"), best_total_usd=("total_usd", "max"), max_trades=("trades", "max"))
    out = g.groupby(by).agg(**agg).reset_index()
    out = out[out.max_trades > 0].drop(columns="max_trades")       # never-true filters say nothing
    for c in out.columns:
        if c.startswith("median_"):
            out[c] = out[c].round(2) + 0.0
    out.insert(len(by), "rule", [words(*r) for r in out[by].itertuples(index=False)])
    return out.sort_values(["share_improved_every_day", "median_change_usd"], ascending=False, ignore_index=True)


def distinct_rows(w: pd.DataFrame, trades_key: dict) -> pd.DataFrame:
    w = w.assign(_k=w.model_id.map(trades_key).fillna(""))
    return w[w.trades > 0].sort_values("total_usd", ascending=False, kind="stable").drop_duplicates("_k").drop(columns="_k")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", nargs="+", default=["2026-12-14", "2026-12-15"])
    ap.add_argument("--archive", default="data/schwab", help="folder with ES_1min.parquet (fills minutes not recorded)")
    ap.add_argument("--root", default="data/schwab/gex_cloud/rec", help="recorder folder: greeks and recorded ES bars")
    ap.add_argument("--top", type=int, default=am.OVERLAY_TOP, help="base settings that get the charm and greek variants")
    ap.add_argument("--account", type=float, default=25_000)
    ap.add_argument("--workers", type=int, default=2, help="processes (one day each)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--demo", action="store_true", help="synthetic bars and greeks, a small grid")
    a = ap.parse_args(argv)
    days = sorted(a.days)
    costs = am.Costs()

    if a.demo:
        bars, greeks = tw.synthetic_runs(tuple(days))
        base_list = [m for m in am.grid() if m.lens in (am.MA_SETS[0], am.MA_SETS[1])][::6]
        a.top = min(a.top, 12)
    else:
        root = Path(a.root) if Path(a.root).is_absolute() else ROOT / a.root
        arch = Path(a.archive) if Path(a.archive).is_absolute() else ROOT / a.archive
        bars, greeks = {}, {}
        for d in days:
            try:
                bars[d] = am.load_bars(d, arch, rec=root)
            except FileNotFoundError as exc:
                print(exc)
                return 1
            g = am.load_greeks(d, root)
            greeks[d] = g if g is not None and len(g) else None
            print(f"{d}: {len(bars[d]):,} bars, greeks {'none' if greeks[d] is None else f'{len(greeks[d])} minutes'}"
                  + ("" if greeks[d] is None or "charm" in greeks[d] else " (no charm recorded)"))
        base_list = am.grid()
    base = {f"B{j + 1:05d}": m for j, m in enumerate(base_list)}
    print(f"stage 1: {len(base):,} base settings on {len(days)} days ...", flush=True)
    s1 = run_all(days, bars, greeks, base, costs, a.workers)
    w1 = wide(days, s1)
    top = pick_top(w1, days, a.top)

    # greeks recorded on every day (a filter on a greek missing on a day would block that whole day)
    cols = None
    for d in days:
        g = greeks.get(d)
        c = {x for x in g.columns if g[x].notna().any()} if g is not None else set()
        cols = c if cols is None else cols & c
    cols = cols or set()
    has_charm = all(am.charm_z(greeks.get(d)) for d in days)
    charm_m, greek_m, base_of = {}, {}, {}
    for bid in top:
        if has_charm:
            for m in am.charm_overlay([base[bid]]):
                k = f"C{len(charm_m) + 1:05d}"
                charm_m[k], base_of[k] = m, bid
        for m in am.overlay([base[bid]], cols) if cols else []:
            k = f"G{len(greek_m) + 1:05d}"
            greek_m[k], base_of[k] = m, bid
    extra = {**charm_m, **greek_m}
    print(f"stage 2: on the best {len(top)} base settings, {len(charm_m):,} charm variants and {len(greek_m):,} greek "
          f"filter / exit variants on {len(days)} days ...", flush=True)
    s2 = run_all(days, bars, greeks, extra, costs, a.workers) if extra else {d: (pd.DataFrame(columns=["model_id", "net_usd", "trades"]), pd.DataFrame()) for d in days}

    models = {**{b: base[b] for b in top}, **extra}
    w = pd.concat([w1[w1.model_id.isin(top)], wide(days, s2) if extra else pd.DataFrame()], ignore_index=True)
    w["base_id"] = w.model_id.map(lambda i: base_of.get(i, i))
    b_tot = w1.set_index("model_id")
    w["base_total"] = np.where(w.model_id.isin(base_of), w.base_id.map(b_tot.total_usd), np.nan)
    for d in days:
        w[f"base_{d}"] = w.base_id.map(b_tot[f"pnl_{d}"])
    w["version"] = np.where(w.model_id.str.startswith("G"), V_WITH + " only", "both versions")
    mm = w.model_id.map(models)
    w["family"] = [m.family for m in mm]
    w["timeframe"] = [f"{m.tf}m" for m in mm]
    w["side"] = [m.side for m in mm]
    w["charm_size"] = [m.csize for m in mm]
    w["charm_exit"] = [m.cexit for m in mm]
    w["greek_filter"] = [m.greek for m in mm]
    w["greek_exit"] = [m.gexit for m in mm]
    w["rules"] = [am.describe(m) for m in mm]

    trades = pd.concat([pd.concat([s1[d][1][s1[d][1].model_id.isin(top)] if len(s1[d][1]) else s1[d][1],
                                   s2[d][1]], ignore_index=True).assign(day=d) for d in days], ignore_index=True)
    if len(trades):
        sz = trades["size"].astype(str) if "size" in trades else ""
        tkey = trades.assign(_k=trades.day + trades.side + trades.entry_t + trades.exit_t + sz).groupby("model_id")._k.agg("|".join).to_dict()
    else:
        tkey = {}
    in_no = ~w.model_id.str.startswith("G")
    vers = {V_NO: distinct_rows(w[in_no], tkey), V_WITH: distinct_rows(w, tkey)}

    # minute equity (mark-to-market, joined across days) for the best 20 of each version and short-hold
    best_ids = list(dict.fromkeys([*vers[V_NO].model_id.head(20), *vers[V_WITH].model_id.head(20)]))
    runs = tw.run_days(days, bars, greeks, {i: models[i] for i in best_ids}, costs) if best_ids else {}
    eq = tw.equity(runs, best_ids + ["SHORT_HOLD"], costs) if runs else pd.DataFrame()
    st = tw.equity_stats(eq, best_ids + ["SHORT_HOLD"]).set_index("model_id") if len(eq) else pd.DataFrame()
    sh = st.loc["SHORT_HOLD"] if len(st) else None

    def model_rows(v: pd.DataFrame, n: int = 20) -> pd.DataFrame:
        v = v.head(n)
        out = pd.DataFrame({"Model ID": v.model_id, "Base setting": v.base_id, "Model type": v.family,
                            "Timeframe": v.timeframe, "Side": v.side, "Charm size": v.charm_size,
                            "Charm exit": v.charm_exit, "Greek filter": v.greek_filter, "Greek exit": v.greek_exit,
                            "Trades": v.trades, **{f"PnL $ {d}": v[f"pnl_{d}"] for d in days},
                            "Total PnL $": v.total_usd,
                            "Max drawdown $ (minute equity)": v.model_id.map(st.max_dd_usd) if len(st) else np.nan,
                            "Return % of account": (v.total_usd / a.account * 100).round(2),
                            "Base setting total $": v.base_id.map(b_tot.total_usd), "Rules": v.rules})
        return out.reset_index(drop=True)

    def top_trades(v: pd.DataFrame) -> pd.DataFrame:
        t = trades[trades.model_id.isin(set(v.model_id))].copy()
        if t.empty:
            return pd.DataFrame()
        t["_k"] = (t.side + pd.to_datetime(t.entry_t).dt.floor("15min").astype(str)
                   + pd.to_datetime(t.exit_t).dt.floor("15min").astype(str))
        t = t.sort_values("usd", ascending=False, kind="stable").drop_duplicates("_k").head(10)
        return pd.DataFrame({"#": range(1, len(t) + 1), "Day": t.day, "Model ID": t.model_id, "Side": t.side,
                             "Contracts": t["size"] if "size" in t else 1, "Entry time": t.entry_t,
                             "Entry price": t.entry.round(2), "Exit time": t.exit_t, "Exit price": t.exit.round(2),
                             "Exit reason": t.why, "Points": t.pts.round(2), "PnL $": t.usd.round(2),
                             "Model": t.model_id.map(w.set_index("model_id").rules)})

    ce = effect_table(w[w.model_id.str.startswith("C")], days, ["charm_size", "charm_exit"],
                      lambda s, x: " and ".join(am.charm_words(am.Model("x", csize=s, cexit=x))))
    ge = effect_table(w[w.model_id.str.startswith("G")], days, ["greek_filter", "greek_exit"],
                      lambda f, x: "; ".join(p for p in ((f"enter only when {am.greek_words(f)}" if f != "none" else ""),
                                                          (f"exit when net {x} turns against over 5 min" if x != "none" else "")) if p))

    # per base setting: base, best / median charm variant, best / median greek variant
    pb = []
    for bid in top[:30]:
        r = w[w.base_id == bid]
        c, g = r[r.model_id.str.startswith("C")], r[r.model_id.str.startswith("G") & (r.trades > 0)]
        pb.append({"Base setting": bid, "Model type": base[bid].family, "Base total $": b_tot.total_usd[bid],
                   "Best charm variant $": c.total_usd.max() if len(c) else np.nan,
                   "Best charm variant": c.loc[c.total_usd.idxmax(), "model_id"] if len(c) else "",
                   "Median charm variant $": round(float(c.total_usd.median()), 2) if len(c) else np.nan,
                   "Best greek filter variant $": g.total_usd.max() if len(g) else np.nan,
                   "Best greek filter variant": g.loc[g.total_usd.idxmax(), "model_id"] if len(g) else "",
                   "Median greek filter variant $": round(float(g.total_usd.median()), 2) if len(g) else np.nan,
                   "Rules": am.describe(base[bid])})
    pb = pd.DataFrame(pb)

    def vsum(name: str, v: pd.DataFrame, ids_in: pd.Series) -> list[tuple]:
        all_rows = w[ids_in]
        b = v.iloc[0] if len(v) else None
        dd = st.max_dd_usd.get(b.model_id, np.nan) if (b is not None and len(st)) else np.nan
        return [(f"{name}: settings tested", f"{len(all_rows):,} ({len(top)} base settings and their variants)"),
                (f"{name}: profitable over the days", f"{int((all_rows.total_usd > 0).sum()):,} of {len(all_rows):,}"),
                (f"{name}: best model", "" if b is None else f"{b.model_id} ({b.family}, {b.timeframe}): {b.total_usd:,.2f} $ "
                 f"({', '.join(f'{d[5:]} {b[f'pnl_{d}']:,.0f}' for d in days)}), max drawdown {dd:,.2f} $"),
                (f"{name}: average of the top 10 (distinct)", f"{v.total_usd.head(10).mean():,.2f} $" if len(v) else "")]

    summ = [("Days", ", ".join(days)), ("Sample", "IN-SAMPLE: the settings are picked and scored on the same days"),
            ("Costs", costs.label), ("Account $", f"{a.account:,.0f}"),
            ("Best base setting (no greeks at all)", f"{top[0]}: {b_tot.total_usd[top[0]]:,.2f} $" if top else ""),
            *vsum(V_NO, vers[V_NO], in_no), *vsum(V_WITH, vers[V_WITH], pd.Series(True, index=w.index)),
            ("Short the open, hold to the close", "" if sh is None else f"{sh.total_usd:,.2f} $, max drawdown {sh.max_dd_usd:,.2f} $"),
            ("Charm recorded on every day", "yes" if has_charm else "NO: no charm variants"),
            ("Synthetic", "YES - demo data" if a.demo else "no")]
    summ = pd.DataFrame(summ, columns=["Item", "Value"])

    pts = []
    if len(vers[V_NO]) and len(vers[V_WITH]):
        bn, bw = vers[V_NO].iloc[0], vers[V_WITH].iloc[0]
        gap = bw.total_usd - bn.total_usd
        pts.append(f"Best model: {V_WITH} {bw.total_usd:,.0f} $ vs {V_NO} {bn.total_usd:,.0f} $ ({gap:+,.0f} $). The WITH "
                   f"version tries {len(greek_m):,} more variants, so part of any gap is choice alone.")
    for name, tab in (("charm sizing / exit", ce), ("greek filter / exit", ge)):
        if len(tab):
            r = tab.iloc[0]
            n_ok = int(((tab.share_improved_every_day >= 0.5) & (tab.median_change_usd > 0)).sum())
            pts.append(f"Best {name}: {r.rule} - improved its base setting on every day in {r.share_improved_every_day:.0%} "
                       f"of {int(r.settings)} settings, median change {r.median_change_usd:+,.0f} $. {n_ok} of {len(tab)} "
                       f"{name} settings improved the median setting and did so on every day at least half the time.")
            worst = tab.sort_values("median_change_usd").iloc[0]
            pts.append(f"Worst {name}: {worst.rule} - median change {worst.median_change_usd:+,.0f} $.")
    if sh is not None and len(vers[V_NO]):
        n_beat = int((vers[V_NO].total_usd > sh.total_usd).sum())
        pts.append(f"{n_beat} distinct models {V_NO} beat short-and-hold ({sh.total_usd:,.0f} $). With only trend-down "
                   "days, beating it is the bar; a chop or up day is needed to tell skill from the trend.")
    pts.append("Charm sizing doubles the contracts, so its PnL and its drawdowns grow together: compare the drawdown "
               "column, not only the PnL.")

    tag = f"{days[0]}_{days[-1]}" + ("-DEMO" if a.demo else "")
    out = Path(a.out) if a.out else ROOT / "reports" / "algo" / f"compare_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    rn = {"rule": "Rule", "settings": "Settings tested", "share_improved": "Share improved (all days together)",
          "share_improved_every_day": "Share improved on every day", "median_change_usd": "Median change $ (all days)",
          "median_total_usd": "Median total $", "best_total_usd": "Best total $",
          **{f"median_change_{d}": f"Median change $ {d}" for d in days}}
    curve = []
    if len(eq):
        curve = [x for x in (vers[V_NO].model_id.iloc[0] if len(vers[V_NO]) else None,
                             vers[V_WITH].model_id.iloc[0] if len(vers[V_WITH]) else None) if x]
        curve = list(dict.fromkeys(curve))
    ev5 = eq[eq.minute % 5 == 4][["time"] + curve + ["SHORT_HOLD"]].round(2) if len(eq) else pd.DataFrame()
    write_sections(out / f"compare_{tag}.csv", [
        ("SUMMARY", summ),
        ("POINTS", pts),
        (f"TOP 20 MODELS - {V_NO} (base settings + charm sizing / exits; one row per distinct list of trades)", model_rows(vers[V_NO])),
        (f"TOP 20 MODELS - {V_WITH} (adds the greek entry filters and greek exits)", model_rows(vers[V_WITH])),
        ("CHARM SIZING AND EXITS: each against its own base setting (ranked: improved on every day first)",
         ce.rename(columns={**rn, "charm_size": "Charm size", "charm_exit": "Charm exit"})),
        ("GREEK FILTERS AND EXITS: each against its own base setting (ranked: improved on every day first)",
         ge.rename(columns={**rn, "greek_filter": "Greek filter", "greek_exit": "Greek exit"})),
        ("PER BASE SETTING (best 30): base vs its charm and greek-filter variants", pb),
        (f"TOP 10 TRADES - {V_NO}", top_trades(vers[V_NO])),
        (f"TOP 10 TRADES - {V_WITH}", top_trades(vers[V_WITH])),
        ("EQUITY every 5 minutes ($, after costs, days joined): best of each version and short-and-hold", ev5),
    ])
    if len(eq):
        colors = ("#2563eb", "#d97706")
        series = [(i, colors[k]) for k, i in enumerate(curve)] + [("SHORT_HOLD", "#111827")]
        lab = {curve[0]: V_NO} if curve else {}
        if len(curve) > 1:
            lab[curve[1]] = V_WITH
        else:
            lab[curve[0]] = "best of both versions"
        legend = "".join(f'<span style="color:{c};margin-right:14px">&#9632; {html.escape(i)} {html.escape(lab.get(i, "short and hold"))} '
                         f'({st.total_usd[i]:,.0f} $)</span>' for i, c in series)
        page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Greek filters vs none {', '.join(days)}</title>
<style>body{{font:14px -apple-system,Segoe UI,sans-serif;margin:24px;color:#111827;max-width:1100px}}
table{{border-collapse:collapse;font-size:12px;margin:8px 0 20px}}td,th{{border:1px solid #e5e7eb;padding:4px 6px;text-align:right}}
th{{background:#f9fafb}}td:first-child{{text-align:left}}li{{margin:6px 0}}</style></head><body>
<h1>With vs without greek filters: {', '.join(days)}</h1>
<p>{html.escape(summ.Value[1])}. {html.escape(costs.label)}.{' <b>SYNTHETIC DEMO DATA.</b>' if a.demo else ''}</p>
<h2>Equity curve (minute mark-to-market, after costs)</h2><div>{legend}</div>{svg_equity(eq, series, days)}
<h2>Summary</h2>{table_html(summ)}<h2>Points</h2><ul>{''.join(f'<li>{html.escape(p)}</li>' for p in pts)}</ul>
<h2>Charm sizing and exits (top 10)</h2>{table_html(ce.drop(columns=['charm_size', 'charm_exit']).head(10) if len(ce) else ce)}
<h2>Greek filters and exits (top 10)</h2>{table_html(ge.drop(columns=['greek_filter', 'greek_exit']).head(10) if len(ge) else ge)}
<p>Details: compare_{tag}.csv</p></body></html>"""
        (out / f"compare_{tag}.html").write_text(page)
    print(summ.to_string(index=False))
    print("\n".join(pts))
    print(f"\nfiles: {out}/compare_{tag}.csv" + (f", compare_{tag}.html" if len(eq) else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
