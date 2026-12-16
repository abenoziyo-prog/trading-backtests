"""Deep study of levels, time of day and context for the ES algo models (quant.live.level_study).

    python scripts/level_study.py --days 2026-12-14 2026-12-15 --archive data/schwab --root data/schwab/gex_cloud/rec

Levels: the 0DTE gamma flip, call and put walls, all-expiries vanna flip (the live map's snapshots), the prior-day
high / low, Asia (20:00-00:00) and London (02:00-05:00) highs / lows, overnight high / low, 15-min opening range,
VWAP. Rules tested on the 30 best base settings of the two-day comparison, one axis at a time, then the best of each
axis together. Writes reports/algo/levels_<first>_<last>/level_study_<first>_<last>.csv with:
  SUMMARY, POINTS
  LEVEL TESTS (summary and every test), TIME OF DAY
  TRADE CONTEXT (the base settings' trades by context at the signal bar)
  RULES (each rule against its own base setting), COMBINATIONS, TOP MODELS, TOP MODEL TRADES
IN-SAMPLE: the rules are picked and scored on the same days.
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
sys.path.insert(0, str(ROOT / "scripts"))

from quant.live import algo_models as am  # noqa: E402
from quant.live import algo_track as at  # noqa: E402
from quant.live import algo_twoday as tw  # noqa: E402
from quant.live import level_study as ls  # noqa: E402
from quant.live import levels as lv  # noqa: E402
from algo_two_day import write_sections  # noqa: E402

TOP_PER_AXIS = 3


def run(days, bars, greeks, spec, costs):
    models = {k: v[3] for k, v in spec.items()}
    runs = tw.run_days(days, bars, greeks, models, costs)
    ids = list(models)
    eq = tw.equity(runs, ids + ["SHORT_HOLD"], costs)
    return runs, tw.equity_stats(eq, ids + ["SHORT_HOLD"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", nargs="+", default=["2026-12-14", "2026-12-15"])
    ap.add_argument("--archive", default="data/schwab")
    ap.add_argument("--root", default="data/schwab/gex_cloud/rec")
    ap.add_argument("--bases", nargs="*", default=None, help="base setting ids (default: level_study.BASES)")
    a = ap.parse_args(argv)
    days = sorted(a.days)
    root = Path(a.root) if Path(a.root).is_absolute() else ROOT / a.root
    arch = Path(a.archive) if Path(a.archive).is_absolute() else ROOT / a.archive
    costs = am.Costs()

    bars, greeks, lvls = {}, {}, {}
    for d in days:
        bars[d] = am.load_bars(d, arch, rec=root)
        lvls[d] = lv.frame(bars[d], d, root)
        g = am.load_greeks(d, root)
        greeks[d] = lv.with_levels(g if g is not None and len(g) else None, lvls[d])
        have = [c for c in lv.ALL_LEVELS if lvls[d][c].notna().any()]
        first = lvls[d]["flip"].first_valid_index()
        print(f"{d}: levels {', '.join(have)}; dealer levels from {first:%H:%M}" if first is not None else f"{d}: no dealer levels")

    # 1. level tests and time of day
    ev = pd.concat([ls.events(bars[d], d, lvls[d]) for d in days], ignore_index=True)
    evs = ls.event_summary(ev)
    tod = pd.concat([ls.tod_profile(bars[d], d) for d in days], ignore_index=True)
    tod_w = tod.pivot(index="block", columns="day", values=["move_pts", "range_pts"])
    tod_w.columns = [f"{a_}_{b_}" for a_, b_ in tod_w.columns]
    tod_w = tod_w.reset_index()

    # 2. the base settings and every rule on them
    bases = {b: at._base(b) for b in (a.bases or ls.BASES)}
    spec = ls.rule_sets(bases)
    print(f"running {len(spec)} models x {len(days)} days ...")
    runs, stats = run(days, bars, greeks, spec, costs)
    sc = ls.score(stats, spec, days)

    # 2b. the new level entries (break / retest of a level)
    lmodels = {f"L{j + 1:04d}": m for j, m in enumerate(ls.level_models())}
    lspec = {k: (k, "level entry", m.family, m) for k, m in lmodels.items()}
    print(f"running {len(lspec)} level-entry models ...")
    lruns, lstats = run(days, bars, greeks, lspec, costs)
    ftab = ls.family_table(lstats, lmodels)
    ltop = lstats[lstats.model_id.isin(list(lmodels))].copy()
    ltop["rules"] = ltop.model_id.map(lambda k: am.describe(lmodels[k]))
    ltop = ltop.head(20)

    # 3. trade context of the base settings
    ctx = pd.concat([ls.trade_context(bars[d], d, greeks[d], runs[d]["trades"][runs[d]["trades"].model_id.isin(list(bases))],
                                      {k: spec[k][3] for k in bases}) for d in days if len(runs[d]["trades"])],
                    ignore_index=True)
    ctab = ls.context_table(ctx)

    # 4. the best rules of each axis together
    pick = {}
    for axis in ("entry filter", "exit", "sizing"):
        s = sc[(sc.axis == axis) & (sc.median_change_usd > 0) & (sc.rule != "tod:0000-2400")]   # not the control
        pick[axis] = ["none"] + list(s.rule.head(TOP_PER_AXIS))
    combo_spec = {}
    for bid, m in bases.items():
        combo_spec[bid] = (bid, "base", "none", m)
        for e, x, z in itertools.product(pick["entry filter"], pick["exit"], pick["sizing"]):
            if (e, x, z) == ("none", "none", "none") or [e, x, z].count("none") == 2:
                continue                                    # one-axis rules are in RULES already
            kw = {}
            if e != "none":
                kw["greek"] = e
            if x != "none":
                kw["dexit"] = x
            if z != "none":
                kw["lsize"] = z
            combo_spec[f"{bid}|{e}|{x}|{z}"] = (bid, "combination", f"entry={e}; exit={x}; size={z}", ls.with_(m, **kw))
    if len(combo_spec) > len(bases):
        print(f"running {len(combo_spec)} combinations ...")
        cruns, cstats = run(days, bars, greeks, combo_spec, costs)
        csc = ls.score(cstats, combo_spec, days)
        csc["words"] = csc.rule
    else:
        cruns, cstats, csc = {}, pd.DataFrame(columns=stats.columns), pd.DataFrame()

    # 5. top models over the days (distinct trade lists), with the base and short-and-hold for reference
    allspec = {**spec, **combo_spec, **lspec}
    st = pd.concat([stats, cstats[~cstats.model_id.isin(stats.model_id)], lstats[lstats.model_id != "SHORT_HOLD"]],
                   ignore_index=True)
    st = st[st.model_id != "SHORT_HOLD"].copy()
    st = st[~st.model_id.str.endswith("|S00")]          # the sizing control (2 contracts on every trade) is leverage, not a model
    st["base"] = st.model_id.map(lambda k: allspec[k][0])
    st["axis"] = st.model_id.map(lambda k: allspec[k][1])
    st["rule"] = st.model_id.map(lambda k: allspec[k][2])
    st["base_total_usd"] = st.base.map(stats.set_index("model_id").total_usd)        # level entries: no base (blank)
    st["rules"] = st.model_id.map(lambda k: am.describe(allspec[k][3]))
    trades = pd.concat([r["trades"] for rr in (runs, cruns, lruns) for r in rr.values() if len(r["trades"])], ignore_index=True)
    sedge = ls.sizing_edge(trades, spec)
    key = trades.groupby("model_id").apply(lambda g: "|".join(f"{x.side}{x.entry_t}{x.exit_t}{x.size}" for x in g.itertuples()),
                                           include_groups=False)
    st["key"] = st.model_id.map(key).fillna("")
    st = st.sort_values(["total_usd", "max_dd_usd"], ascending=False)
    top = st.drop_duplicates("key").head(25)
    sh = stats[stats.model_id == "SHORT_HOLD"].iloc[0]
    top_ids = list(top.model_id.head(3))
    tt = trades[trades.model_id.isin(top_ids)][["day", "model_id", "side", "size", "entry_t", "entry", "exit_t", "exit", "why", "pts", "usd"]]

    # 6. summary
    base_best = stats[stats.model_id.isin(list(bases))].iloc[0]
    pts = summary_points(sc, csc, evs, ctab, tod, stats, top, bases, days, sh, sedge, ftab, ltop)
    summary = pd.DataFrame([
        ("Days", ", ".join(days)),
        ("Sample", "IN-SAMPLE: the rules are written and scored on the same two days (both trend-down days)"),
        ("Costs", costs.label), ("Account $", "25,000"),
        ("Base settings", f"{len(bases)} (the best base settings of the two-day comparison)"),
        ("Rules tested", f"{len(ls.ENTRY_RULES)} entry filters, {len(ls.EXIT_RULES)} exits, {len(ls.SIZE_RULES)} sizing rules "
                         f"on each base setting; then {max(len(combo_spec) - len(bases), 0)} combinations of the best"),
        ("Best base setting", f"{base_best.model_id}: {base_best.total_usd:,.2f} $, max drawdown {base_best.max_dd_usd:,.2f} $"),
        ("Best model", f"{top.iloc[0].model_id}: {top.iloc[0].total_usd:,.2f} $, max drawdown {top.iloc[0].max_dd_usd:,.2f} $"),
        ("Short the open, hold to the close", f"{sh.total_usd:,.2f} $, max drawdown {sh.max_dd_usd:,.2f} $"),
        ("Dealer levels", "; ".join(f"{d} from {lvls[d]['flip'].first_valid_index():%H:%M}" for d in days
                                    if lvls[d]['flip'].first_valid_index() is not None)),
        ("Prior-day levels", "; ".join(f"{d}: {'yes' if lvls[d]['pdh'].notna().any() else 'no (contract roll)'}" for d in days)),
        ("Synthetic", "no"),
    ], columns=["Item", "Value"])
    out = ROOT / "reports" / "algo" / f"levels_{days[0]}_{days[-1]}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"level_study_{days[0]}_{days[-1]}.csv"
    keep = ["model_id", "axis", "rule", "base", "total_usd", "max_dd_usd"] + [f"pnl_{d}" for d in days] + ["base_total_usd", "rules"]
    write_sections(path, [
        ("SUMMARY", summary),
        ("POINTS", pts),
        ("LEVEL TESTS: per level and approach (points THROUGH the level after 15/30/60 min; > 0 = it kept going)", evs),
        ("TIME OF DAY: 30-minute blocks (net move and range, pts)", tod_w),
        ("TRADE CONTEXT: the base settings' trades by their context at the signal bar", ctab),
        ("RULES: each rule against its own base setting (ranked: improved on every day first)", sc),
        ("SIZING EDGE: per contract, the trades a sizing rule doubles vs the ones it leaves at 1 (all base settings)", sedge),
        ("COMBINATIONS of the best rules of each axis, against the base setting", csc),
        ("NEW LEVEL ENTRIES by family and level set (break = close through a support level; retest = back to a level "
         "and rejected)", ftab),
        ("NEW LEVEL ENTRIES: top 20 settings", ltop[["model_id", "total_usd", "max_dd_usd"] + [f"pnl_{d}" for d in days] + ["rules"]]),
        ("TOP 25 MODELS over the days (one row per distinct list of trades; drawdown on the minute equity; sizing rows "
         "trade 2 contracts on some entries, so compare them with SIZING EDGE)", top[keep]),
        (f"TRADES of the top 3 models ({', '.join(top_ids)})", tt),
        ("LEVEL TESTS: every test", ev),
    ])
    ctx.to_csv(out / f"trade_context_{days[0]}_{days[-1]}.csv", index=False)
    st[keep].to_csv(out / f"all_models_{days[0]}_{days[-1]}.csv", index=False)
    print("\n".join(pts))
    print(f"\nfiles: {path}\n       {out / f'trade_context_{days[0]}_{days[-1]}.csv'}\n       {out / f'all_models_{days[0]}_{days[-1]}.csv'}")
    return 0


def summary_points(sc, csc, evs, ctab, tod, stats, top, bases, days, sh, sedge, ftab, ltop) -> list[str]:
    pts = []
    for axis in ("entry filter", "exit", "sizing"):
        s = sc[sc.axis == axis]
        if len(s):
            b = s.iloc[0]
            w = s.sort_values("median_change_usd").iloc[0]
            pts.append(f"Best {axis}: {b.words} - improved its base setting on every day in {b.share_improved_every_day:.0%} of "
                       f"{b.settings} settings, median change {b.median_change_usd:+,.0f} $, median drawdown change "
                       f"{b.median_dd_change_usd:+,.0f} $. Worst: {w.words} ({w.median_change_usd:+,.0f} $).")
            n_ok = int(((s.median_change_usd > 0) & (s.share_improved_every_day >= 0.5)).sum())
            pts.append(f"  {n_ok} of {len(s)} {axis} rules improved the median setting and did so on every day at least half the time.")
    if len(sedge):
        ctrl = sedge[sedge.rule == "tod:0000-2400"]
        good = sedge[(sedge.rule != "tod:0000-2400") & (sedge.edge_usd_per_contract > 0) & (sedge.doubled_trades >= 20)]
        pts.append("Sizing per contract: " + ("; ".join(f"{r.rule} doubles {r.doubled_trades} trades at {r.avg_usd_per_contract_doubled:+,.0f} $ "
                                                       f"vs {r.avg_usd_per_contract_single:+,.0f} $ on the rest" for r in good.head(4).itertuples())
                                              or "no rule picks better trades than the ones it leaves")
                   + (f". Control (2 contracts on every trade): {ctrl.iloc[0].avg_usd_per_contract_doubled:+,.0f} $ per contract." if len(ctrl) else ""))
    if len(ftab):
        f = ftab.iloc[0]
        lt = ltop.iloc[0]
        pts.append(f"New level entries: best family / level set by median {f.family} on {f.levels} "
                   f"({f.share_profitable:.0%} of {f.settings} settings profitable, median {f.median_total_usd:,.0f} $); "
                   f"best single setting {lt.model_id} {lt.total_usd:,.0f} $ (max drawdown {lt.max_dd_usd:,.0f} $).")
    if not len(csc):
        pts.append("Combinations: none to test - no entry filter and no exit improved the median base setting, so only "
                   "the sizing rules stand on their own.")
    if len(csc):
        b = csc.iloc[0]
        pts.append(f"Best combination: {b.rule} - improved on every day in {b.share_improved_every_day:.0%} of settings, median change "
                   f"{b.median_change_usd:+,.0f} $.")
    t = top.iloc[0]
    pts.append(f"Top model {t.model_id}: {t.total_usd:,.0f} $ (base {t.base_total_usd:,.0f} $), max drawdown {t.max_dd_usd:,.0f} $; "
               f"short-and-hold {sh.total_usd:,.0f} $.")
    for col in ("flip_side", "room_bin", "ext_bin", "block"):
        c = ctab[ctab.context == col]
        if len(c) > 1:
            pts.append(f"Base-setting trades by {col}: " + "; ".join(f"{r.value}: {r.trades} trades, avg {r.avg_usd:+,.0f} $, "
                                                                       f"win {r.win_rate:.0%}" for r in c.itertuples()))
    if len(evs):
        held = evs[evs.holds > evs.breaks]
        broke = evs[evs.breaks > evs.holds]
        pts.append("Levels that held more than they broke: " + (", ".join(f"{r.level} ({r.approach}, {r.holds}/{r.tests})" for r in held.itertuples()) or "none"))
        pts.append("Levels that broke more than they held: " + (", ".join(f"{r.level} ({r.approach}, {r.breaks}/{r.tests})" for r in broke.itertuples()) or "none"))
    pts.append("Both days are trend-down days and in-sample: a rule that helps here must still be checked on the days ahead "
               "(scripts/algo_track.py) before it is trusted.")
    return pts


if __name__ == "__main__":
    sys.exit(main())
