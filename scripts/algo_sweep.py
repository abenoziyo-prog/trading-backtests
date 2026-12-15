"""Sweep systematic ES models (VWAP, EMA/WMA, VWAP SD bands, dealer greeks) over one day on 1- and 5-minute bars and
write what each setting would have made after costs. quant.live.algo_models has the rules and the fill model.

    python scripts/algo_sweep.py --day 2026-12-14 --archive data/yahoo --root data/schwab/gex_cloud/rec
    python scripts/algo_sweep.py --day 2026-12-14 --archive data/yahoo          # no greek filters
    python scripts/algo_sweep.py --day 2026-12-15 --archive data/yahoo --root data/schwab/gex_cloud/rec \
        --replay reports/algo/2026-12-14/top_models.csv     # OUT-OF-SAMPLE: re-run the 12-14 winners, unchanged
    python scripts/algo_sweep.py --demo                                          # SYNTHETIC bars, to see the output

Writes to reports/algo/<day>/ (or --out):
  algo_<day>.csv   ONE comma-separated file for Google Sheets (File > Import), in sections:
                   SUMMARY; HINDSIGHT TARGET (max PnL with at most 1..5 trades, perfect foresight: the ceiling);
                   TOP 20 MODELS (identical trade lists shown once; % of the 3-trade hindsight best);
                   BEST MODEL OF EACH TYPE; TOP 10 TRADES; TRADES OF THE MODELS ABOVE (PnL, running balance);
                   GREEK FILTERS AND EXITS (does adding each one help the same setting?); GREEK REGIMES (ES moves
                   per greek configuration, lead/lag check); NESTED MODELS (one model per time window, handing
                   over to the next: the best schedule for 15 / 30 / 60-minute windows and 0..5 handovers, chosen
                   from the top 40 distinct models + the best of each type, and FLAT); MODELS USED IN THE
                   SCHEDULES; HANDOVER MATRIX (model A, then model B at the best 15-min mark, top 12, with the
                   handover times); MODEL TYPES
  schedules.csv    the nested schedules, so --replay re-runs them on another day
  models.csv, top_models.csv, families.csv, trades.csv   the raw tables

Model types: swing (stop-and-reverse on the MA crosses: short, flip long, re-short), stack_vwap, regime_cross,
pullback, band_break, orb_vwap. With --root, the best 150 base settings are re-run with every greek filter (level
sign, or 5-minute change with / against the trade, alone or paired, e.g. gamma negative and vega negative) and every
greek exit (leave when a greek's 5-minute change turns against the trade).

ONE DAY IS ONE SAMPLE. Picking the best of thousands of settings on the day they are scored is curve fitting: every
row is in-sample and descriptive. Read families.csv (is the median setting profitable?) before any single row, and
re-run the winners on days they were not picked on before trusting them.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant.live import algo_combo as combo  # noqa: E402
from quant.live import algo_models as am  # noqa: E402



def add_pnl(trades: pd.DataFrame, account: float) -> pd.DataFrame:
    """Trades with pnl_usd (after costs), pnl_pct of the account, and per model the running PnL and balance."""
    t = trades.rename(columns={"usd": "pnl_usd"}).copy()
    t["pnl_usd"] = t.pnl_usd.round(2)
    t["pnl_pct"] = (t.pnl_usd / account * 100).round(3)
    t["trade_no"] = t.groupby("model_id").cumcount() + 1
    t["cum_pnl_usd"] = t.groupby("model_id").pnl_usd.cumsum().round(2)
    t["balance_usd"] = (account + t.cum_pnl_usd).round(2)
    return t


def distinct(res: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """res with a `trade_list` key; many settings produce the very same trades, so ranked lists keep one row each."""
    if not len(trades):
        return res.assign(trade_list="")
    key = trades.groupby("model_id").apply(lambda t: "|".join(t.side + t.entry_t + t.exit_t), include_groups=False)
    return res.assign(trade_list=res.model_id.map(key).fillna(""))


def model_table(df: pd.DataFrame, account: float, target: float) -> pd.DataFrame:
    pct = lambda usd: round(usd / account * 100, 2)  # noqa: E731
    return pd.DataFrame({
        "Rank": df["rank"], "Model ID": df.model_id, "Model type": df.family, "Timeframe": df.timeframe,
        "Side": df.side, "Greek filter": df.greek_filter, "Greek exit": df.greek_exit, "Rules": df.description,
        "Trades": df.trades, "Wins": df.wins, "Win rate %": (df.win_rate * 100).round(1), "Net PnL $": df.net_usd,
        "% of hindsight best (3 trades)": (df.net_usd / target * 100).round(1) if target > 0 else np.nan,
        "Return % of account": df.net_usd.map(pct), "Ending balance $": (account + df.net_usd).round(2),
        "Max drawdown $": df.max_dd_usd, "Max drawdown % of account": df.max_dd_usd.map(pct),
        "Profit factor": df.profit_factor.map(lambda v: "no losses" if v == np.inf else v),
        "First entry": df.first_entry, "Last exit": df.last_exit,
        **({"PnL $ on the day it was picked": df.picked_day_net_usd} if "picked_day_net_usd" in df else {})})


def greek_effect(res: pd.DataFrame) -> pd.DataFrame:
    """Each greek filter / exit against the very same setting without it: how often it raised the PnL, and by how much."""
    g = res[(res.greek_filter != "none") | (res.greek_exit != "none")]
    if g.empty:
        return pd.DataFrame()
    base = res[(res.greek_filter == "none") & (res.greek_exit == "none")].set_index("base_params").net_usd
    g = g.assign(base_usd=g.base_params.map(base)).dropna(subset=["base_usd"])
    g = g.assign(diff=g.net_usd - g.base_usd)
    out = g.groupby(["greek_filter", "greek_exit"]).agg(
        settings=("diff", "size"), share_improved=("diff", lambda x: round(float((x > 0).mean()), 3)),
        median_change_usd=("diff", "median"), best_net_usd=("net_usd", "max"), max_trades=("trades", "max")).reset_index()
    # a filter that was never true on the day (e.g. gamma positive when gamma stayed negative) blocks every trade:
    # it says nothing about the greek, so it is left out
    out = out[out.max_trades > 0].drop(columns="max_trades")
    out["greek_filter"] = out.greek_filter.map(lambda x: am.greek_words(x) if x != "none" else "none")
    return out.sort_values("median_change_usd", ascending=False, ignore_index=True)


N_CANDIDATES = 40          # distinct top models that the nested schedules choose from (plus the best of each type)
N_MATRIX = 12              # models in the A-then-B handover matrix


def candidates(res: pd.DataFrame, trades: pd.DataFrame, n: int = N_CANDIDATES) -> pd.DataFrame:
    d = distinct(res, trades)
    d = d[d.trades > 0].drop_duplicates("trade_list")
    d["uses_greeks"] = (d.greek_filter != "none") | (d.greek_exit != "none")
    per = d.drop_duplicates(["family", "timeframe", "side", "uses_greeks"])
    return pd.concat([d.head(n), per]).drop_duplicates("model_id").sort_values("net_usd", ascending=False)


def nested_sections(bars, day, res, trades, cands, costs, account, target, replay_plans=None):
    """The nested-model sections: best schedules (or, in a replay, the pick day's schedules re-run), the A-then-B
    matrix. Returns (sections, schedules table to save)."""
    tfs = {r.model_id: int(str(r.timeframe).rstrip("m")) for r in res.itertuples()}
    paths = combo.model_paths(bars, day, trades[trades.model_id.isin(cands.model_id)], tfs, costs)
    for m in cands.model_id:                       # a model with no trades on this day sits flat
        paths.setdefault(m, paths[combo.FLAT])
    best_single = float(cands.net_usd.max()) if len(cands) else 0.0
    pct = lambda usd: round(usd / account * 100, 2)  # noqa: E731
    sections = []
    if replay_plans is not None:
        rows = []
        for r in replay_plans.itertuples():
            plan = combo.plan_from_text(r.schedule)
            if any(m not in paths for _, _, m in plan):
                continue
            x = combo.schedule_pnl(paths, plan, costs)
            rows.append({"Window grid (min)": r.grid_min, "Handovers": r.handovers, "Schedule": r.schedule,
                         "Net PnL $": x["net_usd"], "Return % of account": pct(x["net_usd"]),
                         "Max drawdown $": x["max_dd_usd"], "Contracts traded": x["contracts_traded"],
                         "PnL $ on the day it was picked": r.net_usd})
        sections.append(("NESTED MODELS REPLAYED: the schedules picked on the earlier day, unchanged, on this day",
                         pd.DataFrame(rows)))
        return sections, pd.DataFrame()
    sch = combo.best_schedules(paths, grids=(15, 30, 60), max_switches=5, costs=costs)
    sch["schedule"] = sch.plan.map(combo.plan_text)
    sch = sch.sort_values(["net_usd", "max_dd_usd"], ascending=[False, False], ignore_index=True)
    sections.append(("NESTED MODELS: best schedule of models by time window (one contract; at a handover the old "
                     "model's position is closed and the new model's opened at that minute's open). PICKED WITH "
                     "HINDSIGHT on this day: replay before trusting", pd.DataFrame({
                         "Window grid (min)": sch.grid_min, "Max handovers allowed": sch.max_handovers,
                         "Handovers used": sch.handovers, "Schedule": sch.schedule, "Net PnL $": sch.net_usd,
                         "% of hindsight best (3 trades)": (sch.net_usd / target * 100).round(1) if target > 0 else np.nan,
                         "Return % of account": sch.net_usd.map(pct), "Max drawdown $": sch.max_dd_usd,
                         "PnL / max drawdown": (sch.net_usd / sch.max_dd_usd.abs().replace(0, np.nan)).round(1),
                         "Contracts traded": sch.contracts_traded,
                         "Gain vs best single model $": (sch.net_usd - best_single).round(2)})))
    used = sorted({m for plan in sch.plan for _, _, m in plan} - {combo.FLAT})
    desc = res.set_index("model_id")
    sections.append(("MODELS USED IN THE SCHEDULES", pd.DataFrame({
        "Model ID": used, "Rules": [desc.description.get(m, "") for m in used],
        "Alone: net PnL $": [desc.net_usd.get(m, np.nan) for m in used],
        "Alone: max drawdown $": [desc.max_dd_usd.get(m, np.nan) for m in used]})))
    ids = list(cands.model_id.head(N_MATRIX))
    pnl, when = combo.handoff_matrix(paths, ids, grid=15, costs=costs)
    mat = pnl.round(0).reset_index().rename(columns={"index": "First model (row), then model (column)"})
    sections.append(("HANDOVER MATRIX, NET PnL $: run the row model, hand over to the column model at the best "
                     "15-minute mark (diagonal = the model alone)", mat))
    tm = when.reset_index().rename(columns={"index": "First model (row), then model (column)"})
    sections.append(("HANDOVER MATRIX, TIME OF THE HANDOVER (ET)", tm))
    keep = sch[["grid_min", "max_handovers", "handovers", "schedule", "net_usd", "max_dd_usd", "contracts_traded"]]
    return sections, keep


def write_sheet(path: Path, day: str, account: float, costs, bench: pd.DataFrame, res: pd.DataFrame,
                fam: pd.DataFrame, trades: pd.DataFrame, hind: pd.DataFrame, hind_tr: pd.DataFrame,
                regimes: pd.DataFrame, n_top: int = 10, n_models: int = 20, extra: list | None = None) -> pd.DataFrame:
    """One comma-separated file in titled sections, each with its own header row, separated by a blank row.
    Returns the model rows whose trades are listed."""
    pct = lambda usd: round(usd / account * 100, 2)  # noqa: E731
    target = float(hind.loc[hind.k == 3, "net_usd"].iloc[0]) if len(hind) and (hind.k == 3).any() else np.nan
    sections: list[tuple[str, pd.DataFrame]] = []
    summ = [("Day", day), ("Account balance $", f"{account:.0f}"), ("Contracts per trade", costs.contracts),
            ("Instrument", "ES (E-mini S&P 500 March 2027); $50 per point per contract"), ("Costs", costs.label),
            ("Settings tested", len(res)), ("Settings profitable after costs", int((res.net_usd > 0).sum())),
            ("Hindsight best with 3 trades $ (the target)", f"{target:.2f}"),
            ("Sample", res["sample"].iloc[0] if "REPLAY" in str(res["sample"].iloc[0]) else
             "IN-SAMPLE, ONE DAY: the best rows are the best fit to this day, not a proven edge"),
            ("Fills", "signal at bar close, entry/exit at the next bar open; stop fills at the stop; target fills at the "
                      "band; stop wins if a bar hits both; flat by 16:00")]
    for _, b in bench.iterrows():
        summ.append((f"Benchmark: {b.params}", f"{b.net_usd:.2f} $ ({pct(b.net_usd)}% of account)"))
    sections.append(("SUMMARY", pd.DataFrame(summ, columns=["Item", "Value"])))

    if len(hind):
        h = hind.merge(hind_tr.groupby("k").apply(lambda t: "; ".join(
            f"{r.side} {r.entry_t} {r.entry:.2f} -> {r.exit_t} {r.exit:.2f} ({r.usd:+.0f} $)" for r in t.itertuples()),
            include_groups=False).rename("path"), left_on="k", right_index=True, how="left")
        sections.append(("HINDSIGHT TARGET: the most any trader could have made with at most N trades (perfect "
                         "foresight on 1-min closes, same costs; not tradable)", pd.DataFrame({
                             "Max trades": h.k, "Trades used": h.trades, "Points": h.net_pts, "PnL $ after costs": h.net_usd,
                             "Return % of account": h.net_usd.map(pct), "Path": h.path})))

    d = distinct(res, trades)
    d = d[d.trades > 0].drop_duplicates("trade_list")
    top = d.head(n_models)
    sections.append((f"TOP {n_models} MODELS by PnL (settings with an identical list of trades are shown once)",
                     model_table(top, account, target)))
    d["uses_greeks"] = (d.greek_filter != "none") | (d.greek_exit != "none")
    per = d.drop_duplicates(["family", "timeframe", "side", "uses_greeks"]).sort_values("net_usd", ascending=False)
    sections.append(("BEST MODEL OF EACH TYPE (model type x timeframe x side x with / without greeks)",
                     model_table(per, account, target)))

    if len(trades):
        t = trades.copy()
        # a trade found by many settings, or one a minute apart, is the same trade: keep the best of each
        # side / 15-minute entry window / 15-minute exit window
        t["_k"] = t.side + pd.to_datetime(t.entry_t).dt.floor("15min").astype(str) + pd.to_datetime(t.exit_t).dt.floor("15min").astype(str)
        t = t.sort_values("pnl_usd", ascending=False, kind="stable").drop_duplicates("_k").head(n_top)
        desc = res.set_index("model_id").description
        sections.append((f"TOP {n_top} TRADES after costs (each trade once: the same trade from other settings, or "
                         "one entered and exited within the same 15 minutes, is not repeated)", pd.DataFrame({
                             "#": range(1, len(t) + 1), "Model ID": t.model_id, "Model": t.model_id.map(desc),
                             "Side": t.side, "Entry time": t.entry_t, "Entry price": t.entry.round(2),
                             "Exit time": t.exit_t, "Exit price": t.exit.round(2), "Exit reason": t.why,
                             "Points": t.pts.round(2), "PnL $": t.pnl_usd, "PnL % of account": t.pnl_pct})))

    listed = pd.concat([top, per]).drop_duplicates("model_id")
    if len(trades):
        t = trades[trades.model_id.isin(listed.model_id)].copy()
        order = {m: i for i, m in enumerate(listed.model_id)}
        t = t.sort_values(["model_id", "trade_no"], key=lambda c: c.map(order) if c.name == "model_id" else c)
        sections.append(("TRADES OF THE MODELS ABOVE", pd.DataFrame({
            "Model ID": t.model_id, "Trade #": t.trade_no, "Side": t.side, "Entry time": t.entry_t,
            "Entry price": t.entry.round(2), "Exit time": t.exit_t, "Exit price": t.exit.round(2), "Exit reason": t.why,
            "Points": t.pts.round(2), "PnL $": t.pnl_usd, "PnL % of account": t.pnl_pct,
            "Cumulative PnL $": t.cum_pnl_usd, "Account balance $": t.balance_usd})))

    ge = greek_effect(res)
    if len(ge):
        sections.append(("GREEK FILTERS AND EXITS: each one added to the best base settings, against the same setting "
                         "without it", ge.rename(columns={
                             "greek_filter": "Greek entry filter", "greek_exit": "Greek exit (5-min change turns against)",
                             "settings": "Settings tested", "share_improved": "Share where PnL improved",
                             "median_change_usd": "Median PnL change $", "best_net_usd": "Best PnL $"})))
    if len(regimes):
        sections.append(("GREEK REGIMES: how ES moved in each greek configuration (minutes with greeks only). Lead / "
                         "lag rows: a high correlation with the PAST 5 min and ~0 with the NEXT 15 min means the greek "
                         "mirrors price rather than leads it", regimes.rename(columns={
                             "config": "Configuration", "regime": "Regime", "minutes": "Minutes",
                             "stretches": "Separate stretches", "es_pts_per_min": "ES pts per minute",
                             "es_pts_total": "ES pts total", "share_minutes_es_fell": "Share of minutes ES fell",
                             "next_15min_es_mean": "ES change next 15 min (mean)", "n_next_15min": "n (next 15 min)",
                             "corr_with_es_past_5min": "Corr with ES past 5 min",
                             "corr_with_es_next_15min": "Corr with ES next 15 min"})))

    sections.extend(extra or [])
    sections.append(("MODEL TYPES (is the typical setting profitable, or only the best one?)", fam.rename(columns={
        "family": "Model type", "timeframe": "Timeframe", "settings": "Settings tested",
        "profitable_share": "Share profitable", "median_net_usd": "Median net PnL $", "best_net_usd": "Best net PnL $",
        "worst_net_usd": "Worst net PnL $", "median_trades": "Median trades"})))

    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        for i, (title, df) in enumerate(sections):
            if i:
                w.writerow([])
            w.writerow([title])
            w.writerow(list(df.columns))
            for row in df.itertuples(index=False):
                w.writerow(["" if (isinstance(v, float) and np.isnan(v)) else v for v in row])
    return listed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", default="2026-12-14")
    ap.add_argument("--archive", default="data/yahoo", help="folder with ES_1min.parquet (scripts/fetch_es_volume.py)")
    ap.add_argument("--root", default=None, help="recorder folder for the greek filters (e.g. data/schwab/gex_cloud/rec)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--slip", type=float, default=am.TICK, help="points of slippage per market fill (default 1 tick)")
    ap.add_argument("--commission", type=float, default=2.50, help="$ per side per contract")
    ap.add_argument("--account", type=float, default=25_000, help="account balance in $ for %% returns (default 25,000)")
    ap.add_argument("--contracts", type=int, default=1, help="ES contracts per trade (default 1)")
    ap.add_argument("--trades", type=int, default=50, help="write the trades of this many top settings")
    ap.add_argument("--demo", action="store_true", help="synthetic bars, no files needed")
    ap.add_argument("--replay", default=None, help="a models.csv / top_models.csv from an earlier run: re-run exactly "
                    "those settings on --day (no new search), keeping their model IDs")
    a = ap.parse_args(argv)

    if a.demo:
        bars = am.synthetic_day(a.day)
        greeks = am.synthetic_greeks(bars, a.day)
    else:
        bars = am.load_bars(a.day, ROOT / a.archive if not Path(a.archive).is_absolute() else Path(a.archive))
        greeks = None
        if a.root:
            root = Path(a.root) if Path(a.root).is_absolute() else ROOT / a.root
            greeks = am.load_greeks(a.day, root)
            if greeks is None or greeks.empty:
                print(f"no greeks recorded for {a.day} under {root}: greek filters skipped")
                greeks = None
            else:
                print(f"greeks from {greeks.index.min():%H:%M} to {greeks.index.max():%H:%M} ET ({len(greeks)} minutes)")
    day_bars = bars[bars.index.strftime("%Y-%m-%d") == a.day]
    if day_bars.empty:
        print(f"no 1-minute bars for {a.day} in the archive")
        return 1
    costs = am.Costs(slip_pts=a.slip, commission=a.commission, contracts=a.contracts)
    print(f"{len(day_bars)} bars on {a.day}; running about {len(am.grid()):,} base settings"
          + (f", then the greek filters and exits on the best {am.OVERLAY_TOP}" if greeks is not None else "")
          + " (a few minutes) ...")
    if a.replay:
        src = pd.read_csv(a.replay)
        src = src[src.get("spec").notna()] if "spec" in src else src.iloc[0:0]
        if src.empty:
            print(f"{a.replay} has no `spec` column: re-run the original day with this version first")
            return 1
        models, ids = [am.from_spec(x) for x in src.spec], list(src.model_id)
        print(f"replaying {len(models)} settings from {a.replay} on {a.day} (out-of-sample for them)")
        res, trades = am.sweep(bars, a.day, greeks=greeks, costs=costs, models=models, ids=ids)
        res = res.assign(sample=f"REPLAY: settings picked on another day, unchanged, run on {a.day}")
        prev = src.set_index("model_id").net_usd
        res["picked_day_net_usd"] = res.model_id.map(prev)
    else:
        res, trades = am.sweep(bars, a.day, greeks=greeks, costs=costs)
    bench = pd.DataFrame(am.benchmarks(bars, a.day, costs))
    hind, hind_tr = am.hindsight(bars, a.day, costs)
    regimes = am.greek_regimes(bars, a.day, greeks)
    out = Path(a.out) if a.out else ROOT / "reports" / "algo" / (a.day + ("-DEMO" if a.demo else "") + ("-replay" if a.replay else ""))
    out.mkdir(parents=True, exist_ok=True)

    models = pd.concat([bench, res], ignore_index=True)
    models.to_csv(out / "models.csv", index=False)
    fam = am.robustness(res)
    fam.to_csv(out / "families.csv", index=False)
    if len(trades):
        trades = add_pnl(trades, a.account)
    sheet = out / f"algo_{a.day}.csv"
    target = float(hind.loc[hind.k == 3, "net_usd"].iloc[0]) if len(hind) and (hind.k == 3).any() else np.nan
    extra, cands = [], pd.DataFrame(columns=["model_id"])
    if len(trades):
        cands = res if a.replay else candidates(res, trades)
        plans = None
        if a.replay:
            f = Path(a.replay).parent / "schedules.csv"
            plans = pd.read_csv(f) if f.exists() else None
        if not a.replay or plans is not None:
            print("nested models: searching schedules ..." if plans is None else f"replaying the schedules in {f}")
            extra, sch = nested_sections(bars, a.day, res, trades, cands, costs, a.account, target, plans)
            if len(sch):
                sch.to_csv(out / "schedules.csv", index=False)
    listed = write_sheet(sheet, a.day, a.account, costs, bench, res, fam, trades, hind, hind_tr, regimes, extra=extra)
    pd.concat([listed, res[res.model_id.isin(cands.model_id)]]).drop_duplicates("model_id").to_csv(
        out / "top_models.csv", index=False)
    keep = set(res.model_id.head(a.trades)) | set(listed.model_id) | set(cands.model_id)
    if len(trades):
        trades[trades.model_id.isin(keep)].to_csv(out / "trades.csv", index=False)

    pd.set_option("display.width", 220)
    print("\nIN-SAMPLE, ONE DAY: descriptive only, not a validated edge. Costs:", costs.label)
    if len(hind):
        print("\nHindsight target (max PnL with at most N trades):")
        print(hind.to_string(index=False))
    print(f"\n{len(res)} settings, {int((res.net_usd > 0).sum())} profitable after costs.\nTop 10 (distinct trade lists):")
    print(listed.head(10)[["rank", "family", "params", "trades", "win_rate", "net_usd", "max_dd_usd"]].to_string(index=False))
    print(f"\nGoogle Sheets file: {sheet}\nalso wrote {out}/models.csv, top_models.csv, families.csv, trades.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
