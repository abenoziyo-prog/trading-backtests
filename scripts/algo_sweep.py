"""Sweep systematic ES models (VWAP, EMA/WMA, VWAP SD bands, dealer greeks) over one day on 1- and 5-minute bars and
write what each setting would have made after costs. quant.live.algo_models has the rules and the fill model.

    python scripts/algo_sweep.py --day 2026-12-14 --archive data/yahoo --root data/schwab/gex_cloud/rec
    python scripts/algo_sweep.py --day 2026-12-14 --archive data/yahoo          # no greek filters
    python scripts/algo_sweep.py --day 2026-12-15 --archive data/yahoo --root data/schwab/gex_cloud/rec \
        --replay reports/algo/2026-12-14/top_models.csv     # OUT-OF-SAMPLE: re-run the 12-14 winners, unchanged
    python scripts/algo_sweep.py --day 2026-12-15 --archive data/schwab --root data/schwab/gex_cloud/rec --no-greek-filters
                                       # charm sizing / exits only, no greek entry filters or greek exits
    python scripts/algo_sweep.py --demo                                          # SYNTHETIC bars, to see the output
    (scripts/algo_compare.py runs both versions over several days and compares them)

Writes to reports/algo/<day>/ (or --out):
  algo_<day>.csv   ONE comma-separated file for Google Sheets (File > Import), in sections:
                   SUMMARY; HINDSIGHT TARGET (max PnL with at most 1..5 trades, perfect foresight: the ceiling);
                   TOP 20 MODELS (identical trade lists shown once; % of the 3-trade hindsight best);
                   BEST MODEL OF EACH TYPE; TOP 10 TRADES; TRADES OF THE MODELS ABOVE (PnL, running balance);
                   GREEK FILTERS AND EXITS (does adding each one help the same setting?); HIGHER-TIMEFRAME
                   CANDLE FILTERS (trade only with the 1h / 2h / 4h candle colours, on the best settings); GREEK REGIMES (ES moves
                   per greek configuration, lead/lag check); NESTED MODELS (one model per time window, handing
                   over to the next: the best schedule for 15 / 30 / 60-minute windows and 0..5 handovers, chosen
                   from the top 40 distinct models + the best of each type, and FLAT); MODELS USED IN THE
                   SCHEDULES; HANDOVER MATRIX (model A, then model B at the best 15-min mark, top 12, with the
                   handover times); MODEL TYPES
  schedules.csv    the nested schedules, so --replay re-runs them on another day
  With greeks (--root), also: GREEK SIGNALS (sharp 5-min greek moves, z >= 2 vs the last hour); SWAP SUMMARY and
  SWAP DECISIONS PER OPEN TRADE (at each signal inside an open trade: keep vs flat vs swap to another model, to the
  trade's exit); SWAP RULES (live-usable: flat / swap to the day's leading model / follow the majority, per greek
  and z threshold, from the top 10 models) and SWAP CEILING (best swaps with hindsight, switching only at signals).
  swap_rules.csv   so --replay re-runs the swap rules on another day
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
    sz = trades["size"].astype(str) if "size" in trades else ""
    key = trades.assign(_k=trades.side + trades.entry_t + trades.exit_t + sz).groupby("model_id")._k.agg("|".join)
    return res.assign(trade_list=res.model_id.map(key).fillna(""))


def model_table(df: pd.DataFrame, account: float, target: float) -> pd.DataFrame:
    pct = lambda usd: round(usd / account * 100, 2)  # noqa: E731
    return pd.DataFrame({
        "Rank": df["rank"], "Model ID": df.model_id, "Model type": df.family, "Timeframe": df.timeframe,
        "Side": df.side, "Greek filter": df.greek_filter, "Greek exit": df.greek_exit,
        **({"Charm size": df.charm_size, "Charm exit": df.charm_exit} if "charm_size" in df else {}), "Rules": df.description,
        "Trades": df.trades, "Wins": df.wins, "Win rate %": (df.win_rate * 100).round(1), "Net PnL $": df.net_usd,
        "% of hindsight best (3 trades)": (df.net_usd / target * 100).round(1) if target > 0 else np.nan,
        "Return % of account": df.net_usd.map(pct), "Ending balance $": (account + df.net_usd).round(2),
        "Max drawdown $": df.max_dd_usd, "Max drawdown % of account": df.max_dd_usd.map(pct),
        "Profit factor": df.profit_factor.map(lambda v: "no losses" if v == np.inf else v),
        "First entry": df.first_entry, "Last exit": df.last_exit,
        **({"PnL $ on the day it was picked": df.picked_day_net_usd} if "picked_day_net_usd" in df else {})})


def no_charm(res: pd.DataFrame):
    """True on rows without charm sizing / exit (all rows for results written before charm existed)."""
    if "charm_size" not in res:
        return pd.Series(True, index=res.index)
    return (res.charm_size == "none") & (res.charm_exit == "none")


def uses_greeks(d: pd.DataFrame) -> pd.Series:
    return (d.greek_filter != "none") | (d.greek_exit != "none") | ~no_charm(d)


def charm_effect(res: pd.DataFrame) -> pd.DataFrame:
    """Each charm sizing / exit setting against the very same setting without it."""
    if "charm_size" not in res:
        return pd.DataFrame()
    plain = (res.greek_filter == "none") & (res.greek_exit == "none") & (res.htf_filter == "none" if "htf_filter" in res else True)
    g = res[plain & ~no_charm(res)]
    if g.empty:
        return pd.DataFrame()
    base = res[plain & no_charm(res)].drop_duplicates("base_params").set_index("base_params")
    g = g.assign(base_usd=g.base_params.map(base.net_usd), base_dd=g.base_params.map(base.max_dd_usd)).dropna(subset=["base_usd"])
    g = g.assign(diff=g.net_usd - g.base_usd, dd=g.max_dd_usd - g.base_dd)
    out = g.groupby(["charm_size", "charm_exit"]).agg(
        settings=("diff", "size"), share_improved=("diff", lambda x: round(float((x > 0).mean()), 3)),
        median_change_usd=("diff", "median"), median_dd_change_usd=("dd", "median"),
        best_net_usd=("net_usd", "max")).reset_index()
    out["median_change_usd"] = out.median_change_usd.round(2) + 0.0
    out["median_dd_change_usd"] = out.median_dd_change_usd.round(2) + 0.0
    out["rule"] = [" and ".join(am.charm_words(am.Model("x", csize=a, cexit=b))) for a, b in zip(out.charm_size, out.charm_exit)]
    return out.sort_values("median_change_usd", ascending=False, ignore_index=True)


def greek_effect(res: pd.DataFrame) -> pd.DataFrame:
    """Each greek filter / exit against the very same setting without it: how often it raised the PnL, and by how much."""
    g = res[((res.greek_filter != "none") | (res.greek_exit != "none")) & no_charm(res)]
    if g.empty:
        return pd.DataFrame()
    if "htf_filter" in res:
        g = g[g.htf_filter == "none"]
    base = res[(res.greek_filter == "none") & (res.greek_exit == "none") & no_charm(res)
               & (res.htf_filter == "none" if "htf_filter" in res else True)]
    base = base.drop_duplicates("base_params").set_index("base_params").net_usd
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


def htf_effect(res: pd.DataFrame) -> pd.DataFrame:
    """Each higher-timeframe candle filter against the very same setting without it."""
    if "htf_filter" not in res:
        return pd.DataFrame()
    g = res[(res.htf_filter != "none") & (res.greek_filter == "none") & (res.greek_exit == "none") & no_charm(res)]
    if g.empty:
        return pd.DataFrame()
    base = res[(res.htf_filter == "none") & (res.greek_filter == "none") & (res.greek_exit == "none") & no_charm(res)]
    base = base.drop_duplicates("base_params").set_index("base_params")
    g = g.assign(base_usd=g.base_params.map(base.net_usd), base_dd=g.base_params.map(base.max_dd_usd),
                 base_trades=g.base_params.map(base.trades)).dropna(subset=["base_usd"])
    g = g.assign(diff=g.net_usd - g.base_usd, dd=g.max_dd_usd - g.base_dd, dt=g.trades - g.base_trades)
    out = g.groupby("htf_filter").agg(
        settings=("diff", "size"), share_improved=("diff", lambda x: round(float((x > 0).mean()), 3)),
        median_change_usd=("diff", "median"), median_dd_change_usd=("dd", "median"),
        median_trades_removed=("dt", lambda x: float(-x.median()) + 0.0), median_net_usd=("net_usd", lambda x: round(float(x.median()), 2)),
        best_net_usd=("net_usd", "max")).reset_index()
    out["median_change_usd"] = out.median_change_usd.round(2) + 0.0
    out["median_dd_change_usd"] = out.median_dd_change_usd.round(2) + 0.0
    out["rule"] = out.htf_filter.map(lambda x: am.htf_words(x.split(" ")[0], "flip" in x))
    return out.sort_values("median_change_usd", ascending=False, ignore_index=True)


N_CANDIDATES = 40          # distinct top models that the nested schedules choose from (plus the best of each type)
N_MATRIX = 12              # models in the A-then-B handover matrix


def candidates(res: pd.DataFrame, trades: pd.DataFrame, n: int = N_CANDIDATES) -> pd.DataFrame:
    d = distinct(res, trades)
    d = d[d.trades > 0].drop_duplicates("trade_list")
    d["uses_greeks"] = uses_greeks(d)
    d["uses_htf"] = d.htf_filter != "none" if "htf_filter" in d else False
    per = d.drop_duplicates(["family", "timeframe", "side", "uses_greeks", "uses_htf"])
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


SWAP_BASES = 10            # top distinct models that the swap rules start from
SWAP_TABLE_BASES = 5       # models whose open trades are listed signal by signal
SWAP_Z = (2.0, 2.5, 3.0)
SWAP_GREEKS = {"all": None, "gamma": ["gamma"], "vega": ["vega"], "delta": ["delta"], "vanna": ["vanna"],
               "gamma+vega": ["gamma", "vega"]}


def swap_sections(bars, day, res, trades, cands, greeks, costs, account, replay_rules=None):
    """Swap decisions at greek signals: the signals, every open trade's keep / flat / swap outcomes, the live-usable
    swap rules, and the hindsight ceiling. In a replay, the pick day's rules are re-run unchanged."""
    tfs = {r.model_id: int(str(r.timeframe).rstrip("m")) for r in res.itertuples()}
    paths = combo.model_paths(bars, day, trades[trades.model_id.isin(cands.model_id)], tfs, costs)
    for m in cands.model_id:
        paths.setdefault(m, paths[combo.FLAT])
    pool = [m for m in cands.model_id if m in paths]
    pct = lambda usd: round(usd / account * 100, 2)  # noqa: E731
    sigs = {z: combo.greek_signals(greeks, day, z=z) for z in SWAP_Z}
    sections, rules_out = [], pd.DataFrame()

    def rule_rows(specs):
        rows = []
        for base, rule, gname, z in specs:
            if base not in paths:
                continue
            plan = combo.run_policy(paths, base, sigs[z], rule, pool, SWAP_GREEKS[gname], costs)
            x = combo.schedule_pnl(paths, plan, costs)
            alone = combo.schedule_pnl(paths, [(0, combo.SESSION_MIN, base)], costs)["net_usd"]
            rows.append(dict(base_model=base, rule=rule, greeks=gname, z=z, swaps=len(plan) - 1,
                             net_usd=x["net_usd"], max_dd_usd=x["max_dd_usd"], base_alone_usd=alone,
                             gain_vs_base_usd=round(x["net_usd"] - alone, 2), schedule=combo.plan_text(plan)))
        return pd.DataFrame(rows)

    if replay_rules is not None:
        r = rule_rows([(x.base_model, x.rule, x.greeks, float(x.z)) for x in replay_rules.itertuples()])
        if len(r):
            r = r.merge(replay_rules[["base_model", "rule", "greeks", "z", "net_usd"]].rename(
                columns={"net_usd": "picked_day_net_usd"}), on=["base_model", "rule", "greeks", "z"], how="left")
        sections.append(("SWAP RULES REPLAYED: the pick day's swap rules, unchanged, on this day", r))
        return sections, rules_out

    s2 = sigs[2.0]
    sections.append(("GREEK SIGNALS: a greek's 5-min change at least 2 standard deviations of its last hour "
                     "(z); dir +1 rising, -1 falling", s2.rename(columns={"k": "minute"})))
    bases = list(cands.model_id.head(SWAP_BASES))
    t = combo.swap_table(paths, bases[:SWAP_TABLE_BASES], s2, costs)
    if len(t):
        sections.append(("SWAP SUMMARY: at signals inside open trades, keep the trade vs go flat vs swap to the day's "
                         "leading model (live-usable) vs the best swap (hindsight), mean $ gain over keeping",
                         combo.swap_summary(t)))
        sections.append(("SWAP DECISIONS PER OPEN TRADE (top 5 models): at each signal, $ to the trade's exit if kept, "
                         "if closed, if swapped", t))
    specs = [(b, "keep", "all", 2.0) for b in bases] + [
        (b, rule, gname, z) for b in bases for rule in ("flat", "leader", "majority") for gname in SWAP_GREEKS
        for z in SWAP_Z]
    rr = rule_rows(specs).sort_values(["net_usd", "max_dd_usd"], ascending=[False, False], ignore_index=True)
    rr["pnl_per_dd"] = (rr.net_usd / rr.max_dd_usd.abs().replace(0, np.nan)).round(1)
    rr["return_pct"] = rr.net_usd.map(pct)
    sections.append(("SWAP RULES (usable live: decided only on what is known at the signal); ranked by net PnL; "
                     "keep = the base model alone", rr.head(60)))
    rules_out = rr
    ceil = combo.best_schedules(paths, bounds=list(s2.k), max_switches=5, costs=costs)
    if len(ceil):
        ceil["schedule"] = ceil.plan.map(combo.plan_text)
        sections.append(("SWAP CEILING (hindsight): the best possible swaps if you may switch only at the greek "
                         "signals", ceil[["max_handovers", "handovers", "schedule", "net_usd", "max_dd_usd",
                                          "contracts_traded"]]))
    return sections, rules_out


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
    d["uses_greeks"] = uses_greeks(d)
    d["uses_htf"] = d.htf_filter != "none" if "htf_filter" in d else False
    per = d.drop_duplicates(["family", "timeframe", "side", "uses_greeks", "uses_htf"]).sort_values("net_usd", ascending=False)
    sections.append(("BEST MODEL OF EACH TYPE (model type x timeframe x side x with / without greeks x with / without "
                     "the 1h-4h candle filter)",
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
    ce = charm_effect(res)
    if len(ce):
        sections.append(("CHARM SIZING AND EXITS: each one added to the best base settings, against the same setting "
                         "without it (charm z = its change over 1/5/15 min against its spread over the past hour; "
                         "drawdown change > 0 = smaller drawdown)", ce.rename(columns={
                             "charm_size": "Charm size", "charm_exit": "Charm exit", "rule": "Rule",
                             "settings": "Settings tested", "share_improved": "Share where PnL improved",
                             "median_change_usd": "Median PnL change $", "median_dd_change_usd": "Median drawdown change $",
                             "best_net_usd": "Best PnL $"})))
    he = htf_effect(res)
    if len(he):
        sections.append(("HIGHER-TIMEFRAME CANDLE FILTERS (1h / 2h / 4h): each one added to the best base settings, "
                         "against the same setting without it (drawdown change > 0 = smaller drawdown)", he.rename(columns={
                             "htf_filter": "Filter", "rule": "Rule", "settings": "Settings tested",
                             "share_improved": "Share where PnL improved", "median_change_usd": "Median PnL change $",
                             "median_dd_change_usd": "Median drawdown change $",
                             "median_trades_removed": "Median trades removed", "median_net_usd": "Median PnL $",
                             "best_net_usd": "Best PnL $"})))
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
    ap.add_argument("--archive", default="data/yahoo", help="folder with ES_1min.parquet (Yahoo or bots/schwab_archiver.py); "
                    "only fills minutes the live map did not record")
    ap.add_argument("--root", default=None, help="recorder folder (e.g. data/schwab/gex_cloud/rec): the greeks and the "
                    "1-minute ES bars the live map recorded")
    ap.add_argument("--out", default=None)
    ap.add_argument("--slip", type=float, default=am.TICK, help="points of slippage per market fill (default 1 tick)")
    ap.add_argument("--commission", type=float, default=2.50, help="$ per side per contract")
    ap.add_argument("--account", type=float, default=25_000, help="account balance in $ for %% returns (default 25,000)")
    ap.add_argument("--contracts", type=int, default=1, help="ES contracts per trade (default 1)")
    ap.add_argument("--trades", type=int, default=50, help="write the trades of this many top settings")
    ap.add_argument("--demo", action="store_true", help="synthetic bars, no files needed")
    ap.add_argument("--htf", action="store_true", help="also test the 1h/2h/4h candle filters on the best settings (off by default)")
    ap.add_argument("--no-greek-filters", action="store_true", help="leave out the greek entry filters and greek "
                    "exits (the charm sizing / exits still run unless --no-charm); writes to <day>-nogreekfilters/")
    ap.add_argument("--no-charm", action="store_true", help="leave out the charm sizing and charm exits")
    ap.add_argument("--replay", default=None, help="a models.csv / top_models.csv from an earlier run: re-run exactly "
                    "those settings on --day (no new search), keeping their model IDs")
    a = ap.parse_args(argv)

    if a.demo:
        bars = am.synthetic_day(a.day)
        greeks = am.synthetic_greeks(bars, a.day)
    else:
        root = (Path(a.root) if Path(a.root).is_absolute() else ROOT / a.root) if a.root else None
        arch = ROOT / a.archive if not Path(a.archive).is_absolute() else Path(a.archive)
        try:
            bars = am.load_bars(a.day, arch, rec=root)
        except FileNotFoundError as exc:
            print(exc)
            return 1
        from quant.live import livedata as ld
        n_rec = len(ld.recorded_1min("ES", root)) if root is not None else 0
        print(f"1-minute bars: {'recorded by the live map, ' if n_rec else ''}{arch.name}/ES_1min.parquet filling gaps")
        greeks = None
        if a.root:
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
          + (f", then the greek filters and exits on the best {am.OVERLAY_TOP}" if greeks is not None and not a.no_greek_filters else "")
          + (f", then charm sizing and exits on the best {am.OVERLAY_TOP}" if greeks is not None and not a.no_charm else "")
          + (f", then the 1h/2h/4h candle filters on the best {am.OVERLAY_TOP}" if a.htf else "")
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
        res, trades = am.sweep(bars, a.day, greeks=greeks, costs=costs, htf=a.htf,
                               greek_filters=not a.no_greek_filters, charm=not a.no_charm)
    bench = pd.DataFrame(am.benchmarks(bars, a.day, costs))
    hind, hind_tr = am.hindsight(bars, a.day, costs)
    regimes = am.greek_regimes(bars, a.day, greeks)
    out = Path(a.out) if a.out else ROOT / "reports" / "algo" / (a.day + ("-DEMO" if a.demo else "") + ("-replay" if a.replay else "")
                                                         + ("-nogreekfilters" if a.no_greek_filters and not a.replay else ""))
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
        if greeks is not None:
            rf = Path(a.replay).parent / "swap_rules.csv" if a.replay else None
            rules = pd.read_csv(rf) if rf is not None and rf.exists() else None
            if not a.replay or rules is not None:
                print("swap decisions at greek signals ...")
                sx, rules_out = swap_sections(bars, a.day, res, trades, cands, greeks, costs, a.account, rules)
                extra += sx
                if len(rules_out):
                    rules_out.to_csv(out / "swap_rules.csv", index=False)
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
