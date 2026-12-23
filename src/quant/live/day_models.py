"""New models from chosen days: search wide on those days, keep the few best that do not duplicate each other, and add
them to the model library (scripts/add_day_models.py).

Two stages, on price-derived inputs only (VWAP, SD bands, EMA/WMA, prior-day / Asia / London / overnight / opening-range
levels, time of day), so a day whose greeks were not recorded can be searched too:
  1. every base setting of the sweep (algo_models.grid) and the level break / retest entries (level_study.level_models)
  2. the best distinct ones of stage 1, at most PER_FAMILY of a family, with one entry filter, exit or sizing rule added
Rules that read the flip, the walls or a greek are left out, and so are "room", "lvtp", "lvstop" and the level set "any":
those use the nearest of ALL levels, so they would trade differently on a day that has the walls.

Picks: profitable on EVERY searched day, at least MIN_TRADES trades, ranked by total PnL per contract (a model that
trades 2 contracts is ranked on half its total), each below CORR with the picks before it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.live import algo_models as am
from quant.live import level_study as ls
from quant.live import model_library as ml

STAGE2 = 60
PER_FAMILY = 12
MIN_TRADES = 4
PRICE_LEVELS = ("pdh", "pdl", "asia_h", "asia_l", "lon_h", "lon_l", "onh", "onl", "orh", "orl")
DYN_EXITS = ("atr:2", "atr:3", "sdtrail:1", "bandstep", "vwapsd:2", "vwapsd:3", "vwaprange:0.5", "giveback:0.5")


def price_only(rule: str) -> bool:
    """True when every token reads only price, time or a price level."""
    return all(t.split(":")[0] in PRICE_LEVELS + ("tod", "ext") for t in rule.split("&"))


def stage1() -> dict:
    out = {f"B{i + 1:05d}": ("base setting", m) for i, m in enumerate(am.grid())}
    for j, m in enumerate(ls.level_models()):
        if not set(m.level.split("+")) & {"wall", "flip", "any"} and m.dexit == "none":
            out[f"L{j + 1:04d}"] = ("level entry", m)
    return out


def stage2(best: dict) -> dict:
    """One rule added to each given {id: Model}."""
    out = {}
    for bid, m in best.items():
        for j, r in enumerate(ls.ENTRY_RULES):
            if price_only(r):
                out[f"{bid}|E{j:02d}"] = (f"entry filter {r}", ls.with_(m, greek=r))
        for j, r in enumerate(DYN_EXITS):
            out[f"{bid}|D{j:02d}"] = (f"exit {r}", ls.with_(m, dexit=r))
        for j, r in enumerate(ls.SIZE_RULES):
            if j and price_only(r):                         # 0 is the 2-contracts-always control
                out[f"{bid}|S{j:02d}"] = (f"sizing {r}", ls.with_(m, lsize=r))
    return out


def evaluate(days, bars, greeks, models: dict, costs: am.Costs = am.Costs()):
    """ml.evaluate plus per-contract totals and whether the model made money on every day."""
    pool = {k: ("day search", rule, m) for k, (rule, m) in models.items()}
    lib, flows, eq, runs = ml.evaluate(days, bars, greeks, pool, costs)
    lib["usd_per_contract"] = lib.total_usd / np.where(lib.trades_2_contracts > 0, 2, 1)
    lib["up_every_day"] = (lib[[f"pnl_{d}" for d in days]] > 0).all(axis=1)
    return lib, flows, eq, runs


def eligible(lib: pd.DataFrame, exclude=()) -> pd.DataFrame:
    """Candidates best first, one per distinct trade list (the setting without an added rule wins a tie)."""
    x = lib[lib.up_every_day & (lib.trades >= MIN_TRADES) & ~lib.library_id.isin(set(exclude))].copy()
    x["_added"] = x.source_id.str.contains("|", regex=False)
    x = x.sort_values(["usd_per_contract", "_added"], ascending=[False, True], kind="stable")
    return x.drop_duplicates("trade_key").drop(columns="_added").reset_index(drop=True)


def shortlist(lib: pd.DataFrame, n: int = STAGE2, per_family: int = PER_FAMILY) -> list[str]:
    x = eligible(lib)
    return list(x[x.groupby("family").cumcount() < per_family].source_id.head(n))


def pick(cands: pd.DataFrame, flows: pd.DataFrame, n: int, corr: float = ml.CORR_THRESHOLD) -> list[str]:
    """The best n, skipping any whose 5-minute PnL correlates >= corr with one already picked."""
    out: list[str] = []
    for k in cands.source_id:
        if all(flows[k].corr(flows[p]) < corr for p in out):
            out.append(k)
        if len(out) == n:
            break
    return out


def nearby(lib: pd.DataFrame, models: dict, k: str) -> tuple[int, float]:
    """(settings, share up on every day) among the stage 1 settings with the same family, bars, averages and side: a
    pick whose neighbours lose is more likely luck."""
    m = models[k][1]
    same = [i for i, (_, x) in models.items() if "|" not in i
            and (x.family, x.tf, x.ma, x.lens, x.side) == (m.family, m.tf, m.ma, m.lens, m.side)]
    g = lib[lib.source_id.isin(same)]
    return len(g), round(float(g.up_every_day.mean()), 3) if len(g) else float("nan")


def add_to_library(old: pd.DataFrame, picks: pd.DataFrame, days: list[str]) -> pd.DataFrame:
    """The library with the picks appended: source PINNED (a later rebuild keeps them), picked_through = the last searched
    day, a cluster of their own. They are not leaders, so the leader stacks being tracked stay the same stacks."""
    new = picks[~picks.library_id.isin(old.library_id)].copy()
    first = int(pd.to_numeric(old.cluster, errors="coerce").max()) + 1 if len(old) else 1
    new["source"] = ml.PINNED
    new["cluster"], new["leader"] = np.arange(first, first + len(new)), False
    new["corr_with_leader"], new["cluster_size"], new["same_trades"] = 1.0, 1, 1
    new["in_latest_build"], new["picked_through"], new["built_on"] = True, days[-1], " ".join(days)
    cols = list(old.columns) + [c for c in new if c.startswith("pnl_") and c not in old]
    return pd.concat([old, new.reindex(columns=cols)], ignore_index=True)
