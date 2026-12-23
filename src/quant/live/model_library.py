"""The model library: every profitable model the analyses found, one per distinct list of trades, grouped by how
correlated their PnL is, so that models which make money at different times can be stacked.

    pool = model_library.pool()                                  # {source id: (source, rule, Model)}
    lib, flows = model_library.evaluate(days, bars, greeks, pool) # stats per model + 5-minute PnL per model
    lib = model_library.keep_profitable(lib)                     # total > 0, one per distinct trade list
    lib, corr = model_library.cluster(lib, flows, threshold=0.7)  # leader clustering on the 5-minute PnL

Where the models come from (pool):
  tracker candidate         the frozen candidates of quant.live.algo_track (charm sizing, breakeven stop, filters)
  level study: base         the 31 base settings the level study worked on (best of the 12-14 / 12-15 comparison)
  level study: entry filter / exit / sizing   each level-study rule on each of those base settings
  level study: level entry  the new level_break / level_retest entries (quant.live.level_study.level_models)
The level study's sizing control (2 contracts on every trade) is left out: it is leverage, not a model.

Correlation is measured on each model's PnL per 5-minute block over all the days (mark-to-market, after costs): two
models short at the same time move together (correlation near 1); a model that is flat while another trades, or
that trades the other side, does not. Leader clustering: take the model with the best PnL per $ of drawdown, put
every model whose correlation with it is >= threshold in its cluster, repeat with the best model left. The leaders
are then pairwise below the threshold: those are the models to stack.

Library ids are "M-" + the first 8 hex digits of the SHA-1 of the model's settings (spec JSON), so the same settings
keep the same id whenever and wherever the library is rebuilt. `picked_through` is the last day a model was selected
on: only later days count as its out-of-sample record (scripts/algo_track.py --library).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from quant.live import algo_models as am
from quant.live import algo_track as at
from quant.live import algo_twoday as tw
from quant.live import level_study as ls

BLOCK_MIN = 5                 # minutes per PnL block for the correlations
CORR_THRESHOLD = 0.7          # models at or above this correlation with a leader join its cluster
DD_FLOOR = 250.0              # $: drawdown floor in the PnL-per-drawdown ratio (a model that never dipped is not infinite)
STACK_SIZES = (3, 5, 10)      # stacks of the best N leaders (plus all leaders)
PINNED = "day search"         # source of models added by scripts/add_day_models.py: a rebuild never retires them
PRIORITY = {"tracker candidate": 0, "level study: base": 1, "level study: level entry": 2,
            "level study: sizing": 3, "level study: entry filter": 4, "level study: exit": 5}


def lib_id(m: am.Model) -> str:
    return "M-" + hashlib.sha1(am.spec_of(m).encode()).hexdigest()[:8]


def pool() -> dict:
    """{source id: (source, rule, Model)} of every model the analyses produced (see the module text)."""
    out = {}
    for k, (role, _b, m) in at.candidates().items():
        out[k] = ("tracker candidate", role, m)
    bases = {b: at._base(b) for b in ls.BASES}
    for mid, (_bid, axis, rule, m) in ls.rule_sets(bases).items():
        if mid.endswith("|S00") or mid in out:           # the sizing control; bases the tracker already has
            continue
        out[mid] = ("level study: base" if axis == "base" else f"level study: {axis}", rule, m)
    for j, m in enumerate(ls.level_models()):
        out[f"L{j + 1:04d}"] = ("level study: level entry", f"{m.family} on {m.level}", m)
    return out


def block_flows(eq: pd.DataFrame, ids: list[str], block: int = BLOCK_MIN) -> pd.DataFrame:
    """PnL per `block`-minute block (rows: day + block, columns: model ids) from tw.equity's cumulative equity."""
    x = eq[ids].diff()
    x.iloc[0] = eq[ids].iloc[0]
    key = eq["day"].astype(str) + " " + (eq["minute"] // block).astype(int).map(lambda v: f"{v:03d}")
    return x.groupby(key.to_numpy()).sum()


def evaluate(days: list[str], bars: dict, greeks: dict, pool_: dict, costs: am.Costs = am.Costs()):
    """Run every model of `pool_` on every day. Returns (lib: one row per model with its stats, flows: PnL per
    5-minute block per model, eq: minute equity, runs)."""
    models = {k: v[2] for k, v in pool_.items()}
    runs = tw.run_days(days, bars, greeks, models, costs)
    ids = list(models)
    eq = tw.equity(runs, ids + ["SHORT_HOLD"], costs)
    st = tw.equity_stats(eq, ids + ["SHORT_HOLD"]).set_index("model_id")
    trades = pd.concat([r["trades"] for r in runs.values() if len(r["trades"])], ignore_index=True)
    key, ntr, size2 = {}, {}, {}
    if len(trades):
        sz = trades["size"].astype(str) if "size" in trades else "1"
        k = trades.day.astype(str) + trades.side + trades.entry_t + trades.exit_t + sz
        key = trades.assign(_k=k).groupby("model_id")._k.agg("|".join).to_dict()
        ntr = trades.groupby("model_id").size().to_dict()
        if "size" in trades:
            size2 = trades[trades["size"] > 1].groupby("model_id").size().to_dict()
    rows = []
    for k, (src, rule, m) in pool_.items():
        s = st.loc[k]
        rows.append(dict(source_id=k, library_id=lib_id(m), source=src, rule=rule, family=m.family,
                         timeframe=f"{m.tf}m", side=m.side, trades=int(ntr.get(k, 0)), trades_2_contracts=int(size2.get(k, 0)),
                         total_usd=float(s.total_usd), max_dd_usd=float(s.max_dd_usd),
                         **{f"pnl_{d}": float(s.get(f"pnl_{d}", 0.0)) for d in days},
                         days_up=int(s.days_up), worst_day_usd=float(s.worst_day_usd),
                         ratio=round(float(s.total_usd) / max(abs(float(s.max_dd_usd)), DD_FLOOR), 3),
                         trade_key=key.get(k, ""), rules=am.describe(m), spec=am.spec_of(m)))
    lib = pd.DataFrame(rows)
    flows = block_flows(eq, ids + ["SHORT_HOLD"])
    return lib, flows, eq, runs


def keep_profitable(lib: pd.DataFrame) -> pd.DataFrame:
    """Models with a positive total over the days and at least one trade, one per distinct list of trades (the
    simplest source wins a tie: tracker candidate, base, level entry, sizing, filter, exit; then the higher total).
    `same_trades` counts the settings that produced that very list."""
    p = lib[(lib.total_usd > 0) & (lib.trades > 0)].copy()
    if p.empty:
        return p.assign(same_trades=[])
    p["_prio"] = p.source.map(PRIORITY).fillna(9)
    p = p.sort_values(["_prio", "total_usd"], ascending=[True, False], kind="stable")
    n = p.groupby("trade_key").size()
    p = p.drop_duplicates("trade_key").copy()
    p["same_trades"] = p.trade_key.map(n).astype(int)
    p = p.drop_duplicates("library_id")
    return p.drop(columns="_prio").sort_values("ratio", ascending=False, ignore_index=True)


def cluster(lib: pd.DataFrame, flows: pd.DataFrame, threshold: float = CORR_THRESHOLD):
    """Leader clustering on the correlation of the 5-minute PnL (see the module text). Adds cluster (1 = best
    leader), leader (bool), corr_with_leader, cluster_size. Returns (lib, corr: the correlation matrix of the leaders)."""
    lib = lib.sort_values(["ratio", "total_usd"], ascending=False, ignore_index=True).copy()
    ids = list(lib.source_id)
    x = flows[ids].to_numpy(float)
    sd = x.std(axis=0)
    xc = (x - x.mean(axis=0)) / np.where(sd > 0, sd, np.nan)
    c = np.nan_to_num((xc.T @ xc) / len(x), nan=0.0)
    np.fill_diagonal(c, 1.0)
    left = np.ones(len(ids), bool)
    cl, lead, cw = np.zeros(len(ids), int), np.zeros(len(ids), bool), np.zeros(len(ids))
    k = 0
    for i in range(len(ids)):            # ids are sorted best first: the first unassigned model leads a new cluster
        if not left[i]:
            continue
        k += 1
        members = left & (c[i] >= threshold)
        members[i] = True
        cl[members], cw[members] = k, c[i][members]
        lead[i] = True
        left &= ~members
    lib["cluster"], lib["leader"], lib["corr_with_leader"] = cl, lead, np.round(cw, 3)
    lib["cluster_size"] = lib.cluster.map(lib.cluster.value_counts())
    leaders = [ids[i] for i in np.where(lead)[0]]
    corr = pd.DataFrame(c[np.ix_(lead, lead)], index=leaders, columns=leaders).round(3)
    return lib, corr


def stacks(lib: pd.DataFrame, eq: pd.DataFrame, corr: pd.DataFrame, days: list[str], sizes=STACK_SIZES) -> pd.DataFrame:
    """Stacks of the best N cluster leaders (1 contract each, all at once) and the same stack scaled to one contract
    in total (each model at 1/N), against the best single model and short-and-hold. Drawdowns on the joined minute
    equity."""
    leaders = list(lib[lib.leader].source_id)
    rows = []

    def row(name, ids, scale):
        e = eq[ids].sum(axis=1) * scale
        v = e.to_numpy(float)
        dd = float((v - np.maximum.accumulate(np.r_[0.0, v])[1:]).min()) if len(v) else 0.0
        per = eq.assign(_e=e).groupby("day")._e.last()
        per = per.diff().fillna(per)
        sub = corr.loc[[i for i in ids if i in corr.index], [i for i in ids if i in corr.columns]].to_numpy()
        off = sub[~np.eye(len(sub), dtype=bool)] if len(sub) > 1 else np.array([np.nan])
        rows.append(dict(portfolio=name, models=len(ids), contracts_at_once_max=round(len(ids) * scale, 2),
                         total_usd=round(float(v[-1]), 2), max_dd_usd=round(min(dd, 0.0), 2),
                         ratio=round(float(v[-1]) / max(abs(dd), DD_FLOOR), 3),
                         **{f"pnl_{d}": round(float(per.get(d, 0.0)), 2) for d in days},
                         avg_pairwise_corr=round(float(np.nanmean(off)), 3) if len(ids) > 1 else np.nan,
                         model_ids=" ".join(ids)))

    for n in [s for s in sizes if s < len(leaders)] + [len(leaders)]:
        ids = leaders[:n]
        tag = f"best {n} leaders" if n < len(leaders) else f"all {n} leaders"
        row(f"{tag}, 1 contract each", ids, 1.0)
        row(f"{tag}, scaled to 1 contract in total", ids, 1.0 / max(n, 1))
    best = lib.sort_values("total_usd", ascending=False).source_id.iloc[0] if len(lib) else None
    if best is not None:
        row(f"best single model by PnL ({best})", [best], 1.0)
    top_ratio = lib.source_id.iloc[0] if len(lib) else None
    if top_ratio is not None and top_ratio != best:
        row(f"best single model by PnL per drawdown ({top_ratio})", [top_ratio], 1.0)
    if "SHORT_HOLD" in eq:
        row("short the open, hold to the close", ["SHORT_HOLD"], 1.0)
    return pd.DataFrame(rows)


def cluster_table(lib: pd.DataFrame) -> pd.DataFrame:
    """One row per cluster: its leader and what the members are."""
    rows = []
    for k, g in lib.groupby("cluster", sort=True):
        ld = g[g.leader].iloc[0]
        fam = g.family.value_counts()
        rows.append(dict(cluster=k, leader=ld.source_id, library_id=ld.library_id, leader_source=ld.source,
                         leader_family=ld.family, leader_total_usd=ld.total_usd, leader_max_dd_usd=ld.max_dd_usd,
                         leader_ratio=ld.ratio, members=len(g),
                         member_families="; ".join(f"{f} {n}" for f, n in fam.items()),
                         member_sources="; ".join(f"{s} {n}" for s, n in g.source.value_counts().items()),
                         min_corr_in_cluster=round(float(g.corr_with_leader.min()), 3),
                         best_member_total_usd=round(float(g.total_usd.max()), 2), leader_rules=ld.rules))
    return pd.DataFrame(rows)


def merge_library(old: pd.DataFrame | None, new: pd.DataFrame, picked_through: str) -> pd.DataFrame:
    """The library file: models already in `old` keep their added / picked_through dates (their out-of-sample record
    started then); new models get `picked_through`. Every model's latest stats and cluster come from `new`; models
    no longer profitable on the latest build stay listed with in_latest_build False, except the PINNED ones, which are
    not in the pool and stay in the library as added (never as leaders; their clusters are numbered after the new ones)."""
    new = new.copy()
    new["in_latest_build"] = True
    if old is None or old.empty:
        new["picked_through"] = picked_through
        return new
    keep = old.set_index("library_id")
    new["picked_through"] = new.library_id.map(keep.picked_through).fillna(picked_through)
    gone = old[~old.library_id.isin(new.library_id)].copy()
    gone["in_latest_build"] = gone["source"].eq(PINNED) if "source" in gone else False
    pin = gone["in_latest_build"].astype(bool)
    if pin.any():
        gone.loc[pin, "cluster"] = np.arange(1, int(pin.sum()) + 1) + int(new.cluster.max())
    return pd.concat([new, gone], ignore_index=True)


# ---------------------------------------------------------------- the library day by day (scripts/algo_track.py --library)

def load_library(path) -> tuple[pd.DataFrame, dict]:
    """(library rows, {library_id: Model}) from library.csv."""
    lib = pd.read_csv(path)
    return lib, {r.library_id: am.from_spec(r.spec) for r in lib.itertuples()}


def day_rows(day: str, res: pd.DataFrame, stats: pd.DataFrame, lib: pd.DataFrame) -> pd.DataFrame:
    """One ledger row per library model for `day` (out-of-sample when the day is after its picked_through date)."""
    r = res.set_index("model_id")
    st = stats.set_index("model_id")
    out = lib[["library_id", "source_id", "family", "cluster", "leader", "picked_through"]].copy()
    out.insert(0, "day", day)
    out["sample"] = np.where(day > out.picked_through.astype(str), "out-of-sample", "in-sample")
    out["pnl_usd"] = out.library_id.map(r.net_usd).fillna(0.0).round(2)
    out["trades"] = out.library_id.map(r.trades).fillna(0).astype(int)
    out["intraday_dd_usd"] = out.library_id.map(st.max_dd_usd).fillna(0.0).round(2)
    out["short_hold_usd"] = round(float(st.total_usd.get("SHORT_HOLD", np.nan)), 2)
    return out


def merge_ledger(old: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    if old is None or old.empty:
        return new.sort_values(["day", "library_id"], ignore_index=True)
    keep = old[~(old.day.isin(set(new.day)) & old.library_id.isin(set(new.library_id)))]
    return pd.concat([keep, new], ignore_index=True).sort_values(["day", "library_id"], ignore_index=True)


def _closing_dd(pnl: pd.Series) -> float:
    eq = pnl.cumsum().to_numpy()
    return round(min(float((eq - np.maximum.accumulate(np.r_[0.0, eq])[1:]).min()), 0.0), 2) if len(eq) else 0.0


def scorecard(ledger: pd.DataFrame, lib: pd.DataFrame) -> pd.DataFrame:
    """Per library model over its out-of-sample days: days, total, days up, closing drawdown, worst intraday
    drawdown; with its in-sample stats from the library for reference. Sorted: most out-of-sample days, then total."""
    o = ledger[ledger["sample"] == "out-of-sample"]
    g = o.groupby("library_id")
    sc = pd.DataFrame({"oos_days": g.size(), "oos_total_usd": g.pnl_usd.sum().round(2),
                       "oos_days_up": g.pnl_usd.apply(lambda x: int((x > 0).sum())),
                       "oos_closing_dd_usd": g.pnl_usd.apply(_closing_dd),
                       "oos_worst_intraday_dd_usd": g.intraday_dd_usd.min(),
                       "oos_trades": g.trades.sum()})
    base = lib.set_index("library_id")[["source_id", "family", "cluster", "leader", "picked_through", "total_usd",
                                         "max_dd_usd", "rules"]].rename(columns={"total_usd": "in_sample_total_usd",
                                                                                 "max_dd_usd": "in_sample_max_dd_usd"})
    out = base.join(sc, how="left")
    out[["oos_days", "oos_days_up", "oos_trades"]] = out[["oos_days", "oos_days_up", "oos_trades"]].fillna(0).astype(int)
    out = out.fillna({"oos_total_usd": 0.0, "oos_closing_dd_usd": 0.0, "oos_worst_intraday_dd_usd": 0.0})
    return out.reset_index().sort_values(["oos_days", "oos_total_usd"], ascending=False, ignore_index=True)


def stack_record(ledger: pd.DataFrame, lib: pd.DataFrame, sizes=STACK_SIZES) -> pd.DataFrame:
    """The leader stacks (as in stacks(): best N leaders by in-sample PnL per drawdown, scaled to 1 contract in total)
    day by day on the out-of-sample days of all their members."""
    leaders = list(lib[lib.leader.astype(bool)].sort_values("ratio", ascending=False).library_id) if "ratio" in lib else \
        list(lib[lib.leader.astype(bool)].library_id)
    o = ledger[ledger["sample"] == "out-of-sample"]
    rows = []
    for n in [s for s in sizes if s < len(leaders)] + [len(leaders)]:
        ids = leaders[:n]
        x = o[o.library_id.isin(ids)].pivot_table(index="day", columns="library_id", values="pnl_usd")
        x = x.dropna()                                   # days on which every member was out-of-sample
        per = x.sum(axis=1) / max(n, 1)
        rows.append(dict(portfolio=f"best {n} leaders, scaled to 1 contract in total" if n < len(leaders)
                         else f"all {n} leaders, scaled to 1 contract in total",
                         oos_days=len(per), oos_total_usd=round(float(per.sum()), 2),
                         oos_days_up=int((per > 0).sum()), oos_closing_dd_usd=_closing_dd(per), model_ids=" ".join(ids)))
    return pd.DataFrame(rows)
