"""Nested use of the algo models (quant.live.algo_models): one model runs for part of the session, then another takes
over, and the schedule that made the most is found.

    paths = combo.model_paths(bars1, day, trades, timeframes)          # minute position + PnL path per model
    combo.best_schedules(paths, grids=(15, 30, 60), max_switches=4)    # which model in which window
    combo.handoff_matrix(paths, ids)                                   # model A, then model B at the best time

How a schedule trades (one contract, like the models):
  - inside a window the account holds exactly what the chosen model holds, and takes its fills at its prices;
  - at a handover the old model's position is closed and the new model's position opened at that minute's open
    (only the net change is traded: short -> short costs nothing, short -> long trades two contracts);
  - "flat" is a candidate too, so a schedule can sit out a window.
Costs: every contract traded pays the slippage and the commission (a model's take-profit fills are charged the
slippage too, so a single model's path PnL can be a little under its own PnL).

Windows are fixed clock blocks (every 15, 30 or 60 minutes from 09:30) and the best schedule is found by dynamic
programming over them, with a cap on the number of handovers. CHOSEN WITH HINDSIGHT on the day it is scored: a
schedule that switches models at the right minute of one day is the most curve-fitted thing in this tool. Replay it on
other days (scripts/algo_sweep.py --replay) before reading anything into it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.live.algo_models import NY, POINT, Costs

SESSION_MIN = 390
FLAT = "FLAT"


@dataclass
class Path:
    """One model on the minute grid of the session: minute k runs from 09:30 + k to 09:30 + k + 1.
    pos[k]: position held during minute k; inc[k]: points earned in minute k (raw prices, no slippage);
    fills[k]: contracts the model trades at the START of minute k (k = 390: at the close)."""
    pos: np.ndarray
    inc: np.ndarray
    fills: np.ndarray


def _minute(t: pd.Timestamp, t0: pd.Timestamp) -> int:
    return int(round((t - t0).total_seconds() / 60))


def model_paths(bars1: pd.DataFrame, day: str, trades: pd.DataFrame, timeframes: dict, costs: Costs = Costs()) -> dict:
    """{model_id: Path} for every model in `trades` (columns model_id, side, entry_t, entry, exit_t, exit, why;
    times 'YYYY-MM-DD HH:MM', bar END labels), on the 1-minute bars of `day` (indexed by bar END). `timeframes`:
    model_id -> bar minutes. Signal fills happen at the open of the bar labelled entry_t / exit_t, i.e. tf minutes
    before the label; stops and targets are placed at the end of their bar; 'close' at 16:00. Adds FLAT."""
    t0 = pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=9, minutes=30)
    b = bars1[(bars1.index > t0) & (bars1.index <= t0 + pd.Timedelta(minutes=SESSION_MIN))]
    q = np.full(SESSION_MIN + 1, np.nan)                 # q[k] = price at the start of minute k, q[390] = last close
    k_of = ((b.index - t0).total_seconds() // 60).astype(int) - 1
    q[k_of] = b.open.to_numpy(float)
    q[SESSION_MIN] = b.close.iloc[-1] if len(b) else np.nan
    q = pd.Series(q).ffill().bfill().to_numpy()
    out = {FLAT: Path(np.zeros(SESSION_MIN), np.zeros(SESSION_MIN), np.zeros(SESSION_MIN + 1))}
    for mid, tr in trades.groupby("model_id", sort=False):
        tf = int(timeframes.get(mid, 1))
        pos, inc, fills = np.zeros(SESSION_MIN), np.zeros(SESSION_MIN), np.zeros(SESSION_MIN + 1)
        for r in tr.itertuples():
            d = -1 if r.side == "short" else 1
            sz = float(getattr(r, "size", 1) or 1)
            sz = 1.0 if not np.isfinite(sz) else sz                       # charm sizing: 2 contracts, etc.
            te = pd.Timestamp(r.entry_t, tz=NY) - pd.Timedelta(minutes=tf)
            tx = pd.Timestamp(r.exit_t, tz=NY) - pd.Timedelta(minutes=tf if r.why == "signal" else 0)
            a, z = max(0, _minute(te, t0)), min(SESSION_MIN, _minute(tx, t0))
            if z <= a:
                z = min(SESSION_MIN, a + 1)
            e_raw = r.entry - d * costs.slip_pts                          # undo the model's slippage
            x_raw = r.exit + d * costs.slip_pts if r.why != "target" else r.exit
            pos[a:z] = d * sz
            seg = q[a:z + 1].copy()
            seg[0], seg[-1] = e_raw, x_raw
            inc[a:z] = d * sz * np.diff(seg)
            fills[a] += sz
            fills[z] += sz
        out[mid] = Path(pos, inc, fills)
    return out


def _unit(costs: Costs) -> float:
    return costs.slip_pts * POINT + costs.commission          # $ per contract traded


def schedule_pnl(paths: dict, plan: list[tuple[int, int, str]], costs: Costs = Costs()) -> dict:
    """PnL of a schedule: plan = [(start_minute, end_minute, model_id), ...] covering 0..390 in order.
    Returns net $, gross $, contracts traded, max drawdown $ (minute mark-to-market, after costs), and the equity."""
    inc = np.zeros(SESSION_MIN)
    traded = np.zeros(SESSION_MIN + 1)
    for i, (a, z, m) in enumerate(plan):
        p = paths[m]
        inc[a:z] = p.inc[a:z]
        traded[a + 1:z] += p.fills[a + 1:z]                     # the model's own fills inside the window
        if i == 0 or plan[i - 1][2] == m:
            traded[a] += p.fills[a]
        else:                                                   # handover: trade only the net change
            traded[a] += abs(p.pos[a] - paths[plan[i - 1][2]].pos[a - 1])
    traded[SESSION_MIN] += paths[plan[-1][2]].fills[SESSION_MIN]
    unit = _unit(costs) * costs.contracts
    flow = inc * POINT * costs.contracts - traded[:SESSION_MIN] * unit
    flow[-1] -= traded[SESSION_MIN] * unit
    eq = np.cumsum(flow)
    dd = float((eq - np.maximum.accumulate(np.r_[0.0, eq])[1:]).min())
    return dict(net_usd=round(float(eq[-1]), 2), gross_usd=round(float(inc.sum() * POINT * costs.contracts), 2),
                contracts_traded=int(traded.sum()), max_dd_usd=round(min(dd, 0.0), 2), equity=eq)


def best_schedules(paths: dict, grids=(15, 30, 60), max_switches: int = 5, costs: Costs = Costs(),
                   bounds: list[int] | None = None) -> pd.DataFrame:
    """For each window size and each cap on handovers (0..max_switches), the schedule with the highest net PnL.
    Dynamic programming over (window, model, handovers used). Returns one row per (grid, cap) with the plan.
    `bounds`: switch only at these minutes instead of a clock grid (e.g. the greek signals); grid_min is then 0."""
    ids = list(paths)
    K = len(ids)
    unit = _unit(costs) * costs.contracts
    P = np.stack([paths[m].pos for m in ids])          # K x 390
    I = np.stack([paths[m].inc for m in ids]) * POINT * costs.contracts
    F = np.stack([paths[m].fills for m in ids])        # K x 391
    rows = []
    sets = [(0, sorted({0, SESSION_MIN} | {int(x) for x in bounds if 0 < x < SESSION_MIN}))] if bounds is not None else \
        [(g, list(range(0, SESSION_MIN, g)) + [SESSION_MIN]) for g in grids]
    for g, bounds in sets:
        W = len(bounds) - 1
        # value of model k over window w, its own fills strictly inside the window
        val = np.stack([I[:, a:z].sum(1) - F[:, a + 1:z].sum(1) * unit for a, z in zip(bounds[:-1], bounds[1:])], 1)
        neg = -1e18
        S = max_switches
        best = np.full((W, K, S + 1), neg)
        back = np.zeros((W, K, S + 1, 2), dtype=int)
        best[0, :, 0] = val[:, 0] - F[:, 0] * unit
        for w in range(1, W):
            a = bounds[w]
            # handover cost from model j (position at minute a-1) to model k (position at minute a)
            sw = np.abs(P[:, a][None, :] - P[:, a - 1][:, None]) * unit        # j x k
            stay = F[:, a] * unit                                               # k continues: its own fills at a
            for s in range(S + 1):
                cont = best[w - 1, :, s] - stay                                  # same model
                cand = cont.copy()
                src = np.arange(K)
                srcs = np.full(K, s)
                if s > 0:
                    prev = best[w - 1, :, s - 1][:, None] - sw                   # j -> k
                    np.fill_diagonal(prev, neg)
                    jbest = prev.argmax(0)
                    vbest = prev[jbest, np.arange(K)]
                    better = vbest > cand
                    cand = np.where(better, vbest, cand)
                    src = np.where(better, jbest, src)
                    srcs = np.where(better, s - 1, srcs)
                best[w, :, s] = cand + val[:, w]
                back[w, :, s, 0], back[w, :, s, 1] = src, srcs
        end = best[W - 1] - F[:, SESSION_MIN][:, None] * unit
        for cap in range(S + 1):
            k, s = np.unravel_index(np.argmax(end[:, :cap + 1]), end[:, :cap + 1].shape)
            seq = []
            for w in range(W - 1, -1, -1):
                seq.append(ids[k])
                if w:
                    k, s = back[w, k, s]
            seq = seq[::-1]
            plan = []
            for w, m in enumerate(seq):
                a, z = bounds[w], bounds[w + 1]
                if plan and plan[-1][2] == m:
                    plan[-1] = (plan[-1][0], z, m)
                else:
                    plan.append((a, z, m))
            r = schedule_pnl(paths, plan, costs)
            rows.append(dict(grid_min=g, max_handovers=cap, handovers=len(plan) - 1, plan=plan, models=len({p[2] for p in plan}),
                             **{k_: v for k_, v in r.items() if k_ != "equity"}))
    out = pd.DataFrame(rows)
    out = out.drop_duplicates(subset=["grid_min", "net_usd", "handovers"]) if len(out) else out
    return out.reset_index(drop=True)


def handoff_matrix(paths: dict, ids: list[str], grid: int = 15, costs: Costs = Costs()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Model A (row) until a handover time, then model B (column), the time chosen to maximise net PnL on the grid.
    The diagonal is the model alone. Returns (net $ matrix, handover time matrix 'HH:MM')."""
    pnl = pd.DataFrame(index=ids, columns=ids, dtype=float)
    when = pd.DataFrame(index=ids, columns=ids, dtype=object)
    for a in ids:
        for b_ in ids:
            if a == b_:
                pnl.loc[a, b_] = schedule_pnl(paths, [(0, SESSION_MIN, a)], costs)["net_usd"]
                when.loc[a, b_] = "alone"
                continue
            best, bt = -np.inf, None
            for t in range(grid, SESSION_MIN, grid):
                v = schedule_pnl(paths, [(0, t, a), (t, SESSION_MIN, b_)], costs)["net_usd"]
                if v > best:
                    best, bt = v, t
            pnl.loc[a, b_] = best
            when.loc[a, b_] = hhmm(bt)
    return pnl, when


def hhmm(minute: int) -> str:
    t = pd.Timestamp("2000-01-01 09:30") + pd.Timedelta(minutes=int(minute))
    return f"{t:%H:%M}"


def plan_text(plan, describe: dict | None = None) -> str:
    return " -> ".join(f"{hhmm(a)}-{hhmm(z)} {m}" for a, z, m in plan)


def plan_from_text(text: str) -> list[tuple[int, int, str]]:
    """Inverse of plan_text (for replaying a schedule on another day)."""
    out = []
    for part in text.split(" -> "):
        span, m = part.split(" ", 1)
        a, z = span.split("-")
        mins = lambda s: (int(s[:2]) * 60 + int(s[3:])) - (9 * 60 + 30)  # noqa: E731
        out.append((mins(a), mins(z), m))
    return out


# ------------------------------------------------------------------ swap decisions at greek signals

SIGNAL_GREEKS = ("gamma", "vega", "delta", "vanna", "charm")


def greek_signals(greeks: pd.DataFrame | None, day: str, z: float = 2.0, roc: int = 5, window: int = 60,
                  min_obs: int = 20) -> pd.DataFrame:
    """Sharp moves in the greeks: the 5-minute change of each greek, as a z-score against its own last `window`
    minutes of 5-minute changes (only past values, at least `min_obs`). A signal fires on the minute |z| first reaches
    `z` (not again until it drops back under). Columns: k (decision minute: the signal is known at the end of minute
    k-1, so a swap trades at the open of minute k), time, greek, z, dir (+1 rising, -1 falling).
    On 12-14 gamma, vega and vanna moved with ES (correlation ~0.86 with its past 5 min), so dir +1 mostly means ES
    has just rallied."""
    cols = ["k", "time", "greek", "z", "dir"]
    if greeks is None or not len(greeks):
        return pd.DataFrame(columns=cols)
    t0 = pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=9, minutes=30)
    g = greeks.sort_index()
    g = g[(g.index > t0) & (g.index <= t0 + pd.Timedelta(minutes=SESSION_MIN))]
    rows = []
    for c in SIGNAL_GREEKS:
        if c not in g or not g[c].notna().any():
            continue
        x = pd.to_numeric(g[c], errors="coerce")
        d = x.diff(roc)
        sd = d.rolling(window, min_periods=min_obs).std().shift(1)
        zz = d / sd.where(sd > 0)
        hit = zz.abs() >= z
        onset = hit & ~hit.shift(1, fill_value=False)
        for t, v in zz[onset].items():
            k = _minute(t, t0)
            if 0 < k < SESSION_MIN:
                rows.append(dict(k=k, time=f"{t:%H:%M}", greek=c, z=round(float(v), 2), dir=1 if v > 0 else -1))
    return pd.DataFrame(rows, columns=cols).sort_values(["k", "greek"], ignore_index=True)


def _trades_of(p: Path) -> list[tuple[int, int, int]]:
    """(start, end, direction) of each position stretch of a path."""
    out, k = [], 0
    pos = p.pos
    while k < SESSION_MIN:
        if pos[k] == 0:
            k += 1
            continue
        a, d = k, pos[k]
        while k < SESSION_MIN and pos[k] == d and (k == a or p.fills[k] == 0):
            k += 1
        out.append((a, k, int(d)))
    return out


def _span_value(p: Path, a: int, z: int, prev_pos: float, unit: float, mult: float) -> float:
    """$ of holding path p over minutes a..z-1 after taking over from a position prev_pos at a, and flattening at z."""
    inc = p.inc[a:z].sum() * POINT * mult
    traded = abs(p.pos[a] - prev_pos) + p.fills[a + 1:z].sum() + (abs(p.pos[z - 1]) if z <= SESSION_MIN else 0)
    return inc - traded * unit


def running_pnl(p: Path, k: int, unit: float, mult: float) -> float:
    """A model's PnL from the open to the start of minute k (prices and fills known by then)."""
    return float(p.inc[:k].sum() * POINT * mult - p.fills[:k].sum() * unit)


def swap_table(paths: dict, base_ids: list[str], signals: pd.DataFrame, costs: Costs = Costs()) -> pd.DataFrame:
    """Every open trade of every base model, at every greek signal that fires while it is open: what keeping it to its
    own exit made, against going flat and against swapping to each other model for the same stretch (the other
    model's position is taken over at the signal minute's open and flattened when the base trade would have exited).
    Rows: model, trade, signal, keep $, flat $, best swap (model, $), leader swap (the model with the best PnL so far
    that day, a choice you could make live) $, and whether the signal went against the open trade."""
    unit = _unit(costs) * costs.contracts
    mult = costs.contracts
    others = [m for m in paths if m != FLAT]
    rows = []
    for mid in base_ids:
        if mid not in paths:
            continue
        p = paths[mid]
        for n, (a, z, d) in enumerate(_trades_of(p), start=1):
            for s in signals[(signals.k > a) & (signals.k < z)].itertuples():
                k = s.k
                keep = p.inc[k:z].sum() * POINT * mult - unit         # hold to the trade's own exit
                flat = -unit                                       # close now
                alts = {m: _span_value(paths[m], k, z, d, unit, mult) for m in others if m != mid}
                best_m = max(alts, key=alts.get) if alts else ""
                lead_pool = [m for m in others if m != mid and paths[m].pos[k] == s.dir]
                lead = max(lead_pool, key=lambda m: running_pnl(paths[m], k, unit, mult)) if lead_pool else FLAT
                alts[FLAT] = flat
                rows.append(dict(model_id=mid, trade_no=n, side="short" if d < 0 else "long", trade_start=hhmm(a),
                                 trade_end=hhmm(z), signal_time=s.time, greek=s.greek, z=s.z,
                                 signal_vs_trade="against" if s.dir != d else "with",
                                 keep_usd=round(keep, 2), flat_usd=round(flat, 2),
                                 best_swap_model=best_m, best_swap_usd=round(alts.get(best_m, np.nan), 2),
                                 leader_model=lead, leader_swap_usd=round(alts.get(lead, np.nan), 2)))
    t = pd.DataFrame(rows)
    if len(t):
        t["gain_flat_usd"] = (t.flat_usd - t.keep_usd).round(2)
        t["gain_best_swap_usd"] = (t.best_swap_usd - t.keep_usd).round(2)
        t["gain_leader_usd"] = (t.leader_swap_usd - t.keep_usd).round(2)
    return t


def swap_summary(t: pd.DataFrame) -> pd.DataFrame:
    """Per greek and signal direction against / with the open trade: how often, and the average $ gained by going
    flat, by swapping to the day's leader, and (hindsight) by the best swap, against keeping the trade."""
    if t.empty:
        return pd.DataFrame()
    g = t.groupby(["greek", "signal_vs_trade"])
    return pd.DataFrame({
        "signals_in_open_trades": g.size(),
        "share_flat_beat_keep": g.gain_flat_usd.apply(lambda x: round(float((x > 0).mean()), 3)),
        "mean_gain_flat_usd": g.gain_flat_usd.mean().round(2),
        "share_leader_beat_keep": g.gain_leader_usd.apply(lambda x: round(float((x > 0).mean()), 3)),
        "mean_gain_leader_usd": g.gain_leader_usd.mean().round(2),
        "mean_gain_best_swap_usd_hindsight": g.gain_best_swap_usd.mean().round(2)}).reset_index()


def run_policy(paths: dict, base: str, signals: pd.DataFrame, policy: str, pool: list[str], greeks_used=None,
               costs: Costs = Costs()) -> list[tuple[int, int, str]]:
    """A swap rule you could run live, as a plan. Start on `base`; at each greek signal (of `greeks_used`), with only
    what is known at that minute:
      keep      never swap (the base model alone);
      flat      a signal against the open position -> go flat; the next signal with the base model's position -> back;
      leader    a signal against the open position -> swap to the model of `pool` with the best PnL so far today
                among those already positioned with the signal (none -> flat); otherwise stay;
      majority  -> the majority position of `pool` at that minute; if the current model disagrees, swap to the
                pool's leader holding that position (flat when the majority is flat).
    """
    unit = _unit(costs) * costs.contracts
    cur, plan_start, plan = base, 0, []
    sig = signals if greeks_used is None else signals[signals.greek.isin(greeks_used)]
    if policy == "keep":
        return [(0, SESSION_MIN, base)]
    for k, grp in sig.groupby("k"):
        d = int(np.sign(grp.dir.sum())) or int(grp.dir.iloc[0])
        pos = paths[cur].pos[k - 1] if cur != FLAT else 0
        new = cur
        if policy == "flat":
            if cur != FLAT and pos != 0 and pos != d:
                new = FLAT
            elif cur == FLAT and paths[base].pos[k] in (d, 0):
                new = base
        elif policy in ("leader", "majority"):
            if policy == "majority":
                tot = sum(paths[m].pos[k] for m in pool)
                want = int(np.sign(tot))
            else:
                want = d if (pos != d) else pos
            if policy == "leader" and pos == d:
                want = pos
            if (paths[cur].pos[k] if cur != FLAT else 0) != want:
                cand = [m for m in pool if paths[m].pos[k] == want and m != cur]
                new = max(cand, key=lambda m: running_pnl(paths[m], k, unit, costs.contracts)) if (cand and want != 0) else FLAT
        else:
            raise ValueError(policy)
        if new != cur:
            plan.append((plan_start, k, cur))
            cur, plan_start = new, k
    plan.append((plan_start, SESSION_MIN, cur))
    return plan
