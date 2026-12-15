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
            te = pd.Timestamp(r.entry_t, tz=NY) - pd.Timedelta(minutes=tf)
            tx = pd.Timestamp(r.exit_t, tz=NY) - pd.Timedelta(minutes=tf if r.why == "signal" else 0)
            a, z = max(0, _minute(te, t0)), min(SESSION_MIN, _minute(tx, t0))
            if z <= a:
                z = min(SESSION_MIN, a + 1)
            e_raw = r.entry - d * costs.slip_pts                          # undo the model's slippage
            x_raw = r.exit + d * costs.slip_pts if r.why != "target" else r.exit
            pos[a:z] = d
            seg = q[a:z + 1].copy()
            seg[0], seg[-1] = e_raw, x_raw
            inc[a:z] = d * np.diff(seg)
            fills[a] += 1
            fills[z] += 1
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


def best_schedules(paths: dict, grids=(15, 30, 60), max_switches: int = 5, costs: Costs = Costs()) -> pd.DataFrame:
    """For each window size and each cap on handovers (0..max_switches), the schedule with the highest net PnL.
    Dynamic programming over (window, model, handovers used). Returns one row per (grid, cap) with the plan."""
    ids = list(paths)
    K = len(ids)
    unit = _unit(costs) * costs.contracts
    P = np.stack([paths[m].pos for m in ids])          # K x 390
    I = np.stack([paths[m].inc for m in ids]) * POINT * costs.contracts
    F = np.stack([paths[m].fills for m in ids])        # K x 391
    rows = []
    for g in grids:
        bounds = list(range(0, SESSION_MIN, g)) + [SESSION_MIN]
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
