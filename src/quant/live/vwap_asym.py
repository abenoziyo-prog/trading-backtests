"""The asymmetric risk model on VWAP entries (ari 2026-12-28): small fixed losses, half off at the first target, a
trailed runner, and a position sized as a share of current equity.

Results are in R, the distance from entry to the first stop. One trade a day, decided at a fixed time with VWAP untouched
since 10:00. `fade` trades toward VWAP, `join` away from it. The life of a trade, in order within each bar:

  stop         filled first when a bar reaches both; gaps fill at the open
  first target VWAP (at least a quarter R) or 1.1R: half is taken off (or nothing: the whole position runs), and the stop
               moves to entry plus 0.2R, never closer than half the gain just made
  time stop    not in profit at 11:00 (entries to 10:15) or 11:30 (later entries): out
  soft exit    five closes in a row at -0.65R or worse: out
  trail        after the first target only, from the next bar: the low of the last 15 or 30 minutes, or 3 average
               5-minute ranges below the best price; "close" keeps the raised stop and holds to 16:00

Everything is flat at 16:00.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from quant.live.vwap_retest import N, NQ, TEN, Market
from quant.live.vwap_timed import Timed

AT = (0, 5, 10, 15, 20, 30)
STYLE = ("now", "turn")
WAY = ("fade", "join")
STOPS = ("band", "swing", "or0.25", "or0.5", "12pt", "25pt", "40pt")      # band = the 2 SD band for a fade, VWAP for a join
TIME = (True, False)
SOFT = (True, False)
FIRST = ("vwap half", "1.1R half", "1.1R none")
TRAIL = ("low15", "low30", "atr", "close")
PATHS = list(product(STOPS, TIME, SOFT, FIRST, TRAIL))
AS_WRITTEN = ("band", True, True, "vwap half", "low15")
MIN_STOP = 5.0                                                             # points
MICRO_FEE = 12.0                                                           # $ a round trip for ten micros


def _roll(X: np.ndarray, k: int, how: str) -> np.ndarray:
    r = pd.DataFrame(X.T).rolling(k, min_periods=1)
    return getattr(r, how)().to_numpy().T


class Asym:
    def __init__(self, days, mk: Market = NQ):
        self.T, self.mk = Timed(days, mk), mk
        self.day = self.T.day

    def frame(self, way: str):
        """Prices seen from the trade: up is profit."""
        t = self.T
        return (t.O, t.H, t.L, t.C, t.V) if way == "join" else (-t.O, -t.L, -t.H, -t.C, -t.V)

    def entry(self, at: int, style: str, way: str):
        """(days entered, signal bar per day)"""
        t, T = self.T, TEN + at
        live = t.live(at)
        if style == "now":
            return live, np.full(len(live), T)
        if way == "fade":                                                  # price turns back toward VWAP
            top = np.maximum.accumulate(np.where(t.J >= T, t.H, -np.inf), 1)
            j = t._first((t.C <= top - .25 * t.S[:, [T]]) & (t.J <= T + 30), np.full(len(live), T + 1))
        else:                                                              # a new high after the decision
            top = np.maximum.accumulate(np.where(t.J <= T, t.H, -np.inf), 1)[:, [T]]
            j = t._first((t.C > top) & (t.J <= T + 30), np.full(len(live), T + 1))
        return live & (j < t.hit) & (j < N - 1) & (t._at(t.C, j) > t._at(t.V, j)), j

    def run(self, at: int, style: str, way: str):
        """(R per day, 1R in points per day, entered per day), rows in the order of PATHS."""
        t, tk = self.T, self.mk.tick
        ok, sig = self.entry(at, style, way)
        n, K = len(ok), len(PATHS)
        R, D, on = np.zeros((K, n), np.float32), np.zeros((K, n), np.float32), np.zeros((K, n), bool)
        d = np.flatnonzero(ok)
        if not len(d):
            return R, D, on
        O, H, L, C, V = (x[d] for x in self.frame(way))
        sig, i = sig[d], np.arange(len(d))
        e = O[i, sig + 1] + tk
        c, v, sd, rng = C[i, sig], V[i, sig], t.S[d][i, sig], t.OR[d]
        low15, low30 = _roll(L, 15, "min"), _roll(L, 30, "min")
        five = _roll(_roll(H, 5, "max") - _roll(L, 5, "min"), 30, "mean")
        dist = {}
        for s in STOPS:
            if s == "band":
                lvl = v - np.maximum(2.0, (v - c) / sd + .5) * sd if way == "fade" else v
                x = e - lvl
            elif s == "swing":
                x = e - low15[i, sig] + tk
            else:
                x = rng * float(s[2:]) if s.startswith("or") else np.full(len(d), float(s[:-2]))
            dist[s] = np.maximum(x, MIN_STOP)
        # every path but "1.1R none" is simulated; that one shares the path of "1.1R half" and weights the runner fully
        sim = [p for p in PATHS if p[3] != "1.1R none"]
        S = np.stack([dist[p[0]] for p in sim], 1)
        time, soft = np.array([p[1] for p in sim])[None], np.array([p[2] for p in sim])[None]
        at_vwap = np.array([p[3] == "vwap half" for p in sim])[None]
        tr = np.array([TRAIL.index(p[4]) for p in sim])[None]
        E = e[:, None]
        stop, best = E - S, np.broadcast_to(E, S.shape).copy()
        fixed = E + 1.1 * S
        leg1, leg2 = np.zeros_like(S), np.zeros_like(S)
        opened, scaled, bad = np.ones(S.shape, bool), np.zeros(S.shape, bool), np.zeros(S.shape, np.int16)
        clock = TEN + (60 if at <= 15 else 90)
        for j in range(int(sig.min()) + 1, N):
            act = opened & (sig < j)[:, None]
            o, h, l, cl = (x[:, j][:, None] for x in (O, H, L, C))
            out = act & (l <= stop)
            px = np.minimum(stop, o) - tk - E
            leg1 = np.where(out & ~scaled, px, leg1)
            leg2 = np.where(out, px, leg2)
            opened &= ~out
            act &= ~out
            goal = np.where(at_vwap, np.maximum(V[:, j - 1][:, None], E + .25 * S), fixed)
            hit = act & ~scaled & (h >= goal)
            got = np.maximum(goal, o) - E
            leg1 = np.where(hit, got, leg1)
            stop = np.where(hit, np.maximum(stop, E + np.minimum(.2 * S, .5 * got)), stop)
            scaled |= hit
            best = np.where(act, np.maximum(best, h), best)
            bad = np.where(act & ~scaled & (cl <= E - .65 * S), bad + 1, 0).astype(np.int16)
            quit_ = act & ~scaled & ((soft & (bad >= 5)) | (time & (j == clock) & (cl <= E)))
            if j == N - 1:
                quit_ = act
            px = cl - tk - E
            leg1 = np.where(quit_ & ~scaled, px, leg1)
            leg2 = np.where(quit_, px, leg2)
            opened &= ~quit_
            run = scaled & opened & ~hit
            if run.any():
                new = np.select([tr == 0, tr == 1, tr == 2], [low15[:, j][:, None] - tk, low30[:, j][:, None] - tk, best - 3 * five[:, j][:, None]], -np.inf)
                stop = np.where(run, np.maximum(stop, new), stop)
            if not opened.any():
                break
        fee = MICRO_FEE / self.mk.point
        at_ = {p: k for k, p in enumerate(sim)}
        for k, p in enumerate(PATHS):
            q = at_[p if p[3] != "1.1R none" else (*p[:3], "1.1R half", p[4])]
            pts = leg2[:, q] if p[3] == "1.1R none" else .5 * leg1[:, q] + .5 * leg2[:, q]
            R[k, d], D[k, d], on[k, d] = (pts - fee) / S[:, q], S[:, q], True
        return R, D, on


@dataclass(frozen=True)
class Rules:
    """The account rules of the text."""
    steps: tuple = ((50_000, .005), (150_000, .0075), (float("inf"), .01))
    week_r: float = 5.0          # lost in a week: half size the next week; 0 = off
    cooldown: bool = True        # half size on the trade after a full 1R loss
    unit: int = 1                # micros per step: 1 = whole micros, 10 = whole NQ contracts


def account(day, r, dist, on, start: float = 100_000.0, rules: Rules = Rules(), point: float = 20.0) -> pd.DataFrame:
    """One row a trade: equity before it, micros, $ result. Sizes use equity after the previous trade, rounded down."""
    eq, rows, week, lost, half, hurt = start, [], None, 0.0, False, False
    for i in np.flatnonzero(on):
        w = pd.Timestamp(str(day[i])).to_period("W")
        if w != week:
            half = bool(rules.week_r) and week is not None and lost <= -rules.week_r and w == week + 1
            week, lost = w, 0.0
        pct = next(p for top, p in rules.steps if eq < top)
        pct *= (.5 if half else 1.0) * (.5 if rules.cooldown and hurt else 1.0)
        n = max(int(eq * pct / (dist[i] * point / 10) / rules.unit) * rules.unit, 0)
        usd = n * dist[i] * point / 10 * r[i]
        rows.append((day[i], eq, n, usd, r[i]))
        eq += usd
        if n:
            lost += r[i]
            hurt = r[i] <= -1.0
    return pd.DataFrame(rows, columns=["day", "equity", "micros", "usd", "r"])


def words(at: int, style: str, way: str, path: tuple, flt: tuple) -> str:
    s, tm, sf, first, trail = path
    e = f"10:{at:02d} {'fade to VWAP' if way == 'fade' else 'join the move away from VWAP'}" + ("" if style == "now" else ", after a turn of 0.25 SD" if way == "fade" else ", after a new high/low")
    stop = {"band": "2 SD band" if way == "fade" else "VWAP", "swing": "15-minute swing"}.get(s, f"{s[2:]}x opening range" if s.startswith("or") else f"{s[:-2]} points")
    f = {"vwap half": "half off at VWAP", "1.1R half": "half off at 1.1R", "1.1R none": "no scale-out"}[first]
    tr = {"low15": "15-minute swing trail", "low30": "30-minute swing trail", "atr": "ATR trail", "close": "hold to 16:00"}[trail]
    side, z, slope, rg, last = flt
    x = [q for q in ("" if side == "both" else f"only {side} VWAP", "" if z == "any" else f"stretch {z} SD", "" if slope == "any" else f"VWAP moving {slope} the stretch",
                     "" if rg == "any" else f"{rg} opening range", "" if last == "any" else f"last 5 min {last}") if q]
    return f"{e}; 1R = {stop}; {f}; {tr}; {'time stop' if tm else 'no time stop'}; {'soft exit' if sf else 'no soft exit'}" + ("; " + ", ".join(x) if x else "")
