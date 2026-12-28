"""Time-based VWAP entries (ari 2026-12-28): at 10:00 read the side of VWAP and the stretch in SDs, look up how often
price came back to VWAP by 10:30, 11:00 and 12:00 on past days like this one, and trade on that chance.

The same question can be asked again at 10:30 and 11:00 when VWAP is still untouched ("not back yet: how likely by the
next mark?"). The clock is the exit: a position that has not reached its target is closed at the mark its chance was
quoted for. Every chance and every expected result uses earlier days only.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from quant.live.vwap_retest import N, NQ, TEN, Market, trade

DECIDE = {"10:00": TEN, "10:30": TEN + 30, "11:00": TEN + 60}
MARKS = {"10:30": TEN + 30, "11:00": TEN + 60, "12:00": TEN + 120, "16:00": N - 1}
STOPS = (0.5, 1.0, 1.5, 2.0, 0.0)                  # multiples of the distance to VWAP; 0 = no stop, only the clock
TARGETS = (1.0, 0.5)                               # share of the way to VWAP
EDGES = (1.0, 1.5, 2.0)                            # stretch bands in SDs: under 1, 1 to 1.5, 1.5 to 2, over 2
BANDS = ("under 1 SD", "1 to 1.5 SD", "1.5 to 2 SD", "over 2 SD")
SHRINK = 10                                        # days of the overall average mixed into each group's estimate


@dataclass(frozen=True)
class Clock:
    at: str = "10:00"             # 10:00, 10:30, 11:00, or "first": the first of the three that qualifies
    by: str = "11:00"             # the mark whose chance is read, and the exit time; "next" = the next mark
    chance: float = 0.6           # smallest chance of a retest by that mark; 0 = not asked
    edge: bool = False            # the same trade must also have made money on average on the past days like this one
    stop: float = 1.0
    target: float = 1.0
    lookback: int = 250           # past sessions used
    by_side: bool = True          # separate chances above and below VWAP

    def words(self) -> str:
        when = "at 10:00, else 10:30, else 11:00" if self.at == "first" else f"at {self.at}"
        by = "the next mark" if self.by == "next" else self.by
        ask = [f"the chance of a retest by {by} is at least {self.chance:.0%}"] if self.chance else []
        ask += ["that trade made money on past days like it"] if self.edge else []
        return (f"{when}, VWAP untouched, trade back to {'VWAP' if self.target == 1 else 'half way to VWAP'} if " + " and ".join(ask or ["always"]) +
                f"; {'no stop' if not self.stop else f'stop {self.stop:g}x the distance'}; out by {by}; {self.lookback} past sessions, "
                f"{'side and stretch' if self.by_side else 'stretch only'}")


class Table:
    """What happened on every day after each decision time."""

    def __init__(self, days, mk: Market = NQ):
        n, D, M = len(days), len(DECIDE), len(MARKS)
        self.day = np.array([d.day for d in days])
        self.live = np.zeros((n, D), bool)                  # VWAP untouched since 10:00
        self.side = np.zeros((n, D), int)
        self.z = np.zeros((n, D))
        self.hit = np.zeros((n, D, M), bool)
        self.pnl = np.full((n, D, M, len(STOPS), len(TARGETS)), np.nan)
        for q, d in enumerate(days):
            prev = np.r_[d.vw[0], d.vw[:-1]]
            for a, i in enumerate(DECIDE.values()):
                if d.hit <= i:
                    continue
                s0 = 1 if d.c[i] >= d.vw[i] else -1
                dist = abs(d.c[i] - d.vw[i])
                self.live[q, a], self.side[q, a], self.z[q, a] = True, s0, dist / max(d.sd[i], 1e-9)
                e = d.o[i + 1]
                for b, j in enumerate(MARKS.values()):
                    if j <= i:
                        continue
                    self.hit[q, a, b] = d.hit <= j
                    for k, st in enumerate(STOPS):
                        for t, tg in enumerate(TARGETS):
                            goal = prev if tg == 1 else np.full(N, d.c[i] - s0 * dist * tg)
                            self.pnl[q, a, b, k, t] = trade(d, i + 1, -s0, e + s0 * dist * st if st else np.nan, goal, j, mk)[0]
        self.band = np.digitize(self.z, EDGES)
        self._w: dict = {}

    def _past(self, a: int, lookback: int, by_side: bool):
        """(days x days) weights of the past days in the same group, and of all past days untouched at this time."""
        key = (a, lookback, by_side)
        if key not in self._w:
            q = np.arange(len(self.day))
            past = (q[None] < q[:, None]) & (q[None] >= q[:, None] - lookback) & self.live[None, :, a]
            like = past & (self.band[:, a][None] == self.band[:, a][:, None])
            if by_side:
                like &= self.side[:, a][None] == self.side[:, a][:, None]
            self._w[key] = like.astype(np.float32), past.astype(np.float32)
        return self._w[key]

    def estimate(self, x: np.ndarray, a: int, lookback: int, by_side: bool) -> np.ndarray:
        """Average of x over the past days like each day, pulled toward the average of all past days."""
        like, past = self._past(a, lookback, by_side)
        x = np.nan_to_num(x.astype(np.float32))
        n_all = past.sum(1)
        base = past @ x / np.maximum(n_all, 1)
        out = (like @ x + SHRINK * base) / (like.sum(1) + SHRINK)
        return np.where(n_all >= 40, out, np.nan)            # no trades before there is a history

    def run(self, r: Clock) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(net $, traded, chance used) per day; at most one trade a day."""
        n = len(self.day)
        pnl, on, used = np.zeros(n), np.zeros(n, bool), np.full(n, np.nan)
        marks, times = list(MARKS), list(DECIDE)
        k, t = STOPS.index(r.stop), TARGETS.index(r.target)
        for a, name in enumerate(times):
            if r.at not in ("first", name):
                continue
            b = a if r.by == "next" else marks.index(r.by)
            if list(MARKS.values())[b] <= DECIDE[name]:
                continue
            p = self.estimate(self.hit[:, a, b], a, r.lookback, r.by_side)
            go = self.live[:, a] & ~on & (p >= max(r.chance, 1e-9))
            if r.edge:
                go &= self.estimate(self.pnl[:, a, b, k, t], a, r.lookback, r.by_side) > 0
            pnl[go], on[go], used[go] = self.pnl[go, a, b, k, t], True, p[go]
        return pnl, on, used


def grid() -> list[Clock]:
    where = [(a, b) for a, b in product(("10:00", "10:30", "11:00"), ("10:30", "11:00", "12:00")) if a < b] + [("first", "next"), ("first", "12:00")]
    ask = [(c, False) for c in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9)] + [(0.0, True), (0.5, True), (0.6, True), (0.7, True)]
    return [Clock(a, b, c, e, s, t, n, q) for (a, b), (c, e), s, t, n, q in product(where, ask, STOPS, TARGETS, (120, 250, 750), (True, False))]
