"""Time-based VWAP entries, the wide version (ari 2026-12-28): every way to trade "price is back at VWAP by 10:15, 10:30,
11:00, 12:00" that differs in entry time, entry price, stop, target, clock exit and day type.

All days are mirrored so that price is ABOVE VWAP at 10:00 and the fade is a short; `side` keeps the real direction.
At a decision time with VWAP untouched since 10:00 the entry is one of
  now      market at the next open
  turn     market after a close a quarter SD off the high since the decision (within 30 minutes)
  better   a resting order further from VWAP by half or once the distance, good for 30 minutes, cancelled at a retest
  scale    half now, half with a resting order once the distance further out (same stop and target)
and leaves at the target, the stop or the clock, whichever is first (the stop wins a bar that reaches both). `flip` then
joins the move when the clock runs out with VWAP still untouched. Everything known at the decision, nothing later.
"""
from __future__ import annotations

from itertools import product

import numpy as np

from quant.live.vwap_retest import N, NQ, TEN, Market

AT = (0, 5, 10, 15, 20, 30, 45)                                  # minutes after 10:00
ENTRIES = ("now", "turn", "better 0.5x", "better 1x", "scale")
STOPS = ("1x", "2x", "3x", "or0.25", "or0.5", "or1", "none")     # x = distance to VWAP, or = 09:30-10:00 range
TARGETS = ("half", "vwap", "past", "far")                        # half way, VWAP, 0.5 SD and 1 SD beyond VWAP
ENDS = {"10:15": 15, "10:30": 30, "11:00": 60, "11:30": 90, "12:00": 120, "13:00": 180, "16:00": 360}
WAIT = 30
MICRO_FEE = 12.0                                                 # $ a round trip for ten micros

SIDE, Z, SLOPE, RANGE, LAST5 = ("both", "above", "below"), ("any", "<1", ">=0.5", ">=1", "1-2"), ("any", "with", "against"), ("any", "wide", "narrow"), ("any", "turning", "stretching")
FILTERS = list(product(SIDE, Z, SLOPE, RANGE, LAST5))


class Timed:
    def __init__(self, days, mk: Market = NQ):
        self.mk, self.day = mk, np.array([d.day for d in days])
        s = self.side = np.array([d.side for d in days])
        up = s[:, None] > 0
        g = lambda k: np.stack([getattr(d, k) for d in days])
        o, h, l, c, v = (g(k) for k in ("o", "h", "l", "c", "vw"))
        self.O, self.C, self.V = (np.where(up, x, -x) for x in (o, c, v))
        self.H, self.L = np.where(up, h, -l), np.where(up, l, -h)
        self.S = np.maximum(g("sd"), 1e-9)
        self.hit = np.array([d.hit for d in days])
        self.pV = np.c_[self.V[:, :1], self.V[:, :-1]]
        self.pS = np.c_[self.S[:, :1], self.S[:, :-1]]
        self.OR = self.H[:, :TEN + 1].max(1) - self.L[:, :TEN + 1].min(1)
        cum = np.r_[0.0, np.cumsum(self.OR)]
        i = np.arange(len(days))
        lo = np.maximum(i - 20, 0)
        self.usual = np.where(i >= 5, (cum[i] - cum[lo]) / np.maximum(i - lo, 1), np.nan)
        self.J, self.i = np.arange(N)[None], i

    def _first(self, cond, start):
        x = cond & (self.J >= start[:, None])
        k = x.argmax(1)
        return np.where(x[self.i, k], k, N)

    def _at(self, X, k):
        return X[self.i, np.minimum(k, N - 1)]

    def live(self, at: int) -> np.ndarray:
        T = TEN + at
        return (self.hit > T) & (self.C[:, T] > self.V[:, T])

    def filters(self, at: int) -> np.ndarray:
        """(days x len(FILTERS)) of what is known at the decision."""
        T = TEN + at
        z = (self.C[:, T] - self.V[:, T]) / self.S[:, T]
        slope, mom, big = self.V[:, T] - self.V[:, T - 15], self.C[:, T] - self.C[:, T - 5], self.OR / self.usual
        yes = np.ones(len(z), bool)
        m = {"side": (yes, self.side > 0, self.side < 0), "z": (yes, z < 1, z >= .5, z >= 1, (z >= 1) & (z < 2)), "slope": (yes, slope > 0, slope <= 0),
             "range": (yes, big >= 1, big < 1), "last5": (yes, mom < 0, mom >= 0)}
        return np.stack([a & b & c & d & e for a, b, c, d, e in product(*m.values())], 1)

    def _leg(self, ok, start, price, ref, base, dist, same_bar: bool):
        """Exit bars and prices of a short filled at `price` on bar `start`: {stop: (bar, price)}, {target: (bar, price)}."""
        tk = self.mk.tick
        stops, tgts = {}, {}
        for k in STOPS:
            lvl = np.full(len(ref), np.inf) if k == "none" else base + (dist * float(k[:-1]) if k.endswith("x") else self.OR * float(k[2:]))
            j = self._first(self.H >= lvl[:, None], start)
            stops[k] = j, np.maximum(lvl, self._at(self.O, j)) + tk
        s1 = start + 1 if same_bar else start                    # after a resting fill the target counts from the next bar
        for k, lvl in (("half", np.broadcast_to((ref - dist / 2)[:, None], self.L.shape)), ("vwap", self.pV), ("past", self.pV - .5 * self.pS), ("far", self.pV - self.pS)):
            j = self._first(self.L <= lvl, s1)
            tgts[k] = j, np.minimum(self._at(lvl, j), self._at(self.O, j))
        return ok, start, price, stops, tgts

    def legs(self, at: int, entry: str) -> list:
        """[(weight, leg)]"""
        T, tk = TEN + at, self.mk.tick
        live, c, dist = self.live(at), self.C[:, T], self.C[:, T] - self.V[:, T]
        t1 = np.full(len(c), T + 1)
        if entry == "now":
            o = self.O[:, T + 1]
            return [(1.0, self._leg(live, t1, o - tk, c, o, dist, False))]
        if entry == "turn":
            top = np.maximum.accumulate(np.where(self.J >= T, self.H, -np.inf), 1)
            j = self._first((self.C <= top - .25 * self.S[:, [T]]) & (self.J <= T + WAIT), t1)
            ok = live & (j < self.hit) & (j < N - 1)
            cj, dj = self._at(self.C, j), self._at(self.C, j) - self._at(self.V, j)
            ok &= dj > 0
            o = self._at(self.O, j + 1)
            return [(1.0, self._leg(ok, j + 1, o - tk, cj, o, dj, False))]
        k = {"better 0.5x": .5, "better 1x": 1.0, "scale": 1.0}[entry]
        lvl = c + k * dist
        j = self._first((self.H >= (lvl + tk)[:, None]) & (self.J <= T + WAIT), t1)
        ok = live & (j < self.hit) & (j < N)
        fill = np.maximum(lvl, self._at(self.O, j))
        rest = self._leg(ok, j, fill, c, np.maximum(lvl, fill), dist, True)
        if entry != "scale":
            return [(1.0, rest)]
        return [(.5, self._leg(live, t1, self.O[:, T + 1] - tk, c, lvl, dist, False)), (.5, rest)]

    def paths(self, at: int, entry: str):
        """Yields (stop, target, end, flip, net $ per day, traded per day, reached the target per day)."""
        L, mk = self.legs(at, entry), self.mk
        T = TEN + at
        for sn, tn, (en, e) in product(STOPS, TARGETS, ENDS.items()):
            end = TEN + e
            if end <= T + 1:
                continue
            usd, on, won, timed = np.zeros(len(self.day)), np.zeros(len(self.day), bool), np.zeros(len(self.day), bool), np.zeros(len(self.day), bool)
            for w, (ok, start, price, stops, tgts) in L:
                (a, pa), (t, pt) = stops[sn], tgts[tn]
                m = ok & (start <= end)
                stop, tgt = (a <= t) & (a <= end), (t < a) & (t <= end)
                px = np.where(stop, pa, np.where(tgt, pt, self.C[:, end] + mk.tick))
                fee = 2 * mk.commission if w == 1 else MICRO_FEE
                usd += np.where(m, w * ((price - px) * mk.point - fee), 0.0)
                on |= m
                won |= m & tgt
                timed |= m & ~stop & ~tgt
            yield sn, tn, en, False, usd, on, won
            if en in ("10:30", "11:00", "12:00"):
                f = timed & (self.hit > end)
                buy, line = self.O[:, end + 1] + mk.tick, self.V[:, end]
                f &= buy > line
                j = self._first(self.L <= line[:, None], np.full(len(f), end + 1))
                out = np.where(j < N, np.minimum(line, self._at(self.O, j)), self.C[:, -1]) - mk.tick
                yield sn, tn, en, True, usd + np.where(f, (out - buy) * mk.point - 2 * mk.commission, 0.0), on, won


def words(at: int, entry: str, stop: str, target: str, end: str, flip: bool, flt: tuple) -> str:
    t = f"10:{at:02d}"
    e = {"now": f"{t}: enter at market", "turn": f"{t}: enter once price turns 0.25 SD back (30 min)", "better 0.5x": f"{t}: resting order half the distance further out (30 min)",
         "better 1x": f"{t}: resting order one distance further out (30 min)", "scale": f"{t}: half now, half one distance further out (30 min)"}[entry]
    s = "no stop" if stop == "none" else f"stop {stop[:-1]}x the distance" if stop.endswith("x") else f"stop {float(stop[2:]):g}x the opening range"
    g = {"half": "half way", "vwap": "VWAP", "past": "0.5 SD past VWAP", "far": "1 SD past VWAP"}[target]
    side, z, slope, rng, last = flt
    f = [x for x in ("" if side == "both" else f"only {side} VWAP", "" if z == "any" else f"stretch {z} SD", "" if slope == "any" else f"VWAP moving {slope} the stretch",
                     "" if rng == "any" else f"{rng} opening range", "" if last == "any" else f"last 5 min {last}") if x]
    return f"{e}; target {g}; {s}; out by {end}{', then join the move if VWAP is untouched' if flip else ''}" + ("; " + ", ".join(f) if f else "")
