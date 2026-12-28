"""ari's five strategies on the VWAP retest probabilities (2026-12-28), written as settings of one model.

  1 fade      10:00 snapshot, trade back to VWAP, size by distance, out at 11:30
  2 delayed   the same at 10:05 (or later) if VWAP is still untouched
  3 scaled    size and stop set by the distance band
  4 neutral   flat at the retest and no second fade; what a small rest, a second fade or an opening-range breakout adds
  5 filtered  entry only after a lower high (short) or higher low (long), less size on Monday and Thursday

VWAP, SD bands and fills are those of quant.live.vwap_retest. One fade a day, before the first retest. Sizes are shares
of one NQ; anything but a whole contract is charged as micros (MICRO per side for each tenth).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from quant.live.vwap_retest import N, NQ, TEN, Day, Market

MICRO = 0.60                                       # $ per side per micro (a tenth of one NQ)
STOPS = ("2sd", "bands", "15pt", "40pt", "1x", "1.5x", "none")
TARGETS = ("vwap", "half", "partial", "trail")
CONFIRMS = ("", "swing", "bar5")


@dataclass(frozen=True)
class Plan:
    """The path of one unit. size and slow scale it: see Sized."""
    at: int = 0                 # minutes after 10:00 of the decision, or the first minute a confirmation counts
    until: int = 0              # last minute for a confirmed entry
    confirm: str = ""           # "", swing (1-min pivots), bar5 (5-min bars)
    stop: str = "2sd"
    target: str = "vwap"
    end: int = TEN + 90         # exit bar: 11:30
    after: str = ""             # after the retest: "", rest (a fifth of the size kept to 16:00), again (fade again), break (opening range)


@dataclass(frozen=True)
class Sized:
    plan: Plan
    size: tuple = (1.0, 1.0, 1.0)     # inside 1 SD, 1 to 2 SD, beyond 2 SD
    slow: float = 1.0                 # Monday and Thursday multiplier
    side: str = "both"

    def words(self) -> str:
        p = self.plan
        t = lambda m: f"{(600 + m) // 60}:{(600 + m) % 60:02d}"
        when = f"{t(p.at)}, VWAP untouched" if not p.confirm else \
            f"{t(p.at)} to {t(p.until)}, VWAP untouched, after a {'lower high / higher low' if p.confirm == 'swing' else '5-minute lower high / higher low'}"
        stop = {"2sd": "stop at the 2 SD band", "bands": "stop at the 1.5 / 2.5 / 3.5 SD band by distance", "15pt": "stop 15 points", "40pt": "stop 40 points",
                "1x": "stop 1x the distance", "1.5x": "stop 1.5x the distance", "none": "no stop"}[p.stop]
        tgt = {"vwap": "target VWAP", "half": "target half way", "partial": "half off half way, rest at VWAP", "trail": "stop to entry at half way, target VWAP"}[p.target]
        s = f"{when}: back to VWAP; {tgt}; {stop}; out by {t(p.end - TEN)}; size " + "/".join(f"{x:.0%}" for x in self.size)
        s += {"": "", "rest": "; keep a fifth to 16:00", "again": "; fade again after the retest", "break": "; then trade an opening-range breakout"}[p.after]
        return s + (f"; Mon and Thu at {self.slow:.0%}" if self.slow != 1 else "") + ("" if self.side == "both" else f"; {self.side} only")


def leg(d: Day, i: int, s: int, stop: float, tgt, end: int) -> tuple[float, int, str]:
    """(exit price before slippage, bar, why) of a position held from bar i; same order rules as vwap_retest.trade."""
    adv = d.l[i:end + 1] <= stop if s > 0 else d.h[i:end + 1] >= stop
    a = int(np.argmax(adv)) if np.isfinite(stop) and adv.any() else N
    t = N
    if tgt is not None:
        fav = d.h[i:end + 1] >= tgt[i:end + 1] if s > 0 else d.l[i:end + 1] <= tgt[i:end + 1]
        t = int(np.argmax(fav)) if fav.any() else N
    if a <= t and a < N:
        return (min(stop, d.o[i + a]) if s > 0 else max(stop, d.o[i + a])), i + a, "stop"
    if t < N:
        return (max(tgt[i + t], d.o[i + t]) if s > 0 else min(tgt[i + t], d.o[i + t])), i + t, "target"
    return d.c[end], end, "time"


def confirmed(d: Day, s0: int, how: str) -> np.ndarray:
    """True at the close of each bar once a lower high (above VWAP) or higher low (below) has formed after 10:00."""
    x = d.h if s0 > 0 else -d.l
    ok = np.zeros(N, bool)
    if how == "bar5":                                      # 5-minute bars after 10:00, known at their close
        b = x[TEN + 1:TEN + 1 + 5 * ((N - TEN - 1) // 5)].reshape(-1, 5).max(1)
        k = np.flatnonzero(b[1:] < b[:-1]) + 1
        first = TEN + 5 * (int(k[0]) + 1) if len(k) else N
    else:                                                  # pivots: higher than two bars on each side, known two bars later
        y = x[TEN + 1:]
        m = y[2:-2]
        piv = np.flatnonzero((m > y[1:-3]) & (m > y[:-4]) & (m >= y[3:-1]) & (m >= y[4:])) + 2
        k = np.flatnonzero(y[piv][1:] < y[piv][:-1]) + 1
        first = TEN + 1 + int(piv[k[0]]) + 2 if len(k) else N
    ok[first:] = True
    return ok


def stop_at(d: Day, i: int, s0: int, how: str) -> float:
    """Stop price for a fade decided at the close of bar i with price on side s0 of VWAP."""
    px, vw, sd = d.c[i], d.vw[i], max(d.sd[i], 1e-9)
    dist, z = abs(px - vw), abs(px - vw) / sd
    if how == "none":
        return np.nan
    if how.endswith("pt"):
        return px + s0 * float(how[:-2])
    if how.endswith("x"):
        return px + s0 * dist * float(how[:-1])
    k = 2.0 if how == "2sd" else (1.5 if z < 1 else 2.5 if z < 2 else 3.5)
    return vw + s0 * max(k, z + 0.5) * sd                  # never closer than half an SD


def run_day(d: Day, p: Plan, mk: Market = NQ) -> list[tuple[float, float, int, int, int]]:
    """[(points x size after slippage, contracts traded in and out, distance band, direction, entry bar)] for one unit."""
    i0, out = TEN + p.at, []
    prev = np.r_[d.vw[0], d.vw[:-1]]
    i = i0
    if p.confirm:
        ok = np.flatnonzero(confirmed(d, d.side, p.confirm)[i0:TEN + p.until + 1])
        i = i0 + int(ok[0]) if len(ok) else N
    if i + 1 <= p.end and d.hit > i:
        out.append(fade(d, i, p, prev, mk))
        if p.after == "again":
            j, z = d.hit, (d.c - d.vw) / np.maximum(d.sd, 1e-9)
            while j < p.end:
                far = np.flatnonzero(np.abs(z[j:p.end]) >= 1)
                if not len(far):
                    break
                i = j + int(far[0])
                x = fade(d, i, p, prev, mk)
                out.append(x[:5])
                s0 = 1 if z[i] > 0 else -1
                back = np.flatnonzero((d.l[i + 1:] <= d.vw[i + 1:]) if s0 > 0 else (d.h[i + 1:] >= d.vw[i + 1:]))
                j = i + 1 + int(back[0]) if len(back) else N
    if p.after == "break" and d.hit < N - 1:
        hi, lo = d.h[:TEN + 1].max(), d.l[:TEN + 1].min()
        w = slice(d.hit, TEN + 301)                        # from the retest to 15:00
        k = np.flatnonzero((d.c[w] > hi) | (d.c[w] < lo))
        if len(k):
            i = d.hit + int(k[0])
            s = 1 if d.c[i] > hi else -1
            stop = d.vw[i]
            if s * (d.o[i + 1] - stop) > 0:
                e = d.o[i + 1] + s * mk.tick
                px, _, why = leg(d, i + 1, s, stop, np.full(N, e + 2 * (e - stop)), N - 1)
                out.append((s * (px - e) - (mk.tick if why != "target" else 0), 1.0, 3, s, i + 1))
    return out


def fade(d: Day, i: int, p: Plan, prev: np.ndarray, mk: Market):
    s0 = 1 if d.c[i] >= d.vw[i] else -1
    s, dist, z = -s0, abs(d.c[i] - d.vw[i]), abs(d.c[i] - d.vw[i]) / max(d.sd[i], 1e-9)
    e, stop, half = d.o[i + 1] + s * mk.tick, stop_at(d, i, s0, p.stop), np.full(N, d.c[i] + s * dist / 2)
    cost = lambda why: mk.tick if why != "target" else 0.0
    pts = lambda x: s * (x[0] - e) - cost(x[2])
    band = 0 if z < 1 else 1 if z < 2 else 2
    full = leg(d, i + 1, s, stop, half if p.target == "half" else prev, p.end)
    if p.target in ("vwap", "half"):
        if p.after == "rest" and full[2] == "target" and full[1] < N - 1:
            rest = leg(d, full[1] + 1, s, e, None, N - 1)
            return .8 * pts(full) + .2 * pts(rest), 1.0, band, s, i + 1
        return pts(full), 1.0, band, s, i + 1
    h = leg(d, i + 1, s, stop, half, p.end)
    if p.target == "partial":                              # half off only when the distance is large
        return (pts(full) if band == 0 else .5 * pts(h) + .5 * pts(full)), 1.0, band, s, i + 1
    if h[2] != "target" or h[1] >= p.end:
        return pts(h if h[2] != "target" else full), 1.0, band, s, i + 1
    if s * (prev[h[1]] - half[h[1]]) <= 0 or full[1] == h[1] and full[2] == "target":
        return pts(full), 1.0, band, s, i + 1              # VWAP reached on the same bar
    return pts(leg(d, h[1] + 1, s, e, prev, p.end)), 1.0, band, s, i + 1


class Table:
    """Each plan's trades on each day, once; sizes are applied afterwards."""

    def __init__(self, days: list[Day], mk: Market = NQ):
        self.days, self.mk = days, mk
        self.day = np.array([d.day for d in days])
        wd = pd.DatetimeIndex(self.day).dayofweek.to_numpy()
        self.slow = np.isin(wd, (0, 3))
        self._t: dict = {}

    def trades(self, p: Plan) -> np.ndarray:
        """Rows of (day number, points, band, direction)."""
        if p not in self._t:
            self._t[p] = np.array([(q, x[0], x[2], x[3]) for q, d in enumerate(self.days) for x in run_day(d, p, self.mk)], float).reshape(-1, 4)
        return self._t[p]

    def run(self, r: Sized) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(net $, trades, winning trades) per day."""
        return price(self.trades(r.plan), r, self.slow, self.mk)


def price(t: np.ndarray, r: Sized, slow: np.ndarray, mk: Market = NQ):
    q = t[:, 0].astype(int)
    w = np.array((*r.size, 1.0))[t[:, 2].astype(int)] * np.where(slow[q], r.slow, 1.0)
    if r.side != "both":
        w = np.where((t[:, 3] > 0) == (r.side == "long"), w, 0.0)
    fee = np.where(np.isclose(w, np.round(w)), 2 * mk.commission * w, 2 * MICRO * 10 * w)
    usd, on, n = w * t[:, 1] * mk.point - fee, w > 0, len(slow)
    return np.bincount(q, usd, n), np.bincount(q, on, n), np.bincount(q, on & (usd > 0), n)


def as_written() -> dict[str, Sized]:
    """The five strategies with the sizes, stops and exits of the text."""
    e1130, e12 = TEN + 90, TEN + 120
    core = Plan()
    return {
        "1 Classic 10:00 fade": Sized(core, (1., .5, 0.)),
        "2 Still away at 10:05": Sized(Plan(at=5)),
        "3 Scaled by distance": Sized(Plan(stop="bands", target="trail", end=e1130), (1., .6, .25)),
        "4 Neutral after the retest, then breakout": Sized(Plan(after="break"), (1., .5, 0.)),
        "5 Weekday and confirmation": Sized(Plan(until=60, confirm="swing", target="partial", end=e12), (1., 1., 1.), .5),
    }


SIZES = ((1., 1., 1.), (1., .5, 0.), (1., .6, .25), (1., 0., 0.), (0., 1., 0.), (0., 1., 1.), (.5, 1., 1.), (.25, .6, 1.))
SLOWS = (1.0, 0.5, 0.0)
SIDES = ("both", "long", "short")


def plans() -> dict[str, list[Plan]]:
    ends = (TEN + 60, TEN + 90, TEN + 120, N - 1)
    core = list(product(STOPS, TARGETS, ends))
    return {
        "1": [Plan(0, 0, "", s, t, e) for s, t, e in core],
        "2": [Plan(a, a, "", s, t, e) for a in (5, 15, 30) for s, t, e in core if e > TEN + a],
        "4": [Plan(a, a, "", s, "vwap", TEN + 90, x) for a in (0, 5, 30) for s in STOPS for x in ("rest", "again", "break")],
        "5": [Plan(a, u, c, s, t, e) for a, u in ((0, 30), (0, 60), (30, 90)) for c in ("swing", "bar5") for s, t, e in core if e > TEN + u],
    }


def family(key: str, r: Sized) -> str:
    """Strategy 3 is any plain fade whose size falls with distance and whose stop follows the bands."""
    return "3" if key in "12" and r.plan.stop == "bands" and r.size[0] > r.size[1] > 0 else key


def grid(key: str) -> list[tuple[tuple, float, str]]:
    return [(z, w, sd) for z, w, sd in product(SIZES, SLOWS, SIDES)]
