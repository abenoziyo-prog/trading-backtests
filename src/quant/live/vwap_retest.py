"""Models built on the "price comes back to VWAP after 10:00" study (Edgeful article, ari 2026-12-28).

Everything uses the VWAP that starts at 09:30 and its volume-weighted SD bands, on 1-minute bars by bar END. The side is
read at the close of the 10:00 bar; a retest is the first later bar whose range reaches the VWAP of its own close.

Four families:
  back     at time T, if VWAP has not been retested since 10:00, trade toward it (target VWAP or half way)
  away     same moment, trade the other way: chase the move, hoping today is a day it does not come back
  retest   at the first retest after 10:00, trade the bounce (original side) or the break through VWAP
  fade     from 10:00 on, every close beyond k SD is traded back toward VWAP (several trades a day)

Fills follow algo_models: signal at a bar's close, market fill at the next open with one tick of slippage, the stop
beats the target when one bar reaches both, a stop gapped through fills at the open, targets are resting limits at the
PREVIOUS bar's VWAP with no slippage, everything is flat at the exit time.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

NY = "America/New_York"
N = 390
TEN = 29                       # index of the bar that ends at 10:00


@dataclass(frozen=True)
class Market:
    point: float = 50.0        # $ per point
    tick: float = 0.25
    commission: float = 2.50   # per side


ES, NQ = Market(), Market(point=20.0)


@dataclass
class Day:
    day: str
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    vw: np.ndarray
    sd: np.ndarray
    side: int                  # +1 above VWAP at 10:00, -1 below
    hit: int                   # first bar after 10:00 that reaches VWAP (N = never)
    v: np.ndarray = None
    cv: np.ndarray = None


def make_days(b: pd.DataFrame, min_bars: int = 385) -> list[Day]:
    """Full cash sessions of bars indexed by bar END with a volume column (early closes are left out)."""
    m = b.index.hour * 60 + b.index.minute
    x = b[(m > 570) & (m <= 960)]
    out = []
    for d, g in x.groupby(x.index.strftime("%Y-%m-%d")):
        if len(g) < min_bars:
            continue
        i = (g.index.hour * 60 + g.index.minute - 571).to_numpy()
        a = {k: pd.Series(g[k].to_numpy(float), index=i).reindex(range(N)) for k in ("open", "high", "low", "close", "volume")}
        c = a["close"].ffill().bfill()
        o, h, l = (a[k].fillna(c).to_numpy() for k in ("open", "high", "low"))
        o, h, l = o.copy(), h.copy(), l.copy()
        c, v = c.to_numpy(), a["volume"].fillna(0).to_numpy()
        tp, cv = (h + l + c) / 3, np.maximum(np.cumsum(v), 1e-9)
        vw = np.cumsum(tp * v) / cv
        sd = np.sqrt(np.maximum(np.cumsum(tp * tp * v) / cv - vw * vw, 0))
        side = 1 if c[TEN] >= vw[TEN] else -1
        out.append(Day(d, o, h, l, c, vw, sd, side, first_hit(h, l, vw, side), v, cv))
    return out


def first_hit(h, l, vw, side: int, start: int = TEN + 1) -> int:
    k = np.flatnonzero((l[start:] <= vw[start:]) if side > 0 else (h[start:] >= vw[start:]))
    return start + int(k[0]) if len(k) else N


def trade(d: Day, i: int, s: int, stop: float, tgt: np.ndarray | None, end: int, mk: Market) -> tuple[float, int]:
    """(net $, exit bar) for a market entry at the open of bar i in direction s, flat at the close of bar `end`.
    tgt[j] is the resting target during bar j."""
    entry = d.o[i] + s * mk.tick
    adverse = d.l[i:end + 1] if s > 0 else -d.h[i:end + 1]
    js = np.flatnonzero(adverse <= s * stop) if np.isfinite(stop) else ()
    a = int(js[0]) if len(js) else N
    if tgt is None:
        t = N
    else:
        fav = d.h[i:end + 1] - tgt[i:end + 1] if s > 0 else tgt[i:end + 1] - d.l[i:end + 1]
        jt = np.flatnonzero(fav >= 0)
        t = int(jt[0]) if len(jt) else N
    if a <= t and a < N:
        j = i + a
        px = (min(stop, d.o[j]) if s > 0 else max(stop, d.o[j])) - s * mk.tick
    elif t < N:
        j = i + t
        px = max(tgt[j], d.o[j]) if s > 0 else min(tgt[j], d.o[j])
    else:
        j = end
        px = d.c[j] - s * mk.tick
    return s * (px - entry) * mk.point - 2 * mk.commission, j


@dataclass(frozen=True)
class Rule:
    family: str
    at: int = 0                 # back / away: minutes after 10:00 of the decision; fade / retest: last entry minute
    band: tuple = (0.0, 99.0)   # distance from VWAP at the decision, in SDs
    stop: float = 0.0           # back / away: multiple of the distance; retest / fade: SDs; 0 = none; -1 = at VWAP
    target: float = 1.0         # back / fade: share of the way to VWAP; away: multiples of the distance; retest: SDs; 0 = none
    end: int = 389              # exit bar
    side: str = "both"          # both, long, short
    how: str = ""               # retest: bounce or through

    def words(self) -> str:
        t = lambda m: f"{(600 + m) // 60}:{(600 + m) % 60:02d}"
        stop = {0.0: "no stop", -1.0: "stop at VWAP"}.get(self.stop, "")
        lo, hi = self.band
        dist = "" if (lo, hi) == (0.0, 99.0) else f", {lo:g} to {hi:g} SD from VWAP" if hi < 99 else f", over {lo:g} SD from VWAP"
        if self.family in ("back", "away"):
            s = stop or f"stop {self.stop:g}x the distance"
            g = ("VWAP" if self.target == 1 else "half way to VWAP") if self.family == "back" else \
                (f"target {self.target:g}x the distance" if self.target else "no target")
            return f"{t(self.at)}, no retest yet{dist}: trade {'back to ' + g if self.family == 'back' else 'away from VWAP, ' + g}; {s}; out by {t(self.end - TEN)}; {self.side}"
        if self.family == "retest":
            return f"first retest by {t(self.at)}, {self.how}; stop {self.stop:g} SD; {f'target {self.target:g} SD' if self.target else 'no target'}; {self.side}"
        return f"fade closes beyond {lo:g} SD until {t(self.at)}; {stop or f'stop {self.stop:g} SD further'}; target {'VWAP' if self.target == 1 else 'half way'}; {self.side}"


def ok_side(r: Rule, s: int) -> bool:
    return r.side == "both" or (r.side == "long") == (s > 0)


def run_day(d: Day, r: Rule, mk: Market = ES) -> list[tuple[int, int, float]]:
    """[(entry bar, direction, net $)]."""
    prev = np.r_[d.vw[0], d.vw[:-1]]                       # VWAP known before each bar
    if r.family in ("back", "away"):
        i = TEN + r.at
        if d.hit <= i or i + 1 > r.end:
            return []
        s0 = 1 if d.c[i] >= d.vw[i] else -1
        dist = abs(d.c[i] - d.vw[i])
        if not r.band[0] <= dist / max(d.sd[i], 1e-9) < r.band[1]:
            return []
        s = -s0 if r.family == "back" else s0
        if not ok_side(r, s):
            return []
        e = d.o[i + 1]
        if r.family == "back":
            tgt = prev if r.target == 1 else np.full(N, d.c[i] + s * dist * r.target)
            stop = e - s * dist * r.stop if r.stop > 0 else np.nan
        else:
            tgt = np.full(N, e + s * dist * r.target) if r.target else None
            stop = d.vw[i] if r.stop == -1 else (e - s * dist * r.stop if r.stop > 0 else np.nan)
            if r.stop == -1 and s * (e - stop) <= 0:       # opened on the other side of VWAP
                return []
        return [(i + 1, s, trade(d, i + 1, s, stop, tgt, r.end, mk)[0])]
    if r.family == "retest":
        i = d.hit
        if i > TEN + r.at or i + 1 >= N:
            return []
        s = d.side if r.how == "bounce" else -d.side
        if not ok_side(r, s):
            return []
        e = d.o[i + 1]
        tgt = np.full(N, e + s * d.sd[i] * r.target) if r.target else None
        return [(i + 1, s, trade(d, i + 1, s, e - s * d.sd[i] * r.stop, tgt, r.end, mk)[0])]
    if r.family == "fade":
        k = r.band[0]
        z = (d.c - d.vw) / np.maximum(d.sd, 1e-9)
        out, i, last = [], TEN, TEN + r.at
        armed = np.flatnonzero(np.abs(z) >= k)
        while True:
            nxt = armed[armed >= i]
            if not len(nxt) or nxt[0] > last or nxt[0] + 1 > r.end:
                return out
            i = int(nxt[0])
            s = -1 if z[i] > 0 else 1
            if ok_side(r, s):
                e = d.o[i + 1]
                tgt = prev if r.target == 1 else np.full(N, d.c[i] + s * abs(d.c[i] - d.vw[i]) * r.target)
                stop = e - s * d.sd[i] * r.stop if r.stop > 0 else np.nan
                usd, j = trade(d, i + 1, s, stop, tgt, r.end, mk)
                out.append((i + 1, s, usd))
                i = j
            inside = np.flatnonzero(np.abs(z[i:]) < k)     # price must come back inside the band before the next trade
            if not len(inside):
                return out
            i += max(int(inside[0]), 1)
    raise ValueError(r.family)


def grid() -> list[Rule]:
    sides = ("both", "long", "short")
    g = [Rule("back", at, bd, st, tg, end, sd) for at, bd, st, tg, end, sd in product(
        (0, 5, 15, 30), ((0., 99.), (0., 1.), (1., 2.), (2., 99.), (1., 99.)), (0., .5, 1., 2.), (1., .5), (89, 149, 389), sides)]
    g += [Rule("away", at, bd, st, tg, end, sd) for at, bd, st, tg, end, sd in product(
        (0, 5, 15, 30, 60, 120), ((0., 99.), (1., 99.), (2., 99.)), (-1., .5, 1., 0.), (0., 1., 2.), (209, 389), sides)]
    g += [Rule("retest", at, (0., 99.), st, tg, 389, sd, how) for at, st, tg, sd, how in product(
        (60, 120, 330), (.5, 1., 2.), (0., 1., 2., 3.), sides, ("bounce", "through"))]
    g += [Rule("fade", at, (k, 99.), st, tg, 389, sd) for at, k, st, tg, sd in product(
        (90, 240, 330), (1., 1.5, 2., 2.5, 3.), (0., .5, 1., 2.), (1., .5), sides)]
    return g


# ------------------------------------------------------------------------------------------------ the article's numbers
def stats(days: list[Day]) -> dict:
    hit = np.array([d.hit for d in days])
    side = np.array([d.side for d in days])
    z = np.array([abs(d.c[TEN] - d.vw[TEN]) / max(d.sd[TEN], 1e-9) for d in days])
    wd = np.array([pd.Timestamp(d.day).dayofweek for d in days])
    same = np.array([(1 if d.c[-1] >= d.vw[-1] else -1) == d.side for d in days])
    back = hit < N
    p = lambda m: (float(back[m].mean()), int(m.sum())) if m.any() else (np.nan, 0)
    late = hit > TEN + 5
    out = {"retested by the close": p(np.ones(len(days), bool)), "above VWAP at 10:00": p(side > 0), "below VWAP at 10:00": p(side < 0)}
    for t, k in (("10:15", 15), ("10:30", 30), ("11:00", 60), ("12:00", 120)):
        out[f"retested by {t}"] = (float((hit <= TEN + k).mean()), len(days))
    out["not by 10:05, then by 11:00"] = (float((hit[late] <= TEN + 60).mean()), int(late.sum()))
    out["not by 10:05, then by the close"] = p(late)
    out["within 1 SD at 10:00"], out["1 to 2 SD"], out["over 2 SD"] = p(z < 1), p((z >= 1) & (z < 2)), p(z >= 2)
    out["after a retest, closed on the 10:00 side"] = (float(same[back].mean()), int(back.sum()))
    for i, n in enumerate(("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")):
        out[n] = p(wd == i)
    return out


def coin_flip_rate(days: list[Day], reps: int = 40, seed: int = 0) -> float:
    """How often VWAP would be retested if every minute after 10:00 went up or down at random: each bar keeps its size
    and shape but is mirrored on a coin flip. Volume is kept, so VWAP is rebuilt on the random path."""
    if not days:
        return float("nan")
    rng, n = np.random.default_rng(seed), 0
    for d in days:
        base = np.r_[d.o[0], d.c[:-1]]
        do, dh, dl, dc = d.o - base, d.h - base, d.l - base, d.c - base
        for _ in range(reps):
            f = np.where(np.arange(N) > TEN, rng.choice((-1, 1), N), 1)
            c = d.o[0] + np.cumsum(f * dc)
            b0 = np.r_[d.o[0], c[:-1]]
            h = b0 + np.where(f > 0, dh, -dl)
            l = b0 + np.where(f > 0, dl, -dh)
            cv = d.cv
            vw = np.cumsum((h + l + c) / 3 * d.v) / cv
            n += first_hit(h, l, vw, d.side) < N
    return n / (reps * len(days))
