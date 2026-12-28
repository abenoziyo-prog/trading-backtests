"""Trading models around the 09:30 VWAP, its SD bands, EMAs and volume (ari 2026-12-28), fast enough to test thousands
of settings on years of 1-minute bars.

Five families. Each is written for the long side; the short side is the same rule on mirrored prices.
  revert    price stretched k SD below VWAP, then a sign of a turn (band re-entry, EMA reclaim): buy, target VWAP
  pullback  EMAs stacked up, price dips to VWAP (or the 1 SD band) and turns up: buy, stop some SD below that level
  squeeze   a tight range close to VWAP breaks upward: buy, stop some SD below VWAP
  reclaim   price closes back above VWAP after a stretch below it: buy
  ride      price closes beyond an upper band: buy the trend

Everything a signal reads is known at the close of its bar. Entry is a market order at the next open. The stop is fixed
from the signal bar and beats the target inside one bar; a stop gapped through fills at the open. Moving targets rest at
the previous bar's level. Positions are flat at 16:00. One position per side at a time, at most `cap` trades a day.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from itertools import product

import numpy as np
import pandas as pd

from quant.live.vwap_retest import N, NY, TEN, Market

WINDOWS = {"09:45-11:30": (14, 119), "10:00-15:00": (TEN, 329), "13:00-15:30": (209, 359)}


@dataclass(frozen=True)
class Spec:
    family: str
    level: float = 0.0       # revert / ride: SDs from VWAP; pullback: 0 = VWAP, 1 = the 1 SD band
    trigger: str = ""        # revert: touch, inside, ema9, ema21; pullback: high, ema9
    size: float = 0.0        # pullback: how close (SDs); squeeze: widest range (SDs); reclaim: minutes on the other side
    look: int = 0            # squeeze: bars in the range
    ema: str = "any"         # any, 1m, 5m: the EMAs point the trade's way on that bar size
    vol: str = "any"         # any, falling, rising: last 5 minutes against the 20 before, adjusted for time of day
    slope: str = "any"       # any; flat / with: VWAP moved less / more than 0.25 SD the trade's way in 30 minutes
    fresh: bool = False      # only while VWAP has not been touched since 10:00 (the article's condition)
    stop: float = 1.0        # SDs; revert: from entry, 0 = beyond the recent extreme; others: below the level
    target: str = "vwap"     # vwap, half, band2, r2, r3, close, trail
    window: str = "10:00-15:00"


def _roll(x: np.ndarray, n: int, how: str) -> np.ndarray:
    """Trailing max / min / mean of the last n bars of the session, current bar included."""
    r = pd.DataFrame(x.T).rolling(n, min_periods=1)
    return getattr(r, how)().to_numpy().T


def _lag(x: np.ndarray, n: int, fill=np.nan) -> np.ndarray:
    y = np.full(x.shape, fill, dtype=float)
    y[:, n:] = x[:, :-n]
    return y


class View:
    """Everything the long rules read. The short view is the same with every price negated."""

    def __init__(self, s, o, h, l, c, vw, sd, ema, vr):
        self.s = s
        if s < 0:
            o, h, l, c, vw, ema = -o, -l, -h, -c, -vw, {k: -e for k, e in ema.items()}
        self.o, self.h, self.l, self.c, self.vw, self.sd, self.ema, self.vr = o, h, l, c, vw, sd, ema, vr
        self.z = (c - vw) / sd
        self.up = {"any": np.ones(c.shape, bool)}
        for tf in ("1m", "5m"):
            f, m, w = (ema[f"{tf}{k}"] for k in (9, 21, 50))
            self.up[tf] = (f > m) & (m > w)
        self.turn = {"any": self.up["any"], "1m": ema["1m9"] > ema["1m21"], "5m": ema["5m9"] > ema["5m21"]}
        drift = (vw - _lag(vw, 30)) / sd
        self.slope = {"any": self.up["any"], "flat": drift > -0.25, "with": drift > 0.25}
        self.vol = {"any": self.up["any"], "falling": vr < 0.9, "rising": vr > 1.1}
        self.lo15 = _roll(l, 15, "min")
        self.zlo15 = _roll((l - vw) / sd, 15, "min")
        since = np.zeros(c.shape, bool)                       # VWAP touched since 10:00
        since[:, TEN + 1:] = np.cumsum((l <= vw)[:, TEN + 1:] & (h >= vw)[:, TEN + 1:], axis=1) > 0
        self.fresh = ~since
        self.fresh[:, :TEN] = False
        self.cross = {k: (c > ema[k]) & (_lag(c, 1) <= _lag(ema[k], 1)) for k in ("1m9", "1m21")}
        self.newhigh = c > _lag(h, 1)
        self.prev_vw = np.where(np.isnan(_lag(vw, 1)), vw, _lag(vw, 1))
        self.prev_sd = np.where(np.isnan(_lag(sd, 1)), sd, _lag(sd, 1))
        self.rng = {n: (_lag(_roll(h, n, "max"), 1), _lag(_roll(l, n, "min"), 1)) for n in (15, 30)}
        self.away = {n: _lag(_roll((c >= vw).astype(float), n, "max"), 1, 1.0) == 0 for n in (15, 60)}
        self.trail = (c < ema["1m21"]) & (_lag(c, 1) >= _lag(ema["1m21"], 1))


class Bars:
    """Cash sessions as (days x 390) arrays, and the long and short views."""

    def __init__(self, b: pd.DataFrame, start: str, min_bars: int = 385):
        cl = b["close"]
        e = {f"1m{n}": cl.ewm(span=n, adjust=False).mean() for n in (9, 21, 50)}
        c5 = cl[(cl.index.minute % 5) == 0]                   # bars are indexed by their END: :05 closes a 5-minute bar
        for n in (9, 21, 50):
            e[f"5m{n}"] = c5.ewm(span=n, adjust=False).mean().reindex(b.index, method="ffill")
        m = b.index.hour * 60 + b.index.minute
        x = b.assign(**e)[(m > 570) & (m <= 960)]
        x = x[x.index >= pd.Timestamp(start, tz=NY)]
        dstr = x.index.strftime("%Y-%m-%d")
        n = pd.Series(1, index=dstr).groupby(level=0).size()
        self.day = np.array(sorted(n.index[n >= min_bars]))
        keep = np.isin(dstr, self.day)
        x, dstr = x[keep], dstr[keep]
        r, k = np.searchsorted(self.day, dstr), (x.index.hour * 60 + x.index.minute - 571).to_numpy()

        def mat(name):
            a = np.full((len(self.day), N), np.nan)
            a[r, k] = x[name].to_numpy(float)
            return a
        ff = lambda a: pd.DataFrame(a.T).ffill().bfill().to_numpy().T
        c = ff(mat("close"))
        o, h, l = (np.where(np.isnan(a), c, a) for a in (mat("open"), mat("high"), mat("low")))
        v = np.nan_to_num(mat("volume"))
        cv, tp = np.maximum(np.cumsum(v, 1), 1e-9), (h + l + c) / 3
        base = o[:, :1]                                       # keeps the variance exact at index levels
        q = tp - base
        vw = np.cumsum(q * v, 1) / cv
        sd = np.sqrt(np.maximum(np.cumsum(q * q * v, 1) / cv - vw * vw, 0))
        vw, sd = vw + base, np.maximum(sd, 1e-4 * c)          # floor: one basis point of price
        # volume against the 20 sessions before, minute by minute; then the last 5 minutes against the 20 before them
        usual = pd.DataFrame(v).shift(1).rolling(20, min_periods=5).mean().bfill().to_numpy()
        rel = v / np.maximum(usual, 1e-9)
        a5, a20 = _roll(rel, 5, "mean"), _lag(_roll(rel, 20, "mean"), 5, 1.0)
        vr = a5 / np.maximum(a20, 1e-9)
        ema = {q: ff(mat(q)) for q in e}
        self.long, self.short = (View(s, o, h, l, c, vw, sd, ema, vr) for s in (1, -1))


def signal(w: View, r: Spec) -> tuple[np.ndarray, np.ndarray]:
    """(signal, stop price) at every bar's close, for a long on this view."""
    ok = w.vol[r.vol] & w.slope[r.slope]
    if r.fresh:
        ok = ok & w.fresh
    if r.family == "revert":
        far = w.zlo15 <= -r.level
        t = {"touch": (w.z <= -r.level), "inside": (w.z > -r.level) & (_lag(w.z, 1) <= -r.level),
             "ema9": far & w.cross["1m9"], "ema21": far & w.cross["1m21"]}[r.trigger]
        stop = w.lo15 - 0.1 * w.sd if r.stop == 0 else w.c - r.stop * w.sd
        return ok & t & w.turn[r.ema] & (w.z < -0.3), stop
    base = w.vw
    if r.family == "pullback":
        base = w.vw + r.level * w.sd
        near = _roll((w.l <= base + r.size * w.sd).astype(float), 5, "max") > 0
        t = near & (w.c > base) & (w.newhigh if r.trigger == "high" else w.cross["1m9"])
    elif r.family == "squeeze":
        hi, lo = w.rng[r.look]
        t = (hi - lo <= r.size * w.sd) & (w.c > hi) & (np.abs(hi + lo - 2 * w.vw) / 2 <= 0.75 * w.sd)
    elif r.family == "reclaim":
        t = w.away[int(r.size)] & (w.c > w.vw)
    elif r.family == "ride":
        t = (w.z > r.level) & (_lag(w.z, 1) <= r.level)
        base = w.c if r.stop > 0 else w.vw
    else:
        raise ValueError(r.family)
    return ok & t & w.up[r.ema], base - r.stop * w.sd


def run_side(w: View, r: Spec, mk: Market, cap: int = 2, log: list | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(net $ per day, trades per day, wins per day) of the long rule on this view. `log` collects one row per trade:
    day index, entry bar, exit bar, side, entry price, risk in points, net $."""
    sig, stopm = signal(w, r)
    a, b = WINDOWS[r.window]
    sig = sig.copy()
    sig[:, :a] = False
    sig[:, b + 1:] = False
    sig &= w.c > stopm
    D = len(sig)
    pnl, cnt, win = np.zeros(D), np.zeros(D, int), np.zeros(D, int)
    J = np.arange(N)
    rows = np.flatnonzero(sig.any(1))
    cur = np.zeros(D, int)
    for _ in range(cap):
        s = sig[rows] & (J >= cur[rows, None])
        rows = rows[s.any(1)]
        if not len(rows):
            break
        i = s[s.any(1)].argmax(1)
        stop, e = stopm[rows, i], w.o[rows, i + 1] + mk.tick
        good = e > stop + mk.tick                            # opened through the stop: no trade
        o, h, l, c = w.o[rows], w.h[rows], w.l[rows], w.c[rows]
        live = J > i[:, None]
        if r.target in ("vwap", "half", "band2"):
            vw = w.prev_vw[rows]
            tg = vw if r.target == "vwap" else vw + 2 * w.prev_sd[rows] if r.target == "band2" else \
                np.repeat(((w.c[rows, i] + w.vw[rows, i]) / 2)[:, None], N, 1)
            good &= tg[np.arange(len(rows)), i + 1] > e      # already at the target: no trade
        elif r.target in ("r2", "r3"):
            tg = np.repeat((e + int(r.target[1]) * (e - stop))[:, None], N, 1)
        else:
            tg = np.full(o.shape, np.inf)
        hs, ht = live & (l <= stop[:, None]), live & (h >= tg)
        js, jt = np.where(hs.any(1), hs.argmax(1), N), np.where(ht.any(1), ht.argmax(1), N)
        k = np.arange(len(rows))
        jx = np.full(len(rows), N)
        if r.target == "trail":                              # close under the 21 EMA: out at the next open
            hx = live & w.trail[rows]
            jx = np.where(hx.any(1), hx.argmax(1) + 1, N)
        end = np.full(len(rows), N - 1)
        j = np.minimum.reduce([js, jt, jx, end])
        oj = o[k, j]
        px = np.where((js <= jt) & (js < jx) & (js < N), np.minimum(stop, oj) - mk.tick,
                      np.where((jt < N) & (jt < jx), np.maximum(tg[k, j], oj), np.where(jx < N, oj - mk.tick, c[k, N - 1] - mk.tick)))
        usd = np.where(good, (px - e) * mk.point - 2 * mk.commission, 0.0)
        np.add.at(pnl, rows, usd)
        if log is not None:
            log.append(np.column_stack([rows, i + 1, j, np.full(len(rows), w.s), e * w.s, e - stop, usd])[good])
        np.add.at(cnt, rows, good.astype(int))
        np.add.at(win, rows, usd > 0)
        cur[rows] = np.where(good, j, i + 1)
    return pnl, cnt, win


def grid() -> list[Spec]:
    W, S = tuple(WINDOWS), Spec
    g = [S("revert", level=k, trigger=t, ema=e, vol=vo, slope=sl, fresh=f, stop=st, target=tg, window=w)
         for k, t, e, vo, sl, f, st, tg, w in product((1., 1.5, 2., 2.5), ("touch", "inside", "ema9", "ema21"), ("any", "5m"),
                                                      ("any", "falling", "rising"), ("any", "flat"), (False, True), (0., 1., 2.), ("vwap", "half"), W)
         if not (f and w == "09:45-11:30")]
    T = ("band2", "r2", "r3", "close", "trail")
    g += [S("pullback", level=k, trigger=t, size=z, ema=e, vol=vo, slope=sl, stop=st, target=tg, window=w)
          for k, t, z, e, vo, sl, st, tg, w in product((0., 1.), ("high", "ema9"), (0.1, 0.35), ("1m", "5m"), ("any", "falling", "rising"), ("any", "with"), (.25, .5, 1.), T, W)]
    g += [S("squeeze", size=z, look=n, ema=e, vol=vo, slope=sl, stop=st, target=tg, window=w)
          for z, n, e, vo, sl, st, tg, w in product((.5, 1.), (15, 30), ("any", "1m", "5m"), ("any", "falling", "rising"), ("any", "with"), (.25, .5, 1.), T, W)]
    g += [S("reclaim", size=z, ema=e, vol=vo, slope=sl, stop=st, target=tg, window=w)
          for z, e, vo, sl, st, tg, w in product((15, 60), ("any", "1m", "5m"), ("any", "falling", "rising"), ("any", "flat"), (.25, .5, 1.), T, W)]
    g += [S("ride", level=k, ema=e, vol=vo, slope=sl, stop=st, target=tg, window=w)
          for k, e, vo, sl, st, tg, w in product((1., 1.5, 2., 2.5), ("any", "1m", "5m"), ("any", "falling", "rising"), ("any", "with"), (0., 1., 2.), ("r2", "r3", "close", "trail"), W)]
    return g


def words(r: Spec, side: str) -> str:
    lo, hi = ("below", "above") if side != "short" else ("above", "below")
    head = {"revert": f"price stretched {r.level:g} SD {lo} VWAP, entry on " + {"touch": "the stretch itself", "inside": "a close back inside the band",
                      "ema9": "a close back through the 9 EMA", "ema21": "a close back through the 21 EMA"}.get(r.trigger, ""),
            "pullback": f"pullback to within {r.size:g} SD of {'VWAP' if r.level == 0 else 'the 1 SD band'}, entry on " + ("a break of the last bar" if r.trigger == "high" else "a close back through the 9 EMA"),
            "squeeze": f"{r.look}-minute range no wider than {r.size:g} SD near VWAP breaks",
            "reclaim": f"close back {hi} VWAP after {r.size:g} minutes {lo} it",
            "ride": f"close more than {r.level:g} SD {hi} VWAP"}[r.family]
    f = [] if r.ema == "any" else [f"{r.ema} EMAs with the trade"]
    f += [] if r.vol == "any" else [f"{r.vol} volume"]
    f += {"any": [], "flat": ["VWAP not moving against it"], "with": ["VWAP moving with it"]}[r.slope]
    f += ["VWAP not touched since 10:00"] if r.fresh else []
    st = {"revert": "stop beyond the 15-minute extreme" if r.stop == 0 else f"stop {r.stop:g} SD from entry",
          "ride": "stop at VWAP" if r.stop == 0 else f"stop {r.stop:g} SD from entry"}.get(r.family, f"stop {r.stop:g} SD beyond the level")
    tg = {"vwap": "target VWAP", "half": "target half way to VWAP", "band2": "target the 2 SD band", "r2": "target 2x the risk", "r3": "target 3x the risk",
          "close": "hold to 16:00", "trail": "exit on a close through the 21 EMA"}[r.target]
    return f"{side}: " + "; ".join([head + (" (" + ", ".join(f) + ")" if f else ""), st, tg, r.window])


def neighbour_mean(G: list[Spec], t: np.ndarray) -> np.ndarray:
    """Mean score of each setting's neighbours: settings that differ from it in exactly one field."""
    d = pd.DataFrame([asdict(r) for r in G]).assign(t=t)
    cols = [f.name for f in fields(Spec)]
    tot, n = np.zeros(len(d)), np.zeros(len(d))
    for c in cols[1:]:
        g = d.groupby([x for x in cols if x != c], sort=False).t
        tot += g.transform("sum").to_numpy() - t
        n += g.transform("size").to_numpy() - 1
    return tot / np.maximum(n, 1)
