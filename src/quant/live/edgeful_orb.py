"""Edgeful-style session breakout models on ES / NQ: opening range breakout (ORB) and initial balance (IB) breakouts in
the Asia (19:00-04:00 ET), London (03:00-11:00) and New York (09:30-16:00) sessions.

Bars: 1-minute OHLC in New York time, indexed by bar OPEN time (Dukascopy S&P 500 / Nasdaq 100 CFD candles,
USA500IDXUSD / USATECHIDXUSD, are the 24-hour proxy for ES / NQ; checked against real futures bars in
scripts/edgeful_orb.py --check). One trade per session at most.

ORB: the range is the first `or_min` minutes of the session. Candles of `tf` minutes are built from the session start; the
first candle that starts at or after the end of the range and CLOSES outside it is a break. Entry at that close plus one
tick. Target / stop are fractions of the range height R measured from the entry (ref="entry") or from the broken range
edge (ref="edge").
IB: the balance is the first `ib_min` minutes. A stop order `ext` x R beyond the edge fills on the first 1-minute bar
that touches it (at the level, or the bar's open if it gapped through, plus one tick), until the cutoff. Two contracts:
one leaves at target 1, the other at target 2.
Modes: both_first (trade the first break), long_first / short_first (only when the first break is that way),
long_any / short_any (the first break that way, whatever came before).
Exits on 1-minute bars: stop is checked before targets in the same bar (on an IB entry bar only the stop counts);
breakeven moves the stop to entry + be_offset x R from the bar after price ran be_trigger x R in favour
(be_trigger "tp1": once target 1 is reached); anything open leaves at the session's last close minus one tick.
Costs: one tick slippage on every fill (target fills included) and $1 commission per contract per side, as on the
Edgeful pages. Asia sessions are dated by the day they END (CME trade date); that matched the Edgeful trade counts.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

try:                                      # numba makes the settings sweep ~100x faster; plain Python works too
    from numba import njit
except ImportError:                       # pragma: no cover
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

NY = "America/New_York"
MARKETS = {"ES": dict(inst="USA500IDXUSD", pv=50.0, tick=0.25), "NQ": dict(inst="USATECHIDXUSD", pv=20.0, tick=0.25)}
SESSIONS = {"asia": (19 * 60, 4 * 60), "london": (3 * 60, 11 * 60), "ny": (9 * 60 + 30, 16 * 60)}
COMMISSION = 1.0                          # $ per contract per side
MODES = ("both_first", "long_first", "short_first", "long_any", "short_any")
LIBRARY = Path(__file__).resolve().parents[3] / "envs" / "edgeful-orb-library" / "library.csv.gz"
WD = dict(Mon=0, Tue=1, Wed=2, Thu=3, Fri=4, Sat=5, Sun=6)


@dataclass(frozen=True)
class Spec:
    market: str
    session: str
    kind: str                     # "orb" | "ib"
    tp1: float
    sl: float
    mode: str = "both_first"
    or_min: int = 15
    tf: int = 5
    ref: str = "entry"
    ib_min: int = 60
    ext: float = 0.0
    tp2: float | None = None
    be_trigger: float | str | None = None
    be_offset: float | None = None
    max_range_pct: float | None = None
    cutoff_after_ib: int | None = None
    contracts: int = 1
    # Edgeful per-weekday settings: {"Mon": "short", "Tue": "both", ...}; days not listed are not traded
    weekdays: dict | None = field(default=None, hash=False, compare=False)
    weekday_cutoff_min: dict | None = field(default=None, hash=False, compare=False)   # minutes after session start
    no_be_days: tuple = ()
    max_risk_usd: float | None = None

    @staticmethod
    def from_json(s: str | dict) -> "Spec":
        d = json.loads(s) if isinstance(s, str) else dict(s)
        d = {k: v for k, v in d.items() if k in Spec.__dataclass_fields__}
        if "no_be_days" in d:
            d["no_be_days"] = tuple(d["no_be_days"])
        return Spec(**d)


def sessions(b: pd.DataFrame, sess: str) -> list[tuple]:
    """(trade_date, weekday of trade_date, i0, i1) per session; i0:i1 slices b. Asia is dated by its end day."""
    s0, s1 = SESSIONS[sess]
    t = b.index
    mins = np.asarray(t.hour * 60 + t.minute)
    norm = t.tz_localize(None).normalize()               # naive dates: a day is not 24 hours when the clocks change
    if s0 > s1:
        inside = (mins >= s0) | (mins < s1)
        day = np.where(mins >= s0, norm + pd.Timedelta(days=1), norm)
    else:
        inside = (mins >= s0) & (mins < s1)
        day = np.asarray(norm)
    idx = np.flatnonzero(inside)
    if not len(idx):
        return []
    keys = pd.DatetimeIndex(day[idx])
    brk = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    out = []
    for a, z in zip(np.r_[0, brk], np.r_[brk, len(idx)]):
        d = keys[a]
        out.append((d.date(), d.weekday(), int(idx[a]), int(idx[z - 1] + 1)))
    return out


def _elapsed(b, i0, i1, sess):
    """Minutes since the nominal session start; None when the session's first bar is late (holiday opens)."""
    tm = np.asarray(b.index.hour[i0:i1] * 60 + b.index.minute[i0:i1])
    if not len(tm) or tm[0] != SESSIONS[sess][0]:
        return None
    return (tm - tm[0]) % 1440


def orb_entries(b: pd.DataFrame, ss: list, or_min: int, tf: int, tick: float, sess: str) -> pd.DataFrame:
    h, l, c = b.high.values, b.low.values, b.close.values
    rows = []
    for day, wd, i0, i1 in ss:
        el = _elapsed(b, i0, i1, sess)
        if el is None:
            continue
        orm = el < or_min
        if orm.sum() < max(2, or_min * 0.6):
            continue
        orh, orl = h[i0:i1][orm].max(), l[i0:i1][orm].min()
        if orh <= orl:
            continue
        rec = {"day": day, "wd": wd, "orh": orh, "orl": orl, "R": orh - orl, "mid": (orh + orl) / 2, "i1": i1,
               "st1": -1, "st-1": -1, "t1": 1e9, "t-1": 1e9, "px1": np.nan, "px-1": np.nan}
        g = el // tf
        first = -(-or_min // tf)
        for e in np.flatnonzero(np.r_[g[1:] != g[:-1], True]):
            if g[e] < first:
                continue
            k = i0 + e
            if rec["st1"] < 0 and c[k] > orh:
                rec.update({"st1": k + 1, "px1": c[k] + tick, "t1": el[e]})
            if rec["st-1"] < 0 and c[k] < orl:
                rec.update({"st-1": k + 1, "px-1": c[k] - tick, "t-1": el[e]})
            if rec["st1"] >= 0 and rec["st-1"] >= 0:
                break
        rows.append(rec)
    return pd.DataFrame(rows)



def ib_entries(b: pd.DataFrame, ss: list, ib_min: int, ext: float, tick: float, sess: str, cutoff_el: int = 10 ** 6) -> pd.DataFrame:
    o, h, l = b.open.values, b.high.values, b.low.values
    rows = []
    for day, wd, i0, i1 in ss:
        el = _elapsed(b, i0, i1, sess)
        if el is None:
            continue
        ibm = el < ib_min
        if ibm.sum() < ib_min * 0.6:
            continue
        ibh, ibl = h[i0:i1][ibm].max(), l[i0:i1][ibm].min()
        if ibh <= ibl:
            continue
        R = ibh - ibl
        up, dn = ibh + ext * R, ibl - ext * R
        rec = {"day": day, "wd": wd, "orh": ibh, "orl": ibl, "R": R, "mid": (ibh + ibl) / 2, "i1": i1,
               "st1": -1, "st-1": -1, "t1": 1e9, "t-1": 1e9, "px1": np.nan, "px-1": np.nan, "ref1": np.nan, "ref-1": np.nan}
        for e in range(len(el)):
            if el[e] < ib_min:
                continue
            if el[e] >= cutoff_el:
                break
            k = i0 + e
            if rec["st1"] < 0 and h[k] >= up:
                rec.update({"st1": k, "px1": max(up, o[k]) + tick, "ref1": up, "t1": el[e]})
            if rec["st-1"] < 0 and l[k] <= dn:
                rec.update({"st-1": k, "px-1": min(dn, o[k]) - tick, "ref-1": dn, "t-1": el[e]})
            if rec["st1"] >= 0 and rec["st-1"] >= 0:
                break
        rows.append(rec)
    return pd.DataFrame(rows)


@njit(cache=True)
def sim(o, h, l, c, start, end, side, entry, ref, R, tp1, tp2, sl, trig, off, tick, stop_only_first):
    """Exit of one trade. tp/sl/trig/off are fractions of R; tp/sl from `ref`, breakeven from `entry`.
    trig < 0: no breakeven. tp2 <= 0: both legs use tp1. Returns (points leg 1, points leg 2, bars, code 1 stop / 2 targets / 3 close)."""
    s = 1.0 if side > 0 else -1.0
    stop = ref - s * sl * R
    t1 = ref + s * tp1 * R
    t2 = ref + s * (tp2 if tp2 > 0 else tp1) * R
    open1 = True
    open2 = True
    p1 = 0.0
    p2 = 0.0
    be_on = trig < 0.0
    for i in range(start, end):
        hi = h[i]
        lo = l[i]
        if (s > 0 and lo <= stop) or (s < 0 and hi >= stop):
            px = stop
            if (s > 0 and o[i] < stop) or (s < 0 and o[i] > stop):
                px = o[i]
            px = px - s * tick
            if open1:
                p1 = s * (px - entry)
            if open2:
                p2 = s * (px - entry)
            return p1, p2, i - start, 1
        if not (stop_only_first and i == start):
            if open1 and ((s > 0 and hi >= t1) or (s < 0 and lo <= t1)):
                f = t1
                if (s > 0 and o[i] > t1) or (s < 0 and o[i] < t1):
                    f = o[i]
                p1 = s * (f - s * tick - entry)
                open1 = False
            if open2 and ((s > 0 and hi >= t2) or (s < 0 and lo <= t2)):
                f = t2
                if (s > 0 and o[i] > t2) or (s < 0 and o[i] < t2):
                    f = o[i]
                p2 = s * (f - s * tick - entry)
                open2 = False
            if not open1 and not open2:
                return p1, p2, i - start, 2
            if not be_on:
                fav = (hi - entry) if s > 0 else (entry - lo)
                if fav >= trig * R:
                    be_on = True
                    nst = entry + s * off * R
                    if (s > 0 and nst > stop) or (s < 0 and nst < stop):
                        stop = nst
    px = c[end - 1] - s * tick
    if open1:
        p1 = s * (px - entry)
    if open2:
        p2 = s * (px - entry)
    return p1, p2, end - start, 3


@njit(cache=True)
def grid_sim(o, h, l, c, st, en, side, entry, ref, R, tick, combos, stop_only_first):
    """Every trade (rows) x every exit setting (combos rows: tp1, tp2, sl, trig, off) -> leg points (n, k, 2)."""
    n = len(st)
    k = combos.shape[0]
    out = np.zeros((n, k, 2))
    for j in range(k):
        for i in range(n):
            if st[i] < 0:
                continue
            a, b2, _, _ = sim(o, h, l, c, st[i], en[i], side[i], entry[i], ref[i], R[i], combos[j, 0], combos[j, 1],
                              combos[j, 2], combos[j, 3], combos[j, 4], tick, stop_only_first)
            out[i, j, 0] = a
            out[i, j, 1] = b2
    return out


def _trig(spec: Spec) -> float:
    if spec.be_trigger is None:
        return -1.0
    return float(spec.tp1) if spec.be_trigger == "tp1" else float(spec.be_trigger)


def run(b: pd.DataFrame, spec: Spec, start=None, end=None, cache: dict | None = None) -> pd.DataFrame:
    """Trades of one model on bars b (NY time, bar open index). One row per trade with usd after costs.
    `cache` (any dict) reuses the sessions and entries between calls on the same bars."""
    mk = MARKETS[spec.market]
    tick, pv = mk["tick"], mk["pv"]
    key = (id(b), spec.session, spec.kind, spec.or_min, spec.tf, spec.ib_min, spec.ext, str(start), str(end))
    if cache is not None and key in cache:
        e = cache[key]
    else:
        ss = sessions(b, spec.session)
        if start is not None:
            ss = [s for s in ss if s[0] >= pd.Timestamp(start).date()]
        if end is not None:
            ss = [s for s in ss if s[0] <= pd.Timestamp(end).date()]
        if spec.kind == "orb":
            e = orb_entries(b, ss, spec.or_min, spec.tf, tick, spec.session)
        else:
            e = ib_entries(b, ss, spec.ib_min, spec.ext, tick, spec.session)
        if cache is not None:
            cache[key] = e
    o, h, l, c = (b[k].values.astype(np.float64) for k in ("open", "high", "low", "close"))
    wdname = {v: k for k, v in WD.items()}
    rows = []
    for r in e.to_dict("records"):
        wd = wdname[r["wd"]]
        if spec.max_range_pct is not None and r["R"] / r["mid"] * 100 > spec.max_range_pct:
            continue
        mode = spec.mode
        if spec.weekdays is not None:
            d = spec.weekdays.get(wd)
            if d is None:
                continue
            mode = {"long": "long_first", "short": "short_first", "both": "both_first"}[d]
        t1, tm1 = r["t1"], r["t-1"]
        lim = 1e9
        if spec.cutoff_after_ib is not None:
            lim = spec.ib_min + spec.cutoff_after_ib
        if spec.weekday_cutoff_min and wd in spec.weekday_cutoff_min:
            lim = spec.weekday_cutoff_min[wd]
        t1 = t1 if t1 < lim else 1e9
        tm1 = tm1 if tm1 < lim else 1e9
        if mode == "both_first":
            if min(t1, tm1) >= 1e9 or t1 == tm1:
                continue
            side = 1 if t1 < tm1 else -1
        elif mode == "long_first":
            if not (t1 < tm1):
                continue
            side = 1
        elif mode == "short_first":
            if not (tm1 < t1):
                continue
            side = -1
        elif mode == "long_any":
            if t1 >= 1e9:
                continue
            side = 1
        else:
            if tm1 >= 1e9:
                continue
            side = -1
        st, px = int(r[f"st{side}"]), float(r[f"px{side}"])
        if spec.kind == "orb":
            ref = px if spec.ref == "entry" else (r["orh"] if side == 1 else r["orl"])
        else:
            ref = float(r[f"ref{side}"])
        R = float(r["R"])
        stop_px = ref - side * spec.sl * R
        risk = (abs(px - stop_px) + tick) * pv * spec.contracts
        if spec.max_risk_usd is not None and risk > spec.max_risk_usd:
            continue
        trig = -1.0 if wd in spec.no_be_days else _trig(spec)
        p1, p2, held, code = sim(o, h, l, c, st, int(r["i1"]), side, px, float(ref), R, float(spec.tp1),
                                 float(spec.tp2 or 0.0), float(spec.sl), trig, float(spec.be_offset or 0.0), tick,
                                 spec.kind == "ib")
        legs = (p1, p2) if spec.contracts == 2 else (p1,)
        usd = sum(legs) * pv - 2 * COMMISSION * len(legs)
        rows.append(dict(day=r["day"], weekday=wd, side=side, entry_time=b.index[min(st, len(b) - 1)], entry=px,
                         range=R, stop_pts=abs(px - stop_px), points=sum(legs) / len(legs), usd=usd,
                         exit={1: "stop", 2: "target", 3: "session end"}[code], bars=held))
    return pd.DataFrame(rows)


def stats(tr: pd.DataFrame) -> dict:
    if not len(tr):
        return dict(trades=0, win=np.nan, net=0.0, pf=np.nan, max_dd=0.0)
    p = tr.usd.to_numpy()
    eq = np.cumsum(p)
    gl = -p[p < 0].sum()
    return dict(trades=len(p), win=round(float((p > 0).mean()), 3), net=round(float(p.sum()), 0),
                pf=round(float(p[p > 0].sum() / gl), 2) if gl > 0 else float("inf"),
                max_dd=round(float((eq - np.maximum.accumulate(np.r_[0.0, eq])[1:]).min()), 0))


def _mid(lo, hi):
    return round((lo + hi) / 2, 6)


def _days(**kw):
    return {d: v for k, v in kw.items() for d in k.split("_")}


# The seven Edgeful templates (Jun 17 - Dec 17 2026 pages). Where a page prints a range for the per-weekday settings,
# the midpoint is used; scripts/edgeful_orb.py --replicate also runs every low/mid/high corner of those ranges.
TEMPLATES = {
    "EDG1-NQ-ASIA-ORB15": Spec("NQ", "asia", "orb", or_min=15, tf=15, tp1=.25, sl=.25, max_range_pct=.5, max_risk_usd=3000,
                               weekdays=_days(Sun_Mon_Tue_Wed_Fri="short", Thu="both")),
    "EDG2-NQ-ASIA-ORB15-2T": Spec("NQ", "asia", "orb", or_min=15, tf=15, tp1=.25, tp2=.25, sl=.25, max_range_pct=5,
                                  contracts=2, max_risk_usd=3000, weekdays=_days(Sun_Mon_Tue_Wed_Thu_Fri="short")),
    "EDG3-ES-LONDON-IB": Spec("ES", "london", "ib", ib_min=60, ext=_mid(.10, .45), tp1=_mid(.25, .35), tp2=_mid(.70, .95),
                              sl=_mid(.70, 1.0), be_trigger=_mid(.55, .95), be_offset=0.0, contracts=2,
                              weekdays=_days(Sun_Thu_Fri="long", Tue_Wed="short", Mon="both"),
                              weekday_cutoff_min=_days(Sun_Wed_Thu=90, Mon_Tue_Fri=120)),
    "EDG4-NQ-LONDON-ORB15": Spec("NQ", "london", "orb", or_min=15, tf=5, tp1=_mid(.50, .75), sl=_mid(1.45, 2.0),
                                 be_trigger=_mid(.45, .65), be_offset=_mid(0, .5), no_be_days=("Thu",), max_risk_usd=2150,
                                 weekdays=_days(Sun_Mon_Wed_Thu="short", Tue="both", Fri="long")),
    "EDG5-ES-NY-ORB10": Spec("ES", "ny", "orb", or_min=10, tf=5, tp1=_mid(.45, .65), sl=_mid(1.90, 2.0),
                             be_trigger=_mid(.50, .80), be_offset=_mid(0, .05), max_range_pct=_mid(1, 5), max_risk_usd=2950,
                             weekdays=_days(Mon="short", Tue="both", Wed_Thu_Fri="long")),
    "EDG6-ES-NY-IB": Spec("ES", "ny", "ib", ib_min=60, ext=_mid(.30, .55), tp1=_mid(.25, .35), tp2=_mid(.75, 1.0),
                          sl=_mid(.75, 1.0), be_trigger="tp1", be_offset=0.0, contracts=2,
                          weekdays=_days(Mon="both", Tue_Wed_Thu="short", Fri="long"),
                          weekday_cutoff_min=_days(Mon_Tue_Wed_Thu_Fri=270)),
    "EDG7-ES-ASIA-ORB10": Spec("ES", "asia", "orb", or_min=10, tf=5, tp1=_mid(.50, .75), sl=_mid(1.75, 1.95),
                               be_trigger=_mid(.30, .85), be_offset=_mid(.20, .75), max_range_pct=_mid(.5, 1.25),
                               max_risk_usd=1050, weekdays=_days(Sun_Tue="short", Mon_Thu_Fri="long", Wed="both")),
}


def load_library(path: Path = LIBRARY) -> pd.DataFrame:
    return pd.read_csv(path)
