"""Edgeful session breakout models on ES / NQ: opening range breakout (ORB) and initial balance (IB) pullback entries in
the Asia (19:00-04:00 ET), London (03:00-11:00) and New York (09:30-16:00) sessions.

The rules follow Edgeful's help pages (ORB algo, IB algo, algo optimizer) and were checked trade by trade against the
equity curves printed on the seven template pages (Jun 17 - Dec 17 2026).

Bars: 1-minute OHLC in New York time, indexed by bar OPEN time (Dukascopy S&P 500 / Nasdaq 100 CFD candles,
USA500IDXUSD / USATECHIDXUSD, are the 24-hour proxy for ES / NQ). One trade per session at most.

ORB: the range is the first `or_min` minutes. The first `tf`-minute candle that CLOSES outside it is a break; entry at
that close plus one tick. Target and stop are fractions of the range height R measured from the ENTRY.
IB: the balance is the first `ib_min` minutes. A break is a wick beyond the edge (seen when the `tf` candle ends). Then a
limit order waits `ext` x R back INSIDE the range; the stop sits `sl` x R inside the range (sl > ext, 1 = the other
edge); targets are tp1 / tp2 x R beyond the broken edge. Fills until the cutoff; with `cancel_at_tp1` the order is
dropped when price reaches target 1 first.
Breakeven: the trigger is a share of the distance from entry to target 1, judged when a `tf` candle ends on that candle's
extremes; the stop then moves to entry + be_offset x that same distance.
max_risk_usd caps the loss of the whole position: the stop is pulled in, the trade is not skipped.
Modes: both_first (trade the first break), long_first / short_first (only when the first break is that way),
long_any / short_any (the first break that way, whatever came before).
Day filters, both known before the entry: rel_range keeps ranges of lo to hi times the median range of the 20 sessions
before; trend = (days, 1 or -1) trades only with (1) or against (-1) the last price before the session compared with the
average price of the last 1, 5 or 20 trading days (1,380 one-minute bars a day).
Exits on 1-minute bars, stop before targets in the same bar; what is open leaves at the session's last close.
Costs: one tick on market and stop fills (none on limit fills) and $1 per contract per side, as Edgeful charges them.
Asia sessions are dated by the day they END (CME trade date).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace  # noqa: F401 (replace: used by scripts and tests)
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
IMPROVED_LIBRARY = LIBRARY.with_name("improved.csv.gz")
WD = dict(Mon=0, Tue=1, Wed=2, Thu=3, Fri=4, Sat=5, Sun=6)


@dataclass(frozen=True)
class Spec:
    market: str
    session: str
    kind: str                     # "orb" | "ib"
    tp1: float = 0.0
    sl: float = 0.0
    mode: str = "both_first"
    or_min: int = 15
    tf: int = 5
    ib_min: int = 60
    ext: float = 0.0              # IB: depth of the pullback entry inside the range
    tp2: float | None = None
    be_trigger: float | None = None      # share of the distance entry -> target 1
    be_offset: float | None = None       # new stop = entry + this share of the same distance
    max_range_pct: float | None = None   # skip ranges of this % of price or more
    cutoff_min: int | None = None        # IB: no fills from this many minutes after the session start
    cancel_at_tp1: bool = False
    contracts: int = 1
    max_risk_usd: float | None = None
    rel_range: tuple | None = None       # (lo, hi): range / median range of the 20 sessions before, lo <= x < hi
    trend: tuple | None = None           # (days, sign): sign of price - mean over `days`, times side, must equal sign
    # per-weekday settings: {"Mon": {"side": "short", "tp1": .5, ...}}; days not listed are not traded
    days: dict | None = field(default=None, hash=False, compare=False)

    @staticmethod
    def from_json(s: str | dict) -> "Spec":
        d = json.loads(s) if isinstance(s, str) else dict(s)
        d = {k: v for k, v in d.items() if k in Spec.__dataclass_fields__}
        for k in ("rel_range", "trend"):
            if d.get(k) is not None:
                d[k] = tuple(d[k])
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
    t = b.index[i0:i1]                       # slice first: the whole index is slow to convert for every session
    tm = np.asarray(t.hour * 60 + t.minute)
    if not len(tm) or tm[0] != SESSIONS[sess][0]:
        return None
    return (tm - tm[0]) % 1440


def orb_entries(b: pd.DataFrame, ss: list, or_min: int, tf: int, tick: float, sess: str) -> pd.DataFrame:
    """Per session: range and, for each side (1 / -1), first bar after the break candle (st), its minute (t), entry price (px)."""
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
        rec = {"day": day, "wd": wd, "orh": orh, "orl": orl, "R": orh - orl, "mid": (orh + orl) / 2, "i0": i0, "i1": i1,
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


def ib_breaks(b: pd.DataFrame, ss: list, ib_min: int, tf: int, sess: str) -> pd.DataFrame:
    """Per session: range and, for each side, the 1-minute bar whose wick first breaks the edge (br), its minute (t) and
    the first bar after the tf candle it belongs to (st), from which a pullback order can fill."""
    h, l = b.high.values, b.low.values
    rows = []
    for day, wd, i0, i1 in ss:
        el = _elapsed(b, i0, i1, sess)
        if el is None:
            continue
        n = int((el < ib_min).sum())
        if n < ib_min * 0.6:
            continue
        ibh, ibl = h[i0:i0 + n].max(), l[i0:i0 + n].min()
        if ibh <= ibl:
            continue
        rec = {"day": day, "wd": wd, "orh": ibh, "orl": ibl, "R": ibh - ibl, "mid": (ibh + ibl) / 2, "i0": i0, "i1": i1}
        g = el // tf
        for side, hit in ((1, np.flatnonzero(h[i0 + n:i1] > ibh)), (-1, np.flatnonzero(l[i0 + n:i1] < ibl))):
            e = n + hit[0] if len(hit) else -1
            rec.update({f"br{side}": i0 + e if e >= 0 else -1, f"t{side}": el[e] if e >= 0 else 1e9,
                        f"st{side}": i0 + int(np.searchsorted(g, g[e], "right")) if e >= 0 else -1})
        rows.append(rec)
    return pd.DataFrame(rows)


def day_filters(e: pd.DataFrame, c: np.ndarray, rel: bool, days: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Per session: range / median range of the 20 sessions before (nan under 10), and the sign of the last price before
    the session against the mean of the `days` trading days before it (0 without a trend filter)."""
    ratio = (e.R / e.R.rolling(20, min_periods=10).median().shift(1)).to_numpy(float) if rel else np.full(len(e), np.nan)
    if not days:
        return ratio, np.zeros(len(e))
    i0 = e.i0.to_numpy()
    k = np.maximum(i0 - 1380 * days, 0)
    cs = np.r_[0.0, np.cumsum(c)]
    return ratio, np.sign(c[np.maximum(i0 - 1, 0)] - (cs[i0] - cs[k]) / np.maximum(i0 - k, 1))


@njit(cache=True)
def ib_fill(o, h, l, el, br, st, end, s, lev, t1, cancel):
    """First bar from st whose range reaches the pullback level; -1 when never (or target 1 traded first, with cancel)."""
    if cancel:
        for i in range(br, min(st, end)):
            if (s > 0 and h[i] >= t1) or (s < 0 and l[i] <= t1):
                return -1
    for i in range(st, end):
        if (s > 0 and l[i] <= lev) or (s < 0 and h[i] >= lev):
            return i
        if cancel and ((s > 0 and h[i] >= t1) or (s < 0 and l[i] <= t1)):
            return -1
    return -1


@njit(cache=True)
def sim(o, h, l, c, el, start, end, side, entry, stop, t1, t2, trig, off, tf, tick, limit_entry):
    """Exit of one trade; prices in, points out. trig < 0: no breakeven. t2 = t1 for one target.
    limit_entry: the trade was filled inside bar `start`, so only the stop counts on that bar.
    Returns (points leg 1, points leg 2, bars, code 1 stop / 2 targets / 3 close / 4 target 1 then stop or close)."""
    s = 1.0 if side > 0 else -1.0
    u = s * (t1 - entry)
    open1 = True
    open2 = True
    p1 = 0.0
    p2 = 0.0
    ext = 0.0
    done = trig < 0.0
    for i in range(start, end):
        hi = s * (h[i] if s > 0 else l[i])
        lo = s * (l[i] if s > 0 else h[i])
        first = limit_entry and i == start
        op = s * entry if first else s * o[i]
        if lo <= s * stop:
            p = min(op, s * stop) - tick - s * entry
            return (p if open1 else p1), (p if open2 else p2), i - start, (1 if open1 else 4)
        if not first:
            if open1 and hi >= s * t1:
                p1 = max(op, s * t1) - s * entry
                open1 = False
            if open2 and hi >= s * t2:
                p2 = max(op, s * t2) - s * entry
                open2 = False
            if not open1 and not open2:
                return p1, p2, i - start, 2
            ext = max(ext, hi - s * entry)
        if not done and (i + 1 >= end or el[i + 1] // tf != el[i] // tf) and ext >= trig * u:
            done = True
            if s * entry + off * u > s * stop:
                stop = s * (s * entry + off * u)
    p = s * c[end - 1] - tick - s * entry
    return (p if open1 else p1), (p if open2 else p2), end - start, (3 if open1 else 4)


@njit(cache=True)
def orb_grid(o, h, l, c, el, st, en, side, entry, R, tf, tick, combos):
    """Trades (rows) x exit settings (combos rows: tp, sl, trig, off) -> points."""
    n, k = len(st), combos.shape[0]
    out = np.zeros((n, k))
    for i in range(n):
        if st[i] < 0:
            continue
        for j in range(k):
            t = entry[i] + side[i] * combos[j, 0] * R[i]
            out[i, j] = sim(o, h, l, c, el, st[i], en[i], side[i], entry[i], entry[i] - side[i] * combos[j, 1] * R[i], t, t,
                            combos[j, 2], combos[j, 3], tf, tick, False)[0]
    return out


@njit(cache=True)
def ib_grid(o, h, l, c, el, br, st, en, side, edge, R, ext, cancel, tf, tick, combos):
    """Sessions x exit settings (tp1, tp2, sl, trig, off) -> points of both legs, minute of the fill (1e9 = no trade)."""
    n, k = len(st), combos.shape[0]
    out = np.zeros((n, k))
    when = np.full((n, k), 1e9)
    for i in range(n):
        if st[i] < 0:
            continue
        lev = edge[i] - side[i] * ext * R[i]
        last, f = -1.0, -1
        for j in range(k):
            t1 = edge[i] + side[i] * combos[j, 0] * R[i]
            if combos[j, 0] != last:
                last = combos[j, 0]
                f = ib_fill(o, h, l, el, br[i], st[i], en[i], side[i], lev, t1, cancel)
            if f < 0:
                continue
            px = min(lev, o[f]) if side[i] > 0 else max(lev, o[f])
            r = sim(o, h, l, c, el, f, en[i], side[i], px, edge[i] - side[i] * combos[j, 2] * R[i], t1,
                    edge[i] + side[i] * combos[j, 1] * R[i], combos[j, 3], combos[j, 4], tf, tick, True)
            out[i, j] = r[0] + r[1]
            when[i, j] = el[f]
    return out, when


def minutes(b: pd.DataFrame, sess: str) -> np.ndarray:
    """Minutes since the nominal session start, for every bar."""
    return np.asarray((b.index.hour * 60 + b.index.minute - SESSIONS[sess][0]) % 1440, np.int64)


def pick_side(mode: str, t_long: float, t_short: float) -> int:
    """1 / -1 / 0 (no trade) from the minutes of the first upside and downside break (1e9 = none)."""
    first = 0 if min(t_long, t_short) >= 1e9 or t_long == t_short else (1 if t_long < t_short else -1)
    return {"both_first": first, "long_first": max(first, 0), "short_first": min(first, 0),
            "long_any": 1 if t_long < 1e9 else 0, "short_any": -1 if t_short < 1e9 else 0}[mode]


SIDE_MODE = {"long": "long_first", "short": "short_first", "both": "both_first"}


def run(b: pd.DataFrame, spec: Spec, start=None, end=None, cache: dict | None = None) -> pd.DataFrame:
    """Trades of one model on bars b (NY time, bar open index). One row per trade with usd after costs.
    `cache` (any dict) reuses the sessions and breaks between calls on the same bars."""
    mk = MARKETS[spec.market]
    tick, pv = mk["tick"], mk["pv"]
    key = (id(b), spec.session, spec.kind, spec.or_min if spec.kind == "orb" else spec.ib_min, spec.tf, str(start), str(end))
    if cache is None or key not in cache:
        ss = sessions(b, spec.session)
        if start is not None:                 # 45 days more: the relative range needs the sessions before the start
            ss = [s for s in ss if s[0] >= pd.Timestamp(start).date() - pd.Timedelta(days=45)]
        if end is not None:
            ss = [s for s in ss if s[0] <= pd.Timestamp(end).date()]
        found = ((orb_entries(b, ss, spec.or_min, spec.tf, tick, spec.session) if spec.kind == "orb"
                  else ib_breaks(b, ss, spec.ib_min, spec.tf, spec.session)), minutes(b, spec.session))
        if cache is not None:
            cache[key] = found
    e, el = found if cache is None else cache[key]
    o, h, l, c = (b[k].values.astype(np.float64) for k in ("open", "high", "low", "close"))
    wdname = {v: k for k, v in WD.items()}
    rows, base = [], asdict(spec)
    ratio, way = day_filters(e, c, spec.rel_range is not None, spec.trend[0] if spec.trend else None)
    for r, rel, up in zip(e.to_dict("records"), ratio, way):
        if start is not None and r["day"] < pd.Timestamp(start).date():
            continue
        if spec.rel_range is not None and not np.isnan(rel) and not spec.rel_range[0] <= rel < spec.rel_range[1]:
            continue
        wd = wdname[r["wd"]]
        p = dict(base)
        if spec.days is not None:
            if wd not in spec.days:
                continue
            d = dict(spec.days[wd])
            p["mode"] = SIDE_MODE[d.pop("side")]
            p.update(d)
        if p["max_range_pct"] is not None and r["R"] / r["mid"] * 100 >= p["max_range_pct"]:
            continue
        side = pick_side(p["mode"], r["t1"], r["t-1"])
        if side == 0 or (spec.trend and up * side != spec.trend[1]):
            continue
        R, i1, k = float(r["R"]), int(r["i1"]), int(r[f"st{side}"])
        if spec.kind == "orb":
            px = float(r[f"px{side}"])
            t1 = t2 = px + side * p["tp1"] * R
            if p["tp2"]:
                t2 = px + side * p["tp2"] * R
            stop = px - side * p["sl"] * R
        else:
            edge = float(r["orh"] if side == 1 else r["orl"])
            t1, t2 = edge + side * p["tp1"] * R, edge + side * (p["tp2"] or p["tp1"]) * R
            stop, lev = edge - side * p["sl"] * R, edge - side * p["ext"] * R
            k = ib_fill(o, h, l, el, int(r[f"br{side}"]), k, i1, side, lev, t1, bool(p["cancel_at_tp1"]))
            if k < 0 or (p["cutoff_min"] is not None and el[k] >= p["cutoff_min"]):
                continue
            px = min(lev, o[k]) if side == 1 else max(lev, o[k])
        if p["max_risk_usd"] is not None:
            cap = p["max_risk_usd"] / pv / spec.contracts
            if side * (px - stop) > cap:
                stop = px - side * cap
        trig = -1.0 if p["be_trigger"] is None else float(p["be_trigger"])
        p1, p2, held, code = sim(o, h, l, c, el, k, i1, side, px, stop, t1, t2, trig, float(p["be_offset"] or 0.0),
                                 spec.tf, tick, spec.kind == "ib")
        legs = (p1, p2) if spec.contracts == 2 else (p1,)
        rows.append(dict(day=r["day"], weekday=wd, side=side, entry_time=b.index[min(k, len(b) - 1)], entry=px, range=R,
                         stop_pts=abs(px - stop), points=sum(legs) / len(legs),
                         usd=sum(legs) * pv - 2 * COMMISSION * len(legs),
                         exit={1: "stop", 2: "target", 3: "session end", 4: "target 1, rest later"}[code], bars=held))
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


def _o(side, tp1, sl, trig, off):
    return dict(side=side, tp1=tp1, sl=sl, be_trigger=trig, be_offset=off)


def _i(side, ext, sl, tp1, tp2, trig, off, cutoff):
    return dict(side=side, ext=ext, sl=sl, tp1=tp1, tp2=tp2, be_trigger=trig, be_offset=off, cutoff_min=cutoff)


# The seven Edgeful templates. 01 and 02 print every setting. 03-07 print only the range of each setting over the
# weekdays (04 also prints a 0% breakeven trigger for Thursday); the weekday values below are the ones inside those ranges
# (5% steps) that best reproduce the page's equity curve trade by trade (fitted on Jun 17 - Dec 17 2026, so only earlier
# dates are unseen). EDG3 fits a 15-minute London balance, not 60. EDG6 uses the printed 15-minute chart but is NOT
# recovered: 13 entry rules were tried and none fits its curve clearly better than a shuffled curve.
TEMPLATES = {
    "EDG1-NQ-ASIA-ORB15": Spec("NQ", "asia", "orb", or_min=15, tf=15, tp1=.25, sl=.25, max_range_pct=.5, max_risk_usd=3000,
                               days={d: dict(side="both" if d == "Thu" else "short") for d in ("Mon", "Tue", "Wed", "Thu", "Fri")}),
    "EDG2-NQ-ASIA-ORB15-2T": Spec("NQ", "asia", "orb", or_min=15, tf=15, tp1=.25, tp2=.25, sl=.25, max_range_pct=5, contracts=2,
                                  max_risk_usd=3000, days={d: dict(side="short") for d in ("Mon", "Tue", "Wed", "Thu", "Fri")}),
    "EDG3-ES-LONDON-IB15": Spec("ES", "london", "ib", ib_min=15, tf=5, contracts=2, days={
        "Mon": _i("both", 0.45, 1, 0.3, 0.85, 0.7, 0.65, 120),
        "Tue": _i("short", 0.1, 0.85, 0.25, 0.95, 0.75, 0.75, 120),
        "Wed": _i("short", 0.45, 0.7, 0.35, 0.95, 0.7, 0.65, 90),
        "Thu": _i("long", 0.2, 0.8, 0.25, 0.7, 0.8, 0.5, 90),
        "Fri": _i("long", 0.3, 0.85, 0.25, 0.95, 0.8, 0.15, 120)}),
    "EDG4-NQ-LONDON-ORB15": Spec("NQ", "london", "orb", or_min=15, tf=5, max_risk_usd=2150, days={
        "Mon": _o("short", 0.6, 2, 0.45, 0.45),
        "Tue": _o("both", 0.75, 1.9, 0.45, 0.25),
        "Wed": _o("short", 0.5, 1.75, 0.5, 0.5),
        "Thu": _o("short", 0.5, 1.45, 0, 0),
        "Fri": _o("long", 0.7, 1.45, 0.45, 0.45)}),
    "EDG5-ES-NY-ORB10": Spec("ES", "ny", "orb", or_min=10, tf=5, max_range_pct=5, max_risk_usd=2950, days={
        "Mon": _o("short", 0.45, 1.9, 0.65, 0),
        "Tue": _o("both", 0.65, 1.95, 0.7, 0),
        "Wed": _o("long", 0.6, 1.9, 0.5, 0.05),
        "Thu": _o("long", 0.5, 1.9, 0.5, 0.05),
        "Fri": _o("long", 0.5, 1.95, 0.5, 0)}),
    "EDG6-ES-NY-IB60": Spec("ES", "ny", "ib", ib_min=60, tf=15, contracts=2, cancel_at_tp1=True, days={
        "Mon": _i("both", 0.5, 1, 0.25, 0.75, 0.25, 0.25, 180),
        "Tue": _i("short", 0.3, 0.75, 0.25, 0.75, 0.75, 0.25, 360),
        "Wed": _i("short", 0.35, 0.8, 0.3, 0.75, 0.25, 0, 150),
        "Thu": _i("short", 0.3, 0.85, 0.25, 0.75, 0, 0.5, 180),
        "Fri": _i("long", 0.3, 0.95, 0.25, 0.75, 0.5, 0.5, 150)}),
    "EDG7-ES-ASIA-ORB10": Spec("ES", "asia", "orb", or_min=10, tf=5, max_range_pct=1.25, max_risk_usd=1050, days={
        "Mon": _o("long", 0.65, 1.75, 0.3, 0.2),
        "Tue": _o("short", 0.75, 1.95, 0.75, 0.75),
        "Wed": _o("both", 0.55, 1.95, 0.3, 0.2),
        "Thu": _o("long", 0.5, 1.8, 0.3, 0.2),
        "Fri": _o("long", 0.5, 1.75, 0.55, 0.75)}),
}


# One improved version per template: same market, session and entry type, one setting for all weekdays. Picked on
# 2025-12-28 .. 2026-12-24 AND on the Nasdaq 100 index feed 2018-2025 (up in both 2018-21 and 2022-25), out of
# 87 million settings, so every number for them before 2026-12-25 is in-sample.
IMPROVED = {
    "EDG1-IMPROVED": Spec("NQ", "asia", "orb", or_min=30, tf=15, mode="long_first", tp1=1.0, sl=1.0, be_trigger=.5,
                          be_offset=.25, rel_range=(.7, 99.), trend=(5, 1)),
    "EDG2-IMPROVED": Spec("NQ", "asia", "orb", or_min=30, tf=15, mode="long_first", tp1=.5, tp2=1.5, sl=1.0, be_trigger=1.0,
                          be_offset=0.0, rel_range=(.7, 99.), trend=(5, 1), contracts=2),
    "EDG3-IMPROVED": Spec("ES", "london", "ib", ib_min=15, tf=15, mode="long_any", ext=.1, tp1=.25, tp2=.7, sl=2.0,
                          cutoff_min=75, cancel_at_tp1=True, rel_range=(0., 1.5), contracts=2),
    "EDG4-IMPROVED": Spec("NQ", "london", "orb", or_min=60, tf=5, mode="long_any", tp1=.25, sl=2.5, be_trigger=.5,
                          be_offset=.25, rel_range=(0., 1.5), trend=(20, -1)),
    "EDG5-IMPROVED": Spec("ES", "ny", "orb", or_min=30, tf=5, mode="long_any", tp1=.75, sl=1.25, be_trigger=.5,
                          be_offset=.25, rel_range=(0., 1.5)),
    "EDG6-IMPROVED": Spec("ES", "ny", "ib", ib_min=30, tf=5, mode="long_any", ext=0.0, tp1=.5, tp2=.95, sl=1.25,
                          be_trigger=1.0, be_offset=0.0, cancel_at_tp1=True, rel_range=(0., 1.5), trend=(20, -1), contracts=2),
    "EDG7-IMPROVED": Spec("ES", "asia", "orb", or_min=60, tf=5, mode="long_any", tp1=.625, sl=1.0, be_trigger=.75,
                          be_offset=.5, rel_range=(.7, 99.), trend=(5, 1)),
}


def load_library(path: Path = LIBRARY) -> pd.DataFrame:
    return pd.read_csv(path)
