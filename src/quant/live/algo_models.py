"""Systematic intraday ES models built from VWAP, moving averages, VWAP standard-deviation bands and the dealer greeks,
on 1-minute and 5-minute bars, with a parameter sweep that ranks every setting by realised profit after costs.

    from quant.live import algo_models as am
    bars = am.load_bars("2026-12-14", archive=Path("data/yahoo"))          # 1-minute ES bars with volume
    g = am.load_greeks("2026-12-14", root=Path("data/schwab/gex_cloud/rec"))   # optional
    res, trades = am.sweep(bars, "2026-12-14", greeks=g)                    # one row per model, one per trade

Model families (each runs short-only or long-and-short, on 1-minute or 5-minute bars, EMA or WMA, with an optional
greek filter):
  stack_vwap      all MAs stacked bearish (fast < mid < slow) and close below VWAP -> short; exit on the chosen
                  signal (full bullish stack, fast back over mid, close back over VWAP or over the slow MA).
  regime_cross    all MAs below VWAP and close below VWAP; short each (or only the first) bearish cross of the fast
                  MA under the mid MA; take profit at the VWAP - k SD band, exit early if the close goes back over
                  VWAP or the full stack turns bullish.
  pullback        bearish regime (stack bearish, close under VWAP); short when a bar rallies into the fast or mid MA
                  (or VWAP - 1 SD) and closes back under it; take profit at a band.
  band_break      close crosses under VWAP - k SD; take profit at a lower band, exit if the close regains VWAP.
  orb_vwap        close breaks the opening range low (first 15 or 30 minutes) while under VWAP; stop at the range
                  high or middle; take profit at a band or hold to the close.
  Long-and-short runs mirror every rule (above for below, + for - bands).

Charm sizing and exits (charm = the dealers' delta decay; its rate of change was the one greek change with
information beyond price on 12-14/12-15). cz<w> = charm's change over w minutes divided by the spread of that change
over the past hour (a z-score, past data only), signed per trade: "with" = moving the trade's way (falling for a
short), as in the greek filters.
  csize "z15:1"      trade CHARM_MULT (2) contracts when charm's 15-min z is with the trade by >= 1 at the signal
                     ("z15:1:3" = 3 contracts); otherwise the normal size
  cexit "z15:1"      exit at the next open when charm's 15-min z turns against the open trade by >= 1
        "z15:1:win"  the same, but only while the trade is in profit (take the gain)
        "z15:1:be"   instead of exiting, move the stop to the entry price (breakeven)

Greek filters: none, gamma_neg (net dealer gamma below zero), cell_amplify (the gamma x vanna grid says both hedges
push with the move). The recorder starts when the live map starts, so a filter blocks every bar without greeks.

Fills, all causal (signals are read at a bar's close, nothing reads a later bar):
  - entries and signal exits fill at the NEXT bar's open, plus slippage against us;
  - a stop fills at its price (or the open if the bar opens through it), plus slippage; a take-profit is a resting
    limit at the band value known at the previous bar's close, filled at that price (or a better open), no slippage;
  - a bar that touches both stop and target counts as a stop (the worse case);
  - no new entry in the last ENTRY_CUTOFF minutes; anything open is closed at the last bar's close (plus slippage).
Costs default: 1 tick (0.25 pt) slippage per market fill and $2.50 commission per side per contract, ES $50 a point.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

NY = "America/New_York"
POINT = 50.0               # ES $ per point
TICK = 0.25
ENTRY_CUTOFF = 15          # minutes before 16:00 with no new entries

GREEK_KEYS = ("gamma", "vanna", "vega", "delta", "charm")
SD_WARMUP = 10             # minutes after 09:30 before the VWAP SD bands are used
ROC_MIN = 5                # minutes for a greek's rate of change (d_<greek>)
CHARM_WINDOWS = (1, 5, 15) # minutes of charm change for the charm z-scores cz1 / cz5 / cz15
CHARM_Z_WINDOW = 60        # minutes of past changes a charm z-score is measured against
CHARM_MIN_OBS = 20
CHARM_MULT = 2             # contracts when charm sizing says "size up" (csize without a third number)
MA_SETS = ((9, 21, 50), (5, 13, 34), (8, 21, 55), (3, 8, 21), (5, 10, 20), (9, 20, 200), (13, 34, 89))


@dataclass
class Costs:
    slip_pts: float = TICK          # per market fill
    commission: float = 2.50        # $ per side per contract
    contracts: int = 1

    @property
    def label(self) -> str:
        n = self.contracts
        return (f"slippage {self.slip_pts:g} pt per fill; commission ${self.commission:.2f} per side per contract; "
                f"ES ${POINT:.0f} per point; {n} contract{'s' if n != 1 else ''}")


@dataclass
class Model:
    family: str
    tf: int = 1                     # bar minutes: 1 or 5
    ma: str = "ema"                 # ema or wma
    lens: tuple = (9, 21, 50)
    side: str = "short"             # short or both
    exit: str = "bull_stack"        # bull_stack, fast_mid, vwap, slow, none
    tp_sd: float | None = None      # take profit at VWAP -/+ k SD
    stop: str = "none"              # none, pts:<n>, vwap, or_high, or_mid
    reentry: bool = True            # stack_vwap: re-enter while the condition holds; regime_cross: every cross
    level: str = "fast"             # pullback: fast, mid, sd1; level_break / level_retest: LEVEL_GROUPS names or "any"
    k: float = 1.0                  # band_break: entry band; orb_vwap: opening range minutes
    greek: str = "none"             # greek entry filter: none, or tokens "greek:cond" joined by "&" (see greek_ok)
    gexit: str = "none"             # greek exit: none, or a greek whose 5-min change turns against the trade
    trig: str = "cross"             # swing: cross (fast crosses mid) or stack (full stack forms)
    dexit: str = "none"             # dynamic exits, tokens joined by "&" (see DEXIT_WORDS): atr:k, sdtrail:k, bandstep,
                                    # vwapsd:x, vwaprange:p, giveback:p
    htf: str = "none"               # higher-timeframe candle filter: none, or e.g. "4h&1h" (last CLOSED candles) or
                                    # "live:4h&1h" (the candles still forming, price vs their open); see htf_dirs
    htf_exit: bool = False          # also exit when every listed higher-timeframe candle turns against the trade
    csize: str = "none"             # charm sizing: none, or "z<w>:<thr>[:<mult>]" (see the module text)
    cexit: str = "none"             # charm exit: none, or "z<w>:<thr>[:win|:be]" (see the module text)
    lsize: str = "none"             # level / context sizing: none, or greek_ok tokens; 2 contracts where they all hold
    short_vwap: bool = True         # swing: shorts only below VWAP
    long_vwap: bool = False         # swing: longs only above VWAP
    extra: dict = field(default_factory=dict)

    def params(self) -> str:
        p = [f"tf={self.tf}m", f"ma={self.ma}{'/'.join(map(str, self.lens))}", f"side={self.side}"]
        if self.family in ("stack_vwap", "regime_cross", "band_break", "pullback", "swing"):
            p.append(f"exit={self.exit}")
        if self.tp_sd is not None:
            p.append(f"tp={self.tp_sd:g}sd")
        p.append(f"stop={self.stop}")
        if self.family in ("stack_vwap", "regime_cross"):
            p.append(f"{'reentry' if self.family == 'stack_vwap' else 'every_cross'}={self.reentry}")
        if self.family in ("pullback", "level_break", "level_retest"):
            p.append(f"level={self.level}")
        if self.family == "level_retest":
            p.append(f"tolerance={self.k:g}pts")
        if self.family == "band_break":
            p.append(f"entry_band={self.k:g}sd")
        if self.family == "orb_vwap":
            p.append(f"range={self.k:g}min")
        if self.family == "swing":
            p.append(f"trigger={self.trig} short_below_vwap={self.short_vwap} long_above_vwap={self.long_vwap}")
        p.append(f"greek={self.greek}")
        if self.htf != "none":
            p.append(f"htf={self.htf}" + (" htf_exit" if self.htf_exit else ""))
        if self.dexit != "none":
            p.append(f"dyn_exit={self.dexit}")
        if self.gexit != "none":
            p.append(f"greek_exit={self.gexit}")
        if self.csize != "none":
            p.append(f"charm_size={self.csize}")
        if self.cexit != "none":
            p.append(f"charm_exit={self.cexit}")
        if self.lsize != "none":
            p.append(f"level_size={self.lsize}")
        return " ".join(p)


# ---------------------------------------------------------------- data

def load_bars(day: str, archive: Path | None, future: str = "ES", rec: Path | None = None) -> pd.DataFrame:
    """1-minute bars of the future, re-indexed by bar END (New York), all hours kept (the MAs warm up on the prior
    session; VWAP resets at 09:30). Columns open, high, low, close, volume. Only bars up to the day's 16:00 are kept.
    Source: the bars the live map recorded under `rec` (recorder stream fut_bars), with the file
    <archive>/<future>_1min.parquet (Schwab archiver or Yahoo) filling minutes the recorder does not have."""
    from quant.live import livedata as ld
    b = ld.bars_1min(future, archive, rec)
    end = pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=16)
    if b.empty or not ((b.index >= end - pd.Timedelta(hours=6, minutes=30)) & (b.index < end)).any():
        raise FileNotFoundError(f"no 1-minute {future} bars for {day}: not in the recorded bars under {rec} nor in "
                                f"{archive}/{future}_1min.parquet (python bots/schwab_archiver.py --symbols /{future} "
                                f"or scripts/fetch_es_volume.py --day {day})")
    b = b.copy()
    b.index = b.index + pd.Timedelta(minutes=1)
    b.index.name = "t_ny"
    b = b[["open", "high", "low", "close", "volume"]].astype(float)
    return b[(b.index <= end) & (b.index > end - pd.Timedelta(days=4))].sort_index()


def load_greeks(day: str, root: Path, symbol: str = "SPX") -> pd.DataFrame:
    """Per-minute dealer greeks from the recorder (quant.live.greek_price.frame), indexed by minute END (New York):
    gamma, vanna, cell_kind. Empty when nothing was recorded."""
    from quant.live import greek_price as gp
    f = gp.frame(symbol, day, root=Path(root), archive=Path("/nonexistent"))
    if f.empty:
        return pd.DataFrame()
    keep = [c for c in GREEK_KEYS + ("cell_kind",) if c in f]
    g = f.set_index("t_ny")[keep]
    has = g["gamma"].notna() if "gamma" in g else pd.Series(False, index=g.index)
    return g[has]


# ---------------------------------------------------------------- indicators

def ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False).mean()


def wma(x: pd.Series, n: int) -> pd.Series:
    w = np.arange(1, n + 1, dtype=float)
    return x.rolling(n).apply(lambda v: float(np.dot(v, w) / w.sum()), raw=True)


def resample(bars: pd.DataFrame, tf: int) -> pd.DataFrame:
    """tf-minute bars from 1-minute bars (both indexed by bar END); buckets aligned to the clock (09:30 is a boundary)."""
    if tf == 1:
        return bars
    start = bars.index - pd.Timedelta(minutes=1)
    key = start.floor(f"{tf}min") + pd.Timedelta(minutes=tf)
    g = bars.groupby(key)
    out = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(), "close": g.close.last(),
                        "volume": g.volume.sum()})
    out.index.name = "t_ny"
    return out


ATR_N = 14
RANGE_DAYS = 10           # prior sessions averaged for the typical cash-session range (vwaprange exits)


def prior_range(bars1: pd.DataFrame, day: str, n: int = RANGE_DAYS) -> float:
    """Mean 09:30-16:00 high-low range of up to n sessions before `day` in the 1-minute bars (NaN when none)."""
    b = bars1[bars1.index < pd.Timestamp(day, tz=NY)]
    if b.empty:
        return float("nan")
    hm = b.index.hour * 60 + b.index.minute
    r = b[(hm > 9 * 60 + 30) & (hm <= 16 * 60)]
    if r.empty:
        return float("nan")
    g = r.groupby(r.index.strftime("%Y-%m-%d"))
    rng = (g.high.max() - g.low.min())[g.size() >= 300]
    return float(rng.tail(n).mean()) if len(rng) else float("nan")


DEXIT_WORDS = {
    "atr": "ATR trailing stop: {k} x ATR(14) from the best price since entry",
    "sdtrail": "SD trailing stop: {k} session SDs from the best close since entry",
    "bandstep": "band-step stop: once price closes beyond a VWAP SD band, stop moves to the band one step back toward VWAP",
    "vwapsd": "take profit when price is {k} SDs from VWAP",
    "vwaprange": "take profit when price is {k} x the typical daily range (prior 10 sessions) from VWAP",
    "giveback": "exit when open profit gives back {pct}% of its peak (once the peak is at least 1 ATR)",
    "lvtp": "take profit one tick before the nearest level at least {k} pts past the entry (walls, flip, PDH/PDL, "
            "Asia/London/overnight, opening range; fixed at entry)",
    "lvstop": "level stop: {k} pts beyond the nearest level behind the best close since entry (it trails as levels break)",
}


def dexit_words(spec: str) -> str:
    out = []
    for tok in spec.split("&"):
        name, _, k = tok.partition(":")
        out.append(DEXIT_WORDS[name].format(k=k, pct=int(float(k or 0) * 100)))
    return "; ".join(out)


def dyn_levels(spec: str, b: pd.DataFrame, i: int, d: int, best_px: float, best_close: float, prev_stop: float,
               prev_band: int) -> tuple[float, float, int]:
    """Stop and target for the next bar from the dynamic exits, known at bar i's close. Stops only ever tighten.
    Returns (stop, target, furthest band reached)."""
    stop, tgt, band = prev_stop, np.nan, prev_band
    vw, sd, atr, rng = b.vwap.iloc[i], b.sd.iloc[i], b.atr.iloc[i], b.avg_range.iloc[i]
    tighter = (lambda a, c: c if not np.isfinite(a) else (min(a, c) if d < 0 else max(a, c)))
    for tok in spec.split("&"):
        name, _, k = tok.partition(":")
        k = float(k) if k else 0.0
        if name == "atr" and np.isfinite(atr):
            stop = tighter(stop, best_px - d * k * atr)
        elif name == "sdtrail" and np.isfinite(sd) and sd > 0:
            stop = tighter(stop, best_close - d * k * sd)
        elif name == "bandstep" and np.isfinite(sd) and sd > 0:
            reached = int(np.floor(d * (b.close.iloc[i] - vw) / sd))          # bands crossed in the trade's direction
            band = max(band, reached)
            if band >= 1:
                stop = tighter(stop, vw + d * (band - 1) * sd - d * TICK)
        elif name == "vwapsd" and np.isfinite(sd):
            tgt = vw + d * k * sd
        elif name == "vwaprange" and np.isfinite(rng):
            tgt = vw + d * k * rng
        elif name == "lvstop":
            lvl = level_behind(b.iloc[i], best_close, d)
            if np.isfinite(lvl):
                stop = tighter(stop, lvl - d * k)
    return stop, tgt, band


def session_vwap(b: pd.DataFrame, day: str, warmup: int = None) -> tuple[pd.Series, pd.Series]:
    """VWAP from 09:30 of `day` and its volume-weighted standard deviation, on the bars given (typical price).
    The SD is left empty for the first `warmup` minutes (SD_WARMUP): right after the open it is close to zero, so
    the bands sit on top of price and a "3 SD" target fills within a tick (the 09:33 artifacts of the first run)."""
    warmup = SD_WARMUP if warmup is None else warmup
    t0 = pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=9, minutes=30)
    m = b.index > t0
    x = b[m]
    tp = (x.high + x.low + x.close) / 3
    v = x.volume.cumsum()
    v = v.where(v > 0)
    vw = (tp * x.volume).cumsum() / v
    var = (tp * tp * x.volume).cumsum() / v - vw * vw
    sd = np.sqrt(var.clip(lower=0))
    sd = sd.where(x.index > t0 + pd.Timedelta(minutes=warmup))
    return vw.reindex(b.index), sd.reindex(b.index)


def indicators(bars1: pd.DataFrame, day: str, tf: int, ma: str, lens: tuple, greeks: pd.DataFrame | None) -> pd.DataFrame:
    """The bars of the day's cash session (09:30-16:00) at `tf` minutes with VWAP, sd, the three MAs (warmed up on all
    earlier bars), ATR(14) and the greeks as known at each bar's end."""
    b = resample(bars1, tf).copy()
    f = ema if ma == "ema" else wma
    for name, n in zip(("fast", "mid", "slow"), lens):
        b[name] = f(b.close, n)
    b["vwap"], b["sd"] = session_vwap(b, day)
    tr = pd.concat([b.high - b.low, (b.high - b.close.shift(1)).abs(), (b.low - b.close.shift(1)).abs()], axis=1).max(axis=1)
    b["atr"] = tr.ewm(alpha=1 / ATR_N, adjust=False, min_periods=ATR_N).mean()     # Wilder ATR, warmed on earlier bars
    t0 = pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=9, minutes=30)
    b["avg_range"] = prior_range(bars1, day)
    t_end = pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=16)
    near = bars1[(bars1.index > t_end - pd.Timedelta(days=4)) & (bars1.index <= t_end)]
    for c, v in htf_colors(near).items():          # higher-timeframe candle colours known at each bar's end
        b[c] = v.reindex(v.index.union(b.index)).ffill().reindex(b.index)
    b = b[(b.index > t0) & (b.index <= t0 + pd.Timedelta(hours=6, minutes=30))].copy()
    if greeks is not None and len(greeks):
        g = greeks.sort_index()
        g = g.reindex(g.index.union(b.index)).ffill(limit=5).reindex(b.index)   # last value known at the bar's end
        for c in g:
            b[c] = g[c]
        for c in GREEK_KEYS:                 # change over the last ROC_MIN minutes, known at the bar's end
            if c in b:
                b[f"d_{c}"] = pd.to_numeric(b[c], errors="coerce").diff(max(1, ROC_MIN // tf))
        for c, v in charm_z(greeks).items():
            b[c] = v.reindex(v.index.union(b.index)).ffill(limit=5).reindex(b.index)
    return b


def charm_z(greeks: pd.DataFrame | None) -> dict:
    """{"cz1": Series, "cz5": ..., "cz15": ...}: charm's change over w minutes divided by the spread (std) of that
    change over the previous CHARM_Z_WINDOW minutes, on a 1-minute grid (minute END). Past data only. Empty when
    charm is not recorded."""
    if greeks is None or not len(greeks) or "charm" not in greeks:
        return {}
    x = pd.to_numeric(greeks["charm"], errors="coerce").sort_index()
    x = x[~x.index.duplicated(keep="last")]
    if not x.notna().any():
        return {}
    grid_ = pd.date_range(x.index.min(), x.index.max(), freq="1min")
    x = x.reindex(x.index.union(grid_)).ffill(limit=5).reindex(grid_)
    out = {}
    for w in CHARM_WINDOWS:
        dx = x.diff(w)
        sd = dx.rolling(CHARM_Z_WINDOW, min_periods=CHARM_MIN_OBS).std().shift(1)
        out[f"cz{w}"] = dx / sd.where(sd > 0)
    return out


def charm_spec(spec: str) -> tuple[str, float, str]:
    """"z15:1:win" -> ("cz15", 1.0, "win")."""
    parts = spec.split(":")
    return "c" + parts[0], float(parts[1]), (parts[2] if len(parts) > 2 else "")


def charm_words(m: "Model") -> list[str]:
    out = []
    if m.csize != "none":
        col, thr, mult = charm_spec(m.csize)
        out.append(f"trade {int(float(mult)) if mult else CHARM_MULT} contracts when charm's {col[2:]}-min change is "
                   f"with the trade by >= {thr:g} sd at the signal")
    if m.cexit != "none":
        col, thr, how = charm_spec(m.cexit)
        what = {"": "exit", "win": "exit if in profit", "be": "move the stop to breakeven"}[how]
        out.append(f"{what} when charm's {col[2:]}-min change turns against the trade by >= {thr:g} sd")
    return out



HTF_MINUTES = {"1h": 60, "2h": 120, "4h": 240}
HTF_ANCHOR_H = 18           # 2h / 4h candles start at the 18:00 New York Globex open (18, 22, 02, 06, 10, 14 for 4h)


def htf_colors(bars1: pd.DataFrame) -> dict:
    """For 1h, 2h and 4h candles built from the 1-minute bars (indexed by bar END): per 1-minute bar end, the colour
    (+1 green, -1 red, 0 doji / unknown) of
      htf_c_<tf>: the last candle that had CLOSED by then, and
      htf_l_<tf>: the candle still forming (close so far vs the candle's open).
    Hourly candles start on the hour; 2h and 4h candles are anchored at 18:00 (Globex open). Only past bars are used."""
    out = {}
    if bars1.empty:
        return out
    start = bars1.index - pd.Timedelta(minutes=1)
    shift = pd.Timedelta(hours=24 - HTF_ANCHOR_H)               # 18:00 -> 00:00, so floor() lines candles up at 18:00
    for name, mins in HTF_MINUTES.items():
        key = (start + shift).floor(f"{mins}min") - shift          # candle START, New York
        g = bars1.groupby(key)
        c_open, c_close = g.open.first(), g.close.last()
        col = np.sign(c_close - c_open)
        done = col[col.index + pd.Timedelta(minutes=mins) <= bars1.index[-1]]      # complete candles only
        done.index = done.index + pd.Timedelta(minutes=mins)        # known from the candle's END
        closed = done.reindex(done.index.union(bars1.index)).ffill().reindex(bars1.index)
        out[f"htf_c_{name}"] = closed.fillna(0.0)
        out[f"htf_l_{name}"] = pd.Series(np.sign(bars1.close.to_numpy() - c_open.reindex(key).to_numpy()), index=bars1.index)
    return out


def htf_dirs(spec: str) -> tuple[str, list[str]]:
    """("c" or "l", [timeframes]) from a filter spec such as "4h&1h" or "live:4h&2h"."""
    live = spec.startswith("live:")
    tfs = (spec[5:] if live else spec).split("&")
    for t in tfs:
        if t not in HTF_MINUTES:
            raise ValueError(f"unknown higher timeframe {t!r} (use 1h, 2h, 4h)")
    return ("l" if live else "c"), tfs


def htf_ok(b: pd.DataFrame, spec: str, d: int, against: bool = False) -> pd.Series:
    """True where every listed higher-timeframe candle has colour d (red -1 for a short, green +1 for a long), or with
    against=True colour -d."""
    kind, tfs = htf_dirs(spec)
    want = -d if against else d
    ok = pd.Series(True, index=b.index)
    for t in tfs:
        c = f"htf_{kind}_{t}"
        ok &= (b[c] == want) if c in b else False
    return ok.fillna(False).astype(bool)


def htf_words(spec: str, exit_: bool = False) -> str:
    kind, tfs = htf_dirs(spec)
    which = "still-forming" if kind == "l" else "last closed"
    s = f"trade only with the {which} {' + '.join(tfs)} candles (short when all red, long when all green)"
    return s + ("; exit when they all turn the other colour" if exit_ else "")

# ---------------------------------------------------------------- signals

def _cross_below(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a < b) & (a.shift(1) >= b.shift(1))


def signals(b: pd.DataFrame, m: Model, d: int) -> dict:
    """Entry / exit booleans (read at the bar's close) and take-profit / stop levels for direction d (-1 short, +1
    long). Rules are written for the short side; the long side flips every comparison."""
    s = -d                                    # +1 for short: "below" means x*s < y*s ... flip via multiplying by s
    c, fa, mi, sl, vw, sd = (b[k] * s for k in ("close", "fast", "mid", "slow", "vwap", "sd"))
    hi = (b.high if d < 0 else b.low) * s       # the bar's extreme AGAINST the trade, in short-space
    bear_stack = (fa < mi) & (mi < sl)
    bull_stack = (fa > mi) & (mi > sl)
    below_vwap = c < vw
    entry = pd.Series(False, index=b.index)
    tp = pd.Series(np.nan, index=b.index)
    if m.family == "stack_vwap":
        cond = bear_stack & below_vwap
        entry = cond if m.reentry else cond & ~cond.shift(1, fill_value=False)
    elif m.family == "regime_cross":
        regime = (fa < vw) & (mi < vw) & (sl < vw) & below_vwap
        x = _cross_below(fa, mi) & regime
        if not m.reentry:                     # only the first cross of each regime stretch
            stretch = (regime != regime.shift(1)).cumsum()
            x = x & (x.astype(int).groupby(stretch).cumsum() == 1)
        entry = x
    elif m.family == "pullback":
        lvl = {"fast": fa, "mid": mi, "sd1": (b.vwap + d * b.sd) * s}[m.level]      # sd1, short: VWAP - 1 SD
        entry = bear_stack & below_vwap & (hi >= lvl) & (c < lvl)
    elif m.family == "band_break":
        band = (b.vwap + d * m.k * b.sd) * s
        entry = _cross_below(c, band)
    elif m.family == "swing":
        # stop-and-reverse on the MA crosses: short the bearish cross, long the bullish one (side=both); each
        # position is closed by the opposite cross (exit=fast_mid), which is also where the reverse trade starts
        trig = _cross_below(fa, mi) if m.trig == "cross" else (bear_stack & ~bear_stack.shift(1, fill_value=False))
        need = m.short_vwap if d < 0 else m.long_vwap
        entry = trig & below_vwap if need else trig
    elif m.family == "orb_vwap":
        n = int(m.k)
        t0 = b.index[0] - pd.Timedelta(minutes=m.tf)
        rng = b[b.index <= t0 + pd.Timedelta(minutes=n)]
        if len(rng):
            r_lo, r_hi = rng.low.min(), rng.high.max()
            brk = (r_lo if d < 0 else r_hi) * s
            after = b.index > t0 + pd.Timedelta(minutes=n)
            entry = after & _cross_below(c, pd.Series(brk, index=b.index)) & below_vwap
            m.extra = {"or_lo": r_lo, "or_hi": r_hi}
    elif m.family in ("level_break", "level_retest"):
        # level_break: a close through a level in the trade's direction (short: under a support level) while on the
        # trade's side of VWAP; level_retest: a bar that reaches back to a level and closes away from it again (short:
        # the high tags a level from below and the close is under it), the broken-support-turned-resistance retest
        tol = float(m.k) if m.family == "level_retest" else 0.0
        hit = pd.Series(False, index=b.index)
        for col in level_group(m.level, d, retest=m.family == "level_retest"):
            if col not in b:
                continue
            L = pd.to_numeric(b[col], errors="coerce") * s
            if m.family == "level_break":
                hit |= _cross_below(c, L).fillna(False)
            else:
                away = c.shift(1).rolling(RETEST_LOOK, min_periods=1).min() <= L - RETEST_AWAY   # it left the level first
                hit |= ((hi >= L - tol) & (c < L) & (c.shift(1) < L.shift(1)) & away).fillna(False)
        entry = hit & below_vwap
    if m.tp_sd is not None:
        tp = b.vwap + d * m.tp_sd * b.sd           # short: vwap - k sd
    # exits (signal at close, fill next open)
    ex = {"bull_stack": bull_stack, "fast_mid": fa > mi, "vwap": c > vw, "slow": c > sl,
          "none": pd.Series(False, index=b.index)}[m.exit]
    if m.family in ("regime_cross", "band_break"):
        ex = ex | (c > vw)                       # back over VWAP ends the short thesis
    if m.greek != "none":
        entry = entry & greek_ok(b, m.greek, d)
    if m.htf != "none":
        entry = entry & htf_ok(b, m.htf, d)
        if m.htf_exit:
            ex = ex | htf_ok(b, m.htf, d, against=True)
    if m.gexit != "none":
        col = f"d_{m.gexit}"
        ex = ex | ((b[col] * d < 0).fillna(False) if col in b else False)
    return {"entry": entry.fillna(False).to_numpy(bool), "exit": ex.fillna(False).to_numpy(bool),
            "tp": tp.to_numpy(float)}


def greek_ok(b: pd.DataFrame, spec: str, d: int) -> pd.Series:
    """True where every token of `spec` holds at the bar's close (False where the greek is not recorded).
    Tokens "greek:cond", joined by "&": cond neg / pos = the level's sign; with / against = its 5-minute change goes
    the trade's way (short: falling) or the other way; "cell:amplify" (or damp / fight) = the gamma x vanna grid cell.
    Legacy names gamma_neg and cell_amplify still work."""
    spec = {"gamma_neg": "gamma:neg", "cell_amplify": "cell:amplify"}.get(spec, spec)
    ok = pd.Series(True, index=b.index)
    for tok in spec.split("&"):
        g, cond = tok.split(":")
        if g in LEVEL_COLS and cond in ("with", "against"):     # price's side of a level (quant.live.levels)
            v = pd.to_numeric(b[g], errors="coerce") if g in b else pd.Series(np.nan, index=b.index)
            x = (b.close - v) * d > 0 if cond == "with" else (b.close - v) * d < 0
        elif g == "room":                     # the nearest level ahead of the trade is at least k pts away (or none)
            x = level_room(b, d) >= float(cond)
        elif g == "tod":                      # bar END time within HHMM-HHMM (New York)
            a, z = cond.split("-")
            hm = b.index.hour * 100 + b.index.minute
            x = pd.Series((hm > int(a)) & (hm <= int(z)), index=b.index)
        elif g == "ext":                      # no more than k session SDs past VWAP in the trade's direction
            x = (b.close - b.vwap) * d <= float(cond) * b.sd
        elif g == "cell":
            x = (b["cell_kind"] == cond) if "cell_kind" in b else pd.Series(False, index=b.index)
        elif cond in ("neg", "pos"):
            v = pd.to_numeric(b[g], errors="coerce") if g in b else pd.Series(np.nan, index=b.index)
            x = v < 0 if cond == "neg" else v > 0
        elif cond in ("with", "against"):
            v = b[f"d_{g}"] if f"d_{g}" in b else pd.Series(np.nan, index=b.index)
            x = v * d > 0 if cond == "with" else v * d < 0
        else:
            raise ValueError(tok)
        ok &= x.fillna(False).astype(bool)
    return ok


GREEK_WORDS = {"neg": "negative", "pos": "positive", "with": "moving with the trade over 5 min (falling for a short)",
               "against": "moving against the trade over 5 min (rising for a short)"}
# price levels (quant.live.levels) the filters, exits and sizing can read; the all-expiries gamma flip sits 150-250 pts
# from price on 12-14/12-15, so it is regime context (flip_all:with) but not a target or a stop
LEVEL_COLS = ("pdh", "pdl", "asia_h", "asia_l", "lon_h", "lon_l", "onh", "onl", "orh", "orl",
              "flip", "cwall", "pwall", "flip_all", "vflip_all")
EXIT_LEVELS = tuple(c for c in LEVEL_COLS if c != "flip_all")
LEVEL_NAMES = {"pdh": "the prior-day high", "pdl": "the prior-day low", "asia_h": "the Asia high", "asia_l": "the Asia low",
               "lon_h": "the London high", "lon_l": "the London low", "onh": "the overnight high", "onl": "the overnight low",
               "orh": "the 15-min opening-range high", "orl": "the 15-min opening-range low", "flip": "the 0DTE gamma flip",
               "cwall": "the call wall", "pwall": "the put wall", "flip_all": "the all-expiries gamma flip",
               "vflip_all": "the all-expiries vanna flip"}


def level_room(b: pd.DataFrame, d: int, cols: tuple = EXIT_LEVELS) -> pd.Series:
    """Points from the close to the nearest level AHEAD of a trade in direction d (short: the highest level below the
    close); +inf where no level is ahead."""
    have = [c for c in cols if c in b]
    if not have:
        return pd.Series(np.inf, index=b.index)
    gap = b[have].sub(b.close, axis=0).mul(d)          # > 0: the level is ahead of the trade
    return gap.where(gap > 0).min(axis=1).fillna(np.inf)


def level_ahead(row: pd.Series, close: float, d: int, buf: float, cols: tuple = EXIT_LEVELS) -> float:
    """The nearest level at least `buf` pts ahead of `close` in direction d (nan when none)."""
    v = np.array([row[c] for c in cols if c in row.index], dtype=float)
    v = v[np.isfinite(v) & ((v - close) * d >= buf)]
    return float(v[np.argmin(np.abs(v - close))]) if len(v) else np.nan


def level_behind(row: pd.Series, close: float, d: int, cols: tuple = EXIT_LEVELS) -> float:
    """The nearest level behind `close` (short: the lowest level above it), nan when none."""
    v = np.array([row[c] for c in cols if c in row.index], dtype=float)
    v = v[np.isfinite(v) & ((v - close) * d < 0)]
    return float(v[np.argmin(np.abs(v - close))]) if len(v) else np.nan


RETEST_AWAY = 3.0          # level_retest: price must have closed this many pts past the level ...
RETEST_LOOK = 10           # ... within this many bars before it comes back to it
LEVEL_GROUPS = {"or": ("orl", "orh"), "on": ("onl", "onh"), "asia": ("asia_l", "asia_h"), "lon": ("lon_l", "lon_h"),
                "pd": ("pdl", "pdh"), "wall": ("pwall", "cwall"), "flip": ("flip", "flip")}


def level_group(spec: str, d: int, retest: bool = False) -> list[str]:
    """The level columns a level_break / level_retest model watches: a group name of LEVEL_GROUPS (or "any"),
    several joined by "+". A break short watches the group's support (orl, onl...), a break long its resistance;
    a retest watches both members (a broken low and an untested high can each be the level price returns to)."""
    names = list(LEVEL_GROUPS) if spec == "any" else spec.split("+")
    out = []
    for n in names:
        lo, hi = LEVEL_GROUPS[n]
        out += [lo, hi] if retest else [lo if d < 0 else hi]
    return list(dict.fromkeys(out))


def greek_words(spec: str) -> str:
    spec = {"gamma_neg": "gamma:neg", "cell_amplify": "cell:amplify"}.get(spec, spec)
    out = []
    for tok in spec.split("&"):
        g, cond = tok.split(":")
        if g in LEVEL_COLS and cond in ("with", "against"):
            out.append(f"price on the trade's side of {LEVEL_NAMES[g]} (below it for a short)" if cond == "with"
                       else f"price on the far side of {LEVEL_NAMES[g]} (above it for a short)")
        elif g == "room":
            out.append(f"the nearest level ahead (walls, flip, PDH/PDL, Asia/London/overnight, opening range) is at "
                       f"least {cond} pts away")
        elif g == "tod":
            a, z = cond.split("-")
            out.append(f"the time is {a[:2]}:{a[2:]}-{z[:2]}:{z[2:]}")
        elif g == "ext":
            out.append(f"price is no more than {cond} SD past VWAP in the trade's direction")
        else:
            out.append(f"grid cell {cond}" if g == "cell" else f"net {g} {GREEK_WORDS[cond]}")
    return " and ".join(out)


def stop_level(m: Model, b: pd.DataFrame, i: int, entry: float, d: int) -> float:
    """Stop price for a trade entered at bar i's open in direction d (nan = no stop)."""
    if m.stop == "none":
        return np.nan
    if m.stop.startswith("pts:"):
        return entry - d * float(m.stop[4:])
    if m.stop == "vwap":                               # VWAP at the signal bar's close, plus a tick
        return b.vwap.iloc[max(i - 1, 0)] - d * TICK
    if m.stop in ("or_high", "or_mid"):
        lo, hi = m.extra.get("or_lo", np.nan), m.extra.get("or_hi", np.nan)
        far = hi if d < 0 else lo
        return far if m.stop == "or_high" else (lo + hi) / 2
    raise ValueError(m.stop)


# ---------------------------------------------------------------- engine

def run(b: pd.DataFrame, m: Model, costs: Costs = Costs()) -> list[dict]:
    """Trades of one model on one session's bars (see the module text for the fill rules)."""
    dirs = (-1,) if m.side == "short" else (-1, 1)
    sig = {d: signals(b, m, d) for d in dirs}
    o, h, lo, cl = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    t = b.index
    n = len(b)
    cutoff = t[-1] - pd.Timedelta(minutes=ENTRY_CUTOFF)
    trades: list[dict] = []
    pos, entry_px, entry_t, stop, tp_prev = 0, np.nan, None, np.nan, np.nan
    pend_entry, pend_exit = 0, False
    dyn = m.dexit != "none"
    gb = next((float(x.split(":")[1]) for x in m.dexit.split("&") if x.startswith("giveback:")), None) if dyn else None
    best_px = best_close = peak = np.nan
    band = 0
    atr_v = b["atr"].to_numpy(float) if "atr" in b else np.full(len(b), np.nan)
    size, pend_size = 1, 1
    cs_col, cs_thr, cs_mult = charm_spec(m.csize) if m.csize != "none" else (None, np.nan, "")
    cs_mult = int(float(cs_mult)) if cs_mult else CHARM_MULT
    cs_v = b[cs_col].to_numpy(float) if cs_col in b else None
    cx_col, cx_thr, cx_how = charm_spec(m.cexit) if m.cexit != "none" else (None, np.nan, "")
    cx_v = b[cx_col].to_numpy(float) if cx_col in b else None
    ls_ok = {d: greek_ok(b, m.lsize, d).to_numpy(bool) for d in dirs} if m.lsize != "none" else None
    lv_buf = next((float(x.split(":")[1]) for x in m.dexit.split("&") if x.startswith("lvtp:")), None) if dyn else None
    lv_tp = np.nan

    def close_trade(i, px, why, slip=True):
        nonlocal pos
        px_eff = px - pos * (costs.slip_pts if slip else 0.0)     # a short buys back higher, a long sells lower
        pts = pos * (px_eff - entry_px)
        trades.append(dict(side="short" if pos < 0 else "long", entry_t=entry_t, entry=entry_px, exit_t=t[i],
                           exit=px_eff, why=why, pts=pts, size=size,
                           usd=(pts * POINT - 2 * costs.commission) * costs.contracts * size))
        pos = 0

    for i in range(n):
        if pend_exit and pos:
            close_trade(i, o[i], "signal")
        pend_exit = False
        if pend_entry and not pos:
            pos = pend_entry
            size = pend_size
            entry_px = o[i] + pos * costs.slip_pts                   # a short sells lower, a long buys higher
            entry_t = t[i]
            stop = stop_level(m, b, i, entry_px, pos)
            tp_prev = sig[pos]["tp"][i - 1] if i > 0 else np.nan
            best_px, best_close, peak, band = entry_px, entry_px, 0.0, 0
            lv_tp = np.nan
            if lv_buf is not None and i > 0:                 # the level ahead, known at the signal bar's close
                lvl = level_ahead(b.iloc[i - 1], entry_px, pos, lv_buf)
                lv_tp = lvl - pos * TICK if np.isfinite(lvl) else np.nan
            if np.isfinite(lv_tp):
                tp_prev = lv_tp if not np.isfinite(tp_prev) else (max(tp_prev, lv_tp) if pos < 0 else min(tp_prev, lv_tp))
        pend_entry = 0
        if pos:
            d = pos
            hit_stop = np.isfinite(stop) and ((d < 0 and h[i] >= stop) or (d > 0 and lo[i] <= stop))
            hit_tp = np.isfinite(tp_prev) and ((d < 0 and lo[i] <= tp_prev) or (d > 0 and h[i] >= tp_prev))
            if hit_stop:
                px = max(stop, o[i]) if d < 0 else min(stop, o[i])
                close_trade(i, px, "stop")
            elif hit_tp:
                px = min(tp_prev, o[i]) if d < 0 else max(tp_prev, o[i])
                close_trade(i, px, "target", slip=False)
        last = i == n - 1
        if pos:
            if last:
                close_trade(i, cl[i], "close")
                continue
            if sig[pos]["exit"][i]:
                pend_exit = True
            tp_prev = sig[pos]["tp"][i]
            if np.isfinite(lv_tp):
                tp_prev = lv_tp if not np.isfinite(tp_prev) else (max(tp_prev, lv_tp) if pos < 0 else min(tp_prev, lv_tp))
            if dyn:
                d = pos
                best_px = min(best_px, lo[i]) if d < 0 else max(best_px, h[i])
                best_close = min(best_close, cl[i]) if d < 0 else max(best_close, cl[i])
                stop, tgt, band = dyn_levels(m.dexit, b, i, d, best_px, best_close, stop, band)
                if np.isfinite(tgt):
                    tp_prev = tgt if not np.isfinite(tp_prev) else (max(tp_prev, tgt) if d < 0 else min(tp_prev, tgt))
                if gb is not None:
                    open_pts = d * (cl[i] - entry_px)
                    peak = max(peak, open_pts)
                    if np.isfinite(atr_v[i]) and peak >= atr_v[i] and open_pts <= (1 - gb) * peak:
                        pend_exit = True
            if cx_v is not None and np.isfinite(cx_v[i]) and pos * cx_v[i] <= -cx_thr:   # charm turned against
                d = pos
                if cx_how == "be":
                    be = entry_px
                    stop = be if not np.isfinite(stop) else (min(stop, be) if d < 0 else max(stop, be))
                elif cx_how == "":
                    pend_exit = True
                elif d * (cl[i] - entry_px) > 0:       # "win": only while the trade is in profit
                    pend_exit = True
        if last or t[i] >= cutoff:
            continue
        for d in dirs:
            if sig[d]["entry"][i] and d != pos:             # flat, or a reversal (exit and enter at the next open)
                if pos:
                    pend_exit = True
                pend_entry = d
                pend_size = cs_mult if (cs_v is not None and np.isfinite(cs_v[i]) and d * cs_v[i] >= cs_thr) else 1
                if ls_ok is not None and ls_ok[d][i]:
                    pend_size = max(pend_size, CHARM_MULT)
                break
    return trades


def describe(m: Model) -> str:
    """The model's rules in plain words (for the spreadsheet)."""
    ma = m.ma.upper()
    f, mi, sl = m.lens
    stack = f"{ma} {f} < {mi} < {sl}"
    side = "Short only" if m.side == "short" else ("Short and long" if m.family == "swing" else "Short and long (long = mirror image)")
    exits = {"bull_stack": f"{ma} {f} > {mi} > {sl} (full bullish stack)", "fast_mid": f"{ma} {f} closes back above {ma} {mi}",
             "vwap": "a close back above VWAP", "slow": f"a close above {ma} {sl}", "none": ""}
    tp = f"take profit at VWAP - {m.tp_sd:g} SD" if m.tp_sd is not None else ""
    stop = {"none": "no stop", "vwap": "stop just above VWAP", "or_high": "stop at the opening-range high",
            "or_mid": "stop at the opening-range middle"}.get(m.stop, f"stop {m.stop[4:]} pts" if m.stop.startswith("pts:") else m.stop)
    if m.family == "stack_vwap":
        entry = f"Short when {stack} and close below VWAP" + ("" if m.reentry else " (only when it first turns true)")
        out = [entry, f"exit on {exits[m.exit]}"]
    elif m.family == "regime_cross":
        entry = (f"When {ma} {f}/{mi}/{sl} and price are all below VWAP, short {'every' if m.reentry else 'the first'} "
                 f"{ma} {f} cross under {ma} {mi}")
        out = [entry, f"exit on {exits[m.exit]} or a close above VWAP"]
    elif m.family == "pullback":
        lvl = {"fast": f"{ma} {f}", "mid": f"{ma} {mi}", "sd1": "VWAP - 1 SD"}[m.level]
        out = [f"When {stack} and price is below VWAP, short a bar that rallies into {lvl} and closes back under it"]
        if m.exit != "none":
            out.append(f"exit on {exits[m.exit]}")
    elif m.family == "band_break":
        out = [f"Short a close under VWAP - {m.k:g} SD", "exit on a close back above VWAP"]
    elif m.family == "orb_vwap":
        out = [f"Short a close under the first {m.k:g}-minute range low while below VWAP"]
    elif m.family == "swing":
        trig = (f"{ma} {f} crosses under {ma} {mi}" if m.trig == "cross" else f"{ma} {f} < {mi} < {sl} forms")
        out = [f"Short when {trig}" + (" while below VWAP" if m.short_vwap else "")]
        if m.side == "both":
            ltrig = (f"{ma} {f} crosses over {ma} {mi}" if m.trig == "cross" else f"{ma} {f} > {mi} > {sl} forms")
            out.append(f"long when {ltrig}" + (" while above VWAP" if m.long_vwap else " (VWAP not required)"))
        out.append(f"close each trade on the opposite {ma} {f}/{mi} cross (and reverse if the other side qualifies)")
    elif m.family in ("level_break", "level_retest"):
        names = lambda cols: ", ".join(LEVEL_NAMES[x].replace("the ", "", 1) for x in cols)
        if m.family == "level_break":
            out = [f"Short a close under a support level ({names(level_group(m.level, -1))}) while below VWAP"]
        else:
            out = [f"Short a bar whose high comes back to within {m.k:g} pts of a level it had left by {RETEST_AWAY:g}+ pts "
                   f"({names(level_group(m.level, -1, retest=True))}) and closes back under it, while below VWAP"]
        if m.exit != "none":
            out.append(f"exit on {exits[m.exit]}")
    else:
        out = [m.family]
    out += [x for x in (tp, stop) if x]
    if m.greek != "none":
        out.append(f"enter only when {greek_words(m.greek)}")
    if m.gexit != "none":
        out.append(f"also exit when net {m.gexit} turns against the trade over 5 min (possible reversal)")
    out += charm_words(m)
    if m.lsize != "none":
        out.append(f"trade {CHARM_MULT} contracts when {greek_words(m.lsize)}")
    if m.htf != "none":
        out.append(htf_words(m.htf, m.htf_exit))
    if m.dexit != "none":
        out.append("dynamic exit: " + dexit_words(m.dexit))
    out.append(f"{m.tf}-min bars; {side}; flat by 16:00")
    return "; ".join(out)


def summarize(trades: list[dict]) -> dict:
    if not trades:
        return dict(trades=0, wins=0, win_rate=np.nan, net_pts=0.0, net_usd=0.0, gross_usd=0.0, avg_usd=np.nan,
                     best_usd=np.nan, worst_usd=np.nan, max_dd_usd=0.0, profit_factor=np.nan, first_entry="", last_exit="")
    u = np.array([x["usd"] for x in trades])
    eq = np.cumsum(u)
    dd = float((eq - np.maximum.accumulate(np.r_[0.0, eq])[1:]).min())
    wins = int((u > 0).sum())
    gain, loss = u[u > 0].sum(), -u[u < 0].sum()
    return dict(trades=len(u), wins=wins, win_rate=round(wins / len(u), 3), net_pts=round(sum(x["pts"] for x in trades), 2),
                net_usd=round(float(u.sum()), 2), gross_usd=round(sum(x["pts"] for x in trades) * POINT, 2),
                avg_usd=round(float(u.mean()), 2), best_usd=round(float(u.max()), 2), worst_usd=round(float(u.min()), 2),
                max_dd_usd=round(min(dd, 0.0), 2), profit_factor=round(gain / loss, 2) if loss > 0 else np.inf,
                first_entry=f"{trades[0]['entry_t']:%H:%M}", last_exit=f"{trades[-1]['exit_t']:%H:%M}")


# ---------------------------------------------------------------- sweep

GREEK_FILTERS = tuple(f"{g}:{c}" for g in GREEK_KEYS for c in ("neg", "pos", "with", "against")) + (
    "gamma:neg&vega:neg", "gamma:neg&vega:with", "gamma:with&vega:with", "gamma:with&delta:with",
    "vega:with&delta:with", "gamma:with&vanna:with", "gamma:neg&delta:with", "gamma:with&vega:with&delta:with",
    "cell:amplify")
GREEK_EXITS = ("none", "gamma", "vega", "delta", "vanna")
OVERLAY_TOP = 150          # base settings (distinct trade lists) that get the greek filters and exits
CHARM_SIZES = ("none", "z1:1", "z5:1", "z15:1", "z15:1.5")
CHARM_EXITS = ("none", "z15:1:be", "z15:1.5:be")    # charm exits (exit / exit-if-in-profit) cut the 12-14/12-15
                                                     # trend shorts (median -$4.5k to -$7.7k): only the breakeven stop
                                                     # stays in the sweep; the engine still accepts the others


def grid(greek_filters=("none",)) -> list[Model]:
    """Every base model setting of the sweep (greek filters are layered on the best of them in sweep())."""
    out: list[Model] = []
    for tf, ma, lens in itertools.product((1, 5), ("ema", "wma"), MA_SETS):
        for trig, sv, lv, side, stop in itertools.product(("cross", "stack"), (True, False), (True, False), ("short", "both"),
                                                         ("none", "pts:10", "pts:15")):
            if side == "short" and lv:
                continue
            for gk in greek_filters:
                out.append(Model("swing", tf=tf, ma=ma, lens=lens, side=side, trig=trig, short_vwap=sv, long_vwap=lv,
                                 exit="fast_mid", stop=stop, greek=gk))
    base = itertools.product((1, 5), ("ema", "wma"), MA_SETS, ("short", "both"), greek_filters)
    for tf, ma, lens, side, gk in base:
        kw = dict(tf=tf, ma=ma, lens=lens, side=side, greek=gk)
        for ex, stop, re in itertools.product(("bull_stack", "fast_mid", "vwap", "slow"), ("none", "pts:6", "pts:10", "pts:15"), (True, False)):
            out.append(Model("stack_vwap", exit=ex, stop=stop, reentry=re, **kw))
        for tp, stop, re, ex in itertools.product((None, 1.5, 2.0, 2.5, 3.0), ("none", "vwap", "pts:10"), (True, False), ("bull_stack", "fast_mid")):
            out.append(Model("regime_cross", exit=ex, tp_sd=tp, stop=stop, reentry=re, **kw))
        for lvl, tp, stop in itertools.product(("fast", "mid", "sd1"), (None, 2.0, 3.0), ("pts:6", "pts:10", "vwap")):
            out.append(Model("pullback", level=lvl, exit="fast_mid" if tp is None else "none", tp_sd=tp, stop=stop, **kw))
        if lens == MA_SETS[0]:              # these two do not use the MAs: run them once per timeframe / side / filter
            for k, tp, stop in itertools.product((1.0, 1.5, 2.0), (2.0, 2.5, 3.0, None), ("none", "pts:10")):
                out.append(Model("band_break", k=k, exit="vwap", tp_sd=tp, stop=stop, **kw))
            for k, tp, stop in itertools.product((15, 30), (2.0, 3.0, None), ("or_high", "or_mid", "pts:10")):
                if k % tf == 0:
                    out.append(Model("orb_vwap", k=k, exit="none", tp_sd=tp, stop=stop, **kw))
    return out


def benchmarks(bars1: pd.DataFrame, day: str, costs: Costs = Costs()) -> list[dict]:
    """Reference rows: short the 09:30 open and cover at 16:00, and the perfect-hindsight drop (highest high before the
    lowest low), so the models can be read as a share of what the day offered."""
    t0 = pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=9, minutes=30)
    b = bars1[(bars1.index > t0) & (bars1.index <= t0 + pd.Timedelta(hours=6, minutes=30))]
    if b.empty:
        return []
    o, c = b.open.iloc[0], b.close.iloc[-1]
    i_lo = b.low.idxmin()
    pre = b[b.index <= i_lo]
    hi = pre.high.max()
    lo = b.low.min()
    rt = 2 * costs.commission + 2 * costs.slip_pts * POINT
    n = costs.contracts
    return [dict(model_id="BENCH-open-close", family="benchmark", params="short 09:30 open, cover 16:00 close",
                 trades=1, net_pts=round(o - c, 2), net_usd=round(((o - c) * POINT - rt) * n, 2)),
            dict(model_id="BENCH-hindsight", family="benchmark",
                 params=f"hindsight: short the high before the low ({pre.high.idxmax():%H:%M}), cover the low ({i_lo:%H:%M}); not tradable",
                 trades=1, net_pts=round(hi - lo, 2), net_usd=round((hi - lo) * POINT * n, 2))]


def hindsight(bars1: pd.DataFrame, day: str, costs: Costs = Costs(), kmax: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The most a trader could have made with perfect hindsight using at most k trades (k = 1..kmax), long or short,
    on 1-minute closes, after the same costs per round trip. Not tradable: it is the ceiling the models aim at.
    Returns (one row per k: trades, points, $; the trades of each k)."""
    t0 = pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=9, minutes=30)
    b = bars1[(bars1.index > t0) & (bars1.index <= t0 + pd.Timedelta(hours=6, minutes=30))]
    p = np.r_[b.open.iloc[0], b.close.to_numpy(float)] if len(b) else np.array([])
    t = [b.index[0] - pd.Timedelta(minutes=1)] + list(b.index) if len(b) else []
    n = len(p)
    rt = 2 * costs.slip_pts + 2 * costs.commission / POINT          # points per round trip
    rows, trs = [], []
    for k in range(1, kmax + 1):
        if n < 2:
            break
        neg = -1e18
        # best[j][s]: best points after j completed trades, s = 0 flat, 1 long, 2 short; with back-pointers
        best = np.full((n, k + 1, 3), neg)
        prev = np.zeros((n, k + 1, 3, 2), dtype=int)
        best[0, 0, 0] = 0.0
        best[0, 0, 1] = -p[0]
        best[0, 0, 2] = p[0]
        for i in range(1, n):
            for j in range(k + 1):
                cand = [(best[i - 1, j, 0], (j, 0))]
                if j > 0:
                    cand += [(best[i - 1, j - 1, 1] + p[i] - rt, (j - 1, 1)), (best[i - 1, j - 1, 2] - p[i] - rt, (j - 1, 2))]
                v, src = max(cand, key=lambda x: x[0])
                best[i, j, 0], prev[i, j, 0] = v, src
                for s_, sign in ((1, -1.0), (2, 1.0)):
                    hold, open_ = best[i - 1, j, s_], best[i - 1, j, 0] + sign * p[i]
                    if j < k and open_ > hold:
                        best[i, j, s_], prev[i, j, s_] = open_, (j, 0)
                    else:
                        best[i, j, s_], prev[i, j, s_] = hold, (j, s_)
        j = int(np.argmax(best[n - 1, :, 0]))
        total = best[n - 1, j, 0]
        # walk back
        path, s_, i = [], 0, n - 1
        exit_i = None
        while i > 0:
            pj, ps = prev[i, j, s_]
            if s_ == 0 and ps in (1, 2):
                exit_i, side = i, ps
            if s_ in (1, 2) and ps == 0:
                path.append((i, exit_i, s_))
            j, s_, i = pj, ps, i - 1
        if s_ in (1, 2):
            path.append((0, exit_i, s_))
        path = sorted(path)
        for a, z, sd_ in path:
            pts = (p[z] - p[a]) * (1 if sd_ == 1 else -1)
            trs.append(dict(k=k, side="long" if sd_ == 1 else "short", entry_t=f"{t[a]:%H:%M}", entry=round(p[a], 2),
                            exit_t=f"{t[z]:%H:%M}", exit=round(p[z], 2), pts=round(pts, 2),
                            usd=round((pts - rt) * POINT * costs.contracts, 2)))
        rows.append(dict(k=k, trades=len(path), net_pts=round(total, 2), net_usd=round(total * POINT * costs.contracts, 2)))
    return pd.DataFrame(rows), pd.DataFrame(trs)


def greek_regimes(bars1: pd.DataFrame, day: str, greeks: pd.DataFrame | None) -> pd.DataFrame:
    """How ES moved under each configuration of the greeks on `day` (1-minute bars, minutes with greeks only):
    level signs (e.g. gamma - / vega -) and 5-minute directions of change (e.g. gamma falling / vega falling).
    Per configuration: minutes, separate stretches, ES points per minute while in it, share of minutes ES fell, and
    the mean ES change over the NEXT 15 minutes (does the configuration lead, or only describe the move?).
    The last rows give, per greek, the correlation of its 5-minute change with ES's PAST 5-minute change and with the
    NEXT 15-minute change: a greek that only mirrors price shows a high first number and ~0 for the second."""
    if greeks is None or not len(greeks):
        return pd.DataFrame()
    b = indicators(bars1, day, 1, "ema", (9, 21, 50), greeks)
    b = b[b["gamma"].notna()] if "gamma" in b else b.iloc[0:0]
    if b.empty:
        return pd.DataFrame()
    chg = b.close.diff()
    fwd = b.close.shift(-15) - b.close            # target only, never used by a model
    past = b.close.diff(ROC_MIN)
    have = [g for g in GREEK_KEYS if g in b and b[g].notna().any()]
    sign = {g: np.where(b[g] < 0, "-", np.where(b[g] > 0, "+", "0")) for g in have}
    dirn = {g: np.where(b[f"d_{g}"] < 0, "falling", np.where(b[f"d_{g}"] > 0, "rising", "flat")) for g in have}
    configs = []
    for combo in (("gamma", "vega"), ("gamma", "vanna"), ("gamma", "delta"), ("vega", "delta")):
        if all(c in have for c in combo):
            configs.append(("level signs " + " / ".join(combo), [f"{c} {''}" for c in combo],
                            pd.Series([" / ".join(f"{c} {sign[c][i]}" for c in combo) for i in range(len(b))], index=b.index)))
    for combo in (("gamma",), ("vega",), ("delta",), ("gamma", "vega"), ("gamma", "delta"), ("gamma", "vega", "delta")):
        if all(c in have for c in combo):
            configs.append(("5-min change " + " / ".join(combo), None,
                            pd.Series([" / ".join(f"{c} {dirn[c][i]}" for c in combo) for i in range(len(b))], index=b.index)))
    rows = []
    for kind, _, lab in configs:
        for name, idx in lab.groupby(lab).groups.items():
            m = lab == name
            stretches = int((m & ~m.shift(1, fill_value=False)).sum())
            rows.append(dict(config=kind, regime=name, minutes=int(m.sum()), stretches=stretches,
                             es_pts_per_min=round(float(chg[m].mean()), 3), es_pts_total=round(float(chg[m].sum()), 2),
                             share_minutes_es_fell=round(float((chg[m] < 0).mean()), 3),
                             next_15min_es_mean=round(float(fwd[m].mean()), 2), n_next_15min=int(fwd[m].notna().sum())))
    for g in have:
        dg = b[f"d_{g}"]
        rows.append(dict(config="lead / lag", regime=f"{g}: 5-min change vs ES", minutes=int(dg.notna().sum()),
                         corr_with_es_past_5min=_spearman(dg, past), corr_with_es_next_15min=_spearman(dg, fwd)))
    return pd.DataFrame(rows)


def _spearman(a: pd.Series, b: pd.Series) -> float:
    x = pd.concat([a, b], axis=1).dropna()
    if len(x) < 10:
        return float("nan")
    return round(float(x.iloc[:, 0].rank().corr(x.iloc[:, 1].rank())), 3)


def overlay(models: list[Model], greeks_cols: set) -> list[Model]:
    """The greek filters and greek exits applied to each given base setting (filters on greeks not recorded skipped)."""
    out = []
    for m in models:
        for gf in ("none",) + GREEK_FILTERS:
            need = {t.split(":")[0] for t in gf.split("&")} - {"none", "cell"} if gf != "none" else set()
            if need - greeks_cols or (gf.startswith("cell") and "cell_kind" not in greeks_cols):
                continue
            for gx in GREEK_EXITS:
                if (gf, gx) == ("none", "none") or (gx != "none" and gx not in greeks_cols):
                    continue
                out.append(Model(**{**asdict(m), "greek": gf, "gexit": gx, "extra": {}}))
    return out


def charm_overlay(models: list[Model]) -> list[Model]:
    """Each charm sizing and charm exit setting (and each pair) on each given setting."""
    out = []
    for m in models:
        for cs, cx in itertools.product(CHARM_SIZES, CHARM_EXITS):
            if (cs, cx) != ("none", "none"):
                out.append(Model(**{**asdict(m), "csize": cs, "cexit": cx, "extra": {}}))
    return out


HTF_FILTERS = ("1h", "2h", "4h", "2h&1h", "4h&1h", "4h&2h", "4h&2h&1h")
HTF_FILTERS = HTF_FILTERS + tuple(f"live:{x}" for x in HTF_FILTERS)


def htf_overlay(models: list[Model]) -> list[Model]:
    """Each higher-timeframe candle filter (closed and live; with and without the flip exit) on each given setting."""
    out = []
    for m in models:
        for f in HTF_FILTERS:
            for fx in (False, True):
                out.append(Model(**{**asdict(m), "htf": f, "htf_exit": fx, "extra": {}}))
    return out


def spec_of(m: Model) -> str:
    """The model's settings as JSON (models.csv column `spec`), so a setting can be re-run on another day."""
    d = {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(m).items() if k != "extra"}
    return json.dumps(d, sort_keys=True)


def from_spec(spec: str) -> Model:
    d = json.loads(spec)
    d["lens"] = tuple(d["lens"])
    known = set(Model.__dataclass_fields__)
    return Model(**{k: v for k, v in d.items() if k in known})


def sweep(bars1: pd.DataFrame, day: str, greeks: pd.DataFrame | None = None, models: list[Model] | None = None,
          costs: Costs = Costs(), ids: list[str] | None = None, htf: bool = False, greek_filters: bool = True,
          charm: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every model on `day`. Returns (results: one row per model, ranked by net $; trades: one row per trade).
    With the default grid, stage 2 layers on the best base settings: the greek entry filters and greek exits
    (greek_filters=False leaves them out), the charm sizing and charm exits (charm=False leaves them out) and, with
    htf=True, the higher-timeframe candle filters."""
    has_g = greeks is not None and len(greeks)
    default = models is None
    models = grid() if default else models
    cache: dict = {}
    rows, all_trades = [], []
    sigs: dict = {}

    def one(j, m):
        mid = ids[j] if ids is not None and j < len(ids) else f"M{j + 1:05d}"
        key = (m.tf, m.ma, m.lens)
        if key not in cache:
            cache[key] = indicators(bars1, day, m.tf, m.ma, m.lens, greeks if has_g else None)
        b = cache[key]
        tr = run(b, m, costs)
        rows.append(dict(model_id=mid, family=m.family, timeframe=f"{m.tf}m", ma_type=m.ma, ma_lengths="/".join(map(str, m.lens)),
                         side=m.side, exit_rule=m.exit, take_profit=f"{m.tp_sd:g}sd" if m.tp_sd is not None else "",
                         stop=m.stop, reentry=m.reentry if m.family in ("stack_vwap", "regime_cross") else "",
                         level=m.level if m.family == "pullback" else "",
                         entry_band=f"{m.k:g}sd" if m.family == "band_break" else (f"{m.k:g}min" if m.family == "orb_vwap" else ""),
                         greek_filter=m.greek, greek_exit=m.gexit, charm_size=m.csize, charm_exit=m.cexit,
                         htf_filter=m.htf + (" +flip exit" if m.htf_exit else "") if m.htf != "none" else "none",
                         params=m.params(), description=describe(m),
                         base_params=Model(**{**asdict(m), "greek": "none", "gexit": "none", "htf": "none",
                                              "htf_exit": False, "csize": "none", "cexit": "none",
                                              "extra": {}}).params(),
                         spec=spec_of(m),
                         **summarize(tr)))
        for x in tr:
            all_trades.append(dict(model_id=mid, **x))
        sigs[mid] = (tuple((x["side"], x["entry_t"], x["exit_t"]) for x in tr), m)

    for j, m in enumerate(models):
        one(j, m)
    if default:
        # stage 2: the greek filters and exits, and the higher-timeframe candle filters, on the best base settings
        # (one per distinct list of trades)
        ranked = sorted(rows, key=lambda r: -r["net_usd"])
        seen, base = set(), []
        for r in ranked:
            sig, m = sigs[r["model_id"]]
            if sig and sig not in seen:
                seen.add(sig)
                base.append(m)
            if len(base) >= OVERLAY_TOP:
                break
        extra = htf_overlay(base) if htf else []      # 1h/2h/4h candle filters: off by default (ari, 2026-12-15)
        if has_g:
            cols = {c for c in greeks.columns if greeks[c].notna().any()}
            if greek_filters:
                extra = overlay(base, cols) + extra
            if charm and charm_z(greeks):
                extra = extra + charm_overlay(base)
        for j, m in enumerate(extra, start=len(models)):
            one(j, m)
    res = pd.DataFrame(rows)
    res = res.sort_values(["net_usd", "max_dd_usd"], ascending=[False, False], kind="stable").reset_index(drop=True)
    res.insert(0, "rank", np.arange(1, len(res) + 1))
    res["day"] = day
    res["sample"] = "IN-SAMPLE, 1 day: descriptive only, not a validated edge"
    res["costs"] = costs.label
    trades = pd.DataFrame(all_trades)
    if len(trades):
        for c in ("entry_t", "exit_t"):
            trades[c] = pd.to_datetime(trades[c]).dt.strftime("%Y-%m-%d %H:%M")
    return res, trades


def robustness(res: pd.DataFrame) -> pd.DataFrame:
    """Per family and timeframe: how many settings, the share profitable after costs, median and best net $. A family
    whose median setting loses is not a model: its best row is luck of the parameters."""
    r = res[res.family != "benchmark"]
    g = r.groupby(["family", "timeframe"])
    out = pd.DataFrame({"settings": g.size(), "profitable_share": g.net_usd.apply(lambda x: round((x > 0).mean(), 3)),
                        "median_net_usd": g.net_usd.median().round(2), "best_net_usd": g.net_usd.max().round(2),
                        "worst_net_usd": g.net_usd.min().round(2), "median_trades": g.trades.median()})
    return out.reset_index().sort_values("median_net_usd", ascending=False, ignore_index=True)


def synthetic_day(day: str = "2026-12-14", seed: int = 7) -> pd.DataFrame:
    """SYNTHETIC 1-minute ES bars (prior day 18:00 to `day` 16:00) with a drift down after 11:00, for tests and --demo."""
    rng = np.random.default_rng(seed)
    t = pd.date_range(pd.Timestamp(day, tz=NY) - pd.Timedelta(hours=6), pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=16),
                      freq="1min", inclusive="right")
    hm = t.hour * 60 + t.minute
    drift = np.where((t.day == pd.Timestamp(day).day) & (hm > 11 * 60) & (hm < 13 * 60), -0.12, 0.0)
    r = drift + rng.normal(0, 0.5, len(t))
    c = 7180 + np.cumsum(r)
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + rng.uniform(0, 0.75, len(t))
    lo = np.minimum(o, c) - rng.uniform(0, 0.75, len(t))
    v = rng.integers(200, 2000, len(t)).astype(float) * np.where((hm >= 9 * 60 + 30) & (hm < 16 * 60), 5, 1)
    b = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": v}, index=t)
    b.index.name = "t_ny"
    return b


def synthetic_greeks(bars1: pd.DataFrame, day: str = "2026-12-14", start: str = "10:43", seed: int = 3) -> pd.DataFrame:
    """SYNTHETIC per-minute greeks for tests and --demo (gamma negative and tracking price, vega/delta noisy)."""
    rng = np.random.default_rng(seed)
    b = bars1[(bars1.index > pd.Timestamp(f"{day} {start}", tz=NY)) & (bars1.index <= pd.Timestamp(f"{day} 16:00", tz=NY))]
    px = b.close - b.close.iloc[0]
    g = pd.DataFrame({"gamma": -50e9 + 1e9 * px + rng.normal(0, 3e8, len(b)),
                      "vanna": 2e9 + rng.normal(0, 2e8, len(b)).cumsum() * 0.1,
                      "vega": -1e8 + 5e6 * px + rng.normal(0, 2e7, len(b)),
                      "delta": 1e10 + 4e8 * px + rng.normal(0, 1e9, len(b)),
                      "charm": rng.normal(0, 1e8, len(b))}, index=b.index)
    g["cell_kind"] = np.where(px.diff(15) < 0, "amplify", "damp")
    return g
