"""Price levels for the ES algo models, known at each minute's end (past data only).

Session levels (from the 1-minute ES bars, fixed before 09:30 New York):
  pdh / pdl       prior cash session (09:30-16:00) high / low (left out after a contract roll: ROLL_GAP)
  asia_h / asia_l Asia session 20:00-00:00 New York (quant.sessions)
  lon_h / lon_l   London session 02:00-05:00 New York
  onh / onl       overnight 18:00-09:30 New York
  orh / orl       opening range: the first 15 minutes of the cash session (known from 09:45)

Dealer levels (the live map's `snap` stream, translated onto the future the way the map draws them):
  flip            0DTE gamma flip           (fut_flip)
  cwall / pwall   call wall / put wall      (fut_callWall / fut_putWall)
  flip_all        all-expiries gamma flip   (gv_gamma_flip_all_expiries_level)
  vflip_all       all-expiries vanna flip   (gv_vanna_flip_all_expiries_level)

frame(...) returns one row per minute END with every level as a column; algo_models.indicators copies the columns
onto the bars when the frame is joined to the greeks (with_levels). Bars are indexed by bar END (algo_models.load_bars),
so a session that ends at 00:00 includes the bar that ends at 00:00.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

NY = "America/New_York"
SESSION_LEVELS = ("pdh", "pdl", "asia_h", "asia_l", "lon_h", "lon_l", "onh", "onl")
OR_LEVELS = ("orh", "orl")
DEALER_LEVELS = ("flip", "cwall", "pwall", "flip_all", "vflip_all")
ALL_LEVELS = SESSION_LEVELS + OR_LEVELS + DEALER_LEVELS
OR_MIN = 15
ROLL_GAP = 40.0           # pts between the prior cash close and the 18:00 open read as a contract roll
NAMES = {"pdh": "prior-day high", "pdl": "prior-day low", "asia_h": "Asia high", "asia_l": "Asia low",
         "lon_h": "London high", "lon_l": "London low", "onh": "overnight high", "onl": "overnight low",
         "orh": "15-min opening-range high", "orl": "15-min opening-range low", "flip": "0DTE gamma flip",
         "cwall": "call wall", "pwall": "put wall", "flip_all": "all-expiries gamma flip",
         "vflip_all": "all-expiries vanna flip"}


def _window(bars1: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Bars whose END is in (start, end]."""
    return bars1[(bars1.index > start) & (bars1.index <= end)]


def session_levels(bars1: pd.DataFrame, day: str) -> dict:
    """The fixed levels of `day` (NaN where the bars are missing). bars1 is indexed by bar END (New York)."""
    d0 = pd.Timestamp(day, tz=NY)
    out = {k: np.nan for k in SESSION_LEVELS}
    prev = bars1[bars1.index < d0]
    hm = prev.index.hour * 60 + prev.index.minute
    rth = prev[(hm > 9 * 60 + 30) & (hm <= 16 * 60)]
    if len(rth):
        last = rth.index.strftime("%Y-%m-%d").max()
        r = rth[rth.index.strftime("%Y-%m-%d") == last]
        out["pdh"], out["pdl"] = float(r.high.max()), float(r.low.min())
        prev_day = pd.Timestamp(last, tz=NY)
    else:
        prev_day = d0 - pd.Timedelta(days=1)
    # Asia trades the evening of the prior cash session (after a Friday: the Sunday evening)
    eve = prev_day if prev_day.weekday() < 4 else d0 - pd.Timedelta(days=1)
    for tag, a, b in (("asia", eve + pd.Timedelta(hours=20), eve + pd.Timedelta(hours=24)),
                      ("lon", d0 + pd.Timedelta(hours=2), d0 + pd.Timedelta(hours=5))):
        w = _window(bars1, a, b)
        if len(w) >= 60:
            out[f"{tag}_h"], out[f"{tag}_l"] = float(w.high.max()), float(w.low.min())
    w = _window(bars1, prev_day + pd.Timedelta(hours=18), d0 + pd.Timedelta(hours=9, minutes=30))
    if len(w) >= 60:
        out["onh"], out["onl"] = float(w.high.max()), float(w.low.min())
        # a contract roll between the prior session and this one (the /ES file switches Dec -> Mar on 2026-12-13:
        # +78 pts at the 18:00 open) puts the prior-day levels on the old contract: drop them
        if np.isfinite(out["pdh"]) and len(rth):
            gap = abs(float(w.open.iloc[0]) - float(rth.close.iloc[-1]))
            if gap > ROLL_GAP:
                out["pdh"] = out["pdl"] = np.nan
    return out


def dealer_levels(day: str, root: Path, symbol: str = "SPX") -> pd.DataFrame:
    """Per-minute dealer levels on the future (last snapshot received in each minute, labelled by the minute END)."""
    from quant.live import livedata as ld
    s = ld.read("snap", symbol, day, root=Path(root))
    cols = {"fut_flip": "flip", "fut_callWall": "cwall", "fut_putWall": "pwall",
            "gv_gamma_flip_all_expiries_level": "flip_all", "gv_vanna_flip_all_expiries_level": "vflip_all"}
    if s is None or s.empty or "t_snap_ny" not in s:
        return pd.DataFrame(columns=list(cols.values()))
    t = pd.to_datetime(s["t_snap_ny"])
    t = t.dt.tz_convert(NY) if t.dt.tz is not None else t.dt.tz_localize(NY)
    # every one of these is already on the future (the all-expiries flips: the index flip + basis, as the page shows)
    x = pd.DataFrame({v: pd.to_numeric(s[k], errors="coerce") for k, v in cols.items() if k in s})
    x.index = pd.DatetimeIndex(t.dt.ceil("1min"))
    return x.groupby(level=0).last().sort_index()


def frame(bars1: pd.DataFrame, day: str, root: Path | None) -> pd.DataFrame:
    """Every level per minute END from 09:31 to 16:00 of `day`."""
    d0 = pd.Timestamp(day, tz=NY)
    idx = pd.date_range(d0 + pd.Timedelta(hours=9, minutes=31), d0 + pd.Timedelta(hours=16), freq="1min")
    f = pd.DataFrame(index=idx)
    for k, v in session_levels(bars1, day).items():
        f[k] = v
    t0 = d0 + pd.Timedelta(hours=9, minutes=30)
    orb = _window(bars1, t0, t0 + pd.Timedelta(minutes=OR_MIN))
    known = f.index >= t0 + pd.Timedelta(minutes=OR_MIN)
    f["orh"] = np.where(known, orb.high.max() if len(orb) else np.nan, np.nan)
    f["orl"] = np.where(known, orb.low.min() if len(orb) else np.nan, np.nan)
    if root is not None:
        dl = dealer_levels(day, root)
        if len(dl):
            dl = dl.reindex(dl.index.union(idx)).ffill(limit=5).reindex(idx)
            for c in dl:
                f[c] = dl[c]
    for c in DEALER_LEVELS:
        if c not in f:
            f[c] = np.nan
    return f


def with_levels(greeks: pd.DataFrame | None, levels: pd.DataFrame) -> pd.DataFrame:
    """The greeks frame with the level columns joined on (minute END index), for algo_models.indicators."""
    if greeks is None or not len(greeks):
        return levels.copy()
    g = greeks[~greeks.index.duplicated(keep="last")]
    out = g.reindex(g.index.union(levels.index))
    for c in levels:
        out[c] = levels[c].reindex(out.index)
    return out
