"""Implied-volatility expected ranges and a fade-the-edge mean-reversion test.

Thesis (ari, 2026-12-23): an index like VIX1D says how far the S&P should move in a day. Mark the open +/- k times that
implied move; when price reaches an edge, fade it and expect a return toward the open.

Data (all free):
  * Cboe daily index history CSVs (VIX1D, VIX9D, VIX, VIX3M): https://cdn.cboe.com/api/global/us_indices/daily_prices/
  * Dukascopy 1-minute S&P 500 CFD candles (USA500IDXUSD), one LZMA file per UTC day. A proxy for ES: same index,
    near-24h, no volume, a slowly moving offset to ES (the futures basis). Fine for range touches.

Causality: the band for day D uses only numbers known before the trade (the IV value chosen and the 09:30 anchor);
a touch is seen on bar t and filled at the open of bar t+1; stop and target are checked bar by bar after the fill,
the stop first when one bar touches both (pessimistic).
"""
from __future__ import annotations

import io
import lzma
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

NY = "America/New_York"
CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{name}_History.csv"
DUKA_URL = "https://datafeed.dukascopy.com/datafeed/{inst}/{y:04d}/{m0:02d}/{d:02d}/BID_candles_min_1.bi5"
DUKA_SCALE = {"USA500IDXUSD": 1000.0, "USATECHIDXUSD": 1000.0}
UA = {"User-Agent": "Mozilla/5.0 (research script)"}


# ----------------------------------------------------------------------------------------------------------- data
def fetch_cboe(name: str, session=None) -> pd.DataFrame:
    """Daily OHLC of a Cboe index (VIX1D, VIX9D, VIX, VIX3M ...), indexed by date."""
    import requests

    s = session or requests.Session()
    r = s.get(CBOE_URL.format(name=name), headers=UA, timeout=60, allow_redirects=True)
    r.raise_for_status()
    return parse_cboe(r.text)


def parse_cboe(text: str) -> pd.DataFrame:
    d = pd.read_csv(io.StringIO(text))
    d.columns = [c.strip().lower() for c in d.columns]
    d["date"] = pd.to_datetime(d["date"], format="%m/%d/%Y")
    return d.set_index("date")[["open", "high", "low", "close"]].astype(float).sort_index()


def decode_bi5(raw: bytes, day: pd.Timestamp, scale: float) -> pd.DataFrame:
    """Dukascopy candle file -> 1-minute OHLC indexed by bar-open time (UTC). Records are 24 bytes big-endian:
    seconds from 00:00 UTC, open, close, low, high (ints / scale), volume (float)."""
    if not raw:
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    b = lzma.decompress(raw)
    a = np.array([struct.unpack(">5if", b[i:i + 24]) for i in range(0, len(b) - len(b) % 24, 24)])
    t = pd.Timestamp(day).tz_localize("UTC") + pd.to_timedelta(a[:, 0], unit="s")
    df = pd.DataFrame({"open": a[:, 1], "high": a[:, 4], "low": a[:, 3], "close": a[:, 2], "vol": a[:, 5]}, index=t)
    df[["open", "high", "low", "close"]] /= scale
    # Dukascopy pads closed hours with flat zero-volume candles; drop them
    flat = (df.vol <= 0) & (df.high == df.low)
    return df.loc[~flat, ["open", "high", "low", "close"]]


def fetch_dukascopy_day(day: pd.Timestamp, inst: str = "USA500IDXUSD", session=None, tries: int = 10) -> pd.DataFrame:
    import requests

    url = DUKA_URL.format(inst=inst, y=day.year, m0=day.month - 1, d=day.day)  # month is 0-based in the path
    status = None
    for i in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=45)  # fresh connection each time: kept-alive ones stall
        except requests.RequestException:
            time.sleep(3 * (i + 1))
            continue
        status = r.status_code
        if status == 200:
            return decode_bi5(r.content, day, DUKA_SCALE.get(inst, 1000.0))
        if status == 404:
            return decode_bi5(b"", day, 1.0)
        time.sleep(3 * (i + 1))  # 429: Dukascopy throttles bursts
    raise RuntimeError(f"{url}: failed after {tries} tries (last status {status})")


def fetch_dukascopy(start: str, end: str, cache_dir: Path, inst: str = "USA500IDXUSD", workers: int = 4,
                    log=print, offline: bool = False) -> pd.DataFrame:
    """Weekday 1-min bars from start to end (inclusive), one cached parquet per UTC day; returns NY-time bars.
    Responses can take 15+ s each, so a few days download in parallel; reruns only fetch missing days."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cache_dir.mkdir(parents=True, exist_ok=True)
    days = list(pd.bdate_range(start, end))
    path = {d: cache_dir / f"{inst}_{d:%Y-%m-%d}.parquet" for d in days}
    todo = [] if offline else [d for d in days if not path[d].exists()]   # offline = cached days only

    def one(day):
        try:
            df = fetch_dukascopy_day(day, inst)
        except RuntimeError as e:  # keep going; a rerun fetches only what is missing
            log(f"  skipped {day:%Y-%m-%d}: {e}")
            return day, -1
        df.to_parquet(path[day])
        return day, len(df)

    if todo:
        log(f"  dukascopy {inst}: {len(todo)} of {len(days)} days to download")
        with ThreadPoolExecutor(workers) as ex:
            for n, fut in enumerate(as_completed([ex.submit(one, d) for d in todo]), 1):
                day, rows = fut.result()
                if n % 20 == 0 or n == len(todo):
                    log(f"  {n}/{len(todo)} done (last {day:%Y-%m-%d}, {rows} bars)")
    missing = [d for d in days if not path[d].exists()]
    if missing:
        log(f"  WARNING {len(missing)} days still missing (rerun to retry): {[f'{d:%Y-%m-%d}' for d in missing]}")
    parts = [pd.read_parquet(path[d]) for d in days if path[d].exists()]
    out = pd.concat([p for p in parts if len(p)]).sort_index()
    out = out[~out.index.duplicated()]
    out.index = out.index.tz_convert(NY)
    return out


# ------------------------------------------------------------------------------------------------------- the band
def rth_days(bars: pd.DataFrame, start: str = "09:30", end: str = "16:00") -> dict[pd.Timestamp, pd.DataFrame]:
    """Regular-session bars per NY date (bar-open time in [start, end))."""
    b = bars.between_time(start, end, inclusive="left")
    return {pd.Timestamp(d): g for d, g in b.groupby(b.index.date) if len(g) >= 300}


def iv_for_day(iv: pd.DataFrame, day: pd.Timestamp, when: str) -> float:
    """IV level used for `day`. 'prev_close' = the prior session's close (known overnight); 'open' = today's first
    print (VIX1D's first value comes at ~09:31, so trades using it only start after the warm-up)."""
    if when == "open":
        return float(iv["open"].get(day, np.nan))
    prior = iv.index[iv.index < day]
    return float(iv.loc[prior[-1], "close"]) if len(prior) else np.nan


def daily_sigma(anchor: float, iv_pct: float, days: float = 1.0) -> float:
    """1-standard-deviation move in points: anchor x IV% x sqrt(days/252) (the rule of 16 for one day)."""
    return anchor * iv_pct / 100.0 * np.sqrt(days / 252.0)


def _arrays(g: pd.DataFrame):
    """Index, HH:MM strings and OHLC arrays of a session, computed once per frame (grids call rules many times)."""
    a = g.attrs.get("_arr")
    if a is None:
        a = (g.index, np.asarray(g.index.strftime("%H:%M")),
             *(g[x].to_numpy() for x in ("open", "high", "low", "close")))
        g.attrs["_arr"] = a
    return a


# ------------------------------------------------------------------------------------------------- the fade test
@dataclass(frozen=True)
class Params:
    k: float = 1.0            # band = anchor +/- k * sigma
    stop: float = 0.5         # stop distance beyond the entry, in sigma
    target: str = "open"      # "open" = back to the anchor, "half" = halfway back, "1to1" = stop distance
    first_entry: str = "09:45"
    last_entry: str = "15:00"
    flat: str = "15:55"
    cost_pts: float = 0.5     # round trip, ES points (commission + 1 tick slippage each side, rounded up)


@dataclass
class Trade:
    day: pd.Timestamp
    side: int
    t_in: pd.Timestamp
    px_in: float
    t_out: pd.Timestamp
    px_out: float
    why: str
    sigma: float
    pts: float = field(init=False)

    def __post_init__(self):
        self.pts = self.side * (self.px_out - self.px_in)


def fade_day(g: pd.DataFrame, sigma: float, p: Params, day: pd.Timestamp) -> list[Trade]:
    """At most one short at the upper edge and one long at the lower edge per day, each on its first touch."""
    anchor = float(g["open"].iloc[0])
    up, dn = anchor + p.k * sigma, anchor - p.k * sigma
    t, tod, o, h, l, c = _arrays(g)
    trades: list[Trade] = []
    for side, edge in ((-1, up), (1, dn)):
        hit = np.where((h >= edge) if side < 0 else (l <= edge))[0]
        hit = [i for i in hit if p.first_entry <= tod[i] < p.last_entry and i + 1 < len(g)]
        if not hit:
            continue
        i = hit[0] + 1                                   # fill at the next bar's open
        px = o[i]
        stop = px - side * p.stop * sigma
        dist = abs(px - anchor)
        tgt_off = {"open": dist, "half": dist / 2, "1to1": p.stop * sigma}[p.target]
        tgt = px + side * tgt_off
        out = _walk(t, tod, o, h, l, c, i, side, stop, tgt if tgt_off > 0 else None, p.flat)
        trades.append(Trade(day, side, t[i], px, out[0], out[1], out[2], sigma))
    return trades


def run(days: dict[pd.Timestamp, pd.DataFrame], iv: pd.DataFrame, when: str, p, rule=None) -> pd.DataFrame:
    """Run one rule over many sessions. `rule(g, sigma, p, day)` -> trades; default = the fade."""
    rule = rule or fade_day
    rows = []
    for day, g in days.items():
        v = iv_for_day(iv, day, when)
        if not np.isfinite(v):
            continue
        sig = daily_sigma(float(g["open"].iloc[0]), v)
        rows += [vars(x) for x in rule(g, sig, p, day)]
    tr = pd.DataFrame(rows)
    if len(tr):
        tr["net"] = tr.pts - p.cost_pts
        tr["r"] = tr.net / (p.stop * tr.sigma)          # result in units of risk
    return tr


def summary(tr: pd.DataFrame) -> dict:
    if tr is None or not len(tr):
        return {"trades": 0}
    eq = tr.net.cumsum()
    return {
        "trades": len(tr),
        "win%": round(100 * (tr.net > 0).mean(), 1),
        "net_pts": round(tr.net.sum(), 1),
        "avg_pts": round(tr.net.mean(), 2),
        "avg_R": round(tr.r.mean(), 3),
        "pf": round(tr.net[tr.net > 0].sum() / max(1e-9, -tr.net[tr.net < 0].sum()), 2),
        "max_dd_pts": round((eq - eq.cummax()).min(), 1),
        "stop%": round(100 * (tr.why == "stop").mean(), 1),
    }


def calibration(days: dict[pd.Timestamp, pd.DataFrame], iv: pd.DataFrame, when: str,
                ks=(0.5, 0.75, 1.0, 1.25, 1.5)) -> pd.DataFrame:
    """How the cash session compares with the implied move: range / sigma, and for each k the share of days that
    touch an edge and, of those, how often price came back to the open later the same session vs closed beyond."""
    out = []
    for day, g in days.items():
        v = iv_for_day(iv, day, when)
        if not np.isfinite(v):
            continue
        a = float(g["open"].iloc[0])
        s = daily_sigma(a, v)
        row = {"day": day, "iv": v, "sigma": s, "range_sig": (g.high.max() - g.low.min()) / s,
               "close_sig": (g.close.iloc[-1] - a) / s}
        for k in ks:
            for side, name in ((1, "up"), (-1, "dn")):
                edge = a + side * k * s
                hit = np.where((g.high >= edge) if side > 0 else (g.low <= edge))[0]
                touched = len(hit) > 0
                back = touched and bool(((g.low.iloc[hit[0]:] <= a) if side > 0 else (g.high.iloc[hit[0]:] >= a)).any())
                beyond = touched and bool((g.close.iloc[-1] - edge) * side > 0)
                row[f"t{name}{k}"], row[f"b{name}{k}"], row[f"x{name}{k}"] = touched, back, beyond
        out.append(row)
    return pd.DataFrame(out).set_index("day")


# ------------------------------------------------------------------------------------- breakout and band-as-target
def _walk(t, tod, o, h, l, c, i: int, side: int, stop: float, tgt: float | None, flat: str):
    """Exit of a position opened at bar i's open: stop first, then target (None = no target), flat at `flat`."""
    for j in range(i, len(t)):
        if tod[j] >= flat:
            return t[j], o[j], "time"
        if (l[j] <= stop) if side > 0 else (h[j] >= stop):
            return t[j], (min(stop, o[j]) if side > 0 else max(stop, o[j])), "stop"   # a gap through fills worse
        if tgt is not None and ((h[j] >= tgt) if side > 0 else (l[j] <= tgt)):
            return t[j], tgt, "target"
    return t[-1], c[-1], "time"


@dataclass(frozen=True)
class BreakoutParams:
    """Trade WITH the first close beyond open +/- k sigma (one long and one short per day at most, first wins
    if `one_per_day`). Stop `stop` sigma back from the fill; target `ext` sigma beyond the fill (0 = hold to flat)."""
    k: float = 1.0
    stop: float = 0.5
    ext: float = 0.0
    confirm: str = "close"     # "close" = a bar must close beyond the edge; "touch" = high/low reaching it is enough
    one_per_day: bool = True
    first_entry: str = "09:35"
    last_entry: str = "15:00"
    flat: str = "15:55"
    cost_pts: float = 0.5


def breakout_day(g: pd.DataFrame, sigma: float, p: BreakoutParams, day: pd.Timestamp) -> list[Trade]:
    anchor = float(g["open"].iloc[0])
    t, tod, o, h, l, c = _arrays(g)
    cands = []
    for side in (1, -1):
        edge = anchor + side * p.k * sigma
        if p.confirm == "close":
            m = (c > edge) if side > 0 else (c < edge)
        else:
            m = (h >= edge) if side > 0 else (l <= edge)
        hit = [i for i in np.where(m)[0] if p.first_entry <= tod[i] < p.last_entry and i + 1 < len(g)]
        if hit:
            cands.append((hit[0], side))
    cands.sort()
    if p.one_per_day:
        cands = cands[:1]
    out = []
    for i0, side in cands:
        i = i0 + 1
        px = o[i]
        stop = px - side * p.stop * sigma
        tgt = px + side * p.ext * sigma if p.ext > 0 else None
        x = _walk(t, tod, o, h, l, c, i, side, stop, tgt, p.flat)
        out.append(Trade(day, side, t[i], px, x[0], x[1], x[2], sigma))
    return out


@dataclass(frozen=True)
class TargetParams:
    """Band as the TARGET: at `entry` (e.g. 10:00) go with the move so far if |price - open| >= m sigma,
    target the band edge open +/- k sigma on that side, stop `stop` sigma from the fill. Skip if the edge is
    already reached or less than `min_room` sigma away."""
    entry: str = "10:00"
    m: float = 0.25
    k: float = 1.0
    stop: float = 0.5
    min_room: float = 0.25
    flat: str = "15:55"
    cost_pts: float = 0.5


def target_day(g: pd.DataFrame, sigma: float, p: TargetParams, day: pd.Timestamp) -> list[Trade]:
    anchor = float(g["open"].iloc[0])
    t, tod, o, h, l, c = _arrays(g)
    idx = np.where(tod >= p.entry)[0]
    if not len(idx) or idx[0] == 0:
        return []
    i = int(idx[0])                                     # decide on the previous bar's close, fill at this open
    move = (c[i - 1] - anchor) / sigma
    if abs(move) < p.m or move == 0:
        return []
    side = 1 if move > 0 else -1
    px = o[i]
    tgt = anchor + side * p.k * sigma
    if side * (tgt - px) < p.min_room * sigma:
        return []
    stop = px - side * p.stop * sigma
    x = _walk(t, tod, o, h, l, c, i, side, stop, tgt, p.flat)
    return [Trade(day, side, t[i], px, x[0], x[1], x[2], sigma)]
