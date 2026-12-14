"""Dealer gamma exposure (GEX) from a Schwab option-chain snapshot. Pure calculation: no I/O, no Schwab calls.

Convention (the common "naive GEX", e.g. SqueezeMetrics): dealers are assumed long the calls and short the puts that
customers hold, so call gamma counts +, put gamma counts -. Public data never shows who holds what, so this is an
estimate of the sign, not a measurement.

  GEX of a contract   = sign x gamma x open interest x multiplier x spot^2 x 1%   ($ of underlying dealers must trade
                        per 1% move in the underlying)
  net GEX             sum over contracts; > 0 = "positive gamma" regime (hedging dampens moves), < 0 = "negative"
  gamma flip          the underlying price where net GEX crosses zero, found by re-pricing every contract's gamma
                      (Black-Scholes, its own implied volatility) across spot +/- 10%; the crossing nearest spot
  call wall / put wall  strike with the largest call GEX / the largest (negative) put GEX
Contracts already expired at the snapshot time (today's expiries after 16:00) are left out.
Gamma is computed from each contract's implied volatility (Schwab's 'volatility' field) so the value at spot and the
flip profile are consistent; Schwab's own gamma is kept in the raw rows for reference. Open interest is as of the
previous close (exchanges publish it once a day).

zero_dte() is the same calculation on one expiry only: the nearest one that has not expired (today's until 16:00, the
next session's after that), with the largest open-interest strikes of the calls and of the puts. It needs that expiry's
whole strike range (bots/gex_snapshot.py fetches it without a strike limit), not the +/- 60 strikes of the 30-day chain.
"""
from __future__ import annotations

import math
from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd

from quant.live.calendar import Calendar

YEAR_MIN = 365 * 24 * 60
COLS = ["put_call", "expiry", "dte", "strike", "open_interest", "volume", "iv", "gamma_schwab", "delta", "bid", "ask",
        "mark", "multiplier", "vega_schwab", "theta_schwab", "settlement"]
TEXT = ("put_call", "expiry", "settlement")   # the columns that are not numbers


def contracts(chain: dict) -> pd.DataFrame:
    """Flatten Schwab's callExpDateMap / putExpDateMap into one row per contract."""
    rows = []
    for side, key in (("CALL", "callExpDateMap"), ("PUT", "putExpDateMap")):
        for exp_key, strikes in (chain.get(key) or {}).items():
            for strike, items in strikes.items():
                for o in items:
                    exp = str(o.get("expirationDate") or exp_key.split(":")[0])[:10]
                    rows.append(dict(put_call=side, expiry=exp, dte=int(o.get("daysToExpiration", exp_key.split(":")[-1])),
                                     strike=float(o.get("strikePrice", strike)), open_interest=float(o.get("openInterest") or 0),
                                     volume=float(o.get("totalVolume") or 0), iv=float(o.get("volatility") or np.nan),
                                     gamma_schwab=float(o.get("gamma") or np.nan), delta=float(o.get("delta") or np.nan),
                                     bid=float(o.get("bid") or np.nan), ask=float(o.get("ask") or np.nan),
                                     mark=float(o.get("mark") or np.nan), multiplier=float(o.get("multiplier") or 100),
                                     vega_schwab=_num(o.get("vega")), theta_schwab=_num(o.get("theta")),
                                     settlement=str(o.get("settlementType") or "").upper()))
    t = pd.DataFrame(rows, columns=COLS)
    num = [k for k in COLS if k not in TEXT]
    t[num] = t[num].astype(float)                               # an empty response must not turn columns into objects
    t.loc[(t.iv <= 0) | (t.iv > 500), "iv"] = np.nan          # Schwab marks missing values with -999 / NaN
    t.loc[t.gamma_schwab < 0, "gamma_schwab"] = np.nan
    for k in ("vega_schwab", "theta_schwab"):                 # Schwab's "no value" marker
        t.loc[t[k].abs() >= 999, k] = np.nan
    return t


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def years_left(expiry: pd.Series, asof: datetime) -> np.ndarray:
    """Time to the 16:00 ET expiry in years; same-day contracts keep at least 15 minutes (gamma stays finite)."""
    exp = pd.to_datetime(expiry).dt.date
    mins = np.array([(datetime.combine(e, time(16), asof.tzinfo) - asof).total_seconds() / 60 for e in exp])
    return np.maximum(mins, 15.0) / YEAR_MIN


def bs_gamma(spot: np.ndarray, strike: np.ndarray, iv: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Black-Scholes gamma (zero rate and dividend: gamma barely depends on them over weeks)."""
    sig = iv / 100.0
    sd = sig * np.sqrt(t)
    d1 = (np.log(spot / strike) + 0.5 * sig ** 2 * t) / sd
    return np.exp(-0.5 * d1 ** 2) / math.sqrt(2 * math.pi) / (spot * sd)


def gex_at(c: pd.DataFrame, spot: float, t: np.ndarray) -> np.ndarray:
    sign = np.where(c.put_call.to_numpy() == "CALL", 1.0, -1.0)
    g = bs_gamma(np.full(len(c), spot), c.strike.to_numpy(), c.iv.to_numpy(), t)
    return sign * g * c.open_interest.to_numpy() * c.multiplier.to_numpy() * spot ** 2 * 0.01


def gex_profile(c: pd.DataFrame, grid: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Net GEX of `c` at every price of `grid` in one array operation (the sum of gex_at at each of them)."""
    k, sig = c.strike.to_numpy(), c.iv.to_numpy() / 100.0
    sd = sig * np.sqrt(t)
    w = np.where(c.put_call.to_numpy() == "CALL", 1.0, -1.0) * c.open_interest.to_numpy() * c.multiplier.to_numpy()
    s = grid[:, None]
    d1 = (np.log(s / k) + 0.5 * sd ** 2) / sd
    return (np.exp(-0.5 * d1 ** 2) / math.sqrt(2 * math.pi) / (s * sd) * w).sum(axis=1) * grid ** 2 * 0.01


def summary(c: pd.DataFrame, spot: float, asof: datetime, symbol: str) -> dict:
    num = [k for k in COLS if k not in TEXT]
    c = c.astype({k: float for k in num if k in c})
    c = c[(c.open_interest > 0) & c.iv.notna() & (c.strike > 0)]
    # contracts that have expired by `asof` carry no gamma: earlier days, and today's once the 16:00 close has passed
    # (the chain still lists today's expiries after the close; counted at the 15-minute floor they swamped the totals)
    exp = pd.to_datetime(c.expiry).dt.date
    c = c[(exp > asof.date()) | ((exp == asof.date()) & (asof.time() < time(16)))].reset_index(drop=True)
    out = dict(asof=asof.isoformat(timespec="minutes"), symbol=symbol, spot=round(spot, 2), contracts=len(c))
    if c.empty:
        return out
    t = years_left(c.expiry, asof)
    g = gex_at(c, spot, t)
    by = pd.DataFrame(dict(strike=c.strike, side=c.put_call, gex=g)).groupby(["strike", "side"]).gex.sum().unstack(fill_value=0.0)
    calls, puts = by.get("CALL", pd.Series(dtype=float)), by.get("PUT", pd.Series(dtype=float))
    oi = c.groupby("strike").open_interest.sum()
    today = asof.date().isoformat()
    grid = spot * np.linspace(0.90, 1.10, 201)
    prof = np.array([gex_at(c, s, t).sum() for s in grid])
    cross = np.flatnonzero(np.diff(np.sign(prof)) != 0)
    flip = np.nan
    if len(cross):
        i = cross[np.argmin(np.abs(grid[cross] - spot))]
        flip = grid[i] - prof[i] * (grid[i + 1] - grid[i]) / (prof[i + 1] - prof[i])   # linear interpolation
    net = float(g.sum())
    out.update(net_gex=round(net), call_gex=round(float(g[g > 0].sum())), put_gex=round(float(g[g < 0].sum())),
               net_gex_0dte=round(float(g[(c.expiry == today).to_numpy()].sum())),
               regime="positive" if net > 0 else "negative",
               gamma_flip=round(float(flip), 2) if np.isfinite(flip) else None,
               spot_vs_flip_pct=round(100 * (spot / flip - 1), 2) if np.isfinite(flip) else None,
               call_wall=float(calls.idxmax()) if len(calls) and calls.max() > 0 else None,
               put_wall=float(puts.idxmin()) if len(puts) and puts.min() < 0 else None,
               max_oi_strike=float(oi.idxmax()), expiries=int(c.expiry.nunique()),
               call_volume=int(c[c.put_call == "CALL"].volume.sum()), put_volume=int(c[c.put_call == "PUT"].volume.sum()))
    return out


def drop_am_settled(chain: dict) -> dict:
    """Remove AM-settled contracts (Schwab's settlementType "A": the monthly SPX / NDX series, which stop trading the
    evening before and settle on the opening prices) so that an expiry day's 0DTE figures hold only the contracts that
    are alive during that session. Contracts without the field are kept."""
    for key in ("callExpDateMap", "putExpDateMap"):
        for strikes in (chain.get(key) or {}).values():
            for strike in list(strikes):
                strikes[strike] = [o for o in strikes[strike] if str(o.get("settlementType") or "").upper() != "A"]
                if not strikes[strike]:
                    del strikes[strike]
    return chain


def nearest_expiry(c: pd.DataFrame, asof: datetime) -> str | None:
    """The earliest expiry in `c` that is still alive at `asof` (today's counts until 16:00 ET)."""
    if c.empty:
        return None
    first = asof.date() if asof.time() < time(16) else asof.date() + timedelta(days=1)
    alive = sorted(e for e in c.expiry.unique() if pd.Timestamp(e).date() >= first)
    return alive[0] if alive else None


def zero_dte(c: pd.DataFrame, spot: float, asof: datetime, symbol: str, top: int = 5) -> dict:
    """Dealer gamma and open interest of the nearest live expiry only (same-day before the close).
      net_gex / regime      as in summary(), on this expiry alone: "positive" or "negative"
      gamma_flip            where this expiry's net GEX crosses zero (nearest crossing to spot), if any
      call_wall / put_wall  strike with the most call contracts above the price / put contracts below it, within
                            WALL_BAND of the price; contracts = open interest + today's volume (see walls)
      max_call_oi_strike, max_put_oi_strike, max_call_oi, max_put_oi   the largest open-interest strike per side
      top_call_oi / top_put_oi   the `top` largest strikes per side as "strike:open interest" joined by "|"
    Open interest is the previous close's figure: positions opened today are not in it."""
    out = dict(asof=asof.isoformat(timespec="minutes"), symbol=symbol, spot=round(spot, 2))
    exp = nearest_expiry(c, asof)
    if exp is None:
        return {**out, "contracts": 0}
    num = [k for k in COLS if k not in TEXT]
    c = c.astype({k: float for k in num if k in c})
    c = c[(c.expiry == exp) & (c.strike > 0)]
    listed = len(c)        # contracts Schwab lists for the expiry; early in the morning their open interest is still 0
    every = c                # with the contracts opened today: volume but no open interest yet
    c = c[c.open_interest > 0].reset_index(drop=True)
    out.update(expiry=exp, dte=(pd.Timestamp(exp).date() - asof.date()).days, listed=listed, contracts=len(c))
    if c.empty:
        return out
    for side, name in (("CALL", "call"), ("PUT", "put")):
        oi = c[c.put_call == side].groupby("strike").open_interest.sum().sort_values(ascending=False, kind="stable")
        out[f"{name}_oi"] = int(oi.sum())
        out[f"max_{name}_oi_strike"] = float(oi.index[0]) if len(oi) else None
        out[f"max_{name}_oi"] = int(oi.iloc[0]) if len(oi) else None
        out[f"top_{name}_oi"] = "|".join(f"{k:g}:{int(v)}" for k, v in oi.head(top).items())
        out[f"{name}_volume"] = int(c[c.put_call == side].volume.sum())
    g_c = c[c.iv.notna()].reset_index(drop=True)          # gamma needs an implied volatility
    if g_c.empty:
        return out
    t = years_left(g_c.expiry, asof)
    g = gex_at(g_c, spot, t)
    by = pd.DataFrame(dict(strike=g_c.strike, side=g_c.put_call, gex=g)).groupby(["strike", "side"]).gex.sum().unstack(fill_value=0.0)
    calls, puts = by.get("CALL", pd.Series(dtype=float)), by.get("PUT", pd.Series(dtype=float))
    grid = spot * np.linspace(0.95, 1.05, 201)            # one expiry: its gamma lives close to spot
    prof = gex_profile(g_c, grid, t)
    cross = np.flatnonzero(np.diff(np.sign(prof)) != 0)
    flip = np.nan
    if len(cross):
        i = cross[np.argmin(np.abs(grid[cross] - spot))]
        flip = grid[i] - prof[i] * (grid[i + 1] - grid[i]) / (prof[i + 1] - prof[i])
    net = float(g.sum())
    out.update(net_gex=round(net), call_gex=round(float(g[g > 0].sum())), put_gex=round(float(g[g < 0].sum())),
               regime="positive" if net > 0 else "negative",
               gamma_flip=round(float(flip), 2) if np.isfinite(flip) else None,
               spot_vs_flip_pct=round(100 * (spot / flip - 1), 2) if np.isfinite(flip) else None,
               **walls(*(every[every.put_call == side].assign(size=lambda d: d.open_interest + d.volume.fillna(0.0))
                         .groupby("strike")["size"].sum() for side in ("CALL", "PUT")), spot))
    return out


WALL_BAND = 0.01     # walls are looked for within this fraction of the price, on each side


def walls(call_size: pd.Series, put_size: pd.Series, spot: float, band: float = WALL_BAND) -> dict:
    """call_wall: the strike with the most call contracts above the price, at most `band` away. put_wall: the strike
    with the most put contracts below the price, at most `band` away (the nearer strike on a tie). call_wall_size,
    put_wall_size: the contracts at those strikes.
    `call_size`, `put_size`: contracts per strike = open interest + today's volume. Open interest alone is the previous
    close's figure and does not change during the session, so walls ranked by it stand still all day whatever is traded;
    today's volume is what moves them. Gamma is not used for the ranking: in the last hours of an expiry almost all
    gamma sits on the strike at the price, so both walls then end on that one strike. The band keeps the walls to
    strikes the price can reach today."""
    up = call_size[(call_size.index > spot) & (call_size.index <= spot * (1 + band)) & (call_size > 0)].sort_index()
    down = put_size[(put_size.index < spot) & (put_size.index >= spot * (1 - band)) & (put_size > 0)].sort_index(ascending=False)
    return dict(call_wall=float(up.idxmax()) if len(up) else None, put_wall=float(down.idxmax()) if len(down) else None,
                call_wall_size=int(up.max()) if len(up) else None, put_wall_size=int(down.max()) if len(down) else None)


def spot_of(chain: dict) -> float | None:
    u = chain.get("underlying") or {}
    for v in (chain.get("underlyingPrice"), u.get("last"), u.get("mark"), u.get("close")):
        if v is not None and float(v) > 0:
            return float(v)
    return None


FUTURE = {"$SPX": "/ES", "$NDX": "/NQ"}  # the future each index's levels are read on


CAL = Calendar()


def cash_open(now: datetime) -> bool:
    """Regular index hours: 09:30 New York to the close (16:00, 13:00 on an early-close day) of a trading day
    (quant.live.calendar: NYSE holidays and early closes)."""
    return CAL.is_trading_day(now.date()) and time(9, 30) <= now.time() < CAL.close_time(now.date())


def last_close(now: datetime) -> datetime:
    """The latest cash close at or before `now` (16:00, or 13:00 on an early-close day), naive New York time."""
    d = now.date()
    if not (CAL.is_trading_day(d) and now.time() >= CAL.close_time(d)):
        d = CAL.previous_trading_day(d)
    return datetime.combine(d, CAL.close_time(d))


def futures_levels(z: dict, bars: list, now: datetime, future: str) -> dict:
    """Index levels of a zero_dte() row moved onto the future: level + basis, basis = future - index at one moment.
    `bars` are the future's 1-minute bars, oldest first (anything with .t = bar start and .close).
      cash open    basis = latest future price - the chain's index price (both live); a bar older than 5 minutes is
                   refused
      cash closed  the chain's index price is the last cash close, so the basis is taken at that close: the future's
                   bar that ends at it (15:59, or 12:59 on an early-close day) of the last trading day, minus the
                   index price. Holidays and early closes come from quant.live.calendar. (Before, the rule was "the
                   15:59 bar of the latest weekday that has one": the day after Thanksgiving closes at 13:00 and has
                   none, so on 2026-11-30 it paired Wednesday's /ES close 7,196.75 with Friday's SPX close 7,297.49,
                   a basis of -100.74 instead of about +11.)
    Returns {} when the bars do not allow it. The basis moves a point or two during the day and steps at each
    quarterly roll, so the moved levels are zones, not exact prices."""
    spot = z.get("spot")
    if not bars or not spot:
        return {}
    last = bars[-1]
    if cash_open(now):
        if (now - last.t).total_seconds() > 360:
            return {}
        ref, kind = last, "live"
    else:
        want = last_close(now) - timedelta(minutes=1)
        ref = next((b for b in bars if b.t.replace(tzinfo=None) == want), None)
        if ref is None:
            return {}
        kind = "close"
    basis = ref.close - spot
    out = dict(fut_symbol=future, fut_last=round(last.close, 2), fut_last_at=last.t.isoformat(timespec="minutes"),
               fut_basis=round(basis, 2), fut_basis_kind=kind, fut_basis_at=ref.t.isoformat(timespec="minutes"))
    for k in ("gamma_flip", "call_wall", "put_wall"):
        if z.get(k) is not None and not pd.isna(z.get(k)):
            out["fut_" + k] = round(float(z[k]) + basis, 2)
    return out


# Cost of carry of each future, a year: (interest - dividend yield) of its index, measured from the saved runs
# (ES basis 2026-11-10..25: 2.9-3.3%; NQ 2026-11-10: 3.3%). Only used to judge a measured basis, see check_basis():
# a wrong pairing of prices (a different day, a missed early close) is off by tens of points, carry by a few.
CARRY = {"/ES": 0.030, "/NQ": 0.034}
# How far a measured basis may sit from the carry estimate before it is taken as wrong (points). ES's carry estimate
# is good to a few points (0.4% of carry a year x 7,300 x a quarter = 7 points at most); NQ moves about 3.5 times as
# many points.
CARRY_TOLERANCE = {"/ES": 15.0, "/NQ": 60.0}
ROLL_DAYS = 8   # CME equity futures roll eight days before the quarterly expiry


def quarterly_expiries(day, n: int = 2) -> list:
    """The next `n` quarterly expiries (third Friday of March, June, September, December) on or after `day`."""
    out, y, m = [], day.year, day.month
    while len(out) < n:
        if m % 3 == 0:
            first = datetime(y, m, 1).date()
            third = first + timedelta(days=(4 - first.weekday()) % 7 + 14)
            if third >= day:
                out.append(third)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def carry_basis(index_price: float, day, future: str) -> list[float]:
    """Fair basis (future - index) of the expiring and the next quarterly contract on `day`: index x carry x days to
    expiry / 365. Which of the two the broker's continuous symbol shows around the roll is not known here, so both."""
    return [round(index_price * CARRY[future] * (e - day).days / 365.0, 2) for e in quarterly_expiries(day)]


def check_basis(basis: float, index_price: float, day, future: str) -> tuple[float, str | None]:
    """A measured basis, or the carry estimate when the measured one is too far from both contracts' fair basis.
    Returns (basis, reason) with reason None when the measured basis is kept."""
    fair = carry_basis(index_price, day, future)
    if min(abs(basis - f) for f in fair) <= CARRY_TOLERANCE[future]:
        return basis, None
    front = fair[0] if (quarterly_expiries(day)[0] - day).days > ROLL_DAYS else fair[1]
    return front, f"measured {basis:+.2f} is not near the carry estimate {front:+.2f}, which is used instead"


HOUR = 1.0 / (365 * 24)   # one hour, in years
GREEKS = ("gex", "dex", "vanna", "charm", "vega", "theta")   # the dealer exposures of exposures(), in this order


def bs_greeks(spot, strike, iv, t, call) -> dict:
    """Black-Scholes greeks of one option on one unit of the underlying, zero rate and dividend (as bs_gamma), from the
    implied volatility `iv` in percent and the time to expiry `t` in years. Arrays in, arrays out.
      delta   dV/dS (calls 0..1, puts -1..0)
      gamma   d2V/dS2
      vega    change of the option's value for +1 point of implied volatility (0.01)
      theta   change of the option's value per calendar day of time passing (1/365 of a year; negative)
      vanna   change of delta for +1 point of implied volatility
      charm   change of delta per calendar day of time passing
    Gamma, vega, theta, vanna and charm are the same for a call and a put of one strike (zero rate); delta differs by 1.
    The time units follow Schwab's chain (vega per 1% of volatility, theta per day), so that the two can be compared
    (greek_check)."""
    spot, k = np.asarray(spot, float), np.asarray(strike, float)
    sig, t = np.asarray(iv, float) / 100.0, np.asarray(t, float)
    sd = sig * np.sqrt(t)
    d1 = (np.log(spot / k) + 0.5 * sd ** 2) / sd
    d2 = d1 - sd
    phi = np.exp(-0.5 * d1 ** 2) / math.sqrt(2 * math.pi)
    nd1 = 0.5 * (1.0 + np.vectorize(math.erf, otypes=[float])(d1 / math.sqrt(2)))
    day = 1.0 / 365
    return dict(delta=np.where(np.asarray(call, bool), nd1, nd1 - 1.0), gamma=phi / (spot * sd),
                vega=spot * phi * np.sqrt(t) * 0.01, theta=-spot * phi * sig / (2 * np.sqrt(t)) * day,
                vanna=-phi * d2 / sig * 0.01, charm=phi * d2 / (2 * t) * day)


def exposures(c: pd.DataFrame, spot: float, asof: datetime) -> pd.DataFrame:
    """One row per contract that is alive at `asof` and has open interest and an implied volatility, with the dealers'
    exposure in dollars under the convention of this module (dealers long the calls, short the puts customers hold):
      gex     dollars of the underlying dealers trade per 1% move (as gex_at)
      dex     dealer delta in dollars of the underlying
      vanna   dollars of dealer delta gained per +1 point of implied volatility
      charm   dollars of dealer delta gained per hour of time passing
      vega    dollars the dealers' options gain per +1 point of implied volatility
      theta   dollars the dealers' options gain per hour of time passing
    Columns kept from `c`: put_call, expiry, strike, open_interest, iv, delta (Schwab's), vega_schwab, theta_schwab;
    plus t (years left) and the per-contract greeks bs_delta, bs_vega and bs_theta (per day) for greek_check.
    AM-settled contracts (settlement "A") stop at the open of their expiry day, so on that day they are left out."""
    c = c[(c.open_interest > 0) & c.iv.notna() & (c.strike > 0)].copy()
    exp = pd.to_datetime(c.expiry).dt.date
    am = c["settlement"].eq("A") if "settlement" in c else pd.Series(False, index=c.index)
    live = (exp > asof.date()) | ((exp == asof.date()) & (asof.time() < time(16)) & ~am)
    c = c[live].reset_index(drop=True)
    for k in ("vega_schwab", "theta_schwab"):
        if k not in c:
            c[k] = np.nan
    cols = ["put_call", "expiry", "strike", "open_interest", "multiplier", "iv", "delta", "vega_schwab", "theta_schwab", "t",
            "bs_delta", "bs_vega", "bs_theta", *GREEKS]
    if c.empty:
        return pd.DataFrame(columns=cols)
    t = years_left(c.expiry, asof)
    call = (c.put_call == "CALL").to_numpy()
    g = bs_greeks(spot, c.strike.to_numpy(), c.iv.to_numpy(), t, call)
    pos = np.where(call, 1.0, -1.0) * c.open_interest.to_numpy() * c.multiplier.to_numpy()
    per_hour = 24.0   # the greeks are per day; the exposures per hour
    return c.assign(t=t, bs_delta=g["delta"], bs_vega=g["vega"], bs_theta=g["theta"],
                    gex=pos * g["gamma"] * spot ** 2 * 0.01, dex=pos * g["delta"] * spot,
                    vanna=pos * g["vanna"] * spot, charm=pos * g["charm"] / per_hour * spot,
                    vega=pos * g["vega"], theta=pos * g["theta"] / per_hour)[cols]


def greek_check(x: pd.DataFrame) -> dict:
    """How this module's Black-Scholes greeks compare with the ones Schwab sends in the same chain, on the contracts
    where both are meaningful (at least a day to expiry, Schwab delta between 0.1 and 0.9 in size, Schwab's value
    present). Schwab prices with its own rate, dividend and clock, so a few percent apart is normal; a ratio far from
    1 means a unit or convention differs. Returns n (contracts compared), vega_ratio and theta_ratio (median of ours /
    Schwab's) and delta_diff (median of ours - Schwab's), each None without data."""
    m = x[(x.t >= 1 / 365) & x.delta.abs().between(0.1, 0.9)]
    def ratio(a, b):
        ok = m[b].notna() & (m[b].abs() > 1e-9)
        return round(float((m.loc[ok, a] / m.loc[ok, b]).median()), 3) if ok.any() else None
    d = (m.bs_delta - m.delta).dropna()
    return dict(n=int(len(m)), vega_ratio=ratio("bs_vega", "vega_schwab"), theta_ratio=ratio("bs_theta", "theta_schwab"),
                delta_diff=round(float(d.median()), 4) if len(d) else None)


def strike_table(c: pd.DataFrame, spot: float, asof: datetime) -> pd.DataFrame:
    """Per strike of the nearest live expiry, indexed by strike (same convention as zero_dte: dealers long calls,
    short puts):
      call_gex, put_gex     dollars of dealer gamma per 1% move (put_gex <= 0)
      dex                   dealer delta, dollars of the underlying
      vanna                 dollars of dealer delta gained per +1 point of implied volatility
      charm                 dollars of dealer delta gained per hour of time passing
      vega                  dollars the dealers' options gain per +1 point of implied volatility
      theta                 dollars the dealers' options gain per hour of time passing
      call_oi, put_oi       open interest (the previous close's figure)
      call_volume, put_volume   contracts traded so far today, including strikes with no open interest
    Greeks are Black-Scholes at `spot` with zero rates, from each contract's implied volatility (exposures())."""
    cols = ["call_gex", "put_gex", "dex", "vanna", "charm", "vega", "theta", "call_oi", "put_oi", "call_volume", "put_volume"]
    exp = nearest_expiry(c, asof)
    if exp is None:
        return pd.DataFrame(columns=cols, dtype=float)
    c = c[(c.expiry == exp) & (c.strike > 0)].astype({"open_interest": float, "volume": float, "iv": float, "strike": float})
    call = (c.put_call == "CALL").to_numpy()
    out = pd.DataFrame(dict(call_oi=c[call].groupby("strike").open_interest.sum(), put_oi=c[~call].groupby("strike").open_interest.sum(),
                            call_volume=c[call].groupby("strike").volume.sum(), put_volume=c[~call].groupby("strike").volume.sum()))
    x = exposures(c, spot, asof)
    if len(x):
        is_call = x.put_call == "CALL"
        f = x.assign(call_gex=x.gex.where(is_call, 0.0), put_gex=x.gex.where(~is_call, 0.0))
        out = out.join(f.groupby("strike")[["call_gex", "put_gex", "dex", "vanna", "charm", "vega", "theta"]].sum(), how="outer")
    return out.reindex(columns=cols).fillna(0.0).sort_index()


def flips(x: pd.DataFrame, spot: float, band: float = 0.05, n: int = 201) -> dict:
    """Where the dealers' net gamma and net vanna of the contracts in `x` (exposures() rows, every expiry) change sign,
    looking at prices within `band` of `spot` with each contract's implied vol and time left held fixed:
      gamma_flip   below it dealers are short gamma (they chase moves), above it long (they lean against them)
      vanna_flip   on one side a rise in implied vol makes dealers sell, on the other buy (vanna_above: the sign of
                   net vanna just above the flip)
    The crossing nearest `spot` is taken; None when there is none in the window."""
    out = dict(gamma_flip=None, vanna_flip=None, vanna_above=None)
    if x.empty:
        return out
    grid = spot * np.linspace(1 - band, 1 + band, n)
    k, sig, t = x.strike.to_numpy(), x.iv.to_numpy() / 100.0, x.t.to_numpy()
    w = np.where(x.put_call.to_numpy() == "CALL", 1.0, -1.0) * x.open_interest.to_numpy() * x.multiplier.to_numpy()
    s, sd = grid[:, None], sig * np.sqrt(t)
    d1 = (np.log(s / k) + 0.5 * sd ** 2) / sd
    phi = np.exp(-0.5 * d1 ** 2) / math.sqrt(2 * math.pi)
    prof = dict(gamma=(phi / (s * sd) * w).sum(axis=1) * grid ** 2, vanna=(-phi * (d1 - sd) / sig * w).sum(axis=1) * grid)
    for name, p in prof.items():
        cross = np.flatnonzero(np.diff(np.sign(p)) != 0)
        if not len(cross):
            continue
        i = cross[np.argmin(np.abs(grid[cross] - spot))]
        lvl = grid[i] - p[i] * (grid[i + 1] - grid[i]) / (p[i + 1] - p[i])
        out[f"{name}_flip"] = round(float(lvl), 2)
        if name == "vanna":
            out["vanna_above"] = 1 if p[i + 1] > 0 else -1
    return out


def atm_iv(x: pd.DataFrame, spot: float) -> float:
    """At-the-money implied volatility of one expiry's contracts, percent: calls and puts averaged per strike, then
    interpolated linearly between the two strikes around `spot` (the nearest strike when the price is outside them),
    so it moves smoothly with the price instead of jumping when another strike becomes the nearest."""
    k = x.groupby("strike").iv.mean().dropna().sort_index()
    if k.empty:
        return float("nan")
    lo, hi = k[k.index <= spot], k[k.index >= spot]
    if lo.empty or hi.empty:
        return float(k.iloc[(k.index.to_series() - spot).abs().argmin()])
    k0, k1 = lo.index[-1], hi.index[0]
    if k1 == k0:
        return float(k[k0])
    w = (spot - k0) / (k1 - k0)
    return float(k[k0] * (1 - w) + k[k1] * w)


def term_greeks(c: pd.DataFrame, spot: float, asof: datetime) -> dict:
    """The dealer exposures of every expiry in `c` (the slower multi-expiry fetch of the live map):
      strikes   per strike, all expiries added up: GREEKS columns plus call_oi, put_oi
      expiries  per expiry: GREEKS columns, oi (contracts), dte (calendar days) and atm_iv (atm_iv(), percent)
      totals    each of GREEKS over everything, plus contracts and expiries
      check     greek_check() against Schwab's own greeks
      flips     flips(): the all-expiries gamma flip and vanna flip"""
    x = exposures(c, spot, asof)
    g = list(GREEKS)
    if x.empty:
        return dict(strikes=pd.DataFrame(columns=g + ["call_oi", "put_oi"]), expiries=pd.DataFrame(columns=g + ["oi", "dte", "atm_iv"]),
                    totals=dict({k: 0.0 for k in g}, contracts=0, expiries=0), check=greek_check(x), flips=flips(x, spot))
    strikes = x.groupby("strike")[g].sum()
    strikes["call_oi"] = x[x.put_call == "CALL"].groupby("strike").open_interest.sum()
    strikes["put_oi"] = x[x.put_call == "PUT"].groupby("strike").open_interest.sum()
    exps = x.groupby("expiry")[g].sum()
    exps["oi"] = x.groupby("expiry").open_interest.sum()
    exps["dte"] = [(pd.Timestamp(e).date() - asof.date()).days for e in exps.index]
    exps["atm_iv"] = pd.Series({e: atm_iv(q, spot) for e, q in x.groupby("expiry")})
    totals = {k: float(x[k].sum()) for k in g}
    totals.update(contracts=int(len(x)), expiries=int(x.expiry.nunique()))
    return dict(strikes=strikes.fillna(0.0).sort_index(), expiries=exps.sort_index(), totals=totals, check=greek_check(x),
                flips=flips(x, spot))
