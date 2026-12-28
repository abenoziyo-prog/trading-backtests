"""Dynamic sizing study for the algo models: does trading bigger or smaller by VIX, time of day or the calendar improve
a model's results?

Every rule turns information known BEFORE the entry into a size multiplier in {0.5, 1, 2} (or clipped to that range).
Rules are compared at the SAME average size: the multiplier is divided by its mean over the model's trades, so a rule
only scores if it puts more size on the better trades. Trading bigger overall is leverage, not an improvement.

    f = day_features(days, vix, vix9d, vix1d, spx, events)     # one row per session, all known before 09:30
    s = score(trades, multiplier)                              # flat vs sized, at equal average size
"""
from __future__ import annotations

import numpy as np
import pandas as pd

UP, DOWN = 2.0, 0.5
PCT_WINDOW = 252              # sessions a "low" or "high" reading is judged against
PCT_MIN = 60

# US data releases (08:30) and FOMC decisions (14:00). Sources: bls.gov 2025/2026 schedules and the 2025 shutdown
# revisions page; federalreserve.gov FOMC calendar.
FOMC = ("2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10 "
        "2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09").split()
CPI = ("2025-01-15 2025-02-12 2025-03-12 2025-04-10 2025-05-13 2025-06-11 2025-07-15 2025-08-12 2025-09-11 2025-10-24 "
       "2025-12-18 2026-01-13 2026-02-13 2026-03-11 2026-04-10 2026-05-12 2026-06-10 2026-07-14 2026-08-12 2026-09-11 "
       "2026-10-14 2026-11-10 2026-12-10").split()
JOBS = ("2025-01-10 2025-02-07 2025-03-07 2025-04-04 2025-05-02 2025-06-06 2025-07-03 2025-08-01 2025-09-05 2025-11-20 "
        "2025-12-16 2026-01-09 2026-02-11 2026-03-06 2026-04-03 2026-05-08 2026-06-05 2026-07-02 2026-08-07 2026-09-04 "
        "2026-10-02 2026-11-06 2026-12-04").split()


# ------------------------------------------------------------------------------------------------ calendar
NEXT_SESSION = pd.Timestamp("2026-12-28")     # the session after the last day of the study (25 Dec is a holiday)


def calendar(idx: pd.DatetimeIndex, next_session: pd.Timestamp = NEXT_SESSION) -> pd.DataFrame:
    """Calendar flags for the trading days `idx` (sorted). Exchange holidays are the weekdays missing between them;
    the exchange publishes those in advance."""
    f = pd.DataFrame(index=idx)
    f["month"], f["dow"] = idx.month, idx.dayofweek
    nxt = list(idx[1:]) + [next_session]                       # dates only, from the published exchange calendar
    prv = [pd.NaT] + list(idx[:-1])
    bd = lambda a, b: np.nan if pd.isna(a) or pd.isna(b) else np.busday_count(a.date(), b.date())
    f["pre_holiday"] = [bd(a, b) > 1 for a, b in zip(idx, nxt)]
    f["post_holiday"] = [bd(a, b) > 1 for a, b in zip(prv, idx)]
    third = pd.DatetimeIndex([d + pd.Timedelta(days=(4 - d.dayofweek) % 7 + 14)
                              for d in (idx.to_period("M").to_timestamp())])
    third = third.where(third.isin(idx) | (third > idx[-1]), third - pd.Timedelta(days=1))    # Good Friday, Juneteenth
    f["opex"] = idx == third
    f["quad"] = f.opex & idx.month.isin((3, 6, 9, 12))
    f["opex_week"] = (third - idx).days.to_series(index=idx).between(0, 4).to_numpy() & (idx.dayofweek <= third.dayofweek)
    ym = pd.Series(idx.to_period("M"), index=idx)
    n = ym.groupby(ym).cumcount()
    left = ym.groupby(ym).cumcount(ascending=False)
    left[ym == ym.iloc[-1]] = 99                               # the last month is unfinished: its end is not in idx
    f["turn_of_month"] = ((n < 3) | (left < 2)).to_numpy()
    f["yearend"] = ((idx.month == 12) & (idx.day >= 20)) | ((idx.month == 1) & (idx.day <= 3))
    return f


SEASON_FLAGS = ("pre_holiday", "post_holiday", "opex", "quad", "opex_week", "turn_of_month", "yearend")


def seasonal_range(spx: pd.DataFrame, years: list[int]) -> pd.Series:
    """Expected day range relative to the last 20 days, from the calendar alone: for each year, the average effect of
    month, weekday and each calendar flag over all EARLIER years since 1990 (log effects, fitted together)."""
    rr = (np.log(spx.high / spx.low)).clip(lower=1e-4)
    y = np.log(rr / rr.shift(1).rolling(20).mean())
    c = calendar(spx.index)
    x = pd.get_dummies(c[["month", "dow"]].astype("category"), drop_first=True).astype(float)
    x = pd.concat([x, c[list(SEASON_FLAGS)].astype(float)], axis=1)
    x.insert(0, "const", 1.0)
    out = []
    for yr in years:
        tr = (spx.index.year < yr) & y.notna().to_numpy()
        beta, *_ = np.linalg.lstsq(x[tr].to_numpy(), y[tr].to_numpy(), rcond=None)
        te = spx.index.year == yr
        out.append(pd.Series(np.exp(x[te].to_numpy() @ beta - y[tr].mean()), index=spx.index[te]))
    return pd.concat(out)


# ------------------------------------------------------------------------------------------------ features
def trailing_pct(s: pd.Series, window: int = PCT_WINDOW) -> pd.Series:
    """Where each value sits (0..1) among the last `window` values, itself included."""
    return s.rolling(window, min_periods=PCT_MIN).rank(pct=True)


def day_features(sess: pd.DataFrame, vix: pd.Series, vix9d: pd.Series, vix1d: pd.Series, spx: pd.DataFrame) -> pd.DataFrame:
    """One row per session of `sess` (date index; asia_hi/lo, lon_hi/lo, close), using only the prior close's volatility
    and the finished Asia and London sessions."""
    idx = sess.index
    v = pd.DataFrame({"vix": vix, "vix9d": vix9d, "vix1d": vix1d}).dropna(subset=["vix"])
    ret = np.log(spx.close / spx.close.shift(1))
    v["rv20"] = (ret.rolling(20).std() * np.sqrt(252) * 100).reindex(v.index)
    v["rv5"] = (np.sqrt((ret ** 2).rolling(5).mean() * 252) * 100).reindex(v.index)
    v["iv_rv"] = v.vix / v.rv20
    v["iv_rv_short"] = v.vix9d / v.rv5
    v["term"] = v.vix9d / v.vix
    for c in ("vix", "vix1d", "iv_rv", "iv_rv_short", "term"):
        v[f"{c}_pct"] = trailing_pct(v[c])
    v["vix_rel"] = v.vix / v.vix.rolling(PCT_WINDOW, min_periods=PCT_MIN).median()
    prior = v.shift(1)                                                      # the row before: yesterday's close
    f = prior.reindex(idx, method=None)
    for tag in ("asia", "lon"):
        rng = (sess[f"{tag}_hi"] - sess[f"{tag}_lo"]) / sess.close.shift(1)
        f[f"{tag}_rng_pct"] = trailing_pct(rng)
    f["season"] = seasonal_range(spx, sorted(set(idx.year))).reindex(idx)
    f["season_pct"] = trailing_pct(f.season)
    c = calendar(spx.index).reindex(idx)
    f = f.join(c)
    for name, dates in (("fomc", FOMC), ("cpi", CPI), ("jobs", JOBS)):
        f[name] = idx.isin(pd.to_datetime(dates))
    f["release"] = f.fomc | f.cpi | f.jobs
    return f


# ------------------------------------------------------------------------------------------------ rules
def tercile(p: pd.Series, big: str) -> pd.Series:
    """2x in the `big` third ("low" or "high") of a 0..1 reading, 0.5x in the opposite third, 1x between or unknown."""
    lo, hi = (UP, DOWN) if big == "low" else (DOWN, UP)
    return pd.Series(np.select([p < 1 / 3, p > 2 / 3], [lo, hi], 1.0), index=p.index)


def flag(b: pd.Series, m: float = UP) -> pd.Series:
    return pd.Series(np.where(b.fillna(False).astype(bool), m, 1.0), index=b.index)


def day_rules(f: pd.DataFrame) -> dict:
    """{rule: (variable, words, multiplier per day)}."""
    r = {
        "vix_low": ("VIX", "bigger when VIX is low (its last-year bottom third)", tercile(f.vix_pct, "low")),
        "vix_high": ("VIX", "bigger when VIX is high", tercile(f.vix_pct, "high")),
        "vix_inverse": ("VIX", "size in proportion to 1 / VIX", (1 / f.vix_rel).clip(DOWN, UP).fillna(1.0)),
        "vix1d_low": ("VIX", "bigger when 1-day VIX is low", tercile(f.vix1d_pct, "low")),
        "vix1d_high": ("VIX", "bigger when 1-day VIX is high", tercile(f.vix1d_pct, "high")),
        "iv_over_rv": ("VIX", "bigger when implied is rich against 20-day realized", tercile(f.iv_rv_pct, "high")),
        "iv_under_rv": ("VIX", "bigger when implied is cheap against 20-day realized", tercile(f.iv_rv_pct, "low")),
        "iv9_over_rv5": ("VIX", "bigger when 9-day implied is rich against 5-day realized", tercile(f.iv_rv_short_pct, "high")),
        "iv9_under_rv5": ("VIX", "bigger when 9-day implied is cheap against 5-day realized", tercile(f.iv_rv_short_pct, "low")),
        "term_calm": ("VIX", "bigger when VIX9D is low against VIX", tercile(f.term_pct, "low")),
        "term_stress": ("VIX", "bigger when VIX9D is high against VIX", tercile(f.term_pct, "high")),
        "asia_active": ("Time", "bigger after an active Asia session", tercile(f.asia_rng_pct, "high")),
        "asia_quiet": ("Time", "bigger after a quiet Asia session", tercile(f.asia_rng_pct, "low")),
        "london_active": ("Time", "bigger after an active London session", tercile(f.lon_rng_pct, "high")),
        "london_quiet": ("Time", "bigger after a quiet London session", tercile(f.lon_rng_pct, "low")),
        "season_wide": ("Season", "bigger when the calendar points to a wide day", tercile(f.season_pct, "high")),
        "season_narrow": ("Season", "bigger when the calendar points to a narrow day", tercile(f.season_pct, "low")),
    }
    for k, w in (("release", "FOMC, CPI and jobs days"), ("fomc", "FOMC days"), ("cpi", "CPI days"), ("jobs", "jobs-report days"),
                 ("opex", "monthly OPEX Fridays"), ("opex_week", "OPEX week"), ("quad", "quarterly OPEX"),
                 ("turn_of_month", "turn of the month"), ("yearend", "20 Dec to 3 Jan")):
        r[f"{k}_up"] = ("Season", f"2x on {w}", flag(f[k]))
        r[f"{k}_down"] = ("Season", f"half size on {w}", flag(f[k], DOWN))
    hol = f.pre_holiday.fillna(False).astype(bool) | f.post_holiday.fillna(False).astype(bool)
    r["holiday_up"] = ("Season", "2x next to a holiday", flag(hol))
    r["holiday_down"] = ("Season", "half size next to a holiday", flag(hol, DOWN))
    return r


BUCKETS = (("open", 570, 630), ("late morning", 630, 690), ("midday", 690, 840), ("afternoon", 840, 900), ("close", 900, 961))
TIME_RULES = {
    "open_close": ("bigger 09:30-10:30 and 15:00-16:00, half size 11:30-14:00", {"open": UP, "close": UP, "midday": DOWN}),
    "midday_up": ("bigger 11:30-14:00, half size in the first and last hour", {"open": DOWN, "close": DOWN, "midday": UP}),
    "open_up": ("2x 09:30-10:30", {"open": UP}), "open_down": ("half size 09:30-10:30", {"open": DOWN}),
    "close_up": ("2x 15:00-16:00", {"close": UP}), "close_down": ("half size 15:00-16:00", {"close": DOWN}),
}


def bucket(entry_t: pd.Series) -> pd.Series:
    m = entry_t.dt.hour * 60 + entry_t.dt.minute
    return pd.Series(np.select([(m >= a) & (m < z) for _, a, z in BUCKETS], [n for n, _, _ in BUCKETS], ""), index=entry_t.index)


# ------------------------------------------------------------------------------------------------ scoring
def drawdown(pnl: np.ndarray) -> float:
    eq = np.r_[0.0, np.cumsum(pnl)]
    return float((eq - np.maximum.accumulate(eq)).min())


def tstat(x: np.ndarray) -> float:
    s = x.std(ddof=1)
    return float(x.mean() / s * np.sqrt(len(x))) if s > 0 else 0.0


def daily(usd: np.ndarray, day_code: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(day_code, weights=usd, minlength=n)


def score(usd: np.ndarray, mult: np.ndarray, day_code: np.ndarray, n: int) -> dict:
    """Flat vs sized at equal average size. gain = sized minus flat; t is the t-statistic of the daily gain."""
    w = mult / mult.mean()
    flat, sized = daily(usd, day_code, n), daily(usd * w, day_code, n)
    return dict(flat=flat.sum(), sized=sized.sum(), gain=(sized - flat).sum(), t=tstat(sized - flat),
                dd_flat=drawdown(flat), dd_sized=drawdown(sized))
