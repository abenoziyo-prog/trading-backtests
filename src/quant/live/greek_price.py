"""ES price against the dealer greeks: the minute frame, the correlation and lead-lag work, and the regime statistics
behind scripts/greek_price_report.py.

    from quant.live import greek_price as gp
    f = gp.frame("SPX", "2026-12-15")              # one row per minute: ES close/high/low + greek totals + flips + grid cell
    gp.lead_lag(f)                                 # Spearman of greek level / change with forward ES returns, with n
    gp.regime_stats(f)                             # ES vol, range and return when each greek is + versus -

Data: the live map's recorder (quant.live.recorder, read with quant.live.livedata). Greek totals come from the
all-expiries fetch (term_exp, row ALL, about every 60 s) where it exists, and from the 0DTE snapshot otherwise;
gamma for today's expiry alone is always kept as its own series (gamma_0dte). A minute's values are the last ones
known by the END of that minute, so nothing from later in the minute leaks into a row; the forward returns are the
targets and stay inside one New York day.

Signs follow the map: dealers long calls and short puts. Units: gamma $ per 1% move, vanna $ of delta per vol point,
charm $ of delta per hour, vega $ per vol point, delta $ notional, theta $ per hour.

Honesty rules built in: every statistic carries its sample size; overlapping windows are counted as n / horizon
(effective n); and anything short of MIN_DAYS separate days is marked as descriptive only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from quant.live import livedata as ld

NY = "America/New_York"
# series key -> (label, unit, snap column (0DTE), term_exp ALL column (all expiries))
GREEKS = {
    "gamma": ("Net gamma", "$ per 1% move", "net", "gex"),
    "gamma_0dte": ("Net gamma, 0DTE only", "$ per 1% move", "net", None),
    "vanna": ("Net vanna", "$ delta per vol pt", "vex", "vanna"),
    "charm": ("Net charm", "$ delta per hour", "chx", "charm"),
    "vega": ("Net vega", "$ per vol pt", "vgx", "vega"),
    "delta": ("Net delta", "$ notional", "dxx", "dex"),
    "theta": ("Net theta", "$ per hour", "thx", "theta"),
}
HORIZONS = (1, 5, 15)     # minutes ahead for the forward ES returns
CHANGE = 5                # minutes for the change (rate of change) of each greek
MIN_DAYS = 10             # fewer separate days than this: descriptive only, no conclusion
MIN_EPISODES = 20         # fewer separate stretches of one sign than this: descriptive only
YEAR_MIN = 252 * 390      # cash minutes in a year, to annualise 1-minute volatility
WMAS = (9, 21, 50)        # weighted moving average lengths in 1-minute bars on the price chart
# the grid cell's label -> what the two hedges do to the move (greek_matrix.cell)
CELL_KIND = (("squeeze", "amplify"), ("Both push down", "amplify"), ("Both lean", "damp"), ("Flows fight", "fight"),
             ("One flow", "one"), ("No hedge", "none"))


def cell_kind(label) -> str | None:
    if not isinstance(label, str) or not label:
        return None
    return next((k for key, k in CELL_KIND if key in label), "other")


def _minute(df: pd.DataFrame, t: str = "t_recv_utc") -> pd.Series:
    """The minute a row belongs to, labelled by the minute's END (the moment its last value is known), New York."""
    return df[t].dt.tz_convert(NY).dt.floor("1min") + pd.Timedelta(minutes=1)


def frame(symbol: str, start, end=None, root: Path = ld.REC, scope: str = "auto", rth: bool = True,
          archive: Path = ld.ARCHIVE, wmas=WMAS) -> pd.DataFrame:
    """One row per minute over the New York days start..end (see the module text). Columns: day, es, es_hi, es_lo,
    one column per GREEKS key present, gamma_flip / vanna_flip / gamma_flip_0dte on the future, atm_iv, cell (label),
    cell_kind, cell_weak, greeks_src. `scope`: all (all-expiries totals), 0dte, or auto (all when recorded).
    `rth`: keep 09:30-16:00 only. Also vwap and wma_<n> (add_indicators; `archive` holds the 1-minute ES bars with
    volume). Empty when nothing was recorded."""
    s = ld.read("snap", symbol, start, end, root=root)
    if s.empty:
        return pd.DataFrame()
    s = s.assign(t=_minute(s))
    agg = s.groupby("t").agg(es=("futLast", "last"), es_hi=("futLast", "max"), es_lo=("futLast", "min"))
    last = s.groupby("t").last()
    out = agg.copy()
    out["gamma_0dte"] = last.get("net")
    col = lambda name: last[name] if name in last else pd.Series(np.nan, index=last.index)   # noqa: E731
    out["gamma_flip_0dte"] = col("fut_flip")
    out["gamma_flip"] = col("gv_gamma_flip_all_expiries_level")
    out["vanna_flip"] = col("gv_vanna_flip_all_expiries_level")
    out["atm_iv"] = col("gv_iv_now")
    out["cell"] = col("gv_cell_label").where(col("gv_cur_price").notna(), None) if "gv_cur_price" in last else None
    out["cell_weak"] = col("gv_cur_weak")
    t = ld.read("term_exp", symbol, start, end, root=root) if scope in ("auto", "all") else pd.DataFrame()
    t = t[t.expiry == "ALL"] if len(t) else t
    use_term = len(t) > 0
    if scope == "all" and not use_term:
        raise ValueError("no all-expiries rows (term_exp) recorded for that range; try scope='0dte'")
    if use_term:
        t = t.assign(tm=_minute(t)).groupby("tm").last()
        t = t.reindex(out.index.union(t.index)).ffill(limit=5).reindex(out.index)   # a fetch counts for 5 minutes
        for k, (_, _, _, tcol) in GREEKS.items():
            if tcol and tcol in t:
                out[k] = t[tcol]
        # flips from the fetch itself when the page did not carry them (index level -> future, the snapshot's basis)
        ratio, basis = col("ratio").fillna(1.0), col("basis").fillna(0.0)
        for k in ("gamma_flip", "vanna_flip"):
            if k in t:
                out[k] = out[k].fillna(t[k] * ratio + basis)
    else:
        for k, (_, _, scol, _) in GREEKS.items():
            if k != "gamma_0dte" and scol in last:
                out[k] = last[scol]
    out["es_src"] = "recorded"
    fut = ld.FUTURE.get(symbol.replace("$", ""), "ES")
    bars = ld.es_1min(fut, archive, rec=root)
    out = fill_price(out, bars, ld.days_of(start, end))
    out["greeks_src"] = "all expiries" if use_term else "0DTE"
    out = out.reset_index().rename(columns={"t": "t_ny"})
    out["day"] = out.t_ny.dt.strftime("%Y-%m-%d")
    out = add_indicators(out, bars, wmas)
    if rth:
        hm = out.t_ny.dt.hour * 60 + out.t_ny.dt.minute
        out = out[(hm > 9 * 60 + 30) & (hm <= 16 * 60)]   # minute ends 09:31..16:00
    out["cell_kind"] = out["cell"].map(cell_kind) if "cell" in out else None
    for c in [k for k in GREEKS if k in out] + ["es", "es_hi", "es_lo", "gamma_flip", "vanna_flip", "gamma_flip_0dte", "atm_iv"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return add_returns(out.reset_index(drop=True))


def fill_price(out: pd.DataFrame, bars: pd.DataFrame | None, days: list[str]) -> pd.DataFrame:
    """Add the minutes of `days` the recorder missed (e.g. before it started) from the 1-minute archive `bars`
    (ld.es_1min, indexed by bar END): es = close, es_hi / es_lo = the bar's high / low, es_src '1min archive', every
    greek, flip and cell empty. Recorded minutes are never replaced. `out` is indexed by minute end (New York)."""
    if bars is None or not len(bars) or "close" not in bars:
        return out
    b = bars.copy()
    b.index = b.index.tz_convert(NY)
    b = b[pd.Index(b.index.strftime("%Y-%m-%d")).isin(days) & ~b.index.isin(out.index) & b["close"].notna()]
    if not len(b):
        return out
    add = pd.DataFrame({"es": b["close"].astype(float), "es_hi": b.get("high", b["close"]).astype(float),
                        "es_lo": b.get("low", b["close"]).astype(float), "es_src": "1min archive"}, index=b.index)
    add.index.name = out.index.name
    return pd.concat([out, add]).sort_index()


def wma(x: pd.Series, n: int) -> pd.Series:
    """Linearly weighted moving average: sum(w_i * x_i) / sum(w_i) over the last n values, w = 1..n (oldest to newest)."""
    w = np.arange(1, n + 1, dtype=float)
    return x.rolling(n).apply(lambda v: float(np.dot(v, w) / w.sum()), raw=True)


def add_indicators(f: pd.DataFrame, bars: pd.DataFrame | None = None, wmas=WMAS) -> pd.DataFrame:
    """Session VWAP and weighted moving averages of the future on the minute frame, each value known at the minute's end.
    vwap: from 09:30 New York each day (vwap_eth: from the 18:00 Globex open the evening before, as most futures
    platforms draw it), typical price (high + low + close) / 3 weighted by volume, from the 1-minute
    archive `bars` (ld.es_1min: indexed by bar END). The recorder has no futures volume, so without the archive
    there is no VWAP (column empty, vwap_src 'none').
    wma_<n>: linearly weighted moving average of the last n 1-minute closes (weights 1..n, newest heaviest, as
    ThinkorSwim's WMA; no reset at the day boundary): of the archive's closes (every minute, overnight included) when
    it covers the frame, else of the recorded minutes (es), which start at the map's 06:25 start; empty until n
    closes exist."""
    f = f.copy()
    f["vwap"], f["vwap_eth"], f["vwap_src"] = np.nan, np.nan, "none"
    t = f.t_ny
    use_bars = bars is not None and len(bars) and "volume" in bars
    if use_bars:
        b = bars.copy()
        b.index = b.index.tz_convert(NY)
        b = b[(b.index >= t.min() - pd.Timedelta(days=3)) & (b.index <= t.max())]
        use_bars = len(b) > 0
    if use_bars:
        hm = b.index.hour * 60 + b.index.minute
        start = b.index - pd.Timedelta(minutes=1)                 # bar start
        # cash session: bars ending 09:31..16:00, from the 09:30 open; Globex session: from 18:00 the evening before
        # to 17:00 (its trade date is the date of bar start + 6 h). A session whose first bar is missing gets no VWAP.
        for col, mask, key, first in (
                ("vwap", (hm > 9 * 60 + 30) & (hm <= 16 * 60), start.strftime("%Y-%m-%d"), 9 * 60 + 31),
                ("vwap_eth", np.ones(len(b), bool), (start + pd.Timedelta(hours=6)).strftime("%Y-%m-%d"), 18 * 60 + 1)):
            x, k = b[mask], pd.Index(key)[mask]
            if not len(x):
                continue
            pv = ((x.high + x.low + x.close) / 3 * x.volume).groupby(k).cumsum()
            v = x.volume.groupby(k).cumsum()
            vw = pv / v.where(v > 0)
            m0 = x.index.hour * 60 + x.index.minute
            begins = pd.Series(m0, index=x.index).groupby(k).transform("first")
            vw = vw.where((begins - first).abs() <= 5)            # the session's first 5 minutes must be there
            f[col] = vw.reindex(t).to_numpy()
        f.loc[f.vwap.notna(), "vwap_src"] = "1min archive"
        closes = b.close
        cover = closes.reindex(t).notna().mean()
    else:
        cover = 0.0
    for n in wmas:
        if use_bars and cover >= 0.9:
            f[f"wma_{n}"] = wma(closes, n).reindex(t).to_numpy()
        else:
            f[f"wma_{n}"] = wma(f.es, n).to_numpy()
    f["wma_src"] = "1min archive" if use_bars and cover >= 0.9 else "recorded minutes"
    return f


def greek_keys(f: pd.DataFrame) -> list[str]:
    return [k for k in GREEKS if k in f and f[k].notna().any()]


def add_returns(f: pd.DataFrame, horizons=HORIZONS, change: int = CHANGE) -> pd.DataFrame:
    """Forward / backward ES log returns (fwd_<h>m, ret_<h>m) in basis points, the forward high-low range in points
    (range_<h>m), and each greek's change over `change` minutes (d_<key>), all within one day: a gap in the minutes
    (a missing minute) leaves the value empty rather than reaching across it."""
    f = f.sort_values("t_ny").reset_index(drop=True).copy()
    g = f.groupby("day", sort=False)
    lp = np.log(f.es)

    def spans(n: int) -> pd.Series:   # the row n places away (within the day) is exactly n minutes away
        return (g.t_ny.shift(-n) - f.t_ny).dt.total_seconds().eq(n * 60)

    for h in horizons:
        ok_f, ok_b = spans(h), spans(-h)
        f[f"fwd_{h}m"] = ((np.log(g.es.shift(-h)) - lp) * 1e4).where(ok_f)
        f[f"ret_{h}m"] = ((lp - np.log(g.es.shift(h))) * 1e4).where(ok_b)
        hi = pd.concat([g.es_hi.shift(-i) for i in range(1, h + 1)], axis=1).max(axis=1)
        lo = pd.concat([g.es_lo.shift(-i) for i in range(1, h + 1)], axis=1).min(axis=1)
        f[f"range_{h}m"] = (hi - lo).where(ok_f)
    okc = spans(-change)
    for k in greek_keys(f):
        f[f"d_{k}"] = (f[k] - g[k].shift(change)).where(okc)
    return f


def _spearman(a: pd.Series, b: pd.Series) -> tuple[float, int]:
    ok = a.notna() & b.notna()
    n = int(ok.sum())
    if n < 5 or a[ok].nunique() < 2 or b[ok].nunique() < 2:
        return np.nan, n
    return float(a[ok].rank().corr(b[ok].rank())), n


def lead_lag(f: pd.DataFrame, horizons=HORIZONS, change: int = CHANGE) -> pd.DataFrame:
    """For each greek, its level and its change over `change` minutes at t against the ES return over the next 1, 5
    and 15 minutes (Spearman). Columns: greek, feature (level / change), horizon, r, n, n_eff (n over the window
    length: overlapping windows are not independent), band (1.96 / sqrt(n_eff): |r| inside it is not distinguishable
    from zero), days, verdict."""
    rows = []
    days = f.day.nunique()
    for k in greek_keys(f):
        for feat, x, w in (("level", f[k], 1), (f"change {change}m", f.get(f"d_{k}"), change)):
            if x is None:
                continue
            for h in horizons:
                r, n = _spearman(x, f[f"fwd_{h}m"])
                n_eff = n / max(h, w)
                band = 1.96 / np.sqrt(n_eff) if n_eff > 0 else np.nan
                rows.append(dict(greek=k, feature=feat, horizon=h, r=r, n=n, n_eff=round(n_eff, 1), band=band, days=days,
                                 verdict=verdict(r, band, days, n_eff)))
    return pd.DataFrame(rows)


def verdict(r: float, band: float, days: int, n_eff: float) -> str:
    if not np.isfinite(r):
        return "no data"
    if days < MIN_DAYS or n_eff < 30:
        return "too little data"
    return "outside noise band" if abs(r) > band else "within noise"


def cross_corr(f: pd.DataFrame, key: str, lags=range(-15, 16)) -> pd.DataFrame:
    """Spearman of the greek's 1-minute change with the ES 1-minute return `lag` minutes later. Positive lag: the
    greek moved first. Negative lag: price moved first. Lag 0 is largely mechanical (each greek total is computed
    at the current price, so it moves with it)."""
    g = f.groupby("day", sort=False)
    d1 = f[key] - g[key].shift(1)
    r1 = f["ret_1m"] if "ret_1m" in f else np.log(f.es / g.es.shift(1)) * 1e4
    rows = []
    for lag in lags:
        r, n = _spearman(d1, r1.groupby(f.day).shift(-lag))
        rows.append(dict(lag=lag, r=r, n=n, band=1.96 / np.sqrt(n) if n else np.nan))
    return pd.DataFrame(rows)


def _runs(sign: pd.Series, day: pd.Series) -> pd.Series:
    """A number per separate stretch of one sign (a new day starts a new stretch)."""
    return (sign.ne(sign.shift()) | day.ne(day.shift())).cumsum()


def _block(f: pd.DataFrame, mask: pd.Series, h: int) -> dict:
    x = f[mask]
    r1 = x.get("ret_1m")
    vol = float(r1.std() * np.sqrt(YEAR_MIN) / 100) if r1 is not None and r1.notna().sum() > 2 else np.nan
    return dict(minutes=int(mask.sum()), vol_ann_pct=vol,
                abs_1m_pts=float((x.es * x.ret_1m.abs() / 1e4).mean()) if "ret_1m" in x else np.nan,
                fwd_ret_bp=float(x[f"fwd_{h}m"].mean()), fwd_ret_n=int(x[f"fwd_{h}m"].notna().sum()),
                range_pts=float(x[f"range_{h}m"].mean()), up_share=float((x[f"fwd_{h}m"] > 0).mean()) if len(x) else np.nan)


def regime_stats(f: pd.DataFrame, h: int = 15) -> pd.DataFrame:
    """For each greek, ES behaviour while it is positive versus negative: minutes, share of time, separate stretches
    (episodes) and days, realised vol (1-minute returns, annualised %), mean absolute 1-minute move (points), mean
    forward return over `h` minutes (bp) and how often it was up, mean high-low range over the next `h` minutes
    (points), and a verdict on whether the sample can support a conclusion."""
    rows = []
    for k in greek_keys(f):
        sign = np.sign(f[k]).where(f[k].notna())
        runs = _runs(sign, f.day)
        for side, lab in ((1, "+"), (-1, "−")):
            m = sign.eq(side)
            ep, days = runs[m].nunique(), f.day[m].nunique()
            b = _block(f, m, h)
            enough = days >= MIN_DAYS and ep >= MIN_EPISODES
            rows.append(dict(greek=k, side=lab, share=m.sum() / max(sign.notna().sum(), 1), episodes=ep, days=days, **b,
                             verdict="enough to compare" if enough else "descriptive only"))
    return pd.DataFrame(rows)


def cell_stats(f: pd.DataFrame, h: int = 15) -> pd.DataFrame:
    """ES behaviour per gamma x vanna grid cell (the map's fast version, A)."""
    if "cell" not in f or f["cell"].isna().all():
        return pd.DataFrame()
    rows = []
    runs = _runs(f["cell"].fillna(""), f.day)
    for lab, x in f[f["cell"].notna()].groupby("cell"):
        m = f["cell"].eq(lab)
        rows.append(dict(cell=lab, kind=cell_kind(lab), share=m.mean(), episodes=runs[m].nunique(), days=f.day[m].nunique(),
                         **_block(f, m, h)))
    return pd.DataFrame(rows).sort_values("minutes", ascending=False, ignore_index=True)


def sample_note(f: pd.DataFrame) -> str:
    d = f.day.nunique()
    return (f"{len(f):,} minutes over {d} day{'s' if d != 1 else ''}. "
            + ("That is too little to conclude anything: treat every number below as a description of these days only. "
               f"The verdict columns turn on at {MIN_DAYS}+ separate days." if d < MIN_DAYS else
               "Overlapping windows are counted at n / window length; still check any finding on later days."))


def synthetic_recording(root: Path, days=("2026-12-15", "2026-12-16", "2026-12-17"), symbol: str = "SPX", step_s: int = 5,
                        seed: int = 7) -> Path:
    """Write SYNTHETIC recorder files (snap and term_exp, only the columns frame() reads, plus <FUT>_1min.parquet with
    made-up volume in `root` itself, for archive=root) for testing the report
    without real data. The made-up rules: net gamma follows ES against a drifting gamma flip; ES moves about twice
    as much below the flip; vanna turns on a vanna flip; IV falls as ES rises; the grid cell follows the 15-minute
    ES and IV changes as greek_matrix.cell does. Nothing here is market data."""
    from quant.live.greek_matrix import cell
    rng = np.random.default_rng(seed)
    root = Path(root)
    px = 6850.0
    bars = []
    for day in days:
        t0 = pd.Timestamp(f"{day} 09:30", tz=NY)
        n = int(6.5 * 3600 / step_s)
        ts = t0 + pd.to_timedelta(np.arange(1, n + 1) * step_s, unit="s")
        flip = px - rng.uniform(-25, 25)
        vflip = px + rng.uniform(-40, 40)
        es, gam, flips, iv = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
        iv0 = 15 + rng.uniform(-2, 2)
        for i in range(n):
            flip += rng.normal(0, 0.15)
            g = np.tanh((px - flip) / 12)
            sd = 0.35 * (1.0 if g >= 0 else 2.0) * np.sqrt(step_s / 5)
            px += rng.normal(0, sd) - (0.002 * (px - flip) if g > 0 else 0.0)
            es[i], gam[i], flips[i] = px, g, flip
            iv[i] = iv0 - 0.06 * (px - es[0]) + rng.normal(0, 0.05)
        vanna = np.tanh((es - vflip) / 20)
        mins = np.arange(n) * step_s / 60
        snap = pd.DataFrame(dict(
            symbol=symbol, snap_id=np.arange(n) + 1, t_snap_ny=ts, t_recv_utc=ts.tz_convert("UTC"), fut_src="request",
            futLast=es.round(2), basis=12.0, ratio=1.0, spot=(es - 12).round(2), fut_flip=(flips + rng.normal(0, 2, n)).round(2),
            net=(gam * 4e9 * (1 + mins / 390) + rng.normal(0, 2e8, n)), vex=vanna * 6e8 + rng.normal(0, 5e7, n),
            chx=-2e8 * np.sin(mins / 120) + rng.normal(0, 2e7, n), vgx=3e8 * np.tanh((es - es.mean()) / 30) + rng.normal(0, 3e7, n),
            dxx=-1.5e10 * np.tanh((es - flips) / 40) + rng.normal(0, 5e8, n), thx=-(1e7 + 5e6 * gam) + rng.normal(0, 1e6, n),
            gv_iv_now=iv.round(3), gv_gamma_flip_all_expiries_level=(flips - 8).round(2),
            gv_vanna_flip_all_expiries_level=vflip))
        k = 15 * 60 // step_s
        labels, cp, cw = [], [], []
        for i in range(n):
            if i < k:
                labels.append(None), cp.append(np.nan), cw.append(None)
                continue
            p, v = (1 if es[i] >= es[i - k] else -1), (1 if iv[i] >= iv[i - k] else -1)
            labels.append(cell(gam[i], vanna[i], p, v)["label"]), cp.append(float(p))
            cw.append(bool(abs(es[i] / es[i - k] - 1) < 0.0005))
        snap["gv_cell_label"], snap["gv_cur_price"], snap["gv_cur_weak"] = labels, cp, cw
        every = 60 // step_s
        tr = snap.iloc[::every]
        term = pd.DataFrame(dict(
            expiry="ALL", symbol=symbol, t_recv_utc=tr.t_recv_utc.to_numpy(), t_snap_ny=tr.t_snap_ny.to_numpy(), spot=tr.spot.to_numpy(),
            gex=tr.net.to_numpy() * 2.2, vanna=tr.vex.to_numpy() * 3, charm=tr.chx.to_numpy() * 1.5, vega=tr.vgx.to_numpy() * 4,
            dex=tr.dxx.to_numpy() * 1.8, theta=tr.thx.to_numpy() * 1.3, gamma_flip=tr.gv_gamma_flip_all_expiries_level.to_numpy() - 12,
            vanna_flip=vflip - 12))
        m = snap.set_index(snap.t_snap_ny.dt.floor("1min")).futLast   # a SYNTHETIC 1-minute archive with volume
        ob = m.groupby(level=0).agg(["first", "max", "min", "last"]).set_axis(["open", "high", "low", "close"], axis=1)
        ob["volume"] = rng.integers(500, 4000, len(ob)).astype(float)
        bars.append(ob)
        for stream, df in (("snap", snap), ("term_exp", term)):
            d = root / stream / symbol / day
            d.mkdir(parents=True, exist_ok=True)
            for hh, part in df.groupby(df.t_recv_utc.dt.tz_convert(NY).dt.hour):
                part.to_parquet(d / f"{hh:02d}.parquet", index=False)
    fut = ld.FUTURE.get(symbol, "ES")
    pd.concat(bars).rename_axis("datetime").to_parquet(root / f"{fut}_1min.parquet")   # archive=root reads it
    return root
