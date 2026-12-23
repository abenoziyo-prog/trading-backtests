"""Read the live map's recorded snapshots (quant.live.recorder) and line them up with ES prices for research.

    from quant.live import livedata as ld
    snap = ld.read("snap", "SPX", "2026-12-15")                 # one row per 0DTE snapshot, about every second
    k = ld.read("strikes0", "SPX", "2026-12-15")                # per strike of today's expiry, every snapshot
    p = ld.panel("SPX", "2026-12-15", every="1s", horizons=(60, 300))   # features + ES price + forward ES returns
    g = ld.strike_panel("SPX", "2026-12-15", "vanna", every="1min")     # time x strike matrix of one column
    bars = ld.es_1min("ES")                                     # the 1-minute archive (bots/schwab_archiver.py)

Times. Every recorded row has t_recv_utc: when the snapshot's numbers were known. Prices are joined on that time
with the last price at or before it (pandas merge_asof, direction backward), so nothing from the future leaks into a
row. Forward returns (fwd_ret_<h>s) are the targets: log(ES at t + h) - log(ES at t), the ES price at t + h again being
the last one known at that moment.

ES price, finest first ("auto"):
  quotes    fut_quotes: every quote of the future as it arrived (only for runs with --stream)
  snap      the future's price at every snapshot. fut_src says where it came from: request (the newest 1-minute
            candle's close; its time is fut_px_t), stream, or index+basis (in cash hours between two requests the
            map uses the index price in the chain plus the basis: as fine as the snapshots, off by the basis noise)
  1min      data/schwab/<SYM>_1min.parquet, a bar's close taken at its end (bar start + 1 minute)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
# the recorder's folder: where the map runs (data/schwab/gex/rec), or on the Mac the copy that
# scripts/pull_from_vm.sh brings from the cloud server (data/schwab/gex_cloud/rec) when there is no local one
REC = next((p for p in (ROOT / "data" / "schwab" / "gex" / "rec", ROOT / "data" / "schwab" / "gex_cloud" / "rec") if p.exists()),
           ROOT / "data" / "schwab" / "gex" / "rec")
ARCHIVE = ROOT / "data" / "schwab"
FUTURE = {"SPX": "ES", "SPY": "ES", "NDX": "NQ", "QQQ": "NQ"}
# snap columns used as features by default in panel(): the page's numbers that move during the day
FEATURES = ["net", "flip", "callWall", "putWall", "fut_flip", "fut_callWall", "fut_putWall", "cg", "pg", "vex", "chx", "dxx",
            "vgx", "thx", "callVol", "putVol", "spot", "basis", "term_tot_gx", "term_tot_vx", "term_tot_ch", "term_tot_dx",
            "term_tot_vg", "term_tot_th"]


def days_of(start, end=None) -> list[str]:
    a = pd.Timestamp(start).date()
    b = pd.Timestamp(end).date() if end is not None else a
    return [f"{d:%Y-%m-%d}" for d in pd.date_range(a, b, freq="D")]


def files(stream: str, symbol: str, start, end=None, root: Path = REC) -> list[Path]:
    """The parquet files of one stream and symbol over the days start..end (New York dates)."""
    sym = symbol.replace("$", "").replace("/", "")
    return [f for d in days_of(start, end) for f in sorted((Path(root) / stream / sym / d).glob("*.parquet"))]


def read(stream: str, symbol: str, start, end=None, columns: list[str] | None = None, root: Path = REC,
         greeks: bool = True) -> pd.DataFrame:
    """One recorded stream over the days start..end, in time order (t_recv_utc). Empty when nothing was recorded.
    strikes0 comes with the dealer exposures per strike (strike_greeks) unless `greeks` is False or `columns` is given."""
    if stream == "strikes0" and greeks and columns is None:
        return strike_greeks(read(stream, symbol, start, end, root=root, greeks=False))
    fs = files(stream, symbol, start, end, root)
    if not fs:
        return pd.DataFrame()
    parts = [pd.read_parquet(f, columns=columns) for f in fs]
    df = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else parts[0]
    keys = [k for k in ("t_recv_utc", "strike", "expiry") if k in df]
    return df.sort_values(keys, kind="stable", ignore_index=True) if keys else df


def strike_greeks(k: pd.DataFrame) -> pd.DataFrame:
    """strikes0 rows with the map's per-strike dealer exposures added: call_gex, put_gex, dex, vanna, charm, vega,
    theta, exactly as quant.live.gex.strike_table computes them (Black-Scholes, zero rates, from each side's IV, at
    the row's `spot` and snapshot time t_snap_ny; a side without open interest or IV adds nothing)."""
    from quant.live.gex import YEAR_MIN, bs_greeks
    if k.empty:
        return k
    k = k.copy()
    t_ny = k.t_snap_ny.dt.tz_convert("America/New_York")
    close = pd.to_datetime(k.expiry).dt.tz_localize("America/New_York") + pd.Timedelta(hours=16)
    mins = (close - t_ny).dt.total_seconds().to_numpy() / 60
    alive = mins > 0
    t = np.maximum(mins, 15.0) / YEAR_MIN
    spot = k.spot.to_numpy(float)
    mult = k["multiplier"].to_numpy(float) if "multiplier" in k else 100.0
    out = {g: np.zeros(len(k)) for g in ("call_gex", "put_gex", "dex", "vanna", "charm", "vega", "theta")}
    for tag, sign, call in (("c", 1.0, True), ("p", -1.0, False)):
        oi = k[f"{'call' if call else 'put'}_oi"].to_numpy(float)
        iv = k[f"{tag}_iv"].to_numpy(float) if f"{tag}_iv" in k else np.full(len(k), np.nan)
        ok = alive & (oi > 0) & np.isfinite(iv) & (k.strike.to_numpy(float) > 0)
        if not ok.any():
            continue
        g = bs_greeks(spot[ok], k.strike.to_numpy(float)[ok], iv[ok], t[ok], np.full(ok.sum(), call))
        pos = sign * oi[ok] * (mult[ok] if np.ndim(mult) else mult)
        s = spot[ok]
        out["call_gex" if call else "put_gex"][ok] += pos * g["gamma"] * s ** 2 * 0.01
        out["dex"][ok] += pos * g["delta"] * s
        out["vanna"][ok] += pos * g["vanna"] * s
        out["charm"][ok] += pos * g["charm"] / 24.0 * s
        out["vega"][ok] += pos * g["vega"]
        out["theta"][ok] += pos * g["theta"] / 24.0
    return k.assign(**out)


def recorded_1min(future: str = "ES", rec: Path = REC) -> pd.DataFrame:
    """The future's 1-minute candles saved by the live map (recorder stream fut_bars), in the archive's layout: index
    = bar START (New York), columns open, high, low, close, volume. The last complete version of each minute is kept
    (a minute seen only while it was still forming is left out). Empty when nothing was recorded."""
    d = Path(rec) / "fut_bars" / future.strip("/")
    fs = sorted(d.glob("*/*.parquet")) if d.exists() else []
    if not fs:
        return pd.DataFrame()
    b = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    b = b[b.complete.astype(bool)].sort_values("t_recv_utc", kind="stable").drop_duplicates("bar_start_ny", keep="last")
    b = b.set_index(pd.DatetimeIndex(b.bar_start_ny).tz_convert("America/New_York")).sort_index()
    b.index.name = "t_ny"
    return b[["open", "high", "low", "close", "volume"]].astype(float)


def bars_1min(future: str = "ES", archive: Path | None = ARCHIVE, rec: Path | None = None) -> pd.DataFrame:
    """1-minute bars of the future (index = bar START, New York): the bars the live map recorded (`rec`), with the
    file <archive>/<future>_1min.parquet (Yahoo or Schwab archiver) filling minutes the recorder does not have.
    Recorded bars win where both exist. Empty when neither has anything."""
    parts = []
    if rec is not None:
        r = recorded_1min(future, rec)
        if len(r):
            parts.append(r.assign(src="recorded"))
    f = Path(archive) / f"{future.strip('/')}_1min.parquet" if archive is not None else None
    if f is not None and f.exists():
        a = pd.read_parquet(f)
        idx = a.index if a.index.tz is not None else a.index.tz_localize("America/New_York")
        a.index = idx.tz_convert("America/New_York")
        parts.append(a[["open", "high", "low", "close", "volume"]].astype(float).assign(src="archive"))
    if not parts:
        return pd.DataFrame()
    b = pd.concat(parts)
    b = b[~b.index.duplicated(keep="first")].sort_index()
    b.index.name = "t_ny"
    return b


def es_1min(future: str = "ES", root: Path = ARCHIVE, rec: Path | None = None) -> pd.DataFrame:
    """The 1-minute bars of the future (bars_1min: recorded by the live map when `rec` is given, the archive file
    filling gaps), indexed by the bar's END in UTC (a bar's close is known only then), with the bar start kept as
    `bar_start_ny`. Empty when there are none."""
    b = bars_1min(future, root, rec)
    if b.empty:
        return b
    b["bar_start_ny"] = b.index
    b.index = (b.index + pd.Timedelta(minutes=1)).tz_convert("UTC")
    b.index.name = "t_utc"
    return b


def es_prices(symbol: str, start, end=None, source: str = "auto", implied: bool = True, root: Path = REC,
              archive: Path = ARCHIVE) -> pd.DataFrame:
    """The future's price as a time series: columns t_utc, es, es_src (quotes / request / stream / index+basis / 1min).
    `implied=False` drops the index+basis readings of the snap stream (keeps only prices the future itself traded)."""
    fut = FUTURE.get(symbol.replace("$", ""), "ES")
    if source in ("auto", "quotes"):
        q = read("fut_quotes", fut, start, end, root=root)
        if len(q) and q["last"].notna().any():
            q = q[q["last"].notna()]
            return pd.DataFrame(dict(t_utc=q.t_recv_utc, es=q["last"].astype(float), es_src="quotes")).reset_index(drop=True)
        if source == "quotes":
            return pd.DataFrame(columns=["t_utc", "es", "es_src"])
    if source in ("auto", "snap"):
        s = read("snap", symbol, start, end, columns=["t_recv_utc", "futLast", "fut_src"], root=root)
        if len(s):
            if not implied:
                s = s[s.fut_src != "index+basis"]
            return pd.DataFrame(dict(t_utc=s.t_recv_utc, es=s.futLast.astype(float), es_src=s.fut_src)).dropna(subset=["es"]).reset_index(drop=True)
        if source == "snap":
            return pd.DataFrame(columns=["t_utc", "es", "es_src"])
    b = es_1min(fut, archive)
    if b.empty:
        return pd.DataFrame(columns=["t_utc", "es", "es_src"])
    lo = pd.Timestamp(days_of(start, end)[0], tz="America/New_York")
    hi = pd.Timestamp(days_of(start, end)[-1], tz="America/New_York") + pd.Timedelta(days=1)
    b = b[(b.index >= lo) & (b.index < hi)]
    return pd.DataFrame(dict(t_utc=b.index, es=b.close.astype(float), es_src="1min")).reset_index(drop=True)


def _asof(left: pd.DataFrame, right: pd.DataFrame, on_right: str, prefix: str = "", tolerance=None) -> pd.DataFrame:
    """For each time in left.t_utc, the last row of `right` known at or before it (and how old it is, in seconds)."""
    if right.empty:
        return left
    r = right.rename(columns={c: prefix + c for c in right.columns if c != on_right}).sort_values(on_right)
    r = r.assign(**{f"{prefix}age_s": 0.0}).rename(columns={on_right: "_t"})
    m = pd.merge_asof(left.sort_values("t_utc"), r.assign(_tr=r["_t"]), left_on="t_utc", right_on="_t", direction="backward",
                      tolerance=tolerance)
    m[f"{prefix}age_s"] = (m["t_utc"] - m["_tr"]).dt.total_seconds()
    return m.drop(columns=["_t", "_tr"])


def panel(symbol: str, start, end=None, every: str = "1s", features: list[str] | None = None, es: str = "auto",
          horizons=(60, 300, 900), term: bool = True, csv: list[Path] | None = None, root: Path = REC,
          archive: Path = ARCHIVE) -> pd.DataFrame:
    """One row every `every` from the first to the last snapshot of each day: the snapshot features known at that
    moment (snap_age_s: how old), the all-expiries totals (term_*), the ES price (es, es_src, es_age_s), the forward
    ES log returns over `horizons` seconds (fwd_ret_<h>s, the targets) and the backward ones (ret_<h>s).
    `csv`: further files with an `asof` column (New York time, e.g. gex_live.csv or a grid log) joined the same way."""
    snap = read("snap", symbol, start, end, root=root)
    if snap.empty:
        return pd.DataFrame()
    cols = [c for c in (features or FEATURES) if c in snap]
    keep = ["t_recv_utc", "snap_id", "fut_src", "regime", "expiry"] + [c for c in snap.columns if c.startswith("gv_cur") or c == "gv_cell_label"]
    s = snap[[c for c in dict.fromkeys(keep + cols) if c in snap]]
    grid = []
    for _, d in snap.groupby(snap.t_recv_utc.dt.tz_convert("America/New_York").dt.date):
        grid.append(pd.date_range(d.t_recv_utc.min().ceil(every), d.t_recv_utc.max().floor(every), freq=every))
    out = pd.DataFrame(dict(t_utc=grid[0].append(grid[1:]).tz_convert("UTC") if len(grid) > 1 else grid[0].tz_convert("UTC")))
    out = _asof(out, s, "t_recv_utc", "", tolerance=pd.Timedelta(minutes=2)).rename(columns={"age_s": "snap_age_s"})
    if term:
        t = read("term_exp", symbol, start, end, root=root)
        if len(t):
            t = t[t.expiry == "ALL"]
            t = t[["t_recv_utc"] + [c for c in ("gex", "dex", "vanna", "charm", "vega", "theta") if c in t]]
            out = _asof(out, t, "t_recv_utc", "all_", tolerance=pd.Timedelta(minutes=5))
    px = es_prices(symbol, start, end, es, root=root, archive=archive)
    if len(px):
        out = _asof(out, px.rename(columns={"t_utc": "t_px"}), "t_px", "",
                    tolerance=pd.Timedelta(minutes=2)).rename(columns={"age_s": "es_age_s"})
        p = px.rename(columns={"t_utc": "t_px", "es": "_es"})[["t_px", "_es"]].sort_values("t_px")
        for h in horizons:
            for sign, name in ((1, f"fwd_ret_{h}s"), (-1, f"ret_{h}s")):
                q = pd.merge_asof(out[["t_utc"]].assign(t=out.t_utc + pd.Timedelta(seconds=sign * h)).sort_values("t"), p,
                                  left_on="t", right_on="t_px", direction="backward")
                v = np.log(q["_es"].to_numpy() / out["es"].to_numpy()) if sign > 0 else np.log(out["es"].to_numpy() / q["_es"].to_numpy())
                out[name] = v
            # a forward price beyond the last one recorded is unknown, not flat
            last = p.t_px.max()
            out.loc[out.t_utc + pd.Timedelta(seconds=h) > last, f"fwd_ret_{h}s"] = np.nan
    for f in csv or []:
        x = pd.read_csv(f)
        if "asof" not in x:
            continue
        x["t_x"] = pd.to_datetime(x.pop("asof"), utc=True)
        out = _asof(out, x, "t_x", Path(f).stem + "_", tolerance=pd.Timedelta(minutes=5))
    out["t_ny"] = out.t_utc.dt.tz_convert("America/New_York")
    return out


def strike_panel(symbol: str, start, column: str = "vanna", every: str = "1min", end=None, root: Path = REC) -> pd.DataFrame:
    """Time x strike matrix of one strikes0 column (call_gex, put_gex, dex, vanna, charm, vega, theta, call_oi, put_oi,
    call_volume, put_volume, c_iv, p_iv, ...): the last value in each `every` bucket, labelled by the bucket's END
    (the moment it was known), New York time."""
    greek = column in ("call_gex", "put_gex", "dex", "vanna", "charm", "vega", "theta")
    k = read("strikes0", symbol, start, end, columns=None if greek else ["t_recv_utc", "strike", column], root=root)
    if k.empty:
        return pd.DataFrame()
    k["t"] = k.t_recv_utc.dt.tz_convert("America/New_York").dt.floor(every) + pd.Timedelta(every)
    return k.pivot_table(index="t", columns="strike", values=column, aggfunc="last").sort_index()


def correlations(p: pd.DataFrame, features: list[str] | None = None, method: str = "spearman") -> pd.DataFrame:
    """Correlation of each feature's level and its change over each backward window with each forward ES return in
    `p` (panel()). A first look only: overlapping windows inflate significance, so judge any finding on separate days."""
    fwd = [c for c in p if c.startswith("fwd_ret_")]
    feats = [c for c in (features or FEATURES) if c in p and pd.api.types.is_numeric_dtype(p[c])]
    def corr(a: pd.Series, b: pd.Series) -> float:   # Spearman = Pearson on ranks (no scipy needed)
        ok = a.notna() & b.notna()
        if ok.sum() < 3:
            return np.nan
        a, b = a[ok], b[ok]
        return a.rank().corr(b.rank()) if method == "spearman" else a.corr(b)

    rows = {}
    dt = max(pd.Series(p.t_utc).diff().dt.total_seconds().median(), 1e-9)
    for f in feats:
        rows[f] = {t: corr(p[f], p[t]) for t in fwd}
        for t in fwd:
            h = int(t[len("fwd_ret_"):-1])
            rows.setdefault(f"d_{f}_{h}s", {})[t] = corr(p[f].diff(max(1, int(round(h / dt)))), p[t])
    return pd.DataFrame(rows).T
