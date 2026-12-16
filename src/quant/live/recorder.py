"""Every live-map snapshot, saved in full for research (bots/gex_live.py --record, on by default).

The page and the CSVs keep only a summary (gex_live.csv, one row per snapshot) and one chain a minute. This module
keeps everything a snapshot computed, at every snapshot, so that the dealer positioning can be lined up with ES
price action second by second. Read it back with quant.live.livedata (or scripts/load_live_data.py).

Streams (one folder each), under data/schwab/gex/rec/<stream>/<SYMBOL>/<YYYY-MM-DD>/ (New York date):

  snap          one row per 0DTE snapshot (about every 0.6-1.1 s): the timestamps, the future's price and where it
                came from, the index quote (last, bid, ask, quote time), the basis, and every number the page shows
                (net gamma, flip, walls on the index and on the future, totals of vanna / charm / delta / vega /
                theta, volume, open interest, today's ATM IV) plus the gamma x vanna grid's current cell
  strikes0      the same snapshots, one row per strike of today's expiry within --record-band of the price: open
                interest and volume per side, each side's IV, bid, ask and mark, and the price the greeks were
                computed at. livedata.read() adds the dealer gamma (calls, puts), delta, vanna, charm, vega and theta
                exposure per strike, recomputed exactly as the map computes them (strike_table)
  term_exp      one row per expiry per all-expiries fetch (about every 60 s), plus one row 'ALL' with the totals:
                dealer gamma, delta, vanna, charm, vega, theta, open interest, ATM IV, days to expiry
  term_strike   per strike, all expiries added up, at every all-expiries fetch
  term_chain    the raw contracts of every all-expiries fetch (IV, bid, ask, Schwab greeks, OI, volume per contract):
                quant.live.gex.exposures() recomputes any greek from it
  page          once a minute: the whole page data as JSON (everything drawn, including the text), to replay a view
  fut_quotes    with --stream only: every quote message of the future (last, bid, ask), stamped when it arrived
  fut_bars      the future's 1-minute candles (open, high, low, close, volume) from the price requests the map makes
                anyway (each returns the last 20 minutes), plus a backfill of the last BACKFILL_DAYS days when the map
                starts. A candle is written again only when it changed; `complete` is False for the minute still
                forming. livedata.recorded_1min() keeps the last complete version of each minute.

Every row carries the same clock columns, so the streams join on time:
  t_snap_ny     the snapshot's own clock (the `asof` of gex_live.csv, there cut to the second), New York
  t_sent_utc    when the requests of the snapshot went out
  t_recv_utc    when the last answer was in: the moment the numbers were known (join prices on this one)
  t_sent_ny, t_recv_ny   the same two in New York time
  snap_id       a counter per symbol and run (term streams: one per fetch), to join snap and strikes0

Writing never holds up the map: the loop only puts references on a queue. A background thread builds the rows,
writes one part file per stream every `flush_s` seconds (<HH>-<MMSS>.parquet, zstd) and, once an hour is over,
merges its parts into <HH>.parquet, so no big file is ever rewritten. close() writes what is left and merges.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")
UTC = timezone.utc
FLUSH_S = 60.0     # seconds between part files
BAND = 0.05        # share of the price each side of it kept in strikes0 (0 = every strike)
STREAMS = ("snap", "strikes0", "term_exp", "term_strike", "term_chain", "fut_quotes", "page", "fut_bars")
BACKFILL_DAYS = 15  # days of 1-minute candles of the future recorded when the map starts (one request per future)
BAR_KEEP_S = 3 * 3600   # how long a candle's last written version is remembered (to skip unchanged rewrites)
PAGE_EVERY = 60.0   # seconds between full copies of the page data (stream `page`)
SIDE_COLS = ("iv", "bid", "ask", "mark")   # per side and strike in strikes0, with open interest and volume
# page keys that are text meant for reading, not numbers: left out of the snap rows
SKIP_M = {"prev", "clock", "day", "prevClock"}   # page keys left out of the snap rows: the clock in words, and
                                                  # the previous snapshot's values (the row before holds them)
TEXT_MAX = 40      # longer text values of the grid (sentences) are left out


def folder(symbol: str) -> str:
    return symbol.replace("/", "").replace("$", "")


def _t(x: datetime | None) -> pd.Timestamp | None:
    return None if x is None else pd.Timestamp(x).tz_convert(UTC) if pd.Timestamp(x).tzinfo else pd.Timestamp(x, tz=UTC)


def clock(now: datetime, sent: datetime | None, recv: datetime | None) -> dict:
    """The clock columns every row carries (see the module text)."""
    s, r = _t(sent or now), _t(recv or sent or now)
    return dict(t_snap_ny=pd.Timestamp(now).tz_convert(NY), t_sent_utc=s, t_recv_utc=r,
                t_sent_ny=s.tz_convert(NY), t_recv_ny=r.tz_convert(NY))


def flat(d: dict | None, prefix: str = "", out: dict | None = None, skip=(), text_max: int | None = TEXT_MAX,
         keep_none: bool = False) -> dict:
    """Scalar leaves of a nested dict as one flat row (`a.b` -> `a_b`); lists (and text longer than `text_max`) are
    left out, numbers become floats so a column keeps one type across rows. None is left out unless `keep_none` (a
    missing value is empty in the file), so that a key that is None at one snapshot and a dict at another makes no
    stray column."""
    out = {} if out is None else out
    for k, v in (d or {}).items():
        if k in skip:
            continue
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flat(v, key + "_", out, text_max=text_max)
        elif isinstance(v, (bool, np.bool_)):
            out[key] = bool(v)
        elif isinstance(v, (int, float, np.integer, np.floating)):
            out[key] = float(v)
        elif isinstance(v, str) and (text_max is None or len(v) <= text_max):
            out[key] = v
        elif v is None and keep_none:
            out[key] = None
    return out


def underlying_quote(u: dict | None) -> dict:
    """The index quote of a chain answer (Schwab's `underlying` block): last, bid, ask, mark, volume and its times."""
    u = u or {}
    out = {f"idx_{k}": (float(u[k]) if u.get(k) is not None else None) for k in ("last", "bid", "ask", "mark", "totalVolume")}
    for k in ("quoteTime", "tradeTime"):
        v = u.get(k)
        out[f"idx_{k}_utc"] = pd.Timestamp(int(v), unit="ms", tz=UTC) if v else None
    return out


def snap_row(symbol: str, sid: int, ck: dict, data: dict, extra: dict) -> pd.DataFrame:
    """One `snap` row: the clock, `extra` (price source, quote, basis reading...) and every number on the page."""
    m = data["M"]
    row = dict(symbol=symbol, snap_id=sid, **ck, **extra)
    flat(m, "", row, SKIP_M, text_max=None, keep_none=True)
    a, b = float(m.get("ratio") or 1.0), float(m.get("basis") or 0.0)
    for k in ("flip", "callWall", "putWall"):   # the levels on the future, as the page draws them
        row[f"fut_{k}"] = None if m.get(k) is None else round(float(m[k]) * a + b, 2)
    # the gamma x vanna grid and the greek combinations: every number and label of the section, its sentences as text
    for name, gv in grids(data).items():
        flat(gv, f"{name}_", row, text_max=None)   # cur, px, iv, flows, read, stable (version B) ... ; lists below
        cells = {(c.get("price"), c.get("vol")): c for c in gv.get("cells") or []}
        for tag, cur in (("cell", gv.get("cur")), ("stable_cell", (gv.get("stable") or {}).get("cur"))):
            c = cells.get(((cur or {}).get("price"), (cur or {}).get("vol")))   # the highlighted cell's own text
            if c:
                flat({k: v for k, v in c.items() if k not in ("price", "vol")}, f"{name}_{tag}_", row, text_max=None)
        for (p, v), c in cells.items():   # all four cells: what each would mean, given the gamma and vanna signs
            flat({k: x for k, x in c.items() if k not in ("price", "vol")},
                 f"{name}_cells_{'up' if p == 1 else 'down'}_vol{'up' if v == 1 else 'down'}_", row, text_max=None)
        for key in ("combos", "levels"):   # named entries: the greek combinations, the flip levels on the future
            for e in gv.get(key) or []:
                if isinstance(e, dict):
                    flat({k: x for k, x in e.items() if k != "name"}, f"{name}_{slug(str(e.get('name', '')))}_", row, text_max=None)
    row["notes"] = " | ".join(data.get("notes") or [])
    t = data.get("T") or {}
    flat({k: v for k, v in t.items() if k not in ("R", "X", "H")}, "term_", row, text_max=None)   # the all-expiries tiles as last fetched
    return pd.DataFrame([row])


def grids(data: dict) -> dict[str, dict]:
    """The grid sections of the page data: GV, and any further version (a key starting with GV, e.g. GV2)."""
    return {k.lower(): v for k, v in data.items() if k.startswith("GV") and isinstance(v, dict)}


def slug(text: str) -> str:
    """'Gamma × time (charm)' -> 'gamma_time_charm'."""
    out = "".join(ch.lower() if ch.isalnum() else "_" for ch in text)
    return "_".join(p for p in out.split("_") if p)


def strikes_rows(symbol: str, sid: int, ck: dict, table: pd.DataFrame, c: pd.DataFrame, expiry, spot: float,
                 band: float) -> pd.DataFrame:
    """`strikes0` rows: per strike of today's expiry within `band` of `spot`, the inputs of the map's greeks (open
    interest as the map used it, volume, and each side's IV, bid, ask and mark) and the price they were computed at.
    The dealer exposures (strike_table's call_gex, put_gex, dex, vanna, charm, vega, theta) are not stored: they
    follow exactly from these columns (quant.live.livedata.strike_greeks recomputes them), and storing them made the
    file four times larger. float32 keeps it small; strikes and counts stay exact."""
    t = table
    if band > 0 and len(t):
        t = t[(t.index >= spot * (1 - band)) & (t.index <= spot * (1 + band))]
    if t.empty:
        return pd.DataFrame()
    out = t[["call_oi", "put_oi", "call_volume", "put_volume"]].astype("float32").rename_axis("strike").reset_index()
    out["strike"] = out["strike"].astype("float64")
    if c is not None and len(c) and expiry is not None:
        x = c[(c.expiry == expiry) & c.strike.isin(t.index)]
        for side, tag in (("CALL", "c"), ("PUT", "p")):
            s = x[x.put_call == side].groupby("strike")[[k for k in SIDE_COLS if k in x]].mean()
            s.columns = [f"{tag}_{k}" for k in s.columns]
            out = out.merge(s.astype("float32"), left_on="strike", right_index=True, how="left")
        out["multiplier"] = np.float32(x.multiplier.iloc[0] if len(x) and "multiplier" in x else 100.0)
    for k, v in ck.items():
        out[k] = v
    out["symbol"], out["snap_id"], out["spot"], out["expiry"] = symbol, sid, float(spot), str(expiry)[:10]
    return out


def term_rows(symbol: str, fid: int, ck: dict, c: pd.DataFrame, g: dict, spot: float) -> dict[str, pd.DataFrame]:
    """The three term streams of one all-expiries fetch (term_greeks() result `g`, contracts `c`)."""
    head = dict(symbol=symbol, fetch_id=fid, spot=float(spot), **ck)
    ex = g["expiries"].rename_axis("expiry").reset_index()
    ex["expiry"] = ex["expiry"].astype(str).str[:10]
    tot = dict(expiry="ALL", **{k: v for k, v in g["totals"].items()},
               **{f"check_{k}": v for k, v in (g.get("check") or {}).items()},   # the comparison with Schwab's greeks
               **{k: v for k, v in (g.get("flips") or {}).items()})               # gamma_flip, vanna_flip, vanna_above (index)
    ex = pd.concat([ex, pd.DataFrame([tot])], ignore_index=True)
    st = g["strikes"].astype("float64").rename_axis("strike").reset_index()
    raw = c.copy()
    num = raw.select_dtypes("number").columns.difference(["strike"])
    raw[num] = raw[num].astype("float32")
    out = {}
    for name, df in (("term_exp", ex), ("term_strike", st), ("term_chain", raw)):
        for k, v in head.items():
            df[k] = v
        out[name] = df
    return out


class Recorder:
    """The background writer (see the module text). Thread-safe: put() may be called from any thread."""

    def __init__(self, root: Path, flush_s: float = FLUSH_S, band: float = BAND, start: bool = True):
        self.root, self.flush_s, self.band = Path(root), float(flush_s), float(band)
        self.q: queue.Queue = queue.Queue()
        self.buf: dict[tuple[str, str, str], list[pd.DataFrame]] = {}
        self.ids: dict[tuple[str, str], int] = {}
        self.errors = 0
        self.last_error: str | None = None
        self.written = 0   # bytes written in part files
        self.page_at: dict[str, float] = {}
        self.bar_seen: dict[str, dict[int, tuple]] = {}   # per symbol: candle start (ms) -> last written values
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="recorder", daemon=True) if start else None
        if self._thread:
            self._thread.start()

    def next_id(self, stream: str, symbol: str) -> int:
        with self._lock:
            k = (stream, symbol)
            self.ids[k] = self.ids.get(k, 0) + 1
            return self.ids[k]

    # -- what the live loop calls: cheap, the work happens in the writer thread -------------------------------------
    def snapshot(self, symbol: str, now: datetime, sent: datetime | None, recv: datetime | None, data: dict,
                 c: pd.DataFrame | None, table: pd.DataFrame | None, extra: dict | None = None) -> None:
        sid = self.next_id("snap", symbol)
        self.q.put(("snap", symbol, now, sid, sent, recv, data, c, table, dict(extra or {})))

    def term(self, symbol: str, now: datetime, sent: datetime | None, recv: datetime | None, c: pd.DataFrame, g: dict,
             spot: float) -> None:
        self.q.put(("term", symbol, now, self.next_id("term", symbol), sent, recv, c, g, float(spot)))

    def quote(self, symbol: str, recv: datetime, last: float | None, bid: float | None, ask: float | None) -> None:
        self.q.put(("quote", symbol, recv, last, bid, ask))

    def bars(self, symbol: str, recv: datetime, candles: list[dict]) -> None:
        """Schwab price-history candles of the future (dicts with datetime in ms, open, high, low, close, volume)."""
        if candles:
            self.q.put(("bars", symbol, recv, list(candles)))

    # -- the writer thread ------------------------------------------------------------------------------------------
    def _build(self, item) -> list[tuple[str, str, datetime, pd.DataFrame]]:
        kind, symbol = item[0], folder(item[1])
        if kind == "snap":
            _, _, now, sid, sent, recv, data, c, table, extra = item
            ck = clock(now, sent, recv)
            out = [("snap", symbol, now, snap_row(symbol, sid, ck, data, extra))]
            ts = pd.Timestamp(now).timestamp()
            if ts - self.page_at.get(symbol, -1e18) >= PAGE_EVERY:   # the whole page as JSON, once a minute
                self.page_at[symbol] = ts
                out.append(("page", symbol, now, pd.DataFrame([dict(symbol=symbol, snap_id=sid, **ck,
                                                                     data=json.dumps(data, default=str, separators=(",", ":")))])))
            m = data["M"]
            if table is not None and m.get("spot") is not None:
                s = strikes_rows(symbol, sid, ck, table, c, m.get("expiry"), float(m["spot"]), self.band)
                if len(s):
                    out.append(("strikes0", symbol, now, s))
            return out
        if kind == "term":
            _, _, now, fid, sent, recv, c, g, spot = item
            return [(k, symbol, now, v) for k, v in term_rows(symbol, fid, clock(now, sent, recv), c, g, spot).items()]
        if kind == "bars":
            _, _, recv, candles = item
            return [("fut_bars", symbol, recv, df)] if len(df := self._bar_rows(symbol, recv, candles)) else []
        _, _, recv, last, bid, ask = item
        r = _t(recv)
        return [("fut_quotes", symbol, recv, pd.DataFrame([dict(symbol=symbol, t_recv_utc=r, t_recv_ny=r.tz_convert(NY),
                                                                 last=last, bid=bid, ask=ask)]))]

    def _bar_rows(self, symbol: str, recv: datetime, candles: list[dict]) -> pd.DataFrame:
        r = _t(recv)
        now_ms = r.timestamp() * 1000
        seen = self.bar_seen.setdefault(symbol, {})
        rows = []
        for c in candles:
            ms = int(c["datetime"])
            vals = tuple(float(c.get(k, np.nan)) for k in ("open", "high", "low", "close", "volume"))
            done = ms + 60_000 <= now_ms
            if seen.get(ms) == vals + (done,):
                continue
            seen[ms] = vals + (done,)
            rows.append((ms, *vals, done))
        for ms in [k for k in seen if k < now_ms - BAR_KEEP_S * 1000]:
            del seen[ms]
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows, columns=["ms", "open", "high", "low", "close", "volume", "complete"])
        start = pd.to_datetime(df.pop("ms"), unit="ms", utc=True)
        df.insert(0, "bar_start_ny", start.dt.tz_convert(NY))
        df.insert(0, "symbol", symbol)
        df["t_recv_utc"] = r
        df["t_recv_ny"] = r.tz_convert(NY)
        return df

    def _take(self, item) -> None:
        try:
            for stream, symbol, now, df in self._build(item):
                day = pd.Timestamp(now).tz_convert(NY).strftime("%Y-%m-%d") if pd.Timestamp(now).tzinfo else f"{now:%Y-%m-%d}"
                self.buf.setdefault((stream, symbol, day), []).append(df)
        except Exception as exc:   # a bad snapshot must not stop the recorder or the map
            self.errors += 1
            self.last_error = repr(exc)[:300]

    def _loop(self) -> None:
        due = time.monotonic() + self.flush_s
        while not self._stop.is_set():
            try:
                self._take(self.q.get(timeout=0.5))
            except queue.Empty:
                pass
            if time.monotonic() >= due:
                self.flush()
                due = time.monotonic() + self.flush_s

    def drain(self) -> None:
        while True:
            try:
                self._take(self.q.get_nowait())
            except queue.Empty:
                return

    def flush(self, final: bool = False) -> None:
        """Write one part file per stream, symbol and day; merge the parts of every hour that is over (all of them
        when `final`)."""
        self.drain()
        buf, self.buf = self.buf, {}
        now = datetime.now(NY)
        for (stream, symbol, day), parts in buf.items():
            try:
                df = pd.concat(parts, ignore_index=True)
                d = self.root / stream / symbol / day
                d.mkdir(parents=True, exist_ok=True)
                tcol = "t_recv_ny"
                first = df[tcol].min()
                f = d / f"{first:%H}-{first:%M%S}-{len(list(d.glob(f'{first:%H}-*.parquet'))):03d}.parquet"
                df = order(stream, df)
                tmp = f.with_suffix(".tmp")
                df.to_parquet(tmp, compression="zstd", index=False)
                tmp.replace(f)
                self.written += f.stat().st_size
            except Exception as exc:
                self.errors += 1
                self.last_error = repr(exc)[:300]
        for d in self._days():
            today = d.name == f"{now:%Y-%m-%d}"
            for hour in sorted({p.name[:2] for p in d.glob("??-*.parquet")}):
                if final or not today or hour < f"{now:%H}":
                    try:
                        compact(d, hour)
                    except Exception as exc:
                        self.errors += 1
                        self.last_error = repr(exc)[:300]

    def _days(self) -> list[Path]:
        return [d for s in STREAMS for d in (self.root / s).glob("*/*") if d.is_dir()] if self.root.exists() else []

    def close(self, timeout: float = 30.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)
        self.flush(final=True)

    def status(self) -> str:
        err = f", {self.errors} errors (last: {self.last_error})" if self.errors else ""
        return f"recorder: {self.written / 1e6:.1f} MB written{err}"


def order(stream: str, df: pd.DataFrame) -> pd.DataFrame:
    """Rows of a file in time order, per strike for the per-strike streams: neighbouring rows are then alike and the
    file compresses several times better. Readers sort by time again (quant.live.livedata.read)."""
    keys = (["strike"] if stream in ("strikes0", "term_strike", "term_chain") else []) + ["t_recv_ny"]
    return df.sort_values([k for k in keys if k in df], kind="stable", ignore_index=True)


def compact(d: Path, hour: str) -> Path:
    """Merge the part files of one hour (and an <HH>.parquet left by an earlier run) into <HH>.parquet."""
    parts = sorted(d.glob(f"{hour}-*.parquet"))
    f = d / f"{hour}.parquet"
    frames = ([pd.read_parquet(f)] if f.exists() else []) + [pd.read_parquet(p) for p in parts]
    if not frames:
        return f
    df = order(d.parent.parent.name, pd.concat(frames, ignore_index=True))
    tmp = f.with_suffix(".tmp")
    df.to_parquet(tmp, compression="zstd", index=False)
    tmp.replace(f)
    for p in parts:
        p.unlink(missing_ok=True)
    return f
