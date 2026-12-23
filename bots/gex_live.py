"""Live dealer map: fetch the SPX (or NDX) 0DTE chain as fast as Schwab's request limit allows and update the page.

    python bots/gex_live.py --open --underlying BOTH  # ES and NQ in one terminal, both on one page (live_map.html)
    python bots/gex_live.py --open                    # ES from SPX, about every 1.1 seconds until 16:15 New York
    python bots/gex_live.py --open --underlying NQ    # the same map for NQ from NDX alone
    python bots/gex_live.py --symbols '$SPX' SPY      # a second map from SPY: about every 1.6 seconds
    python bots/gex_live.py --open --stream           # /ES price from the quote stream: a snapshot about every 0.55 seconds
    python bots/gex_live.py --every 10                # slower

Read-only, like bots/gex_snapshot.py: the only Schwab calls are the option chain and the future's price history
(ReadOnlyClient.MARKET_DATA) and, with --stream, a quote subscription for the future (LEVELONE_FUTURES).

Pace. A cycle is one request for the /ES price and one per symbol (calls and puts together): two for SPX. Schwab's
limit is reported as 120 requests a minute (REQUEST_LIMIT); the loop spends --rate of them (default 110), which makes
a cycle every 2 x 60 / 110 = 1.1 seconds. A cycle cannot be shorter than Schwab takes to answer, about a second. If
Schwab does not answer the combined request with both sides, the loop asks for calls and puts separately from then on
(three requests, 1.6 seconds). If Schwab answers 429 (too many requests) the loop slows down by half and says so; after RECOVER_S seconds without
another it takes one step back, until it is at full pace again.

Requests do not wait for one another: a new one goes out on schedule while earlier answers are still on their way (at
most MAX_FLIGHT at a time), so a slow answer does not delay the next snapshot. An answer that arrives after a newer one
is dropped. While the access token is within two minutes of its renewal, requests go one at a time.

In cash hours (09:30-16:00 New York) the chain's own index price is live, so the /ES price is not asked for at every
snapshot: it is index + basis, and the real /ES price is asked for every BASIS_EVERY seconds to renew the basis. A
snapshot then costs one request and the budget gives one about every 0.58 seconds. The levels are moved onto /ES
with the median of the last BASIS_KEEP basis readings, because one reading is noisy by a point or more. The Greeks
are computed at the chain's index price at every snapshot, also at the ones where the real /ES price was asked for:
/ES minus the median basis is off by that reading's noise. If the basis jumps by more than
the basis jump of UNDERLYINGS (5 points on ES, 20 on NQ) between two checks the index price is taken as not live and the loop goes back to asking every time.
--price-every-snapshot turns this off.

--stream takes the /ES price from Schwab's quote stream instead of asking for it: the price is then the last trade at
the moment a chain arrives, and a snapshot costs one request, so the same budget gives one every 0.55 seconds. While
the stream is not connected the loop asks for the price as before. Schwab may allow one stream per login: do not use
--stream while another program streams with the same Schwab login (the cloud /NQ bot does).

Each cycle:
  1. the latest /ES price (the newest 1-minute candle, including the minute still forming)
  2. the nearest-expiry chains with every strike; one snapshot a minute is kept under
     data/schwab/gex/<SYMBOL>_0DTE/live/<date>/
  3. the Greeks at the price implied by /ES (index: /ES minus the basis, or the chain's own index price while that
     is live in cash hours; SPY: /ES divided by the price ratio), then
     data/schwab/gex/live/es_map.html (es_spy_map.html) plus its data file (quant.live.gex_map): levels on /ES,
     gamma / vanna / charm per strike, and what changed against the previous snapshot, five minutes ago and the start
  4. one row per symbol is appended to data/schwab/gex/gex_live.csv

Greeks of every expiry (--greeks-every, default every 60 seconds; 0 turns it off): on its own, slower interval and in
its own thread, the index chain of every expiry up to --greeks-days ahead (default 14, today's included) is fetched,
--greeks-strikes strikes around the price (default 160), one request per GREEKS_CHUNK expiry days (3 requests for 14
days). Gamma, delta, vanna, charm, vega and theta exposure are computed locally (quant.live.gex.term_greeks: Black-Scholes
from each contract's implied volatility, at the price of the last map snapshot) and shown in the page's "All expiries"
section: per strike, per expiry and their totals through the session. The page also says how these greeks compare with
the ones Schwab sends in the same chain (vega, theta and delta). One row per fetch goes to data/schwab/gex/gex_greeks.csv
and the contracts are saved every GREEKS_SAVE_EVERY seconds under <SYMBOL>_TERM/live/<date>/. The fetch's requests come
out of the --rate budget (3 a minute at the defaults), so the 0DTE snapshot is that much slower (about 3%). Delta, vega
and theta of today's expiry are on the page at every snapshot, next to vanna and charm, at no extra request.

Gamma x vanna grid (quant.live.greek_matrix), from the same fetch: price falling / rising x implied vol rising /
falling, the dealers' gamma and vanna hedge in each cell from the signs of their net all-expiries gamma and vanna, and
the one cell the market is in now from the future's price and the ATM implied vol (nearest expiry at least a day out)
against their values at the 09:30 cash open, with a dead band (0.15%, 0.3 vol points) and a 3-minute hold before a side
changes; the gamma and vanna flips of all expiries as levels. --matrix-minutes (default 15) is the window of the dollar
size of the hedges. Next to it: gamma x time (charm), gamma x expected move and the passive
(charm + vanna) flow, each with one line on what it means for price action.

Research recording (quant.live.recorder, on unless --no-record): every snapshot is saved in full under
data/schwab/gex/rec/ with its send and receive times: the page's numbers, the per-strike inputs of today's greeks,
every all-expiries fetch and, with --stream, every quote of the future. It is written by a background thread, one small
file a minute merged per hour (about 110 MB a day). scripts/load_live_data.py and quant.live.livedata join it to ES
prices; docs/LIVE_DATA.md lists the columns.

The basis (future - index) is fixed when the run starts: outside cash hours it is taken at the last cash close (the
future's 15:59 bar minus the chain's index price, which is that close); inside cash hours from the two live prices at
the start. Start it before the open when possible. SPY has no basis: its strikes are moved onto /ES by the price ratio
/ES / SPY, taken once at the start from SPY's newest 1-minute bar and the future's bar of the same minute.

data/schwab/gex/live/live_map.html shows the map (with SPY, the two side by side). Open it once: it updates in place.

NQ (--underlying NQ, or --symbols '$NDX' [QQQ]): the same loop and page for /NQ from the NDX 0DTE chain (NDX lists an
expiry every weekday; the AM-settled monthly series is left out as for SPX). The page is nq_map.html, framed by
nq_live_map.html; while ES and NQ runs are both going, live_map.html shows both, side by side or one at a time
(the buttons on top, or the keys 0, 1 and 2; reload it once).

ES and NQ together: --underlying BOTH runs the two in one process (one terminal, one Ctrl-C, one page: live_map.html),
each future in its own loop with its own basis, open interest and thresholds, exactly as two separate runs would. It
cannot be combined with --symbols or --stream. Two terminals (--underlying ES and --underlying NQ) still work. Either
way the runs share Schwab's
request limit: each run notes itself in live/.run_<future>.pid and spends --rate divided by the number of runs going
(rechecked every PEERS_EVERY seconds), so two runs take about twice as long per snapshot as one. The thresholds that
are in points (the basis jump, the "what changed" notes) are larger for NQ: see UNDERLYINGS and gex_map.MOVES.
"""
from __future__ import annotations

import argparse
import csv
import os
import signal
import sys
import threading
import time
import webbrowser
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import date, datetime, timedelta, timezone
from datetime import time as dtime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bots"))

import gex_snapshot as snap  # noqa: E402
from quant.live.greek_matrix import LOOKBACK_MIN  # noqa: E402
from quant.live.gex import atm_iv, cash_open, check_basis, contracts, futures_levels, spot_of, strike_table, term_greeks, zero_dte  # noqa: E402
from quant.live.gex_map import Session, page_name, write, write_frame  # noqa: E402
from quant.live.recorder import BACKFILL_DAYS, BAND, FLUSH_S, Recorder, underlying_quote  # noqa: E402
from quant.live.schwab_feed import LivePrice, ReadOnlyClient, history_bars, make_client, run_price_stream  # noqa: E402

NY = snap.NY
REQUEST_LIMIT = 120  # requests a minute, as reported for Schwab's market-data API (schwabdev documentation, not Schwab's own)
DEFAULT_RATE = 110   # what the loop spends of it
SOURCES = {"$SPX": "/ES", "SPY": "/ES", "$NDX": "/NQ", "QQQ": "/NQ"}  # option chain -> the future its levels are read on
ETFS = ("SPY", "QQQ")
INDEXES = tuple(s for s in SOURCES if s not in ETFS)
# --underlying: the default chain, the frame page and the points the basis may jump by between two checks before the
# index price in the chain is taken as not live (NQ moves about 3.5 times as many points as ES for the same move)
UNDERLYINGS = {"ES": dict(future="/ES", symbols=["$SPX"], frame="live_map.html", basis_jump=5.0),
               "NQ": dict(future="/NQ", symbols=["$NDX"], frame="nq_live_map.html", basis_jump=20.0)}
PEERS_EVERY = 30.0   # seconds between checks of how many runs share the request limit
MAX_FLIGHT = 4       # snapshots whose answers may be awaited at the same time
BASIS_EVERY = 10.0   # seconds between requests for the future's price while it is derived from the live index price
BASIS_KEEP = 60      # basis readings the levels' basis is the median of (60 x BASIS_EVERY = 10 minutes)
OPEN_SETTLE = dtime(9, 35)   # no basis readings before this: in the first minutes the index is computed from stocks
                             # that have not all opened yet (2026-11-25: readings 10.4 to 19.4 in 30 seconds)
MAX_OUTLIERS = 3     # basis readings in a row further than the basis jump from the basis before the index price is not trusted
RECOVER_S = 120.0    # seconds without a 429 before the loop takes back one step of a slowdown
OI_LOOKBACK = 5      # days of saved snapshots searched for an earlier open interest of today's expiry
NEXT_OI_EXPIRIES = 3  # upcoming expiries whose open interest is kept each day, so a weekend, holiday or skipped day is covered
OI_PUBLISHED = "about 06:30 New York"   # when OPRA publishes the day's open interest (Databento, ThetaData docs)
PRINT_EVERY = 15     # seconds between status lines in the terminal (--verbose prints every cycle)
# The slower greeks fetch (--greeks-every): every expiry of the index up to GREEKS_DAYS calendar days ahead, today's
# included, GREEKS_STRIKES strikes around the price (Schwab counts both sides together), GREEKS_CHUNK expiry days per
# request (calls and puts in one), so 14 days cost 3 requests. Its requests come out of the same --rate budget.
GREEKS_EVERY = 60.0
GREEKS_DAYS = 14
GREEKS_STRIKES = 160
GREEKS_CHUNK = 7
GREEKS_SAVE_EVERY = 300.0   # seconds between saved multi-expiry snapshots (<SYMBOL>_TERM/live/<date>/)


BAR_SINK = None   # set to Recorder.bars when recording: every /ES or /NQ candle list the map receives is saved


def backfill_bars(client: ReadOnlyClient, rec: Recorder, future: str, days: int) -> int:
    """Record the last `days` days of the future's 1-minute candles (one price-history request, read-only), so the
    recorded bars cover the overnight session and earlier days too. Returns the number of candles."""
    now = datetime.now(timezone.utc)
    r = client.get_price_history_every_minute(future, start_datetime=now - timedelta(days=days), end_datetime=now,
                                              need_extended_hours_data=True)
    r.raise_for_status()
    candles = r.json().get("candles", [])
    rec.bars(future, now, candles)
    return len(candles)


def last_price(client: ReadOnlyClient, future: str, now: datetime) -> tuple[float, datetime] | None:
    """The newest 1-minute candle of the future, including the minute still forming (its close is the last trade)."""
    r = client.get_price_history_every_minute(future, start_datetime=now - timedelta(minutes=20), end_datetime=now,
                                              need_extended_hours_data=True)
    r.raise_for_status()
    candles = r.json().get("candles", [])
    if BAR_SINK is not None and future.startswith("/"):   # the recorder keeps the candles (stream fut_bars)
        try:
            BAR_SINK(future, datetime.now(timezone.utc), candles)
        except Exception:
            pass
    if not candles:
        return None
    c = max(candles, key=lambda x: x["datetime"])
    return float(c["close"]), datetime.fromtimestamp(c["datetime"] / 1000, NY)


def start_basis(client: ReadOnlyClient, future: str, index_price: float, now: datetime) -> tuple[float, str]:
    """The basis for the run and a short description of where it comes from (see the module text). A basis far from
    what carry allows (check_basis) is replaced by the carry estimate until the first live reading after OPEN_SETTLE."""
    lv = futures_levels(dict(spot=index_price), history_bars(client, future, now - timedelta(days=5), now), now, future)
    if not lv:
        raise ValueError(f"no usable {future} bar for the basis")
    at = datetime.fromisoformat(lv["fut_basis_at"]) + timedelta(minutes=1)   # a bar's start + 1 minute = its end
    note = (f"live at the start, {now:%H:%M} New York" if lv["fut_basis_kind"] == "live"
            else f"at the cash close, {at:%Y-%m-%d %H:%M}")
    basis, why = check_basis(float(lv["fut_basis"]), index_price, now.date(), future)
    if why:
        print(f"{now:%H:%M:%S}  {future} basis {why}", flush=True)
        note = f"carry estimate ({why}); renewed from live prices after {OPEN_SETTLE:%H:%M}"
    return basis, note


def renew_basis(st: dict, reading: float, jump: float) -> bool:
    """Take one live basis reading (future - the chain's index price) into `st`. A reading more than `jump` points
    from the current basis is left out; MAX_OUTLIERS of them in a row mean the index price in the chain does not
    follow the market, and False is returned (the caller then asks for the future's price at every snapshot). The
    first reading of the run is taken as it is: it replaces the start basis, which may be from the last close.
    (Before, the first outlier turned the index price off for the day and was still counted: on 2026-11-25 the
    readings 10.39, 14.89 and about 19.4 in the first 30 seconds after the open left the basis at 14.88 all day,
    1.5 points above the 13.0-13.4 the prices showed.)"""
    seen = st.setdefault("basis_seen", [])
    st["live_basis"] = reading
    if seen and abs(reading - st["basis"]) > jump:
        st["outliers"] = st.get("outliers", 0) + 1
        return st["outliers"] < MAX_OUTLIERS
    st["outliers"] = 0
    st["basis"] = steady_basis(seen, reading)
    return True


def start_ratio(client: ReadOnlyClient, future: str, etf: str, now: datetime) -> tuple[float, str]:
    """future / ETF price ratio for the run, from the ETF's newest 1-minute bar and the future's bar of that minute."""
    e = last_price(client, etf, now)
    if e is None:
        e_bars = history_bars(client, etf, now - timedelta(days=5), now)
        if not e_bars:
            raise ValueError(f"no {etf} price for the ratio")
        e = (e_bars[-1].close, e_bars[-1].t)
    price, at = e
    f_bars = [b for b in history_bars(client, future, at - timedelta(minutes=5), at + timedelta(minutes=2)) if b.t <= at]
    if not f_bars or price <= 0:
        raise ValueError(f"no {future} bar at {at:%Y-%m-%d %H:%M} for the ratio")
    return f_bars[-1].close / price, f"at {at:%H:%M} New York, {at:%Y-%m-%d}"


def fetch(client: ReadOnlyClient, symbol: str, now: datetime, state: dict, out: Path, pool=None) -> tuple[pd.DataFrame, float]:
    """The nearest-expiry chain of `symbol` and its underlying price. The first call finds the expiry day
    (bots/gex_snapshot.fetch_0dte); later ones ask for that day directly, calls and puts at the same time when a
    thread pool is given. One snapshot a minute is saved."""
    d = out / (snap.folder(symbol) + "_0DTE") / "live" / f"{now:%Y-%m-%d}"
    live_day = now.date() if (now.hour, now.minute) < (16, 0) else now.date() + timedelta(days=1)
    if state.get("day") is None or state["day"] < live_day:   # the start of the run, or today's expiry is over
        c, spot = snap.fetch_0dte(client, symbol, now, out=d, pause=0.0)
        state["day"], state["saved"] = date.fromisoformat(str(c.expiry.iloc[0])[:10]), f"{now:%H%M}"
        return c, spot
    from schwab.client import Client
    T = Client.Options.ContractType
    got = []
    if not state.get("split"):   # calls and puts in one request; if Schwab does not answer that with both sides, two
        try:
            got = [snap.fetch_side(client, symbol, state["day"], T.ALL)]
            if got[0][0].put_call.nunique() < 2:
                raise ValueError("one side missing")
        except Exception as exc:
            if "429" in repr(exc):
                raise
            state["split"], got = True, []
            print(f"{now:%H:%M:%S}  {symbol}: the combined calls-and-puts request failed ({repr(exc)[:120]}); using two requests from now on", flush=True)
    if not got:
        got = list((pool.map if pool else map)(lambda ct: snap.fetch_side(client, symbol, state["day"], ct), (T.CALL, T.PUT)))
    parts, spot = [p for p, _ in got if len(p)], next((x for _, x in got if x is not None), None)
    if not parts or spot is None:
        raise ValueError(f"empty {symbol} chain for {state['day']}")
    c = pd.concat(parts, ignore_index=True)
    c.attrs["underlying"] = next((p.attrs.get("underlying") for p in parts if p.attrs.get("underlying")), None)
    if state.get("saved") != f"{now:%H%M}":
        d.mkdir(parents=True, exist_ok=True)
        c.assign(spot=spot, asof=now.isoformat(timespec="seconds")).to_parquet(d / f"{now:%Y-%m-%d_%H%M}.parquet")
        state["saved"] = f"{now:%H%M}"
    return c, spot


def oi_file(out: Path, symbol: str, expiry) -> Path:
    """Where the open interest of one expiry is kept for the next morning: <SYMBOL>_0DTE/oi/<expiry>.parquet."""
    return out / (snap.folder(symbol) + "_0DTE") / "oi" / f"{str(expiry)[:10]}.parquet"


def save_oi(out: Path, symbol: str, c: pd.DataFrame, now: datetime) -> bool:
    """Keep the open interest of the chain `c` (one expiry) when it has any. Open interest is published once a day,
    about 06:30 New York, as of the previous close, and Schwab's API answers 0 for every contract until then. The
    contracts that expire tomorrow already carry today's figure, so saving it today gives tomorrow's map levels
    before 06:30 (one day older than the figure published then)."""
    if c.empty or not (c.open_interest > 0).any():
        return False
    keep = c.groupby(["put_call", "strike"], as_index=False).open_interest.sum().assign(asof=now.isoformat(timespec="seconds"))
    f = oi_file(out, symbol, c.expiry.iloc[0])
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    keep.to_parquet(tmp)
    tmp.replace(f)
    return True


def find_oi(out: Path, symbol: str, expiry, now: datetime) -> pd.DataFrame | None:
    """The saved open interest of `expiry`: its oi/ file, or else the newest snapshot of an earlier day (saved after
    that day's 16:00, when the map had moved on to this expiry) whose open interest is not 0."""
    f = oi_file(out, symbol, expiry)
    if f.exists():
        return pd.read_parquet(f)
    live = out / (snap.folder(symbol) + "_0DTE") / "live"
    for back in range(1, OI_LOOKBACK + 1):
        d = live / f"{now.date() - timedelta(days=back):%Y-%m-%d}"
        for g in sorted(d.glob("*.parquet"), reverse=True) if d.exists() else []:
            if g.stem[-4:] < "1600":
                break   # earlier files of that day hold that day's own expiry
            try:
                c = pd.read_parquet(g, columns=["put_call", "expiry", "strike", "open_interest", "asof"])
            except Exception:
                continue
            c = c[c.expiry.astype(str).str[:10] == str(expiry)[:10]]
            if (c.open_interest > 0).any():
                return c.groupby(["put_call", "strike"], as_index=False).open_interest.sum().assign(asof=str(c["asof"].iloc[0]))
    return None


def with_prior_oi(c: pd.DataFrame, saved: pd.DataFrame | None) -> pd.DataFrame:
    """`c` with the saved open interest in place of Schwab's zeros, matched by side and strike."""
    if saved is None or c.empty or (c.open_interest > 0).any():
        return c
    m = c.drop(columns="open_interest").merge(saved[["put_call", "strike", "open_interest"]], on=["put_call", "strike"], how="left")
    return m.assign(open_interest=m.open_interest.fillna(0.0))[c.columns]


def nearest_oi(out: Path, symbol: str, expiry) -> pd.DataFrame | None:
    """When nothing was saved for `expiry`: the saved open interest of the expiry nearest to it (another contract
    set), as a stand-in by side and strike, so that the levels are not empty. Marked with `stand_in` = its expiry."""
    folder = oi_file(out, symbol, expiry).parent
    want = pd.Timestamp(str(expiry)[:10])
    best = None
    for f in folder.glob("*.parquet") if folder.exists() else []:
        try:
            gap = abs((pd.Timestamp(f.stem) - want).days)
            s = pd.read_parquet(f)
        except Exception:
            continue
        if f.stem == str(expiry)[:10] or s.empty or not (s.open_interest > 0).any():
            continue
        key = (gap, -pd.Timestamp(f.stem).value)   # nearest expiry; on a tie the later one
        if best is None or key < best[0]:
            best = (key, s.assign(stand_in=f.stem))
    return None if best is None else best[1]


def oi_note(saved: pd.DataFrame | None) -> str:
    """The page line before today's open interest is published: which saved figure is used and from when."""
    if saved is None:
        return (f"not yet published today, and none is saved for any expiry. Levels stay n/a until Schwab sends it at "
                f"{OI_PUBLISHED}; the map fills in by itself.")
    at = pd.Timestamp(saved["asof"].iloc[0])
    end = f"Schwab sends today's at {OI_PUBLISHED}; the map switches to it by itself."
    if "stand_in" in saved:
        exp = pd.Timestamp(saved["stand_in"].iloc[0])
        return (f"not yet published today, and none was saved for today's contracts. STAND-IN: open interest of the "
                f"{exp:%a %d %b} expiry (saved {at:%a %d %b %H:%M} New York), matched by strike. These are other "
                f"contracts, so walls and levels are approximate. {end}")
    return (f"not yet published today. Using the figure saved {at:%a %d %b %H:%M} New York (that day's publication, "
            f"as of the close before it), so it is older than today's will be. {end}")


def save_next_oi(client: ReadOnlyClient, symbol: str, now: datetime, out: Path) -> list[str]:
    """Once a day in cash hours: fetch the next NEXT_OI_EXPIRIES expiries after today's (one request per weekday
    tried, a holiday has no chain) and keep their open interest, so that the next mornings' maps have levels before
    06:30 even after a weekend, a holiday or a day the map was not run. A later save of the same expiry replaces it."""
    from schwab.client import Client
    saved = []
    for ahead in range(1, 8):
        day = now.date() + timedelta(days=ahead)
        if day.weekday() >= 5:
            continue
        c, _ = snap.fetch_side(client, symbol, day, Client.Options.ContractType.ALL)
        if not len(c):
            continue
        if save_oi(out, symbol, c, now):
            saved.append(f"{day}")
        if len(saved) >= NEXT_OI_EXPIRIES:
            break
    return saved


def oi_symbols(symbol: str) -> list[str]:
    """Whose next expiries a run keeps once a day: its own chain's and, for an index, the other indexes' too, so that
    the NQ map has levels before 06:30 also after days when only the ES map ran (and the other way round)."""
    return [symbol] + ([s for s in INDEXES if s != symbol] if symbol in INDEXES else [])


def prior_oi(client: ReadOnlyClient, symbol: str, now: datetime, state: dict, out: Path, c: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """Before Schwab has today's open interest: the chain with the saved one and the note the page shows. Once it
    has it: keep it for tomorrow (this expiry once, and in cash hours the next expiries once a day)."""
    if c.empty:
        return c, None
    exp = str(c.expiry.iloc[0])[:10]
    if (c.open_interest > 0).any():
        if state.get("oi_kept") != (exp, now.date()):
            save_oi(out, symbol, c, now)
            state["oi_kept"] = (exp, now.date())
        if cash_open(now) and state.get("next_oi") != now.date():
            state["next_oi"] = now.date()
            for sym in oi_symbols(symbol):
                try:
                    days = save_next_oi(client, sym, now, out)
                    print(f"{now:%H:%M:%S}  {sym}: open interest of the {', '.join(days)} expiries saved for the next mornings" if days else
                          f"{now:%H:%M:%S}  {sym}: no next expiry with open interest found", flush=True)
                except Exception as exc:
                    print(f"{now:%H:%M:%S}  {sym}: could not save the next expiry's open interest: {repr(exc)[:160]}", flush=True)
        return c, None
    if state.get("oi_for") != exp:
        saved = find_oi(out, symbol, exp, now)
        state["oi_for"], state["oi_saved"] = exp, saved if saved is not None else nearest_oi(out, symbol, exp)
    saved = state["oi_saved"]
    return with_prior_oi(c, saved), oi_note(saved)


def cycle(client: ReadOnlyClient, ses: Session, symbol: str, now: datetime, state: dict, out: Path, chain=None, px=None,
          fetch_s: float | None = None, spot: float | None = None) -> dict:
    """One snapshot and one page. `state` carries the expiry day, the basis and the last known future price between
    cycles. `chain` (fetch()'s result) and `px` (last_price()'s) are fetched here when the caller did not. `spot` is
    the price the Greeks are computed at when the caller knows it (chain_spot()); otherwise the future's price minus
    the basis."""
    t0 = time.monotonic()
    c, index_quote = chain or fetch(client, symbol, now, state, out)
    if "basis" not in state:
        if symbol in ETFS:
            state["basis"] = 0.0
            state["ratio"], state["note"] = start_ratio(client, ses.future, symbol, now)
        else:
            state["ratio"] = 1.0
            state["basis"], state["note"] = start_basis(client, ses.future, index_quote, now)
    px = px or last_price(client, ses.future, now)
    if px is not None:
        state["fut"], state["fut_at"] = px
    if "fut" not in state:
        raise ValueError(f"no {ses.future} price")
    if fetch_s is None:
        fetch_s = time.monotonic() - t0
    if spot is None:
        spot = (state["fut"] - state["basis"]) / state["ratio"]
    state["spot"] = spot
    c, note = prior_oi(client, symbol, now, state, out, c)
    z = zero_dte(c, spot, now, symbol)
    near = c[c.expiry == z.get("expiry")] if z.get("expiry") else c.iloc[:0]
    table = strike_table(c, spot, now)
    state["rec"] = (c, table)   # for the recorder (quant.live.recorder): the chain and per-strike table of this snapshot
    data = ses.add(now, z, table, state["fut"], state["basis"], state["note"], index_quote, fetch_s,
                   state["ratio"], note, atm_iv(near[near.iv.notna()], spot) if len(near) else None)
    write(out / "live" / page_name(ses.future, ses.index), data)
    m = data["M"]
    a, b = state["ratio"], state["basis"]
    row = dict(asof=m["asof"], symbol=symbol, future=ses.future, fut_last=m["futLast"], basis=b, ratio=round(a, 5), spot_used=m["spot"],
               index_quote=m["indexQuote"], regime=m["regime"], net_gex=m["net"],
               fut_gamma_flip=None if m["flip"] is None else round(m["flip"] * a + b, 2),
               fut_call_wall=None if m["callWall"] is None else round(m["callWall"] * a + b, 2),
               fut_put_wall=None if m["putWall"] is None else round(m["putWall"] * a + b, 2),
               call_volume=m["callVol"], put_volume=m["putVol"], fetch_s=m["fetchS"])
    append_row(out / "gex_live.csv", row)
    if data.get("GV"):
        append_row(out / "gex_grid.csv", grid_row(m, data["GV"]))
    return data


def grid_row(m: dict, gv: dict) -> dict:
    """One line of gex_grid.csv: both versions of the gamma x vanna grid's current cell at this snapshot, with the
    future's price and the ATM implied vol they are read from, so the two can be compared after the close.
    Cells are "price,vol" with +1 rising / -1 falling (empty when none is picked)."""
    st, sb, a = gv["stable"]["state"], gv["stable"]["cur"], gv.get("cur")
    lab = lambda c: "" if not c else f"{c['price']:+d},{c['vol']:+d}"   # noqa: E731
    name = lambda c: "" if not c else next(x["label"] for x in gv["cells"] if x["price"] == c["price"] and x["vol"] == c["vol"])   # noqa: E731
    iv = gv.get("iv") or {}
    return dict(asof=m["asof"], fut_last=m["futLast"], gamma=round(gv["gamma"]), vanna=round(gv["vanna"]),
                iv_source=gv.get("ivExpiry"), atm_iv=None if not iv else round(iv["now"], 3),
                a_cell=lab(a), a_label=name(a), a_weak=bool(a and a["weak"]),
                a_px_pct=None if not gv.get("px") else round(gv["px"]["pct"], 4), a_iv_chg=None if not iv else round(iv["chg"], 3),
                b_cell=lab(sb), b_label=name(sb), b_weak=bool(sb and sb["weak"]),
                b_px_gap_pct=None if st["pxGap"] is None else round(st["pxGap"], 4),
                b_iv_gap=None if st["ivGap"] is None else round(st["ivGap"], 3), b_anchor=st["anchorLabel"],
                b_flips=st["flips"], provisional=bool(gv.get("provisional")))


def record(rec: Recorder, symbol: str, r: dict, data: dict, state: dict, chain, src: str | None, px,
           live: LivePrice | None = None) -> None:
    """Hand one snapshot to the recorder (quant.live.recorder): what cycle() computed plus where the future's price
    came from (stream, request: the newest 1-minute candle's close, or index+basis between two requests), the time
    of that price, the raw basis reading and the index quote of the chain answer. Only references are passed: the
    rows are built in the recorder's own thread."""
    c, table = state.get("rec", (None, None))
    u = getattr(chain[0], "attrs", {}).get("underlying") if chain else None
    extra = dict(fut_src=src, fut_px_t=pd.Timestamp(px[1]) if px else None, live_basis=state.get("live_basis"),
                 asked=bool(r.get("asked")), **underlying_quote(u))
    if live is not None:
        extra.update(fut_bid=live.bid, fut_ask=live.ask)
    rec.snapshot(symbol, r["now"], r.get("sent"), r.get("recv"), data, c, table, extra)


def greek_requests(days: int, chunk: int = GREEKS_CHUNK) -> int:
    """Requests one multi-expiry greeks fetch costs (one per chunk of expiry days; a missing side costs one more)."""
    return -(-(int(days) + 1) // chunk)


def fetch_term(client: ReadOnlyClient, symbol: str, now: datetime, days: int = GREEKS_DAYS, strikes: int = GREEKS_STRIKES,
               chunk: int = GREEKS_CHUNK) -> tuple[pd.DataFrame, float | None]:
    """Every expiry of `symbol` from today to `days` ahead, `strikes` strikes around the price, calls and puts in one
    request per `chunk` expiry days (one more request for a side Schwab leaves out of the combined answer). AM-settled
    contracts are kept (the monthly SPX series holds a large part of the open interest); exposures() drops them on
    their expiry day. Returns the contract rows and the underlying price of the first answer."""
    from schwab.client import Client
    T = Client.Options.ContractType
    parts, spot, a, end = [], None, now.date(), now.date() + timedelta(days=int(days))
    while a <= end:
        b = min(a + timedelta(days=chunk - 1), end)

        def ask(ct):
            r = client.get_option_chain(symbol, contract_type=ct, include_underlying_quote=True, strike_count=strikes,
                                        from_date=a, to_date=b)
            r.raise_for_status()
            chain = r.json()
            del r
            return contracts(chain), spot_of(chain)
        c, px = ask(T.ALL)
        spot = spot or px
        if len(c) and c.put_call.nunique() < 2:   # one side missing from the combined answer: ask for it alone
            other = T.PUT if (c.put_call == "CALL").all() else T.CALL
            c2, _ = ask(other)
            c = pd.concat([c, c2], ignore_index=True)
        if len(c):
            parts.append(c)
        a = b + timedelta(days=1)
    if not parts:
        raise ValueError(f"empty {symbol} chain for the next {days} days")
    return pd.concat(parts, ignore_index=True), spot


def term_row(symbol: str, now: datetime, spot: float, g: dict, z: dict | None = None) -> dict:
    """One line of gex_greeks.csv: the multi-expiry totals and the check against Schwab's greeks."""
    t, k = g["totals"], g["check"]
    return dict(asof=now.isoformat(timespec="seconds"), symbol=symbol, spot_used=round(spot, 2), contracts=t["contracts"],
                expiries=t["expiries"], **{f"net_{n}": round(t[n]) for n in ("gex", "dex", "vanna", "charm", "vega", "theta")},
                check_n=k["n"], vega_vs_schwab=k["vega_ratio"], theta_vs_schwab=k["theta_ratio"], delta_minus_schwab=k["delta_diff"])


def greeks_cycle(client: ReadOnlyClient, ses: Session, symbol: str, now: datetime, state: dict, out: Path, a,
                 fetched: tuple | None = None) -> dict:
    """One multi-expiry greeks fetch (fetch_term), computed at the price the last map snapshot used (or the chain's
    own index price before the first one) and handed to the map (Session.set_term). One line goes to gex_greeks.csv;
    the rows are saved every GREEKS_SAVE_EVERY seconds. Returns the totals and the check."""
    c, quote = fetched or fetch_term(client, symbol, now, a.greeks_days, a.greeks_strikes)
    spot = state.get("spot") or quote
    if not spot:
        raise ValueError("no price to compute the greeks at")
    g = term_greeks(c, spot, now)
    ses.set_term(now, g, spot, int(a.greeks_days), float(a.greeks_every))
    if now.timestamp() - state.get("term_saved", 0.0) >= GREEKS_SAVE_EVERY:
        d = out / (snap.folder(symbol) + "_TERM") / "live" / f"{now:%Y-%m-%d}"
        d.mkdir(parents=True, exist_ok=True)
        c.assign(spot=spot, asof=now.isoformat(timespec="seconds")).to_parquet(d / f"{now:%Y-%m-%d_%H%M%S}.parquet")
        state["term_saved"] = now.timestamp()
    append_row(out / "gex_greeks.csv", term_row(symbol, now, spot, g))
    return g


def append_row(path: Path, row: dict) -> None:
    """Add one line to the CSV without reading it back (the file grows by thousands of rows a session). The line is
    written in the file's own column order. Only a file that lacks one of the row's columns, from an older version,
    is rewritten, once, with the union of the columns. (Comparing the column order instead rewrote the whole file at
    every snapshot once the union had put a new column at the end.)"""
    header = None
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            header = next(csv.reader(f), None)
        if header and not set(row) <= set(header):
            snap.append_csv(path, pd.DataFrame([row]))
            return
    cols = header or list(row)
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(cols)
        w.writerow(["" if row.get(k) is None else row[k] for k in cols])


def line(data: dict) -> str:
    m, top = data["M"], (data["movers"][0] if data["movers"] else None)
    on = lambda v: v * (m.get("ratio") or 1.0) + m["basis"]  # noqa: E731
    lv = "  ".join(f"{n} {on(m[k]):,.2f}" for n, k in (("flip", "flip"), ("call wall", "callWall"), ("put wall", "putWall")) if m[k] is not None)
    net = "n/a" if m["net"] is None else f"{m['net'] / 1e9:+.2f}bn"
    act = f"  most active {on(top['k']):,.0f} ({top['dc']} calls, {top['dp']} puts)" if top else ""
    return f"{m['clock']}  {m['index']:<4}{m['future']} {m['futLast']:,.2f}  {str(m['regime']).upper()} {net}  {lv}{act}  [{m['fetchS']}s]"


def token_fresh(client: ReadOnlyClient, margin_s: float = 120.0) -> bool:
    """True when the access token is known to stay valid for `margin_s` more seconds. Only then are the requests of a
    cycle sent at the same time: a renewal must happen in one request alone, or two would write the token file at once.
    Anything unknown counts as not fresh."""
    try:
        return float(client.token_metadata.token["expires_at"]) - time.time() > margin_s
    except Exception:
        return False


def interval(requests: int, rate: float, every: float = 0.0) -> float:
    """Seconds between cycles: the fastest the request budget allows for `requests` per cycle, or `every` when that
    is slower."""
    return max(float(every), requests * 60.0 / min(max(rate, 1.0), REQUEST_LIMIT))


def ease(brake: float, quiet_s: float) -> float:
    """The slowdown factor after `quiet_s` seconds without a 429: one step (x1.5) is taken back per RECOVER_S, down to 1.
    Schwab answers 429 now and then even at half the allowed rate, so a slowdown that never ends would add up over a
    session to a loop several times slower than the limit asks for."""
    return max(1.0, brake / 1.5) if brake > 1.0 and quiet_s >= RECOVER_S else brake


def steady_basis(seen: list, reading: float) -> float:
    """The basis the levels are moved onto the future with: the median of the last BASIS_KEEP readings, `reading`
    included (`seen` is updated in place). One reading is the future's price minus an index price that are not taken
    at the same instant, so it jumps by a point or more from one check to the next while the true basis hardly
    changes within a day. Used raw, it would shift the flip and both walls on the future by that noise every check."""
    seen.append(float(reading))
    del seen[:-BASIS_KEEP]
    return round(float(pd.Series(seen).median()), 2)


def requests_per_cycle(states: list[dict]) -> int:
    """One for the future's price, one per chain (two for a chain that has to be asked for as calls and puts)."""
    return 1 + sum(2 if st.get("split") else 1 for st in states)


def index_symbol(runs: dict) -> str | None:
    """The index among the symbols of the run (its chain carries the live index price in cash hours), if any."""
    return next((sym for sym in runs if sym not in ETFS), None)


def chain_spot(sym: str, imp, index_live: bool, chain) -> float | None:
    """The price the Greeks of `sym` are computed at while the index price in its chain is live: that index price,
    at every snapshot. None otherwise, and cycle() takes the future's price minus the basis. `imp` is
    implied_price()'s result. The real future price minus the median basis is not used here: it differs from the
    index by the noise of that one basis reading (up to a point), which moved net gamma at every price check."""
    return float(chain[1]) if index_live and imp and sym == imp[1] and chain[1] is not None else None


def implied_price(runs: dict, chains: dict) -> tuple[float, str] | None:
    """The future's price implied by the index price of a chain answer: index + the run's basis. None before the
    basis is known or without an index chain."""
    sym = index_symbol(runs)
    if sym is None or sym not in chains or "basis" not in runs[sym][1]:
        return None
    return chains[sym][1] + runs[sym][1]["basis"], sym


def grab(client: ReadOnlyClient, runs: dict, future: str, now: datetime, out: Path, pool, live: LivePrice | None,
         ctl: dict | None = None) -> dict:
    """The network part of one snapshot, run in a worker thread: the future's price (from the stream when it is
    connected, else one request) and every symbol's chain. Returns dict(now, px, chains, errors, fetch_s, asked).
    With ctl["index"] set and the cash market open, the price is asked for only every BASIS_EVERY seconds (asked=True);
    in between px is None and the caller derives it from the chain's index price (implied_price)."""
    t0, errors, px = time.monotonic(), [], None
    sent = datetime.now(timezone.utc)
    p = live.get() if live else None
    px_job = None
    ctl = ctl if ctl is not None else {}
    sym = index_symbol(runs)
    skip = bool(p is None and ctl.get("index") and sym and cash_open(now) and "basis" in runs[sym][1]
                and t0 - ctl.get("px_at", -1e9) < BASIS_EVERY)
    asked = p is None and not skip
    if asked:
        ctl["px_at"] = t0
    if p is not None:
        px = (p, now)
    elif skip:
        pass
    elif token_fresh(client):
        px_job = pool.submit(last_price, client, future, now)
    else:   # a token close to its renewal: alone and first, so the renewal happens in this one request
        try:
            px = last_price(client, future, now)
        except Exception as exc:
            errors.append(f"{future} price: {repr(exc)[:160]}")
    jobs = {sym: pool.submit(fetch, client, sym, now, state, out) for sym, (_, state) in runs.items()}
    if px_job is not None:
        try:
            px = px_job.result()
        except Exception as exc:
            errors.append(f"{future} price: {repr(exc)[:160]}")
    chains = {}
    for sym, job in jobs.items():
        try:
            chains[sym] = job.result()
        except Exception as exc:  # one bad answer must not end the run or the other symbol
            errors.append(f"{sym} chain: {repr(exc)[:160]}")
    return dict(now=now, px=px, chains=chains, errors=errors, fetch_s=time.monotonic() - t0, asked=asked, sent=sent,
                recv=datetime.now(timezone.utc))


def stream_status(on: bool, live: LivePrice) -> str:
    """What the terminal says about the price stream: connected, still connecting, or why the last try failed."""
    if on:
        return "from the stream"
    if live.error:
        return f"one request per snapshot. The stream failed and will be tried again: {live.error}"
    return "one request per snapshot while the stream connects"


def pick(underlying: str | None, symbols: list[str] | None) -> tuple[str, list[str]]:
    """The future of the run and its chains: --symbols when given (all read on one future), else --underlying's."""
    if not symbols:
        u = UNDERLYINGS[(underlying or "ES").upper()]
        return u["future"], list(u["symbols"])
    symbols = list(dict.fromkeys(symbols))
    futures = {SOURCES[s] for s in symbols}
    if len(futures) > 1:
        raise SystemExit("one future per run: start ES (--underlying ES) and NQ (--underlying NQ) in two terminals")
    future = futures.pop()
    if underlying and UNDERLYINGS[underlying.upper()]["future"] != future:
        raise SystemExit(f"--symbols {' '.join(symbols)} are read on {future}, not on {underlying.upper()}")
    return future, symbols


def setting(future: str, key: str):
    return next(u[key] for u in UNDERLYINGS.values() if u["future"] == future)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:   # someone else's process: alive
        return True
    except OSError:
        return False
    return True


def futures_going(folder: Path, mine: Path | None = None) -> list[str]:
    """The futures of the live-map runs going now: the .run_<future>.pid files in `folder` whose process is alive
    (a file left by a run that crashed is removed), this run's included."""
    out = []
    for f in sorted(folder.glob(".run_*.pid")) if folder.exists() else []:
        try:
            pid = int(f.read_text().strip())
        except (OSError, ValueError):
            continue
        if f == mine or pid_alive(pid):
            out.append("/" + f.name[len(".run_"):-len(".pid")].upper())
        else:
            f.unlink(missing_ok=True)
    return out


def runs_going(folder: Path, mine: Path | None = None) -> int:
    """How many live-map runs share Schwab's request limit (at least 1: this run)."""
    return max(1, len(futures_going(folder, mine)))


def write_frames(folder: Path, future: str, symbols: list[str], going: list[str]) -> None:
    """The run's own frame page (live_map.html for ES, nq_live_map.html for NQ) and, while ES and NQ runs are both
    going, live_map.html with both: this run's maps and the other run's index map, ES first."""
    own = [(SOURCES[s], s.strip("$")) for s in symbols]
    write_frame(folder / setting(future, "frame"), own)
    order = [u["future"] for u in UNDERLYINGS.values()]
    others = [(f, next(s for s in INDEXES if SOURCES[s] == f).strip("$")) for f in dict.fromkeys(going)
              if f != future and f in order]
    if others:
        write_frame(folder / UNDERLYINGS["ES"]["frame"], sorted(own + others, key=lambda m: order.index(m[0])))


SOLO = threading.Lock()   # held by a snapshot sent while the token is near its renewal, across the runs of one process


def solo(fn, *args):
    """`fn(*args)` while no other run of this process sends: the token renewal must happen in one request alone."""
    with SOLO:
        return fn(*args)


def jobs_for(underlying: str | None, symbols: list[str] | None) -> list[tuple[str, list[str]]]:
    """The runs of this process as (future, chains): one, or ES and NQ for --underlying BOTH (one process, one page)."""
    if (underlying or "").upper() == "BOTH":
        if symbols:
            raise SystemExit("--underlying BOTH maps SPX on ES and NDX on NQ: leave out --symbols")
        return [(u["future"], list(u["symbols"])) for u in UNDERLYINGS.values()]
    return [pick(underlying, symbols)]


def pid_file(future: str) -> Path:
    return snap.OUT / "live" / f".run_{future.strip('/').lower()}.pid"


def run(a, client: ReadOnlyClient, future: str, symbols: list[str], halt: threading.Event, open_page: Path | None,
        tag: str = "") -> None:
    """One future's loop until --until or `halt`. `open_page` is the page --open opens after the first snapshot (None:
    this run does not open one). `tag` starts the run's own terminal lines when several runs share the terminal."""
    mine = pid_file(future)
    jump = setting(future, "basis_jump")
    live = LivePrice() if a.stream else None
    rec: Recorder | None = getattr(a, "rec", None)
    if live is not None and rec is not None:   # every quote of the future, as it arrives
        live.on_quote = lambda last, bid, ask: rec.quote(future, datetime.now(timezone.utc), last, bid, ask)
    ctl = dict(index=not a.price_every_snapshot, px_at=-1e9, peers=1)
    going = futures_going(mine.parent, mine)
    ctl["peers"] = max(1, len(going))
    if live is not None:
        threading.Thread(target=run_price_stream, args=(client, future, live, halt), daemon=True).start()
    lookback = float(getattr(a, "matrix_minutes", LOOKBACK_MIN))
    runs = {sym: (Session(SOURCES[sym], 1.0, index=sym.strip("$"), lookback_min=lookback), {}) for sym in symbols}
    for k, v in (("greeks_every", 0.0), ("greeks_days", GREEKS_DAYS), ("greeks_strikes", GREEKS_STRIKES)):
        if not hasattr(a, k):   # arguments built by hand (tests): the greeks fetch is off unless asked for
            setattr(a, k, v)
    greek_sym = index_symbol(runs) if a.greeks_every > 0 else None   # the multi-expiry greeks: index chains only
    greeks_rate = greek_requests(a.greeks_days) * 60.0 / a.greeks_every if greek_sym else 0.0
    gk = dict(job=None, at=-1e9)

    def say(text: str) -> None:
        print(tag + text, flush=True)

    def states() -> list[dict]:
        return [st for _, st in runs.values()]

    def from_index() -> bool:   # the future's price comes from the chain's live index price, checked every BASIS_EVERY
        sym = index_symbol(runs)
        return bool(ctl["index"] and sym and cash_open(datetime.now(NY)) and "basis" in runs[sym][1])

    def pace(brake: float, streamed: bool) -> float:   # the stream, or the index price, saves the price request of a snapshot
        free = streamed or from_index()
        rate = (a.rate / ctl["peers"] - (60.0 / BASIS_EVERY if from_index() and not streamed else 0.0)
                - greeks_rate)   # the slower greeks fetch is paid for out of the same budget

        return min(60.0, brake * interval(requests_per_cycle(states()) - (1 if free else 0), rate, a.every))

    every = pace(1.0, False)
    page = snap.OUT / "live" / setting(future, "frame")
    write_frames(page.parent, future, symbols, going)
    hh, mm = (int(x) for x in a.until.split(":"))
    shared = (f" (Schwab's limit shared by {ctl['peers']} map runs)" if ctl["peers"] > 1 else "")
    say(f"{future} map: {page}\n{tag}A snapshot every {every:.1f} seconds{shared}"
        + (f", {interval(len(symbols), a.rate, a.every):.2f} once the {future} price stream is connected" if live else "")
        + (f"; greeks of every {greek_sym} expiry to {a.greeks_days} days ahead every {a.greeks_every:.0f} seconds "
           f"({greek_requests(a.greeks_days)} requests each)" if greek_sym else "")
        + ". Open the page once, it updates in place. Ctrl-C stops.\n")
    opened, printed, brake, done_at, streaming, stream_err, n_done, by_index = False, 0.0, 1.0, None, None, None, 0, False
    pending: list = []
    next_at = quiet_from = peers_at = time.monotonic()
    with ThreadPoolExecutor(MAX_FLIGHT) as outer, ThreadPoolExecutor(MAX_FLIGHT * (len(symbols) + 1)) as inner, \
            ThreadPoolExecutor(1) as slow:
        while not halt.is_set():
            now = datetime.now(NY)
            if (now.hour, now.minute) >= (hh, mm):
                say(f"{a.until} New York reached: stopping.")
                break
            # a new request goes out on schedule without waiting for the previous answer, but only once the run is
            # set up and while the token is far from its renewal; otherwise one at a time (and, with ES and NQ in one
            # process, one run at a time: solo())
            ready, fresh = all("basis" in st for st in states()), token_fresh(client)
            room = len(pending) < (MAX_FLIGHT if ready and fresh else 1)
            if room and time.monotonic() >= next_at:
                args = (grab, client, runs, future, now, snap.OUT, inner, live, ctl)
                pending.append(outer.submit(*args) if fresh else outer.submit(solo, *args))
                next_at = max(next_at + every, time.monotonic())   # late once does not mean a burst afterwards
            pause = max(0.0, min(next_at - time.monotonic(), 0.25))
            if pending:   # until the next request is due; with no room left, until an answer arrives
                done = wait(pending, timeout=pause if room else 0.25, return_when=FIRST_COMPLETED)[0]
            else:
                done = set()
                time.sleep(pause)
            results = []
            for job in done:
                pending.remove(job)
                try:
                    results.append(job.result())
                except Exception as exc:
                    say(f"{now:%H:%M:%S}  failed: {repr(exc)[:200]}")
            for r in sorted(results, key=lambda r: r["now"]):
                errors, lines = r["errors"], []
                if done_at is not None and r["now"] <= done_at:   # an older answer that arrived after a newer one
                    continue
                done_at = r["now"]
                p = live.get() if live else None
                px = (p, datetime.now(NY)) if p is not None else r["px"]
                src = "stream" if p is not None else "request" if px is not None else None
                imp = implied_price(runs, r["chains"])
                if px is None and not r["asked"] and imp:      # between two price checks: index price + basis
                    px = (round(imp[0], 2), r["now"])
                    src = "index+basis"
                elif (px is not None and imp and ctl["index"] and cash_open(r["now"])
                      and r["now"].time() >= OPEN_SETTLE):   # a real price: renew the basis
                    st = runs[imp[1]][1]
                    basis = round(px[0] - r["chains"][imp[1]][1], 2)
                    if not renew_basis(st, basis, jump):
                        ctl["index"] = False   # the index price in the chain does not follow the market: do not rely on it
                        say(f"{r['now']:%H:%M:%S}  the basis read {basis - st['basis']:+.2f} points away from its usual value "
                            f"{MAX_OUTLIERS} times in a row, so the index price in the chain is not live: asking for the "
                            f"{future} price at every snapshot from now on")
                    st["note"] = (f"middle of the last {len(st['basis_seen'])} checks, one every {BASIS_EVERY:.0f} seconds; "
                                  f"between checks {future} is the index plus this basis")
                for sym, chain in r["chains"].items():
                    ses, state = runs[sym]
                    ses.every_s = every
                    try:
                        at = chain_spot(sym, imp, bool(ctl["index"] and cash_open(r["now"])), chain)
                        data = cycle(client, ses, sym, r["now"], state, snap.OUT, chain, px, r["fetch_s"], at)
                        lines.append(line(data))
                        if rec is not None:
                            record(rec, sym, r, data, state, chain, src, px, live)
                    except Exception as exc:
                        errors.append(f"{sym}: {repr(exc)[:160]}")
                n_done += 1 if lines else 0
                mono = time.monotonic()
                if lines and (a.verbose or mono - printed >= PRINT_EVERY):
                    print("\n".join(lines) + f"   answer {r['fetch_s']:.2f}s, {n_done} snapshots", flush=True)
                    printed = mono
                for e in errors:
                    say(f"{r['now']:%H:%M:%S}  failed: {e}")
                if any("429" in e for e in errors):   # too many requests: slow down by half and pause
                    brake = min(brake * 1.5, 20.0)
                    say(f"{r['now']:%H:%M:%S}  Schwab answered 429 (too many requests): slowing down to one snapshot "
                        f"every {pace(brake, bool(p)):.1f} seconds")
                    next_at = time.monotonic() + 10
                    quiet_from = time.monotonic()
                if open_page is not None and not opened and lines:
                    webbrowser.open(open_page.as_uri())
                    opened = True
            if greek_sym:   # the slower greeks fetch: in its own thread, never more than one at a time
                job = gk["job"]
                if job is not None and job.done():
                    gk["job"] = None
                    try:
                        c, quote = job.result()
                        ses, st = runs[greek_sym]
                        g_at = datetime.now(NY)
                        g = greeks_cycle(client, ses, greek_sym, g_at, st, snap.OUT, a, (c, quote))
                        if rec is not None:
                            rec.term(greek_sym, g_at, gk.get("sent"), gk.get("recv"), c, g, st.get("spot") or quote)
                        t, k = g["totals"], g["check"]
                        if a.verbose or not gk.get("said"):
                            say(f"{datetime.now(NY):%H:%M:%S}  greeks of {t['expiries']} {greek_sym} expiries, "
                                f"{t['contracts']} contracts: net delta {t['dex'] / 1e9:+.2f}bn, vega {t['vega'] / 1e6:+.1f}M per vol point, "
                                f"charm {t['charm'] / 1e6:+.1f}M per hour. Against Schwab's own greeks ({k['n']} contracts): "
                                f"vega x{k['vega_ratio']}, theta x{k['theta_ratio']}, delta {k['delta_diff']:+}" if k["delta_diff"] is not None
                                else f"{datetime.now(NY):%H:%M:%S}  greeks of {t['expiries']} {greek_sym} expiries, {t['contracts']} contracts "
                                     f"with open interest")
                            gk["said"] = True
                    except Exception as exc:
                        say(f"{datetime.now(NY):%H:%M:%S}  greeks fetch failed: {repr(exc)[:200]}")
                        if "429" in repr(exc):
                            brake = min(brake * 1.5, 20.0)
                            quiet_from = time.monotonic()
                if (gk["job"] is None and time.monotonic() - gk["at"] >= a.greeks_every and token_fresh(client)
                        and all("basis" in st for st in states())):
                    gk["at"] = time.monotonic()
                    gk["sent"], gk["recv"] = datetime.now(timezone.utc), None
                    gk["job"] = slow.submit(fetch_term, client, greek_sym, datetime.now(NY), a.greeks_days, a.greeks_strikes)
                    gk["job"].add_done_callback(lambda f: gk.__setitem__("recv", datetime.now(timezone.utc)))
            on = bool(live and live.get() is not None)
            if live is not None and (on != streaming or (not on and live.error != stream_err)):
                stream_err = live.error
                say(f"{datetime.now(NY):%H:%M:%S}  {future} price: " + stream_status(on, live))
                streaming = on
            if from_index() != by_index and not on:
                by_index = from_index()
                say(f"{datetime.now(NY):%H:%M:%S}  {future} price: " + (f"from the live index price in the chain, checked against {future} every {BASIS_EVERY:.0f} seconds"
                                                                         if by_index else "one request per snapshot"))
            if ease(brake, time.monotonic() - quiet_from) < brake:   # no 429 for a while: take one step back
                brake, quiet_from = ease(brake, time.monotonic() - quiet_from), time.monotonic()
                say(f"{datetime.now(NY):%H:%M:%S}  no 429 for {RECOVER_S:.0f} seconds: back to one snapshot every "
                    f"{pace(brake, on):.1f} seconds")
            if time.monotonic() - peers_at >= PEERS_EVERY:   # another map started or stopped: share the limit anew
                peers_at, going = time.monotonic(), futures_going(mine.parent, mine)
                n = max(1, len(going))
                if n != ctl["peers"]:
                    ctl["peers"] = n
                    write_frames(page.parent, future, symbols, going)
                    say(f"{datetime.now(NY):%H:%M:%S}  {n} map run{'s' if n > 1 else ''} going: one snapshot every "
                        f"{pace(brake, on):.1f} seconds")
            every = pace(brake, on)


def claim(futures: list[str]) -> list[Path]:
    """Note this process in live/.run_<future>.pid for each future, or stop when another process maps one of them."""
    files = [pid_file(f) for f in futures]
    for f, mine in zip(futures, files):
        other = mine.read_text().strip() if mine.exists() else ""
        if other.isdigit() and int(other) != os.getpid() and pid_alive(int(other)):
            sys.exit(f"a {f} map is already running (process {other}): stop it first")
    for mine in files:
        mine.parent.mkdir(parents=True, exist_ok=True)
        mine.write_text(str(os.getpid()))
    return files


def main() -> None:
    snap.load_env()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--underlying", type=str.upper, choices=sorted(UNDERLYINGS) + ["BOTH"],
                    help="ES (default): /ES from the SPX chain; NQ: /NQ from the NDX chain; BOTH: ES and NQ in this one "
                         "process, shown together on live_map.html")
    ap.add_argument("--symbols", nargs="+", choices=sorted(SOURCES),
                    help="chains to map, shown left to right, all on one future (default: --underlying's index)")
    ap.add_argument("--rate", type=float, default=DEFAULT_RATE, help=f"requests a minute to spend (at most {REQUEST_LIMIT})")
    ap.add_argument("--every", type=float, default=0.0, help="seconds between snapshots; 0 (default) = as fast as --rate allows")
    ap.add_argument("--stream", action="store_true",
                    help="take the future's price from Schwab's quote stream instead of one request per snapshot")
    ap.add_argument("--price-every-snapshot", action="store_true",
                    help="ask for the future's price at every snapshot also in cash hours (default then: every 10 seconds, "
                         "with the live index price from the chain in between)")
    ap.add_argument("--greeks-every", type=float, default=GREEKS_EVERY,
                    help=f"seconds between fetches of every index expiry for the greeks section (default {GREEKS_EVERY:.0f}; 0 = off)")
    ap.add_argument("--greeks-days", type=int, default=GREEKS_DAYS,
                    help=f"calendar days of expiries in that fetch, today's included (default {GREEKS_DAYS})")
    ap.add_argument("--greeks-strikes", type=int, default=GREEKS_STRIKES,
                    help=f"strikes around the price in that fetch, both sides together (default {GREEKS_STRIKES})")
    ap.add_argument("--matrix-minutes", type=float, default=LOOKBACK_MIN,
                    help=f"lookback window of the gamma x vanna grid: price and ATM implied vol direction over this many "
                         f"minutes (default {LOOKBACK_MIN:.0f})")
    ap.add_argument("--no-record", action="store_true",
                    help="do not save every snapshot under data/schwab/gex/rec/ (quant.live.recorder; on by default)")
    ap.add_argument("--record-band", type=float, default=BAND * 100,
                    help=f"percent of the price each side of it whose strikes are saved per snapshot (default {BAND * 100:.0f}; 0 = all)")
    ap.add_argument("--record-flush", type=float, default=FLUSH_S,
                    help=f"seconds between the recorder's writes (default {FLUSH_S:.0f})")
    ap.add_argument("--until", default="16:15", help="New York time to stop at (HH:MM)")
    ap.add_argument("--open", action="store_true", help="open the page in the browser after the first snapshot")
    ap.add_argument("--verbose", action="store_true", help="print every cycle (default: a status line every 15 seconds)")
    a = ap.parse_args()
    for k in ("SCHWAB_API_KEY", "SCHWAB_APP_SECRET"):
        if not os.environ.get(k):
            sys.exit(f"{k} is not set. Add it to {ROOT / '.env'}")
    jobs = jobs_for(a.underlying, a.symbols)
    if a.stream and len(jobs) > 1:
        sys.exit("--stream reads one future (Schwab may allow one stream per login): leave it out with --underlying BOTH")
    client = make_client(os.environ["SCHWAB_API_KEY"], os.environ["SCHWAB_APP_SECRET"], os.environ["SCHWAB_TOKEN_PATH"],
                         extra=ReadOnlyClient.MARKET_DATA)
    files = claim([f for f, _ in jobs])
    a.rec = None if a.no_record else Recorder(snap.OUT / "rec", a.record_flush, a.record_band / 100.0)
    if a.rec is not None:
        print(f"Recording every snapshot under {snap.OUT / 'rec'} (scripts/load_live_data.py reads it; --no-record turns it off)", flush=True)
        global BAR_SINK
        BAR_SINK = a.rec.bars
        for fut, _ in jobs:
            try:
                n = backfill_bars(client, a.rec, fut, BACKFILL_DAYS)
                print(f"Recorded {n:,} {fut} 1-minute bars of the last {BACKFILL_DAYS} days (stream fut_bars)", flush=True)
            except Exception as exc:   # the map runs without it
                print(f"{fut} bar backfill failed: {repr(exc)[:200]}", flush=True)
    halt = threading.Event()

    def stop(*_):   # systemctl stop / restart sends SIGTERM: end like Ctrl-C, so the recorder writes what it holds
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, stop)
    except ValueError:   # not the main thread (tests)
        pass
    page = snap.OUT / "live" / setting(jobs[0][0], "frame")   # with BOTH: live_map.html, which shows ES and NQ
    if len(jobs) > 1:
        print(f"ES and NQ in one process: one page, {page}\n", flush=True)

    def go(i: int, future: str, symbols: list[str]) -> None:
        tag = f"[{future.strip('/')}] " if len(jobs) > 1 else ""
        try:
            run(a, client, future, symbols, halt, page if a.open and i == 0 else None, tag)
        except Exception as exc:   # one future's failure must not end the other's map
            print(f"{tag}{datetime.now(NY):%H:%M:%S}  {future} map stopped: {repr(exc)[:300]}", flush=True)

    threads = [threading.Thread(target=go, args=(i, f, s), daemon=True) for i, (f, s) in enumerate(jobs)]
    try:
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(0.5)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        halt.set()
        for t in threads:
            t.join(5)
        if a.rec is not None:
            a.rec.close()
            print(a.rec.status(), flush=True)
        for mine in files:
            try:
                if mine.read_text().strip() == str(os.getpid()):
                    mine.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    main()
