"""The live map's research recorder (quant.live.recorder) and its loader (quant.live.livedata)."""
import importlib.util
import json
import threading
import time as _time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from quant.live import livedata as ld
from quant.live.gex import strike_table, term_greeks, zero_dte
from quant.live.gex_map import Session
from quant.live.recorder import Recorder, compact, slug, underlying_quote
from quant.live.schwab_feed import LivePrice, handle_quote_message

NY = ZoneInfo("America/New_York")
UTC = timezone.utc


def chain(day, spot=7000.0, expiries=None, vol_bump=0.0):
    rows = []
    for e in expiries or [day]:
        for k in range(6800, 7210, 5):
            for side in ("CALL", "PUT"):
                rows.append(dict(put_call=side, expiry=f"{e}", dte=(e - day).days, strike=float(k), open_interest=100.0 + k % 7,
                                 volume=5.0 + vol_bump, iv=18.0 + abs(k - spot) / 100, gamma_schwab=0.001, delta=0.5, bid=1.0, ask=1.1,
                                 mark=1.05, multiplier=100.0, vega_schwab=np.nan, theta_schwab=np.nan, settlement=""))
    return pd.DataFrame(rows)


def test_every_snapshot_is_recorded_with_its_clock_and_read_back(tmp_path):
    day = datetime(2026, 12, 15, 10, 0, tzinfo=NY)
    rec = Recorder(tmp_path, flush_s=3600, band=0.01, start=False)
    ses = Session("/ES", 1.0)
    for i in range(5):
        now = day + timedelta(seconds=i)
        c = chain(day.date(), vol_bump=i)
        spot = 7000.0 + i
        table = strike_table(c, spot, now)
        data = ses.add(now, zero_dte(c, spot, now, "$SPX"), table, spot + 12, 12.0, "note", spot, 0.5, 1.0, None, 18.0)
        sent = now.astimezone(UTC) + timedelta(milliseconds=10)
        u = dict(last=spot, bid=spot - 0.5, ask=spot + 0.5, quoteTime=int(sent.timestamp() * 1000))
        rec.snapshot("$SPX", now, sent, sent + timedelta(milliseconds=900), data, c, table,
                     dict(fut_src="index+basis", **underlying_quote(u)))
    g = term_greeks(chain(day.date(), expiries=[day.date(), day.date() + timedelta(days=3)]), 7002.0, day)
    rec.term("$SPX", day + timedelta(seconds=3), day + timedelta(seconds=2), day + timedelta(seconds=3),
             chain(day.date(), expiries=[day.date(), day.date() + timedelta(days=3)]), g, 7002.0)
    for i in range(3):
        rec.quote("/ES", (day + timedelta(seconds=i, milliseconds=500)).astimezone(UTC), 7012.0 + i, 7011.75 + i, 7012.25 + i)
    rec.flush(final=True)
    # one file per hour after the merge, under rec/<stream>/<SYMBOL>/<date>/
    assert [f.name for f in (tmp_path / "snap" / "SPX" / "2026-12-15").iterdir()] == ["10.parquet"]
    s = ld.read("snap", "SPX", "2026-12-15", root=tmp_path)
    assert len(s) == 5 and list(s.snap_id) == [1, 2, 3, 4, 5]
    assert (s.t_recv_utc - s.t_sent_utc).dt.total_seconds().round(3).eq(0.9).all()
    assert str(s.t_recv_utc.dt.tz) == "UTC" and str(s.t_sent_ny.dt.tz) == "America/New_York"
    assert s.t_snap_ny.iloc[0] == pd.Timestamp(day) and s.idx_bid.iloc[0] == 6999.5 and s.fut_src.iloc[0] == "index+basis"
    # every number of the page's top section is a column, plus the levels on the future
    for k in ("futLast", "net", "flip", "callWall", "putWall", "vex", "chx", "dxx", "vgx", "thx", "callVol", "basis", "fut_flip", "notes"):
        assert k in s, k
    assert s.callVol.iloc[-1] - s.callVol.iloc[0] == 4 * len(strike_table(chain(day.date()), 7000.0, day))
    k = ld.read("strikes0", "SPX", "2026-12-15", root=tmp_path)
    assert set(k.snap_id) == {1, 2, 3, 4, 5} and k.strike.between(7000 * 0.99, 7004 * 1.01).all()
    assert {"call_gex", "put_gex", "dex", "vanna", "charm", "vega", "theta", "call_oi", "put_oi", "c_iv", "p_bid"} <= set(k)
    one = k[k.snap_id == 1].set_index("strike")
    t0 = strike_table(chain(day.date()), 7000.0, day)
    for col in ("call_gex", "put_gex", "dex", "vanna", "charm", "vega", "theta"):   # recomputed as the map computes them
        assert np.allclose(one[col], t0.loc[one.index, col], rtol=1e-5, atol=1e-3), col
    assert (one.call_oi == t0.loc[one.index].call_oi).all() and (one.call_volume == t0.loc[one.index].call_volume).all()
    ex = ld.read("term_exp", "SPX", "2026-12-15", root=tmp_path)
    assert list(ex.expiry) == ["2026-12-15", "2026-12-18", "ALL"] and ex.gex.iloc[-1] == g["totals"]["gex"]
    assert {"gamma_flip", "vanna_flip", "check_vega_ratio"} <= set(ex)   # the all-expiries flips and the Schwab check
    assert {"gv_read", "gv_stable_read", "gv_cell_label", "gv_gamma_time_charm_value", "notes"} <= set(s)   # both grid versions
    assert len(ld.read("term_strike", "SPX", "2026-12-15", root=tmp_path)) == len(g["strikes"])
    assert len(ld.read("term_chain", "SPX", "2026-12-15", root=tmp_path)) == 2 * 82 * 2
    q = ld.read("fut_quotes", "ES", "2026-12-15", root=tmp_path)
    assert list(q["last"]) == [7012.0, 7013.0, 7014.0]
    page = ld.read("page", "SPX", "2026-12-15", root=tmp_path)
    assert len(page) == 1 and json.loads(page.data.iloc[0])["M"]["futLast"] == 7012.0   # the whole page, once a minute
    # the panel: features known at each second, ES from the quotes, forward returns as targets
    p = ld.panel("SPX", "2026-12-15", every="1s", horizons=(1,), root=tmp_path, archive=tmp_path)
    assert len(p) >= 4 and (p.es_src == "quotes").all() and (p.snap_age_s >= 0).all()
    first = p.iloc[0]
    assert first.es == 7012.0 + int((first.t_utc - pd.Timestamp(day).tz_convert("UTC")).total_seconds() - 0.5)
    assert np.isclose(first.fwd_ret_1s, np.log(7013.0 / 7012.0)) or pd.isna(first.fwd_ret_1s)
    sp = ld.strike_panel("SPX", "2026-12-15", "vanna", every="1s", root=tmp_path)
    assert sp.shape[0] >= 4 and 7000.0 in sp.columns
    assert slug("Gamma × time (charm)") == "gamma_time_charm"


def test_parts_of_an_hour_are_merged_and_an_earlier_merge_is_kept(tmp_path):
    d = tmp_path / "snap" / "SPX" / "2026-12-15"
    d.mkdir(parents=True)
    t = pd.Timestamp("2026-12-15 10:00", tz=NY)
    pd.DataFrame(dict(t_recv_ny=[t], x=[1.0])).to_parquet(d / "10.parquet")
    for i in (1, 2):
        pd.DataFrame(dict(t_recv_ny=[t + pd.Timedelta(minutes=i)], x=[float(i + 1)])).to_parquet(d / f"10-0{i}00-000.parquet")
    compact(d, "10")
    assert [f.name for f in d.iterdir()] == ["10.parquet"] and list(pd.read_parquet(d / "10.parquet").x) == [1.0, 2.0, 3.0]


def test_es_1min_bars_are_joined_at_their_end(tmp_path):
    idx = pd.date_range("2026-12-15 10:00", periods=3, freq="1min", tz=NY, name="time")
    pd.DataFrame(dict(open=1.0, high=1.0, low=1.0, close=[7000.0, 7001.0, 7002.0], volume=1), index=idx).to_parquet(tmp_path / "ES_1min.parquet")
    b = ld.es_1min("ES", tmp_path)
    assert b.index[0] == pd.Timestamp("2026-12-15 10:01", tz=NY) and b.bar_start_ny.iloc[0] == idx[0]
    px = ld.es_prices("SPX", "2026-12-15", source="1min", root=tmp_path, archive=tmp_path)
    assert list(px.es) == [7000.0, 7001.0, 7002.0] and (px.es_src == "1min").all()


def test_stream_quotes_keep_bid_and_ask_and_reach_the_recorder():
    lp, seen = LivePrice(), []
    lp.on_quote = lambda last, bid, ask: seen.append((last, bid, ask))
    handle_quote_message(dict(content=[dict(key="/ESZ26", BID_PRICE=7000.25), dict(key="/ESZ26", LAST_PRICE=7000.5, ASK_PRICE=7000.75)]), "/ES", lp)
    assert lp.ticks == 1 and (lp.bid, lp.ask, lp.price) == (7000.25, 7000.75, 7000.5)
    assert seen == [(None, 7000.25, None), (7000.5, 7000.25, 7000.75)]


def test_the_live_loop_records_each_snapshot_without_changing_the_map(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gex_live_rec", Path(__file__).resolve().parents[1] / "bots/gex_live.py")
    live = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)
    monkeypatch.setattr(live.snap, "OUT", tmp_path)
    today = datetime.now(NY).date()

    def fetch(client, symbol, now, state, out, pool=None):
        state.update(day=today)
        c = chain(today)
        c.attrs["underlying"] = dict(last=7000.0, bid=6999.0, ask=7001.0, quoteTime=int(_time.time() * 1000))
        return c, 7000.0

    monkeypatch.setattr(live, "fetch", fetch)
    monkeypatch.setattr(live, "fetch_term", lambda client, symbol, now, days, strikes: (chain(today, expiries=[today, today + timedelta(days=7)]), 7000.0))
    monkeypatch.setattr(live, "last_price", lambda client, future, now: (7012.0, now))
    monkeypatch.setattr(live, "start_basis", lambda client, future, idx, now: (12.0, "test"))
    monkeypatch.setattr(live, "save_next_oi", lambda *a, **k: [])
    client = SimpleNamespace(token_metadata=SimpleNamespace(token={"expires_at": _time.time() + 3600}))
    rec = Recorder(tmp_path / "rec", flush_s=3600)
    a = SimpleNamespace(stream=False, price_every_snapshot=False, rate=110.0, every=0.2, until="23:59", verbose=False,
                        greeks_every=600.0, greeks_days=10, greeks_strikes=120, rec=rec)
    files = live.claim(["/ES"])
    halt = threading.Event()
    t = threading.Thread(target=live.run, args=(a, client, "/ES", ["$SPX"], halt, None, ""))
    t.start()
    csv = tmp_path / "gex_live.csv"
    deadline = _time.monotonic() + 30
    while _time.monotonic() < deadline and not (rec.ids.get(("snap", "$SPX"), 0) >= 3 and rec.ids.get(("term", "$SPX"))):
        _time.sleep(0.1)
    halt.set()
    t.join(10)
    for f in files:
        f.unlink()
    rec.close()
    assert rec.errors == 0, rec.last_error
    n = len(pd.read_csv(csv))
    day = f"{datetime.now(NY):%Y-%m-%d}"
    s = ld.read("snap", "SPX", day, root=tmp_path / "rec")
    assert len(s) == n and (s.t_recv_utc >= s.t_sent_utc).all() and s.idx_bid.notna().all()
    g = pd.read_csv(csv)   # the recorded numbers are the map's own
    assert np.allclose(s.net.to_numpy(), g.net_gex.to_numpy()) and np.allclose(s.futLast.to_numpy(), g.fut_last.to_numpy())
    assert len(ld.read("term_exp", "SPX", day, root=tmp_path / "rec")) == 3
    assert ld.read("term_exp", "SPX", day, root=tmp_path / "rec").t_recv_utc.notna().all()


def _candles(t0, closes, vol=100):
    ms = int(pd.Timestamp(t0).timestamp() * 1000)
    return [dict(datetime=ms + i * 60_000, open=c - 1, high=c + 1, low=c - 2, close=c, volume=vol + i) for i, c in enumerate(closes)]


def test_future_bars_are_recorded_once_per_change_and_read_back_complete(tmp_path):
    rec = Recorder(tmp_path, flush_s=3600, start=False)
    t0 = pd.Timestamp("2026-12-15 10:00", tz=NY)
    # three requests: the 10:02 minute is still forming in the first two, then it is complete
    rec.bars("/ES", (t0 + pd.Timedelta(minutes=2, seconds=20)).to_pydatetime(), _candles(t0, [7000.0, 7001.0, 7002.0]))
    rec.bars("/ES", (t0 + pd.Timedelta(minutes=2, seconds=30)).to_pydatetime(), _candles(t0, [7000.0, 7001.0, 7003.0]))
    rec.bars("/ES", (t0 + pd.Timedelta(minutes=3, seconds=5)).to_pydatetime(), _candles(t0, [7000.0, 7001.0, 7003.5, 7004.0]))
    rec.flush(final=True)
    raw = pd.concat(pd.read_parquet(f) for f in (tmp_path / "fut_bars" / "ES").glob("*/*.parquet"))
    assert len(raw) == 3 + 1 + 2          # unchanged complete minutes are not written again
    b = ld.recorded_1min("ES", tmp_path)
    assert list(b.index) == list(pd.date_range(t0, periods=3, freq="1min", tz=NY))   # 10:03 never completed: left out
    assert list(b.close) == [7000.0, 7001.0, 7003.5] and b.volume.iloc[2] == 102


def test_recorded_bars_win_and_the_archive_fills_the_gaps(tmp_path):
    rec = Recorder(tmp_path / "rec", flush_s=3600, start=False)
    t0 = pd.Timestamp("2026-12-15 10:00", tz=NY)
    rec.bars("/ES", (t0 + pd.Timedelta(minutes=5)).to_pydatetime(), _candles(t0 + pd.Timedelta(minutes=2), [7100.0, 7101.0]))
    rec.flush(final=True)
    idx = pd.date_range(t0, periods=5, freq="1min", tz=NY, name="time")
    pd.DataFrame(dict(open=1.0, high=1.0, low=1.0, close=[7000.0, 7001.0, 7002.0, 7003.0, 7004.0], volume=1),
                 index=idx).to_parquet(tmp_path / "ES_1min.parquet")
    b = ld.bars_1min("ES", tmp_path, tmp_path / "rec")
    assert list(b.close) == [7000.0, 7001.0, 7100.0, 7101.0, 7004.0]
    assert list(b.src) == ["archive", "archive", "recorded", "recorded", "archive"]
    e = ld.es_1min("ES", tmp_path, rec=tmp_path / "rec")
    assert e.index[2] == pd.Timestamp("2026-12-15 10:03", tz=NY) and e.close.iloc[2] == 7100.0


def test_the_map_hands_every_candle_list_to_the_recorder_and_backfills(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gex_live_bars", Path(__file__).resolve().parents[1] / "bots/gex_live.py")
    live = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)
    t0 = pd.Timestamp("2026-12-15 10:00", tz=NY)
    candles = _candles(t0, [7000.0, 7001.0])

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return dict(candles=candles)

    asked = []
    client = SimpleNamespace(get_price_history_every_minute=lambda sym, **k: asked.append((sym, k)) or Resp())
    got = []
    monkeypatch.setattr(live, "BAR_SINK", lambda fut, recv, c: got.append((fut, len(c))))
    px = live.last_price(client, "/ES", datetime.now(NY))
    assert px[0] == 7001.0 and got == [("/ES", 2)]
    live.last_price(client, "SPY", datetime.now(NY))          # an ETF price is not a future bar
    assert got == [("/ES", 2)]
    rec = Recorder(tmp_path, flush_s=3600, start=False)
    assert live.backfill_bars(client, rec, "/ES", 15) == 2
    k = asked[-1][1]
    assert k["need_extended_hours_data"] and (k["end_datetime"] - k["start_datetime"]).days == 15
