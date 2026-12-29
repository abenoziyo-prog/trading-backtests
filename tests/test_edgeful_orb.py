import json

import numpy as np
import pandas as pd

from quant.live import edgeful_orb as E


def _bars(start, closes, spread=0.5):
    idx = pd.date_range(start, periods=len(closes), freq="1min", tz=E.NY)
    c = np.asarray(closes, float)
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + spread, "low": np.minimum(o, c) - spread, "close": c}, index=idx)


def _sim(o, h, l, c, stop, t1, t2, trig=-1.0, off=0.0, tf=1, start=1, limit=False):
    a = [np.array(x, float) for x in (o, h, l, c)]
    return E.sim(*a, np.arange(len(o)), start, len(o), 1, 100.0, stop, t1, t2, trig, off, tf, 0.25, limit)


def test_stop_beats_target_in_same_bar():
    p1, _, _, code = _sim([100, 100], [100.5, 110], [99.5, 90], [100, 100], 95.0, 105.0, 105.0)
    assert code == 1 and p1 == -5.25


def test_breakeven_trigger_is_a_share_of_the_target_distance():
    # target 5 points away: 50% = 2.5 points. The run to 103 arms the stop at entry, the next bar trades through it
    bars = ([100, 100, 103], [100, 103, 103], [100, 100, 99], [100, 103, 99])
    p1, _, _, code = _sim(*bars, 90.0, 105.0, 105.0, trig=.5)
    assert code == 1 and p1 == -0.25
    assert _sim(*bars, 90.0, 105.0, 105.0, trig=.7)[3] == 3               # 3.5 points never reached
    assert _sim(*bars, 90.0, 105.0, 105.0, trig=.5, off=.2)[0] == 0.75    # stop at entry + 1 point, minus a tick


def test_breakeven_waits_for_the_candle_to_end():
    # 2-minute candles: minute 2 reaches the trigger, minute 3 (same candle) dips below entry: still in the trade
    p1, _, _, code = _sim([100, 100, 103, 101], [100, 100, 103, 101], [100, 100, 99, 101], [100, 100, 101, 101], 90.0, 105.0, 105.0,
                          trig=.5, tf=4)
    assert code == 3 and p1 == 0.75


def test_targets_have_no_slippage_and_session_end_does():
    p1, p2, _, code = _sim([100, 100, 103], [100, 103.5, 104], [100, 99.5, 102], [100, 103, 103], 95.0, 103.0, 120.0)
    assert code == 4 and p1 == 3.0 and p2 == 2.75


def test_asia_session_dated_by_end_day():
    b = _bars("2026-03-02 19:00", [100.0] * 600)        # Monday 19:00 -> Tuesday 04:00
    ss = E.sessions(b, "asia")
    assert ss[0][0] == pd.Timestamp("2026-03-03").date() and ss[0][1] == 1


def test_asia_session_stays_whole_when_the_clocks_change():
    for sunday in ("2026-03-08", "2026-11-01"):
        ss = E.sessions(_bars(f"{sunday} 19:00", [100.0] * 540), "asia")
        assert len(ss) == 1 and ss[0][3] - ss[0][2] == 540
        assert ss[0][0] == (pd.Timestamp(sunday) + pd.Timedelta(days=1)).date()


def test_orb_break_on_candle_close():
    closes = [100, 101, 99, 100, 100] + [100.2] * 5 + [100.4, 100.6, 100.8, 101.0, 102.0] + [102.0] * 380
    b = _bars("2026-03-03 09:30", closes)
    ss = E.sessions(b, "ny")
    e = E.orb_entries(b, ss, 5, 5, 0.25, "ny")
    assert len(e) == 1 and e.orh.iloc[0] == 101.5 and e.orl.iloc[0] == 98.5
    # the 09:40-09:44 candle closes at 102 > 101.5: long entry at the close + 1 tick, path from the next bar
    assert e.px1.iloc[0] == 102.25 and e.st1.iloc[0] == 15 and e["st-1"].iloc[0] == -1


def test_run_and_spec_roundtrip():
    closes = [100, 101, 99, 100, 100] + [100.2] * 5 + [100.4, 100.6, 100.8, 101.0, 102.0] + list(np.linspace(102, 106, 375))
    b = _bars("2026-03-03 09:30", closes)
    s = E.Spec("ES", "ny", "orb", or_min=5, tf=5, tp1=1.0, sl=1.0)
    tr = E.run(b, s)
    assert len(tr) == 1 and tr.exit.iloc[0] == "target" and tr.side.iloc[0] == 1
    assert E.Spec.from_json(json.dumps(s.__dict__)) == s
    assert len(E.TEMPLATES) == 7
    for t in E.TEMPLATES.values():
        assert E.Spec.from_json(json.dumps(t.__dict__)) == t


def test_dollar_cap_pulls_the_stop_in_and_keeps_the_trade():
    closes = [100, 101, 99, 100, 100] + [100.2] * 5 + [100.4, 100.6, 100.8, 101.0, 102.0] + [101.0] * 375
    b = _bars("2026-03-03 09:30", closes)
    s = E.Spec("ES", "ny", "orb", or_min=5, tf=5, tp1=1.0, sl=1.0, max_risk_usd=50)
    tr = E.run(b, s)
    assert len(tr) == 1 and tr.stop_pts.iloc[0] == 1.0 and tr.exit.iloc[0] == "stop"


def _ib_day(after):
    return _bars("2026-03-03 09:30", [100, 104, 96, 100] + [100] * 11 + after + [after[-1]] * (375 - len(after)), spread=0.0)


def test_ib_enters_on_the_pullback_inside_the_range():
    # balance 96-104 (R 8). Breaks to 105, falls back to 100, then runs to 113
    b = _ib_day([105, 105, 105, 105, 105, 102, 100, 100, 104, 113])
    s = E.Spec("ES", "ny", "ib", ib_min=15, tf=5, ext=.25, sl=.75, tp1=.25, tp2=1.0, contracts=2)
    tr = E.run(b, s)
    assert len(tr) == 1 and tr.entry.iloc[0] == 102.0 and tr.stop_pts.iloc[0] == 4.0
    assert tr.usd.iloc[0] == (4 + 10) * 50 - 4                     # targets 106 and 112, measured from the edge at 104
    assert E.run(_ib_day([105] * 10), s).empty                     # no pullback, no trade


def test_ib_order_is_cancelled_when_target_1_trades_first():
    b = _ib_day([107, 107, 107, 107, 107, 102, 100, 100, 104, 113])
    kw = dict(ib_min=15, tf=5, ext=.25, sl=.75, tp1=.25, tp2=1.0, contracts=2)
    assert len(E.run(b, E.Spec("ES", "ny", "ib", **kw))) == 1
    assert E.run(b, E.Spec("ES", "ny", "ib", cancel_at_tp1=True, **kw)).empty


def test_grids_agree_with_run():
    rng = np.random.default_rng(0)
    b = pd.concat([_bars(f"2026-03-{d:02d} 09:30", 100 + np.cumsum(rng.normal(0, .5, 390))) for d in (3, 4, 5, 6)])
    ss, el = E.sessions(b, "ny"), E.minutes(b, "ny")
    a = [b[k].values.astype(float) for k in ("open", "high", "low", "close")]
    e = E.ib_breaks(b, ss, 30, 5, "ny")
    pts, when = E.ib_grid(*a, el, e.br1.values.astype(np.int64), e.st1.values.astype(np.int64), e.i1.values.astype(np.int64),
                          np.ones(len(e), np.int64), e.orh.values.astype(float), e.R.values.astype(float), .2, False, 5, .25,
                          np.array([[.25, .7, .85, .5, 0.0]]))
    tr = E.run(b, E.Spec("ES", "ny", "ib", mode="long_any", ib_min=30, ext=.2, sl=.85, tp1=.25, tp2=.7, be_trigger=.5, be_offset=0.0, contracts=2))
    assert len(tr) == (when < 1e9).sum() and np.isclose(tr.usd.sum(), pts.sum() * 50 - 4 * len(tr))
    e = E.orb_entries(b, ss, 15, 5, .25, "ny")
    pts = E.orb_grid(*a, el, e.st1.values.astype(np.int64), e.i1.values.astype(np.int64), np.ones(len(e), np.int64), e.px1.fillna(0).values,
                     e.R.values.astype(float), 5, .25, np.array([[.5, 1.0, .5, .25]]))
    tr = E.run(b, E.Spec("ES", "ny", "orb", mode="long_any", or_min=15, tp1=.5, sl=1.0, be_trigger=.5, be_offset=.25))
    assert np.isclose(tr.usd.sum(), pts.sum() * 50 - 2 * len(tr))


def test_library_specs_load():
    if not E.LIBRARY.exists():
        return
    lib = E.load_library()
    assert {"library_id", "net_12m", "spec", "cluster", "leader"} <= set(lib.columns)
    assert (lib.net_12m > 0).all() and lib.library_id.is_unique
    for s in lib.spec.head(50):
        E.Spec.from_json(s)


def test_relative_range_and_trend_use_only_earlier_sessions():
    rng = np.random.default_rng(3)
    idx = pd.date_range("2026-01-05 00:00", "2026-03-20 23:59", freq="1min", tz=E.NY)
    c = 5000 + np.cumsum(rng.normal(0, .5, len(idx)))
    b = pd.DataFrame({"open": np.r_[c[0], c[:-1]], "close": c}, index=idx)
    b["high"], b["low"] = b[["open", "close"]].max(axis=1) + .25, b[["open", "close"]].min(axis=1) - .25
    b = b[b.index.dayofweek < 5]
    ss = E.sessions(b, "ny")
    e = E.orb_entries(b, ss, 15, 5, .25, "ny")
    ratio, way = E.day_filters(e, b.close.to_numpy(), True, 5)
    j = 30
    assert np.isclose(ratio[j], e.R[j] / np.median(e.R[j - 20:j]))
    i0 = int(e.i0[j])
    assert way[j] == np.sign(c[i0 - 1] - c[i0 - 1380 * 5:i0].mean())
    # changing every bar from this session's start on leaves its trend unchanged
    b2 = b.copy()
    b2.iloc[i0:] += 500
    assert E.day_filters(e, b2.close.to_numpy(), True, 5)[1][j] == way[j]
    base = E.Spec("ES", "ny", "orb", tp1=.5, sl=1.0, or_min=15, tf=5)
    allt = E.run(b, base)
    up = E.run(b, E.replace(base, trend=(5, 1)))
    dn = E.run(b, E.replace(base, trend=(5, -1)))
    assert 0 < len(up) < len(allt) and len(up) + len(dn) == len(allt)
    small = E.run(b, E.replace(base, rel_range=(0., 1.)))
    med = dict(zip(e.day, ratio))
    assert len(small) and all(np.isnan(med[d]) or med[d] < 1 for d in small.day)
    # a later start date must not change the filters of the days that remain
    late = E.run(b, E.replace(base, rel_range=(0., 1.)), start="2026-03-02")
    assert late.usd.tolist() == small.usd[small.day >= pd.Timestamp("2026-03-02").date()].tolist()


def test_improved_models_match_their_templates_market_and_session():
    assert len(E.IMPROVED) == 7
    for (k, s), t in zip(E.IMPROVED.items(), E.TEMPLATES.values()):
        assert (s.market, s.session, s.kind, s.contracts) == (t.market, t.session, t.kind, t.contracts), k
        assert E.Spec.from_json(json.dumps(E.asdict(s))) == s
    if E.IMPROVED_LIBRARY.exists():
        L = E.load_library(E.IMPROVED_LIBRARY)
        assert set(E.IMPROVED) <= set(L.pick.dropna())
        assert (L.net_12m > 0).all() and (L.net_2018_21_nq > 0).all() and (L.net_2022_25_nq > 0).all()
        for j in L.spec.head(50):
            E.Spec.from_json(j)
