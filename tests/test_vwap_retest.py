import numpy as np
import pandas as pd

from quant.live import vwap_retest as v


def _day(path, vol=100.0):
    """A session whose closes follow `path`; each bar opens at the prior close."""
    c = np.asarray(path, float)
    o = np.r_[c[0], c[:-1]]
    idx = pd.date_range("2026-01-05 09:31", periods=v.N, freq="1min", tz=v.NY)
    b = pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c, "volume": vol}, index=idx)
    return v.make_days(b)[0]


def _up_then_back():
    return _day(np.r_[np.linspace(100, 130, 60), np.linspace(130, 90, v.N - 60)])


def test_retest_is_after_ten_and_on_the_right_side():
    d = _up_then_back()
    assert d.side == 1 and v.TEN < d.hit < v.N
    assert d.l[d.hit] <= d.vw[d.hit] and (d.l[v.TEN + 1:d.hit] > d.vw[v.TEN + 1:d.hit]).all()
    assert _day(np.linspace(100, 200, v.N)).hit == v.N


def test_back_to_vwap_wins_and_away_loses_when_it_returns():
    d = _up_then_back()
    back = v.run_day(d, v.Rule("back", at=5), v.NQ)
    away = v.run_day(d, v.Rule("away", at=5, stop=-1.0, target=0.0), v.NQ)
    assert back[0][1] == -1 and away[0][1] == 1 and away[0][2] < 0


def test_stop_beats_target_in_the_same_bar_and_costs_are_charged():
    d = _day(np.full(v.N, 100.0))
    d.h[50], d.l[50] = 110, 90
    usd, j = v.trade(d, 40, 1, 95.0, np.full(v.N, 105.0), v.N - 1, v.NQ)
    assert j == 50 and np.isclose(usd, (95 - .25 - 100.25) * 20 - 5)


def test_decisions_do_not_use_later_bars():
    d = _up_then_back()
    p = np.r_[np.linspace(100, 130, 60), np.linspace(130, 90, v.N - 60)]
    p[200:] += 50
    e = _day(p)
    for r in v.grid()[::37]:
        a = [(i, s) for i, s, _ in v.run_day(d, r) if i < 200]
        b = [(i, s) for i, s, _ in v.run_day(e, r) if i < 200]
        assert a == b


def test_early_close_days_are_left_out():
    idx = pd.date_range("2026-11-27 09:31", periods=210, freq="1min", tz=v.NY)
    b = pd.DataFrame({k: 100.0 for k in ("open", "high", "low", "close", "volume")}, index=idx)
    assert v.make_days(b) == []
