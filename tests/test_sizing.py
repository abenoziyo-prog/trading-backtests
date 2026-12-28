import numpy as np
import pandas as pd

from quant.live import sizing as z


def _inputs():
    idx = pd.bdate_range("2024-01-02", "2026-12-24")
    rng = np.random.default_rng(1)
    close = pd.Series(5000 * np.exp(np.cumsum(rng.normal(0, .01, len(idx)))), index=idx)
    spx = pd.DataFrame({"open": close, "high": close * 1.005, "low": close * .995, "close": close})
    vix = pd.Series(18 + np.cumsum(rng.normal(0, .2, len(idx))), index=idx)
    s = spx.loc["2025":].copy()
    for t in ("asia", "lon"):
        s[f"{t}_hi"], s[f"{t}_lo"] = s.close + rng.uniform(5, 20, len(s)), s.close - 5
    return s, vix, spx


def test_features_do_not_see_the_day_itself():
    s, vix, spx = _inputs()
    a = z.day_features(s, vix, vix * .9, vix * .8, spx)
    d = s.index[-1]
    v2, spx2, s2 = vix.copy(), spx.copy(), s.copy()
    v2[d] = 80.0
    spx2.loc[d, ["high", "close"]] *= 1.05
    s2.loc[d, "close"] *= 1.05
    b = z.day_features(s2, v2, v2 * .9, v2 * .8, spx2)
    pd.testing.assert_series_equal(a.loc[d], b.loc[d])


def test_same_size_everywhere_is_no_gain():
    usd, dc = np.array([100., -50., 30.]), np.array([0, 1, 1])
    r = z.score(usd, np.full(3, 2.0), dc, 2)
    assert r["gain"] == 0 and r["flat"] == r["sized"] == 80


def test_gain_is_from_picking_better_trades():
    r = z.score(np.array([100., -100.]), np.array([2.0, 0.5]), np.array([0, 1]), 2)
    assert np.isclose(r["sized"], 100 * 1.6 - 100 * .4)


def test_opex_and_holidays():
    idx = pd.bdate_range("2025-01-02", "2025-12-31").difference(pd.to_datetime(["2025-04-18", "2025-07-04"]))
    c = z.calendar(idx, pd.Timestamp("2026-01-02"))
    assert c.opex["2025-04-17"] and c.opex["2025-03-21"] and c.quad["2025-03-21"] and not c.quad["2025-04-17"]
    assert c.pre_holiday["2025-07-03"] and c.post_holiday["2025-07-07"]


def test_buckets():
    t = pd.Series(pd.to_datetime(["2025-01-02 09:31", "2025-01-02 10:30", "2025-01-02 12:00", "2025-01-02 15:30"]))
    assert list(z.bucket(t)) == ["open", "late morning", "midday", "close"]
