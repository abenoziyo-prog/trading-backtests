import numpy as np

from quant.live import vwap_clock as k
from quant.live.vwap_retest import NQ, make_days, trade
from test_vwap_models import bars


def test_chances_use_earlier_days_only():
    days = make_days(bars(days=90, seed=2))
    full, cut = k.Table(days), k.Table(days[:70])
    for r in k.grid()[::331]:
        a, b = full.run(r), cut.run(r)
        for x, y in zip(a, b):
            np.testing.assert_allclose(np.asarray(x, float)[:70], np.asarray(y, float), atol=1e-6)


def test_one_trade_a_day_and_result_is_the_engine_trade():
    days = make_days(bars(days=60, seed=4))
    T = k.Table(days)
    pnl, on, _ = T.run(k.Clock(at="10:30", by="12:00", chance=0.0, stop=1.0))
    i, n = k.DECIDE["10:30"], 0
    for q, d in enumerate(days):
        assert on[q] == (T.live[q, 1] and T.live[:q, 1].sum() >= 40)
        if on[q]:
            s = -1 if d.c[i] >= d.vw[i] else 1
            dist = abs(d.c[i] - d.vw[i])
            want = trade(d, i + 1, s, d.o[i + 1] - s * dist, np.r_[d.vw[0], d.vw[:-1]], k.MARKS["12:00"], NQ)[0]
            assert abs(pnl[q] - want) < 1e-6
            n += 1
    assert (~on | T.live[:, 1]).all()
