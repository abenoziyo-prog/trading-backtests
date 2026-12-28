import numpy as np

from quant.live import vwap_timed as t
from quant.live.vwap_retest import NQ, TEN, make_days, trade
from test_vwap_models import bars

DAYS = make_days(bars(days=70, seed=6))


def test_market_entries_match_the_day_engine():
    T = t.Timed(DAYS)
    for at in (0, 15, 45):
        for sn, tn, en, flip, usd, on, _ in T.paths(at, "now"):
            if flip or tn not in ("vwap", "half") or sn not in ("none", "1x", "or0.5"):
                continue
            i = TEN + at
            for q, d in enumerate(DAYS):
                s = -d.side
                if not (d.hit > i and d.side * (d.c[i] - d.vw[i]) > 0):
                    assert not on[q] and usd[q] == 0
                    continue
                dist, e = abs(d.c[i] - d.vw[i]), d.o[i + 1]
                risk = {"none": np.nan, "1x": dist, "or0.5": .5 * (d.h[:TEN + 1].max() - d.l[:TEN + 1].min())}[sn]
                tgt = np.r_[d.vw[0], d.vw[:-1]] if tn == "vwap" else np.full(390, d.c[i] + s * dist / 2)
                assert abs(usd[q] - trade(d, i + 1, s, e - s * risk, tgt, TEN + t.ENDS[en], NQ)[0]) < 1e-6


def test_nothing_reads_later_days_or_later_bars():
    A, B = t.Timed(DAYS), t.Timed(DAYS[:50])
    for at in t.AT:
        np.testing.assert_array_equal(A.filters(at)[:50], B.filters(at))
        cut = TEN + at + 1                                   # bars after the decision do not change the filters
        X = t.Timed(DAYS)
        for k in ("O", "H", "L", "C", "V", "S"):
            getattr(X, k)[:, cut:] += 25.0
        np.testing.assert_array_equal(A.filters(at), X.filters(at))
    for e in t.ENTRIES:                                      # bars after the clock exit do not change the result
        X = t.Timed(DAYS)
        for k in ("O", "H", "L", "C", "V", "pV"):
            getattr(X, k)[:, TEN + 61:] += 40.0
        X.hit = np.where(X.hit > TEN + 60, TEN + 61, X.hit)
        for a, b in zip(A.paths(5, e), X.paths(5, e)):
            if t.ENDS[a[2]] <= 60 and not a[3]:
                np.testing.assert_allclose(a[4], b[4], atol=1e-6)


def test_better_price_and_scale():
    T = t.Timed(DAYS)
    now, far, both = (next(iter(T.paths(0, e))) for e in ("now", "better 1x", "scale"))
    assert 0 < far[5].sum() < now[5].sum() and (both[5] == now[5]).all()
    ok, start, price, *_ = T.legs(0, "better 1x")[0][1]
    c, d = T.C[:, TEN], T.C[:, TEN] - T.V[:, TEN]
    assert (price[ok] >= (c + d)[ok] - 1e-9).all() and (start[ok] < T.hit[ok]).all() and (start[ok] > TEN).all()
