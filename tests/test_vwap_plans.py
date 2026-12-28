import numpy as np

from quant.live import vwap_plans as p
from quant.live.vwap_retest import NQ, TEN, Rule, make_days, run_day
from test_vwap_models import bars

DAYS = make_days(bars(days=60, seed=5))


def test_plain_fade_is_the_engine_trade():
    T = p.Table(DAYS)
    for at, end, stop, mult in ((0, TEN + 90, "none", 0.), (5, TEN + 120, "none", 0.), (30, 389, "none", 0.)):
        got = T.run(p.Sized(p.Plan(at=at, stop=stop, end=end)))[0]
        want = [sum(x[2] for x in run_day(d, Rule("back", at, stop=mult, end=end), NQ)) for d in DAYS]
        np.testing.assert_allclose(got, want, atol=1e-6)


def test_size_weekday_and_micro_costs():
    T = p.Table(DAYS)
    one = T.trades(p.Plan())
    half = T.run(p.Sized(p.Plan(), (.5, .5, .5)))[0]
    np.testing.assert_allclose(half[one[:, 0].astype(int)], one[:, 1] * 10 - 6.0, atol=1e-6)
    off = T.run(p.Sized(p.Plan(), slow=0.0))
    assert not off[0][T.slow].any() and not off[1][T.slow].any() and off[1][~T.slow].any()


def test_nothing_uses_later_bars():
    """Changing the bars after the entry bar never changes whether or where a trade is entered."""
    rng = np.random.default_rng(1)
    for key, P in p.plans().items():
        for q in P[::23]:
            for d in DAYS[:12]:
                t = p.run_day(d, q)
                if not t:
                    continue
                i = t[0][4]
                b = {k: getattr(d, k).copy() for k in ("o", "h", "l", "c", "vw", "sd")}
                shift = rng.normal(0, 40)
                for k in ("o", "h", "l", "c", "vw"):
                    b[k][i + 1:] += shift
                hit = d.hit if d.hit <= i else i + 5
                e = p.run_day(type(d)(d.day, **b, side=d.side, hit=hit, v=d.v, cv=d.cv), q)
                assert e and e[0][2:5] == t[0][2:5], (key, q)


def test_confirmation_needs_a_lower_high_or_higher_low():
    for how in ("swing", "bar5"):
        for d in DAYS[:20]:
            k = np.flatnonzero(p.confirmed(d, d.side, how))
            assert not len(k) or k[0] >= TEN + 6
            if len(k) and how == "bar5":
                x, i = (d.h if d.side > 0 else -d.l), k[0]
                assert x[i - 4:i + 1].max() < x[i - 9:i - 4].max()


def test_as_written_and_grid_run():
    T = p.Table(DAYS)
    for r in p.as_written().values():
        net, n, w = T.run(r)
        assert len(net) == len(DAYS) and n.sum() > 0 and (w <= n).all() and r.words()
