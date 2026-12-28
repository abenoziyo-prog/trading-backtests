import numpy as np

from quant.live import vwap_asym as a
from quant.live.vwap_retest import N, TEN, make_days
from test_vwap_models import bars

DAYS = make_days(bars(days=40, seed=8))
A = a.Asym(DAYS)


def slow(M, q, at, way, path):
    """The same trade written as a plain loop."""
    s, tm, sf, first, trail = path
    O, H, L, C, V = (x[q] for x in M.frame(way))
    T = TEN + at
    e = O[T + 1] + .25
    sd, OR = M.T.S[q, T], M.T.OR[q]
    d = {"band": e - (V[T] - max(2, (V[T] - C[T]) / sd + .5) * sd) if way == "fade" else e - V[T], "swing": e - L[max(T - 14, 0):T + 1].min() + .25,
         "or0.25": .25 * OR, "or0.5": .5 * OR, "12pt": 12, "25pt": 25, "40pt": 40}[s]
    d = max(d, 5.0)
    stop, best, sc, bad, l1, five = e - d, e, False, 0, None, None
    rng = lambda j: np.mean([H[max(k - 4, 0):k + 1].max() - L[max(k - 4, 0):k + 1].min() for k in range(max(j - 29, 0), j + 1)])
    for j in range(T + 1, N):
        if L[j] <= stop:
            l2 = min(stop, O[j]) - .25 - e
            break
        goal = max(V[j - 1], e + .25 * d) if first == "vwap half" else e + 1.1 * d
        best, new = max(best, H[j]), False
        if not sc and H[j] >= goal:
            l1 = max(goal, O[j]) - e
            stop, sc, new = max(stop, e + min(.2 * d, .5 * l1)), True, True
        bad = bad + 1 if not sc and C[j] <= e - .65 * d else 0
        if j == N - 1 or not sc and (sf and bad >= 5 or tm and j == TEN + (60 if at <= 15 else 90) and C[j] <= e):
            l2 = C[j] - .25 - e
            break
        if sc and not new:
            stop = max(stop, {"low15": L[max(j - 14, 0):j + 1].min() - .25, "low30": L[max(j - 29, 0):j + 1].min() - .25, "atr": best - 3 * rng(j), "close": -np.inf}[trail])
    l1 = l2 if l1 is None else l1
    return ((l2 if first == "1.1R none" else .5 * l1 + .5 * l2) - .6) / d


def test_vector_engine_matches_a_plain_loop():
    for at, way in ((0, "fade"), (15, "join"), (30, "fade")):
        R, D, on = A.run(at, "now", way)
        for k in range(0, len(a.PATHS), 13):
            for q in np.flatnonzero(on[k])[:12]:
                assert abs(R[k, q] - slow(A, q, at, way, a.PATHS[k])) < 1e-4, (at, way, a.PATHS[k], q)


def test_turn_entries_come_after_the_decision_and_before_the_retest():
    for way in a.WAY:
        ok, j = A.entry(5, "turn", way)
        assert ok.any() and (j[ok] > TEN + 5).all() and (j[ok] <= TEN + 35).all() and (j[ok] < A.T.hit[ok]).all()


def test_account_rounds_down_and_steps_risk():
    day = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-12"]
    r, d, on = np.array([-1.05, 2.0, 1.0, 0.0, -1.0]), np.full(5, 12.0), np.ones(5, bool)
    x = a.account(day, r, d, on, 100_000)
    assert x.micros[0] == 31                                  # $750 / $24 a micro
    assert x.micros[1] == int(x.equity[1] * .00375 / 24)      # half size after a full loss
    assert x.micros[2] == int(x.equity[2] * .0075 / 24)
    assert a.account(day, r, d, on, 100_000, a.Rules(unit=10)).micros[0] == 30
    assert a.account(day, r, d, on, 40_000).micros[0] == int(200 / 24)
    assert a.account(day, r, np.full(5, 100.0), on, 25_000, a.Rules(unit=10)).micros.sum() == 0


def test_weekly_limit_halves_the_next_week():
    day = ["2026-01-05", "2026-01-06", "2026-01-12", "2026-01-20"]
    x = a.account(day, [-3.0, -3.0, 1.0, 1.0], [10.0] * 4, [True] * 4, 100_000, a.Rules(cooldown=False))
    assert x.micros[2] == int(x.equity[2] * .00375 / 20) and x.micros[3] == int(x.equity[3] * .0075 / 20)
