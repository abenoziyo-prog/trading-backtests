"""The vectorised VWAP models: no look-ahead, mirrored sides, and fills that match a bar-by-bar loop."""
import numpy as np
import pandas as pd
import pytest

from quant.live import vwap_models as m
from quant.live.vwap_retest import N, NQ


def bars(days=12, seed=0, sign=1):
    rng = np.random.default_rng(seed)
    out = []
    for d in pd.bdate_range("2025-03-03", periods=days, tz="America/New_York"):
        t = d + pd.Timedelta(minutes=571) + pd.to_timedelta(np.arange(N), unit="min")
        c = 20000 + sign * np.cumsum(rng.normal(0, 8, N))
        o = np.r_[20000, c[:-1]]
        w = rng.exponential(4, (2, N))
        up, dn = (w[0], w[1]) if sign > 0 else (w[1], w[0])
        out.append(pd.DataFrame(dict(open=o, high=np.maximum(o, c) + up, low=np.minimum(o, c) - dn, close=c, volume=rng.integers(50, 500, N).astype(float)), index=t))
    return pd.concat(out)


SPECS = [m.grid()[i] for i in range(0, len(m.grid()), 97)]


def test_signals_do_not_read_the_future():
    b = bars()
    full = m.Bars(b, "2025-03-03")
    cut = b.copy()
    last = cut.index.normalize() == cut.index[-1].normalize()
    late = last & (cut.index.hour * 60 + cut.index.minute > 720)         # rewrite the last afternoon
    cut.loc[late, ["open", "high", "low", "close"]] += 500
    cut.loc[late, "volume"] *= 9
    other = m.Bars(cut, "2025-03-03")
    k = 720 - 570
    for r in SPECS:
        for x, y in ((full.long, other.long), (full.short, other.short)):
            (s1, p1), (s2, p2) = m.signal(x, r), m.signal(y, r)
            assert (s1[-1, :k] == s2[-1, :k]).all(), r
            np.testing.assert_allclose(p1[-1, :k], p2[-1, :k])


def test_short_is_the_mirror_of_long():
    a, b = m.Bars(bars(seed=3), "2025-03-03"), m.Bars(bars(seed=3, sign=-1), "2025-03-03")
    for r in SPECS[:60]:
        x, y = m.run_side(a.long, r, NQ), m.run_side(b.short, r, NQ)
        np.testing.assert_array_equal(x[1], y[1])
        np.testing.assert_allclose(x[0], y[0], atol=1.0)                 # the SD floor scales with the price level


def slow(w, r, mk, cap=2):
    sig, stopm = m.signal(w, r)
    a, b = m.WINDOWS[r.window]
    out = np.zeros(len(sig))
    for d in range(len(sig)):
        i, n = a, 0
        while i <= b and n < cap:
            if not (sig[d, i] and w.c[d, i] > stopm[d, i]):
                i += 1
                continue
            n += 1
            e, stop = w.o[d, i + 1] + mk.tick, stopm[d, i]
            half = (w.c[d, i] + w.vw[d, i]) / 2
            tg = {"vwap": lambda j: w.vw[d, j - 1], "half": lambda j: half, "band2": lambda j: w.vw[d, j - 1] + 2 * w.sd[d, j - 1],
                  "r2": lambda j: e + 2 * (e - stop), "r3": lambda j: e + 3 * (e - stop)}.get(r.target, lambda j: np.inf)
            if e <= stop + mk.tick or tg(i + 1) <= e:
                i += 1
                continue
            px = None
            for j in range(i + 1, N):
                if r.target == "trail" and j > i + 1 and w.trail[d, j - 1]:
                    px = w.o[d, j] - mk.tick
                elif w.l[d, j] <= stop:
                    px = min(stop, w.o[d, j]) - mk.tick
                elif w.h[d, j] >= tg(j):
                    px = max(tg(j), w.o[d, j])
                if px is not None:
                    break
            if px is None:
                px = w.c[d, N - 1] - mk.tick
            out[d] += (px - e) * mk.point - 2 * mk.commission
            i = j
    return out


@pytest.mark.parametrize("k", range(0, len(SPECS), 6))
def test_fills_match_a_bar_by_bar_loop(k):
    b = m.Bars(bars(seed=5), "2025-03-03")
    for w in (b.long, b.short):
        np.testing.assert_allclose(m.run_side(w, SPECS[k], NQ)[0], slow(w, SPECS[k], NQ), atol=1e-6)
