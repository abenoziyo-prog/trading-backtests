"""The run of every model on the recorded sessions (scripts/algo_all_models.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import algo_all_models as X  # noqa: E402
from quant.live import soft_lock as sl  # noqa: E402
from quant.live import vwap_library as vl  # noqa: E402
from test_vwap_models import bars  # noqa: E402


def test_nq_trades_add_up_to_the_library_runner():
    R = vl.Runner(bars(days=25, seed=7), "2000-01-01")
    lib, cache, seen = vl.load(), {}, 0
    todo = [vl.from_spec(s) for s in lib.spec.iloc[::250]] + [e["model"] for e in sl.load().values() if e["engine"] == "vwap"]
    for kind, r, side in todo:
        t = X.nq_trades(R, kind, r, side, cache)
        usd, n = R.run(kind, r, side)
        np.testing.assert_allclose(np.bincount(t[:, 0].astype(int), t[:, 3], len(R.day)), np.nan_to_num(usd), atol=.01)
        assert len(t) == n[np.isfinite(usd)].sum() and (side == "both" or not len(t) or set(t[:, 1]) == {1 if side == "long" else -1})
        seen += len(t) > 0
    assert seen > 20


def test_table_and_combinations():
    d = ["2026-12-14", "2026-12-15"]
    t = pd.DataFrame([("a", d[0], 1, 10, 3000.), ("a", d[1], -1, 10, -2000.), ("b", d[0], 1, 50, -500.), ("b", d[1], 1, 5, 2500.), ("c", d[0], 1, 10, 100.)], columns=X.COLS)
    k = X.table(t)
    assert k.loc["a", ["trades", "win", "long", "pf", "net", "dd"]].tolist() == [2, .5, .5, 1.5, 1000, -2000]
    P = X.flows(t, ["a", "b", "c"], d)
    assert P.sum(0).tolist() == [1000, 2000, 100] and X.drawdown(P).tolist() == [-2000, -500, 0]
    s, c = X.combine(P)[0]
    want = max(X.score(P[:, list(q)].sum(), X.drawdown(P[:, list(q)].sum(1)[:, None])[0], len(q)) for q in ((0, 1), (1, 2), (0, 1, 2)))
    assert abs(s - want) < 1e-9 and 1 in c
