"""Charm sizing / charm exits in the algo models and the with-vs-without greek filters comparison."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from quant.live import algo_combo as combo
from quant.live import algo_models as am
from quant.live import algo_twoday as tw

DAY = "2026-12-14"


def _bars_greeks():
    bars = am.synthetic_day(DAY)
    g = am.synthetic_greeks(bars, DAY, start="09:31")
    return bars, g


def test_charm_z_is_causal_and_scaled():
    bars, g = _bars_greeks()
    z = am.charm_z(g)
    assert set(z) == {"cz1", "cz5", "cz15"}
    # changing charm after a time must not change any z before it
    g2 = g.copy()
    cut = g.index[200]
    g2.loc[g2.index > cut, "charm"] *= 5
    z2 = am.charm_z(g2)
    for k in z:
        a, b = z[k][z[k].index <= cut], z2[k][z2[k].index <= cut]
        assert np.allclose(a.fillna(0), b.fillna(0))
    assert am.charm_z(g.drop(columns="charm")) == {}


def test_charm_size_doubles_only_trades_with_charm():
    bars, g = _bars_greeks()
    base = am.Model("stack_vwap", lens=(9, 21, 50), side="both", exit="fast_mid")
    sized = am.Model(**{**base.__dict__, "csize": "z5:0.5", "extra": {}})
    b = am.indicators(bars, DAY, 1, "ema", (9, 21, 50), g)
    t0, t1 = am.run(b, base), am.run(b, sized)
    assert [(x["entry_t"], x["exit_t"]) for x in t0] == [(x["entry_t"], x["exit_t"]) for x in t1]
    assert {x["size"] for x in t1} <= {1, 2} and any(x["size"] == 2 for x in t1)
    for a, c in zip(t0, t1):
        assert abs(c["usd"] - a["usd"] * c["size"]) < 1e-6
    # sizing follows the charm z at the signal bar, in the trade's direction
    z = b["cz5"]
    for x in t1:
        sig = b.index[b.index.get_loc(x["entry_t"]) - 1]
        d = -1 if x["side"] == "short" else 1
        assert (x["size"] == 2) == bool(d * z[sig] >= 0.5)


def test_charm_exit_variants():
    bars, g = _bars_greeks()
    b = am.indicators(bars, DAY, 1, "ema", (9, 21, 50), g)
    base = am.Model("stack_vwap", lens=(9, 21, 50), exit="none")
    plain = am.run(b, base)
    ex = am.run(b, am.Model("stack_vwap", lens=(9, 21, 50), exit="none", cexit="z15:0.5"))
    win = am.run(b, am.Model("stack_vwap", lens=(9, 21, 50), exit="none", cexit="z15:0.5:win"))
    be = am.run(b, am.Model("stack_vwap", lens=(9, 21, 50), exit="none", cexit="z15:0.5:be"))
    assert len(ex) >= len(plain) and any(x["why"] == "signal" for x in ex)
    # charm exits fire at the next open after charm turned against the trade
    for x in ex:
        if x["why"] == "signal":
            prev = b.index[b.index.get_loc(x["exit_t"]) - 1]
            assert -1 * b["cz15"][prev] <= -0.5           # short: charm rising = against
    assert all(x["why"] in ("signal", "close", "stop") for x in win)
    assert all(x["why"] in ("stop", "close") for x in be)
    assert "breakeven" in am.describe(am.Model("pullback", cexit="z15:1:be"))
    assert "2 contracts" in am.describe(am.Model("pullback", csize="z15:1"))


def test_model_paths_scale_with_size():
    bars, g = _bars_greeks()
    m = am.Model("stack_vwap", lens=(9, 21, 50), side="both", exit="fast_mid", csize="z5:0.5")
    res, tr = am.sweep(bars, DAY, greeks=g, models=[m], ids=["S"])
    assert "size" in tr and (tr["size"] == 2).any()
    p = combo.model_paths(bars, DAY, tr, {"S": 1})["S"]
    assert set(np.unique(np.abs(p.pos))) <= {0, 1, 2}
    assert p.fills.sum() == 2 * tr["size"].sum()
    runs = tw.run_days([DAY], {DAY: bars}, {DAY: g}, {"S": m})
    eq = tw.equity(runs, ["S"])
    assert abs(eq.S.iloc[-1] - tr.usd.sum()) < 1.0


def test_sweep_versions_and_spec_round_trip():
    m = am.Model("pullback", csize="z15:1", cexit="z15:1:win")
    assert am.from_spec(am.spec_of(m)) == m
    old = am.spec_of(am.Model("pullback")).replace('"csize": "none", ', "").replace('"cexit": "none", ', "")
    assert am.from_spec(old).csize == "none"            # specs written before charm still load
    assert len(am.charm_overlay([am.Model("pullback")])) == len(am.CHARM_SIZES) * len(am.CHARM_EXITS) - 1


def test_compare_demo(tmp_path):
    p = Path(__file__).resolve().parents[1] / "scripts" / "algo_compare.py"
    spec = importlib.util.spec_from_file_location("algo_compare", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--demo", "--workers", "1", "--top", "4", "--out", str(tmp_path)]) == 0
    f = next(tmp_path.glob("compare_*.csv")).read_text()
    for sec in ("SUMMARY", "POINTS", "TOP 20 MODELS - WITHOUT greek filters", "TOP 20 MODELS - WITH greek filters",
                "CHARM SIZING AND EXITS", "GREEK FILTERS AND EXITS", "TOP 10 TRADES - WITHOUT", "EQUITY"):
        assert sec in f
    assert next(tmp_path.glob("compare_*.html")).exists()
