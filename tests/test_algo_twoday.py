"""Two-day report and the greek analysis at the entries (quant.live.algo_twoday, scripts/algo_two_day.py)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from quant.live import algo_models as am
from quant.live import algo_twoday as tw

DAYS = ("2026-12-14", "2026-12-15")


def _runs():
    bars, greeks = tw.synthetic_runs(DAYS)
    models = {"A": am.Model("pullback", lens=(5, 13, 34), side="both", level="mid", tp_sd=3.0, stop="vwap", exit="none"),
              "B": am.Model("stack_vwap", lens=(9, 21, 50), exit="bull_stack")}
    return bars, greeks, models, tw.run_days(list(DAYS), bars, greeks, models)


def test_equity_joins_the_days_and_ends_at_the_trades_pnl():
    bars, greeks, models, runs = _runs()
    eq = tw.equity(runs, ["A", "B", "SHORT_HOLD"])
    assert len(eq) == 2 * tw.SESSION_MIN and list(eq.day.unique()) == list(DAYS)
    for m in ("A", "B"):
        total = sum(r["trades"].loc[r["trades"].model_id == m, "usd"].sum() for r in runs.values() if len(r["trades"]))
        assert abs(eq[m].iloc[-1] - total) < 1.0          # minute equity ends where the closed trades end
    st = tw.equity_stats(eq, ["A", "B"])
    assert (st.max_dd_usd <= 0).all() and set(st.columns) >= {f"pnl_{d}" for d in DAYS}


def test_greek_features_use_only_the_past():
    bars, greeks, _, _ = _runs()
    d = DAYS[0]
    full = tw.greek_features(greeks[d], bars[d], d)
    cut_t = pd.Timestamp(f"{d} 11:30", tz=am.NY)
    part = tw.greek_features(greeks[d][greeks[d].index <= cut_t], bars[d][bars[d].index <= cut_t], d)
    a, b = full.loc[:cut_t], part.loc[:cut_t]
    assert np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True)


def test_entry_tables_and_summary():
    bars, greeks, _, runs = _runs()
    ev = tw.entry_events(runs, bars, greeks)
    assert len(ev) and {"fwd30_pts", "avg_pnl_usd", "gamma_z5", "gamma_rz5"} <= set(ev.columns)
    t = tw.greek_entry_tables(ev)
    assert len(t["corr"]) and len(t["buckets"])
    pts = tw.summary_points(ev, t, tw.lead_lag(bars, greeks, list(DAYS)), list(DAYS))
    assert pts[0].startswith("Sample:") and any("residual" in p.lower() for p in pts)


def test_script_demo_writes_three_files(tmp_path):
    spec = importlib.util.spec_from_file_location("two_day", Path(__file__).resolve().parents[1] / "scripts/algo_two_day.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--demo", "--out", str(tmp_path)]) == 0
    names = sorted(p.name for p in tmp_path.iterdir())
    assert len(names) == 3 and any(n.endswith(".html") for n in names)
    assert "<svg" in next(tmp_path.glob("*.html")).read_text()

