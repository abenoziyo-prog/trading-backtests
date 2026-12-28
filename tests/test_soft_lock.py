import pandas as pd

from quant.live import algo_track as at
from quant.live import day_models as dm
from quant.live import soft_lock as sl


def test_copy_matches_the_solve_model():
    base = at._base("B01942")
    solved = dm.stage2({"B01942": base})["B01942|E07"][1]
    assert sl.load()["B01942|E07"]["model"] == solved


def _row(day, pnl, version="v1"):
    return dict(day=day, model_id="X", version=version, sample="", pnl_usd=pnl, trades=1, intraday_dd_usd=0.0,
                long_hold_usd=10.0)


def test_record_restarts_when_settings_change():
    env = {"X": dict(in_sample_through="2026-12-24", version="v2")}
    old = pd.DataFrame([_row("2026-12-28", 500.0)])
    led = sl.merge_ledger(old, pd.DataFrame([_row("2026-12-28", 100.0, "v2"), _row("2026-12-24", 7.0, "v2")]))
    sc = sl.scorecard(led, env).set_index("sample")
    assert len(led) == 3
    assert sc.loc["out-of-sample", "total_usd"] == 100.0 and sc.loc["in-sample", "total_usd"] == 7.0


def test_same_day_rerun_replaces():
    led = sl.merge_ledger(pd.DataFrame([_row("2026-12-28", 1.0)]), pd.DataFrame([_row("2026-12-28", 2.0)]))
    assert list(led.pnl_usd) == [2.0]
