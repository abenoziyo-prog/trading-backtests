"""Frozen algo candidates and their out-of-sample ledger (quant.live.algo_track, scripts/algo_track.py)."""
import importlib.util
from pathlib import Path

import pandas as pd

from quant.live import algo_models as am
from quant.live import algo_track as at


def test_candidates_match_the_compare_ids():
    c = at.candidates()
    g = am.grid()
    # base ids are positions in the sweep grid; C00719 = B04021 + 2 contracts on charm z15 + breakeven stop
    assert c["B04021"][2] == g[4020]
    m = c["C00719"][2]
    assert (m.family, m.tf, m.ma, m.lens, m.stop, m.csize, m.cexit) == ("pullback", 1, "wma", (5, 10, 20), "pts:6", "z15:1", "z15:1:be")
    assert c["B02272+GV"][2].greek == "gamma:neg&vega:with" and c["B02272+GV"][1] == "B02272"
    assert all(b in c for _, b, _ in c.values())          # every candidate's base is tracked too


def test_charm_exits_left_out_of_the_sweep():
    assert all(x == "none" or x.endswith(":be") for x in am.CHARM_EXITS)


def test_ledger_replaces_days_and_scores_out_of_sample_only():
    def rows(day, pnl, base):
        return pd.DataFrame([dict(day=day, model_id="X", role="charm sizing", base="B", pnl_usd=pnl, trades=1,
                                  intraday_dd_usd=-100.0, base_pnl_usd=base, short_hold_usd=50.0,
                                  sample="in-sample" if day <= at.FROZEN_AFTER else "out-of-sample")])
    led = at.merge_ledger(None, pd.concat([rows("2026-12-15", 900, 100), rows("2026-12-16", 300, 100)]))
    led = at.merge_ledger(led, rows("2026-12-16", -200, 100))          # re-run of a day replaces it
    led = at.merge_ledger(led, rows("2026-12-17", 500, 600))
    assert len(led) == 3
    s = at.scorecard(led).iloc[0]
    assert s.oos_days == 2 and s.oos_total_usd == 300 and s.oos_vs_base_usd == -400
    assert s.oos_days_beat_base == 0 and s.in_sample_total_usd == 900 and s.oos_closing_dd_usd == -200


def test_track_demo(tmp_path):
    p = Path(__file__).resolve().parents[1] / "scripts" / "algo_track.py"
    spec = importlib.util.spec_from_file_location("algo_track_script", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--demo", "--out", str(tmp_path)]) == 0
    assert mod.main(["--demo", "--day", "2026-12-16", "2026-12-17", "--out", str(tmp_path)]) == 0
    led = pd.read_csv(tmp_path / "ledger.csv")
    assert sorted(led.day.unique()) == ["2026-12-15", "2026-12-16", "2026-12-17"]
    assert len(led) == 3 * len(at.SPEC)
    f = (tmp_path / "track_2026-12-17.csv").read_text()
    for sec in ("SUMMARY", "SCORECARD", "DAY 2026-12-17", "DAILY PnL", "TRADES 2026-12-17"):
        assert sec in f


def test_track_refuses_days_without_greeks(tmp_path, monkeypatch):
    p = Path(__file__).resolve().parents[1] / "scripts" / "algo_track.py"
    spec = importlib.util.spec_from_file_location("algo_track_script2", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    bars = am.synthetic_day("2026-12-16")
    monkeypatch.setattr(mod.am, "load_bars", lambda *a, **k: bars)
    monkeypatch.setattr(mod.am, "load_greeks", lambda *a, **k: pd.DataFrame())
    assert mod.main(["--day", "2026-12-16", "--out", str(tmp_path)]) == 1
    assert not (tmp_path / "ledger.csv").exists()
