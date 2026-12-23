"""Aggregate solver: leave-one-day-out picks never see the day they are scored on; the demo writes every section."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import solve_aggregate as sa  # noqa: E402


def test_leave_one_out_ignores_the_scored_day():
    lib = pd.DataFrame(dict(source_id=["A", "B", "C"], trades=[3, 3, 3], trades_2_contracts=[0, 0, 1], rules="",
                            pnl_x=[100.0, -50.0, 900.0], pnl_y=[-20.0, 60.0, 900.0]))
    r = sa.leave_one_out(lib, ["x", "y"]).set_index("day")
    assert r.picked_on_other_days["x"] == "B" and r.pnl_on_this_day["x"] == -50.0
    assert r.picked_on_other_days["y"] == "A" and r.pnl_on_this_day["y"] == -20.0


def test_demo(tmp_path):
    assert sa.main(["--demo", "--workers", "2", "--out", str(tmp_path)]) == 0
    t = next(tmp_path.glob("aggregate_*.csv")).read_text()
    for sec in ("SUMMARY", "BEST, 1 contract", "BEST PER FAMILY", "STACKS", "LEAVE ONE DAY OUT", "CEILING"):
        assert sec in t
