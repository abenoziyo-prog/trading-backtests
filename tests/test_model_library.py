"""Model library: pool, distinct profitable models, correlation clusters, stacks, out-of-sample ledger."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from quant.live import algo_models as am
from quant.live import model_library as ml

DAYS = ["2026-12-14", "2026-12-15"]


def _script(name):
    p = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_t", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pool_has_every_source_and_no_sizing_control():
    p = ml.pool()
    srcs = {v[0] for v in p.values()}
    assert {"tracker candidate", "level study: base", "level study: level entry", "level study: sizing",
            "level study: entry filter", "level study: exit"} <= srcs
    assert not any(k.endswith("|S00") for k in p)
    assert sum(v[0] == "level study: level entry" for v in p.values()) == 936
    m = p["L0001"][2]
    assert ml.lib_id(m) == ml.lib_id(am.from_spec(am.spec_of(m)))      # stable id from the settings


def test_keep_profitable_dedupes_and_prefers_simple_sources():
    lib = pd.DataFrame([
        dict(source_id="X|E01", library_id="M-1", source="level study: entry filter", total_usd=500.0, trades=2, trade_key="a", ratio=1.0),
        dict(source_id="X", library_id="M-2", source="level study: base", total_usd=500.0, trades=2, trade_key="a", ratio=1.0),
        dict(source_id="Y", library_id="M-3", source="level study: level entry", total_usd=-5.0, trades=1, trade_key="b", ratio=0.0),
        dict(source_id="Z", library_id="M-4", source="level study: level entry", total_usd=10.0, trades=0, trade_key="", ratio=0.0)])
    k = ml.keep_profitable(lib)
    assert list(k.source_id) == ["X"] and int(k.same_trades.iloc[0]) == 2


def test_cluster_leaders_are_pairwise_below_threshold_and_stacks_scale():
    rng = np.random.default_rng(1)
    base = rng.normal(0, 1, 156)
    flows = pd.DataFrame({"A": base, "B": base + rng.normal(0, 0.1, 156), "C": rng.normal(0, 1, 156),
                          "D": rng.normal(0, 1, 156)})
    lib = pd.DataFrame(dict(source_id=list("ABCD"), library_id=[f"M-{x}" for x in "ABCD"], ratio=[3.0, 2.0, 1.5, 1.0],
                            total_usd=[300.0, 200.0, 150.0, 100.0], family=["f"] * 4, source=["s"] * 4,
                            max_dd_usd=[-100.0] * 4, rules=[""] * 4, side=["short"] * 4))
    out, corr = ml.cluster(lib, flows, 0.7)
    assert out.set_index("source_id").cluster["B"] == out.set_index("source_id").cluster["A"]
    assert list(out[out.leader].source_id) == ["A", "C", "D"]
    off = corr.to_numpy()[~np.eye(len(corr), dtype=bool)]
    assert (off < 0.7).all()
    eq = pd.DataFrame({"day": ["2026-12-14"] * 3 + ["2026-12-15"] * 3, "minute": [0, 1, 2] * 2,
                       "A": [0, 100, 50, 80, 150, 200.0], "C": [0, -20, 10, 30, 40, 60.0], "D": [0, 0, 0, 10, 10, 10.0],
                       "B": [0] * 6, "SHORT_HOLD": [0, 50, 60, 70, 80, 90.0]})
    st = ml.stacks(out, eq, corr, DAYS, sizes=(2,)).set_index("portfolio")
    one, scaled = st.loc["best 2 leaders, 1 contract each"], st.loc["best 2 leaders, scaled to 1 contract in total"]
    assert one.total_usd == 260.0 and scaled.total_usd == 130.0 and scaled.max_dd_usd == one.max_dd_usd / 2


def test_merge_library_keeps_picked_through_and_ledger_counts_oos():
    old = pd.DataFrame(dict(library_id=["M-1"], picked_through=["2026-12-15"], cluster=[1], leader=[True]))
    new = pd.DataFrame(dict(library_id=["M-1", "M-2"], cluster=[1, 2], leader=[True, True]))
    lib = ml.merge_library(old, new, "2026-12-16")
    assert dict(zip(lib.library_id, lib.picked_through)) == {"M-1": "2026-12-15", "M-2": "2026-12-16"}
    led = pd.DataFrame([dict(day=d, library_id=i, sample="out-of-sample" if d > p else "in-sample", pnl_usd=v,
                             trades=1, intraday_dd_usd=-10.0)
                        for d, i, p, v in [("2026-12-16", "M-1", "2026-12-15", 100.0), ("2026-12-16", "M-2", "2026-12-16", 50.0),
                                           ("2026-12-17", "M-1", "2026-12-15", -40.0), ("2026-12-17", "M-2", "2026-12-16", 20.0)]])
    lib = lib.assign(source_id=["a", "b"], family="f", total_usd=[1.0, 1.0], max_dd_usd=[-1.0, -1.0], rules="", ratio=[2.0, 1.0])
    sc = ml.scorecard(led, lib).set_index("library_id")
    assert sc.oos_days["M-1"] == 2 and sc.oos_total_usd["M-1"] == 60.0 and sc.oos_closing_dd_usd["M-1"] == -40.0
    assert sc.oos_days["M-2"] == 1 and sc.oos_total_usd["M-2"] == 20.0
    stk = ml.stack_record(led, lib, sizes=())
    assert stk.oos_days.iloc[0] == 1 and stk.oos_total_usd.iloc[0] == (-40.0 + 20.0) / 2


def test_build_library_and_track_it_demo(tmp_path):
    b = _script("build_library")
    assert b.main(["--demo", "--out", str(tmp_path / "lib")]) == 0
    lib = pd.read_csv(tmp_path / "lib" / "library.csv")
    assert len(lib) and lib.leader.any() and (lib.total_usd > 0).all() and lib.library_id.is_unique
    sheet = next((tmp_path / "lib").glob("library_*.csv")).read_text()
    for sec in ("SUMMARY", "POINTS", "STACKS", "CLUSTERS", "LEADER CORRELATIONS", "SOURCES", "LIBRARY", "EQUITY"):
        assert sec in sheet
    t = _script("algo_track")
    assert t.main(["--demo", "--day", "2026-12-16", "--out", str(tmp_path / "trk"),
                   "--library", str(tmp_path / "lib" / "library.csv")]) == 0
    led = pd.read_csv(tmp_path / "trk" / "library_ledger.csv")
    assert set(led.library_id) == set(lib.library_id) and (led["sample"] == "out-of-sample").all()
    assert (tmp_path / "trk" / "library_track_2026-12-16.csv").exists()
