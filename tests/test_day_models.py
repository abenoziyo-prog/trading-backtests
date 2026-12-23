"""Day search: price-only pool, distinct uncorrelated picks, pinned library rows."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from quant.live import day_models as dm
from quant.live import model_library as ml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
DAYS = ["2026-12-21", "2026-12-22"]


def test_pool_reads_price_only():
    s1 = dm.stage1()
    assert {m.family for _, m in s1.values()} >= {"swing", "pullback", "level_break", "level_retest"}
    k = next(iter(s1))
    for _, m in list(s1.values()) + list(dm.stage2({k: s1[k][1]}).values()):
        assert m.gexit == m.csize == m.cexit == "none"
        assert m.greek == "none" or dm.price_only(m.greek)
        assert m.lsize == "none" or dm.price_only(m.lsize)
        assert not set(m.level.split("+")) & {"wall", "flip", "any"} and "lv" not in m.dexit
    assert not dm.price_only("flip:with&orl:with") and not dm.price_only("room:10")


def test_pick_needs_every_day_up_and_skips_lookalikes():
    r = lambda k, usd, up, key, n=5: dict(source_id=k, library_id="M-" + k, usd_per_contract=usd, up_every_day=up,
                                          trades=n, trade_key=key)
    lib = pd.DataFrame([r("A|E01", 900.0, True, "a"), r("A", 900.0, True, "a"), r("B", 800.0, True, "b"), r("C", 700.0, True, "c"),
                        r("D", 999.0, False, "d"), r("E", 950.0, True, "e", 1), r("F", 990.0, True, "f")])
    c = dm.eligible(lib, exclude=["M-F"])
    assert list(c.source_id) == ["A", "B", "C"]
    rng = np.random.default_rng(0)
    a = rng.normal(size=156)
    fl = pd.DataFrame({"A": a, "B": a + rng.normal(0, .1, 156), "C": rng.normal(size=156)})
    assert dm.pick(c, fl, 5) == ["A", "C"]


def test_added_models_survive_a_rebuild():
    old = pd.DataFrame(dict(library_id=["M-1"], source=["x"], cluster=[1], leader=[True], picked_through=["2026-12-15"],
                            in_latest_build=[True]))
    lib = dm.add_to_library(old, pd.DataFrame(dict(library_id=["M-1", "M-9"], source=["s", "s"])), DAYS)
    x = lib.set_index("library_id")
    assert list(x.index) == ["M-1", "M-9"] and x.picked_through["M-9"] == DAYS[-1] and not x.leader["M-9"]
    new = pd.DataFrame(dict(library_id=["M-2", "M-3"], source=["x", "x"], cluster=[1, 2], leader=[True, True]))
    y = ml.merge_library(lib, new, "2026-12-23").set_index("library_id")
    assert y.in_latest_build.astype(bool).to_dict() == {"M-2": True, "M-3": True, "M-1": False, "M-9": True}
    assert y.cluster["M-9"] == 3


def test_demo(tmp_path):
    import add_day_models as s
    assert s.main(["--demo", "--days", *DAYS, "--check-days", "2026-12-18", "--out", str(tmp_path)]) == 0
    t = next(tmp_path.glob("day_models_*.csv")).read_text()
    for sec in ("SUMMARY", "PICKS", "STACKS", "TRADES", "FAMILIES", "NEXT BEST"):
        assert sec in t
