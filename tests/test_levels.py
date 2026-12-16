"""Price levels (quant.live.levels) and the level filters / exits / sizing of quant.live.algo_models."""
import numpy as np
import pandas as pd

from quant.live import algo_models as am
from quant.live import level_study as ls
from quant.live import levels as lv

NY = am.NY
DAY = "2026-12-15"            # a Tuesday


def overnight_bars():
    """1-minute bars (index = bar END) from the prior 09:31 to DAY 16:00 with known session extremes."""
    t = pd.date_range(pd.Timestamp("2026-12-14 09:31", tz=NY), pd.Timestamp(f"{DAY} 16:00", tz=NY), freq="1min")
    c = np.full(len(t), 100.0)
    b = pd.DataFrame({"open": c, "high": c + 0.25, "low": c - 0.25, "close": c, "volume": 100.0}, index=t)

    def put(a, z, hi, lo):
        m = (b.index > pd.Timestamp(a, tz=NY)) & (b.index <= pd.Timestamp(z, tz=NY))
        b.loc[m, "high"] = hi
        b.loc[m, "low"] = lo
    put("2026-12-14 12:00", "2026-12-14 12:05", 120.0, 99.0)      # prior-day high 120
    put("2026-12-14 14:00", "2026-12-14 14:05", 101.0, 90.0)      # prior-day low 90
    put("2026-12-14 21:00", "2026-12-14 21:05", 110.0, 95.0)      # Asia
    put(f"{DAY} 03:00", f"{DAY} 03:05", 108.0, 97.0)              # London
    put(f"{DAY} 09:31", f"{DAY} 09:40", 130.0, 70.0)              # opening range, after the overnight window
    return b


def test_session_levels_from_their_windows():
    s = lv.session_levels(overnight_bars(), DAY)
    assert (s["pdh"], s["pdl"]) == (120.0, 90.0)
    assert (s["asia_h"], s["asia_l"]) == (110.0, 95.0)
    assert (s["lon_h"], s["lon_l"]) == (108.0, 97.0)
    assert (s["onh"], s["onl"]) == (110.0, 95.0)                 # 18:00-09:30: the 09:31 bars are not overnight


def test_opening_range_is_known_only_after_15_minutes():
    f = lv.frame(overnight_bars(), DAY, None)
    assert f.loc[pd.Timestamp(f"{DAY} 09:44", tz=NY), ["orh", "orl"]].isna().all()
    assert tuple(f.loc[pd.Timestamp(f"{DAY} 09:45", tz=NY), ["orh", "orl"]]) == (130.0, 70.0)
    assert f[list(lv.DEALER_LEVELS)].isna().all().all()          # no recorder: no dealer levels


def test_prior_day_levels_dropped_after_a_contract_roll():
    b = overnight_bars()
    m = b.index > pd.Timestamp("2026-12-14 18:00", tz=NY)
    b.loc[m, ["open", "high", "low", "close"]] += 80.0            # the new contract trades 80 pts higher
    s = lv.session_levels(b, DAY)
    assert np.isnan(s["pdh"]) and np.isnan(s["pdl"]) and s["onh"] == 190.0


def frame_with(levels: dict, closes):
    t = pd.date_range(pd.Timestamp(f"{DAY} 09:31", tz=NY), periods=len(closes), freq="1min")
    c = np.asarray(closes, float)
    o = np.r_[c[0], c[:-1]]
    b = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.25, "low": np.minimum(o, c) - 0.25, "close": c,
                      "volume": 1000.0}, index=t)
    g = pd.DataFrame(levels, index=t)
    return am.indicators(b, DAY, 1, "ema", (3, 8, 21), g)


def test_level_filter_room_and_time_tokens():
    closes = np.r_[np.full(30, 100.0), 100 - np.arange(1, 61) * 0.2]
    ind = frame_with({"flip": 95.0, "pwall": 85.0}, closes)
    side = am.greek_ok(ind, "flip:with", -1)                       # short: close below the flip
    assert (side == (ind.close < 95.0)).all()
    room = am.level_room(ind, -1)
    i = ind.index[-1]
    assert np.isclose(room[i], ind.close[i] - 85.0)                  # below the flip: the put wall is next
    assert (am.greek_ok(ind, "room:5", -1) == (room >= 5)).all()
    tod = am.greek_ok(ind, "tod:0930-1000", -1)
    assert tod[pd.Timestamp(f"{DAY} 10:00", tz=NY)] and not tod[pd.Timestamp(f"{DAY} 10:01", tz=NY)]
    words = am.describe(am.Model("stack_vwap", greek="room:10", lsize="flip:with", dexit="lvtp:5"))
    assert "at least 10 pts away" in words and "2 contracts when price on the trade's side of the 0DTE gamma flip" in words


def test_level_target_fills_one_tick_before_the_level_and_sizing_doubles():
    closes = np.r_[np.full(30, 100.0), 100 - np.arange(1, 61) * 0.2]
    ind = frame_with({"pwall": 90.0}, closes)
    m = am.Model("stack_vwap", lens=(3, 8, 21), reentry=False, exit="none", dexit="lvtp:2", lsize="pwall:against")
    tr = am.run(ind, m)
    assert tr[0]["why"] == "target" and np.isclose(tr[0]["exit"], 90.25) and tr[0]["size"] == 2
    base = am.run(ind, am.Model("stack_vwap", lens=(3, 8, 21), reentry=False, exit="none"))
    assert base[0]["why"] == "close" and base[0]["size"] == 1


def test_level_stop_trails_behind_broken_levels():
    closes = np.r_[np.full(30, 100.0), 100 - np.arange(1, 31) * 0.3, 91 + np.arange(1, 31) * 0.3]
    ind = frame_with({"lon_l": 95.0}, closes)
    m = am.Model("stack_vwap", lens=(3, 8, 21), reentry=False, exit="none", dexit="lvstop:1")
    tr = am.run(ind, m)
    assert tr[0]["why"] == "stop" and np.isclose(tr[0]["exit"], 96.0 + 0.25)   # level + 1 pt, plus slippage


def test_rule_sets_change_one_axis_and_score_against_the_base():
    m = am.Model("stack_vwap")
    spec = ls.rule_sets({"B1": m})
    assert spec["B1"][1] == "base"
    axes = {a for _, a, _, _ in spec.values()}
    assert axes == {"base", "entry filter", "exit", "sizing"}
    e = next(v for k, v in spec.items() if v[1] == "entry filter")
    assert e[3].greek == e[2] and e[3].dexit == "none" and e[3].lsize == "none"
    stats = pd.DataFrame([dict(model_id="B1", total_usd=100.0, max_dd_usd=-50.0, pnl_d1=40.0, pnl_d2=60.0),
                          dict(model_id="B1|E00", total_usd=150.0, max_dd_usd=-40.0, pnl_d1=50.0, pnl_d2=100.0)])
    sc = ls.score(stats, {k: spec[k] for k in ("B1", "B1|E00")}, ["d1", "d2"])
    r = sc.iloc[0]
    assert r.settings == 1 and r.share_improved_every_day == 1.0 and r.median_change_usd == 50.0 and r.median_dd_change_usd == 10.0


def test_level_break_shorts_the_close_under_a_support_level_below_vwap():
    closes = np.r_[np.full(30, 100.0), 100 - np.arange(1, 61) * 0.2]       # falls through 95 at bar 30 + 25
    ind = frame_with({"orl": 95.0, "orh": 105.0}, closes)
    m = am.Model("level_break", level="or", exit="none", stop="pts:10", side="short")
    e = am.signals(ind, m, -1)["entry"]
    first = ind.index[np.flatnonzero(e)[0]]
    assert ind.close[first] < 95.0 and ind.close.shift(1)[first] >= 95.0 and e.sum() == 1
    assert am.level_group("or+wall", -1) == ["orl", "pwall"] and am.level_group("on", 1) == ["onh"]
    assert "support level" in am.describe(m)


def test_level_retest_shorts_a_rejection_from_below():
    closes = np.r_[np.full(30, 100.0), 100 - np.arange(1, 21) * 0.5, 90 + np.arange(1, 11) * 0.45, np.full(30, 93.0)]
    ind = frame_with({"lon_l": 95.0}, closes)
    ind.loc[ind.index[61], "high"] = 95.5                      # a wick back up to the broken London low
    m = am.Model("level_retest", level="lon", k=1.0, exit="none", stop="pts:6")
    e = am.signals(ind, m, -1)["entry"]
    # the first break through 95 (bars 30-45) is not a retest; the bounce back to within 1 pt of 95 is (bar 58 on)
    assert not e[:56].any() and np.flatnonzero(e)[0] == 58 and e[61]
