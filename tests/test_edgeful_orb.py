import json

import numpy as np
import pandas as pd

from quant.live import edgeful_orb as E


def _bars(start, closes, spread=0.5):
    idx = pd.date_range(start, periods=len(closes), freq="1min", tz=E.NY)
    c = np.asarray(closes, float)
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + spread, "low": np.minimum(o, c) - spread, "close": c}, index=idx)


def test_stop_beats_target_in_same_bar():
    o = h = l = c = None
    o = np.array([100.0, 100.0]); h = np.array([100.5, 110.0]); l = np.array([99.5, 90.0]); c = np.array([100.0, 100.0])
    p1, p2, _, code = E.sim(o, h, l, c, 1, 2, 1, 100.0, 100.0, 10.0, 0.5, 0.0, 0.5, -1.0, 0.0, 0.25, False)
    assert code == 1 and p1 == -5.25


def test_breakeven_then_back_to_entry():
    o = np.array([100.0, 100.0, 104.0]); h = np.array([100.0, 104.0, 104.0]); l = np.array([100.0, 100.0, 99.0])
    c = np.array([100.0, 104.0, 99.0])
    # target 100% (110) never hit; 30% run (103) moves the stop to entry; next bar trades through entry
    p1, _, _, code = E.sim(o, h, l, c, 1, 3, 1, 100.0, 100.0, 10.0, 1.0, 0.0, 0.5, 0.3, 0.0, 0.25, False)
    assert code == 1 and p1 == -0.25


def test_two_targets_and_session_end():
    o = np.array([100.0, 100.0, 103.0]); h = np.array([100.0, 103.5, 104.0]); l = np.array([100.0, 99.5, 102.0])
    c = np.array([100.0, 103.0, 103.0])
    p1, p2, _, code = E.sim(o, h, l, c, 1, 3, 1, 100.0, 100.0, 10.0, 0.3, 2.0, 0.5, -1.0, 0.0, 0.25, False)
    assert code == 3 and p1 == 2.75 and p2 == 2.75      # leg 1 at 103 - tick, leg 2 out at the last close - tick


def test_asia_session_dated_by_end_day():
    b = _bars("2026-03-02 19:00", [100.0] * 600)        # Monday 19:00 -> Tuesday 04:00
    ss = E.sessions(b, "asia")
    assert ss[0][0] == pd.Timestamp("2026-03-03").date() and ss[0][1] == 1


def test_asia_session_stays_whole_when_the_clocks_change():
    for sunday in ("2026-03-08", "2026-11-01"):
        ss = E.sessions(_bars(f"{sunday} 19:00", [100.0] * 540), "asia")
        assert len(ss) == 1 and ss[0][3] - ss[0][2] == 540
        assert ss[0][0] == (pd.Timestamp(sunday) + pd.Timedelta(days=1)).date()


def test_orb_break_on_candle_close():
    closes = [100, 101, 99, 100, 100] + [100.2] * 5 + [100.4, 100.6, 100.8, 101.0, 102.0] + [102.0] * 380
    b = _bars("2026-03-03 09:30", closes)
    ss = E.sessions(b, "ny")
    e = E.orb_entries(b, ss, 5, 5, 0.25, "ny")
    assert len(e) == 1 and e.orh.iloc[0] == 101.5 and e.orl.iloc[0] == 98.5
    # the 09:40-09:44 candle closes at 102 > 101.5: long entry at the close + 1 tick, path from the next bar
    assert e.px1.iloc[0] == 102.25 and e.st1.iloc[0] == 15 and e["st-1"].iloc[0] == -1


def test_run_and_spec_roundtrip():
    closes = [100, 101, 99, 100, 100] + [100.2] * 5 + [100.4, 100.6, 100.8, 101.0, 102.0] + list(np.linspace(102, 106, 375))
    b = _bars("2026-03-03 09:30", closes)
    s = E.Spec("ES", "ny", "orb", or_min=5, tf=5, tp1=1.0, sl=1.0)
    tr = E.run(b, s)
    assert len(tr) == 1 and tr.exit.iloc[0] == "target" and tr.side.iloc[0] == 1
    assert E.Spec.from_json(json.dumps(s.__dict__)) == s
    assert len(E.TEMPLATES) == 7


def test_library_specs_load():
    if not E.LIBRARY.exists():
        return
    lib = E.load_library()
    assert {"library_id", "net_12m", "spec", "cluster", "leader"} <= set(lib.columns)
    assert (lib.net_12m > 0).all() and lib.library_id.is_unique
    for s in lib.spec.head(50):
        E.Spec.from_json(s)
