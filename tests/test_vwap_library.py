"""The NQ VWAP library and the NQ models of algo-soft-lock."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from quant.live import soft_lock as sl
from quant.live import vwap_library as vl
from quant.live import vwap_models as m
from quant.live import vwap_retest as v
from test_vwap_models import bars

VWAP = {k: e for k, e in sl.load().items() if e["engine"] == "vwap"}


def test_library_file_and_specs_round_trip():
    lib = vl.load()
    assert lib.library_id.is_unique and (lib.net_18m > 0).all() and (lib.trades_18m >= 60).all()
    for x in lib.iloc[::400].itertuples():
        kind, r, side = vl.from_spec(x.spec)
        assert vl.spec_of(kind, r, side) == x.spec and vl.lib_id(x.spec) == x.library_id and vl.family(kind, r) == x.family and vl.words(kind, r, side) == x.rules


CLOCK = {"NQ-VWAP-TIMED-A", "NQ-VWAP-TIMED-B", "NQ-VWAP-JOIN1000", "NQ-VWAP-TURN1030"}


def test_soft_lock_nq_models_and_the_first_five_are_in_the_library():
    assert set(VWAP) == {"NQ-VWAP-MEANREV", "NQ-VWAP-1030", "NQ-VWAP-BANDTREND", "NQ-VWAP-FADE1000", "NQ-VWAP-SHORT1015", "NQ-VWAP-STRENGTH-3R", "NQ-VWAP-DIP-1SD", "NQ-VWAP-PULLBACK", "NQ-VWAP-STRENGTH-CLOSE"} | CLOCK
    ids = set(vl.load().library_id)
    for k in set(VWAP) - CLOCK:
        kind, r, side = VWAP[k]["model"]
        assert vl.lib_id(vl.spec_of(kind, r, side)) in ids


def test_rows_match_the_engines_and_skip_short_sessions():
    b = bars(days=25, seed=7)
    last = b.index[-1].strftime("%Y-%m-%d")
    short = b[(b.index.strftime("%Y-%m-%d") != last) | (b.index.hour < 13)]
    days = sorted(set(b.index.strftime("%Y-%m-%d")))[-3:]
    rows = sl.vwap_rows(days, b, VWAP)
    assert set(rows.day) == set(days) and (rows["sample"] == "in-sample").all()
    assert last not in set(sl.vwap_rows(days, short, VWAP).day)
    R = vl.Runner(b, days[0])
    r = VWAP["NQ-VWAP-1030"]["model"][1]
    want = [sum(x[2] for x in v.run_day(d, r, v.NQ)) for d in R.days]
    np.testing.assert_allclose(rows[rows.model_id == "NQ-VWAP-1030"].pnl_usd, want, atol=0.01)
    r = VWAP["NQ-VWAP-BANDTREND"]["model"][1]
    want = m.run_side(R.B.long, r, v.NQ)[0] + m.run_side(R.B.short, r, v.NQ)[0]
    np.testing.assert_allclose(rows[rows.model_id == "NQ-VWAP-BANDTREND"].pnl_usd, want, atol=0.01)


def test_clock_models_use_the_days_before_and_never_guess_without_them():
    b = bars(days=60, seed=3)
    all_days = sorted(set(b.index.strftime("%Y-%m-%d")))
    env = {k: VWAP[k] for k in CLOCK}
    whole = sl.vwap_rows(all_days, b, env).set_index(["day", "model_id"])
    assert (whole.groupby("model_id").trades.sum() > 0).sum() >= 3
    one = sl.vwap_rows(all_days[-1:], b, env).set_index(["day", "model_id"])          # a daily run sees the same trade
    assert len(one) == 4 and (one.pnl_usd - whole.pnl_usd.reindex(one.index)).abs().max() < .011
    assert set(whole.index.get_level_values(0)) == set(all_days[5:])                  # no average yet: no row
    assert sl.vwap_rows(all_days[-1:], b[b.index >= all_days[-3]], env).empty


def test_tracker_follows_nq_from_the_recorder(tmp_path, monkeypatch):
    b = bars(days=25, seed=8)
    b.index = b.index - pd.Timedelta(minutes=1)
    arch = tmp_path / "arch"
    arch.mkdir()
    b.to_parquet(arch / "NQ_1min.parquet")
    es = b.copy()
    es.to_parquet(arch / "ES_1min.parquet")
    f = Path(__file__).resolve().parents[1] / "scripts" / "algo_track.py"
    sp = importlib.util.spec_from_file_location("algo_track_script", f)
    t = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(t)
    small = vl.load().head(5)
    monkeypatch.setattr(vl, "load", lambda path=None: small)
    day = b.index[-1].strftime("%Y-%m-%d")
    t.main(["--day", day, "--archive", str(arch), "--root", str(tmp_path / "none"), "--out", str(tmp_path / "out"), "--library"])
    led = pd.read_csv(tmp_path / "out" / sl.NAME / "ledger.csv")
    assert set(led.model_id) == {"B01942|E07", "B03202", "B03202|S07", *VWAP}      # no greeks: no row for the flip-sized one
    assert len(pd.read_csv(tmp_path / "out" / "vwap_library_ledger.csv")) == 5
