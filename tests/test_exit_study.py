"""Dynamic exits (quant.live.algo_models dexit) and the multi-day exit study (quant.live.exit_study)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from quant.live import algo_models as am
from quant.live import exit_study as es
from tests.test_algo_models import bars_from

ROOT = Path(__file__).resolve().parents[1]
DAY = "2026-12-14"


def v_shape():
    # flat, a steady fall, then a sharp rally: a short with only a signal exit gives most of it back
    closes = np.r_[np.full(60, 100.0), 100 - np.arange(1, 121) * 0.25, 70 + np.arange(1, 211) * 0.2]
    b = bars_from(closes)
    return am.indicators(b, DAY, 1, "ema", (3, 8, 21), None)


def short_model(**kw):
    return am.Model("stack_vwap", lens=(3, 8, 21), exit="bull_stack", reentry=False, **kw)


def test_atr_trail_exits_on_the_rally_and_keeps_more():
    ind = v_shape()
    base = am.run(ind, short_model())
    trail = am.run(ind, short_model(dexit="atr:2"))
    assert trail[0]["why"] == "stop" and trail[0]["exit_t"] < base[0]["exit_t"]
    assert trail[0]["usd"] > base[0]["usd"]
    # the stop only tightens: it never sits above the entry-side extreme + k ATR seen at entry
    assert trail[0]["exit"] < trail[0]["entry"] + 2 * ind.atr.max() + 1


def test_vwap_sd_target_fills_at_the_band():
    ind = v_shape()
    tr = am.run(ind, short_model(dexit="vwapsd:1"))
    t = tr[0]
    assert t["why"] == "target"
    i = ind.index.get_loc(pd.Timestamp(t["exit_t"]))
    band_prev = ind.vwap.iloc[i - 1] - ind.sd.iloc[i - 1]
    assert np.isclose(t["exit"], min(band_prev, ind.open.iloc[i]))


def test_bandstep_and_giveback_exit_before_the_signal():
    ind = v_shape()
    base = am.run(ind, short_model())[0]
    for spec in ("bandstep", "giveback:0.3", "sdtrail:1"):
        t = am.run(ind, short_model(dexit=spec))[0]
        assert t["exit_t"] <= base["exit_t"], spec


def test_dexit_words_cover_every_exit():
    for ex in es.EXITS[1:]:
        assert am.dexit_words(ex)
    assert "dynamic exit" in am.describe(short_model(dexit="atr:2"))


def test_calibration_and_study_on_synthetic_days():
    b = es.synthetic_days()
    days = es.sessions(b)
    assert len(days) == 5
    cal, touch = es.calibrate(b, days)
    assert len(cal) == 5 and (cal.max_dist_sd > 0).all() and cal.prior10_avg_range.iloc[1:].notna().all()
    q, t = es.calibration_summary(cal, touch)
    assert set(t.band) == {1, 2, 3} and (t.share_touched.between(0, 1)).all()
    res, daily = es.study(b, days[:2], {"A": short_model()})
    assert len(daily) == 2 * len(es.variants(short_model()))
    o = res[res["mode"] == "original"]
    assert len(o) == 1 and np.allclose(res.gain_vs_original_usd, res.total_usd - o.total_usd.iloc[0], atol=0.02)
    assert not es.exit_types(res).empty


def test_script_demo_writes_the_sheet(tmp_path):
    spec = importlib.util.spec_from_file_location("exit_study_script", ROOT / "scripts" / "exit_study.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--demo", "--out", str(tmp_path)]) == 0
    f = next(tmp_path.glob("exit_study_*.csv"))
    txt = f.read_text()
    for want in ("SUMMARY", "CALIBRATION: percentiles", "BAND TOUCHES", "EXIT TYPES", "BEST EXIT PER MODEL",
                 "ALL RESULTS", "DAILY PnL"):
        assert want in txt, want


def test_htf_study_on_synthetic_days():
    from quant.live import htf_study as hs
    bars = es.synthetic_days()
    days = es.sessions(bars)
    al = hs.alignment(bars, days)
    assert set(al["filter"]) == set(hs.FILTERS)
    assert ((al.share_red + al.share_green + al.share_mixed - 1).abs() < 0.01).all()
    m = am.Model("pullback", lens=(5, 13, 34), side="both", level="fast", tp_sd=3.0, stop="vwap", exit="none")
    res, daily = es.study(bars, days, {"A": m}, variants_fn=hs.variants)
    assert len(res) == len(hs.variants(m))
    unf = res[(res["mode"] == "own exit") & (res.exit == "none")].trades_per_day.iloc[0]
    filt = res[(res["mode"] == "own exit") & (res.exit != "none")].trades_per_day
    assert (filt <= unf + 1e-9).all()                  # a filter can only remove entries
    ft = hs.filter_types(res)
    assert len(ft) == 3 * len(hs.FILTERS)
