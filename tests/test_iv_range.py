import lzma
import struct

import numpy as np
import pandas as pd
import pytest

from quant import iv_range as ivr


def _day(prices, start="2026-06-01 09:30"):
    t = pd.date_range(start, periods=len(prices), freq="1min", tz=ivr.NY)
    p = np.asarray(prices, float)
    return pd.DataFrame({"open": p, "high": p + 0.1, "low": p - 0.1, "close": p}, index=t)


def test_parse_cboe():
    d = ivr.parse_cboe("DATE,OPEN,HIGH,LOW,CLOSE\n12/21/2026,10.77,12.49,9.54,12.39\n12/22/2026,10.61,13.1,9.4,13.03\n")
    assert list(d.index.strftime("%Y-%m-%d")) == ["2026-12-21", "2026-12-22"]
    assert d.loc["2026-12-22", "close"] == pytest.approx(13.03)


def test_decode_bi5_scales_and_drops_flat_padding():
    recs = [(0, 7000000, 7001000, 6999000, 7002000, 1.0), (60, 7001000, 7001000, 7001000, 7001000, 0.0)]
    raw = lzma.compress(b"".join(struct.pack(">5if", *r) for r in recs))
    d = ivr.decode_bi5(raw, pd.Timestamp("2026-12-01"), 1000.0)
    assert len(d) == 1
    assert d.iloc[0].tolist() == pytest.approx([7000.0, 7002.0, 6999.0, 7001.0])
    assert str(d.index[0]) == "2026-12-01 00:00:00+00:00"


def test_iv_for_day_uses_prior_close_only():
    iv = pd.DataFrame({"open": [10.0, 20.0], "close": [11.0, 21.0]},
                      index=pd.to_datetime(["2026-06-01", "2026-06-02"]))
    assert ivr.iv_for_day(iv, pd.Timestamp("2026-06-02"), "prev_close") == 11.0
    assert ivr.iv_for_day(iv, pd.Timestamp("2026-06-02"), "open") == 20.0
    assert np.isnan(ivr.iv_for_day(iv, pd.Timestamp("2026-06-01"), "prev_close"))


def test_daily_sigma_rule_of_16():
    assert ivr.daily_sigma(1000.0, 15.87) == pytest.approx(1000 * 0.1587 / np.sqrt(252))


def test_fade_short_hits_target_next_bar_fill():
    # anchor 100, sigma 10, k=1 -> upper edge 110. Touch at 09:40, fill at 09:41 open (111), back to 100 later.
    px = [100] * 10 + [110, 111, 108, 104, 100] + [100] * 400
    g = _day(px)
    tr = ivr.fade_day(g, 10.0, ivr.Params(k=1.0, stop=0.5, target="open", first_entry="09:35"), pd.Timestamp("2026-06-01"))
    assert len(tr) == 1
    t = tr[0]
    assert t.side == -1 and t.px_in == 111 and t.why == "target"
    assert t.px_out == pytest.approx(100.0)
    assert t.pts == pytest.approx(11.0)


def test_fade_stop_checked_first_and_no_entry_before_window():
    # touch at 09:31 is ignored (before first_entry); later touch at 09:40, then runs through the stop
    px = [100, 112] + [100] * 8 + [110, 111, 117, 120] + [120] * 400
    g = _day(px)
    tr = ivr.fade_day(g, 10.0, ivr.Params(k=1.0, stop=0.5, target="open", first_entry="09:35"), pd.Timestamp("2026-06-01"))
    assert len(tr) == 1 and tr[0].why == "stop"
    assert tr[0].t_in.strftime("%H:%M") == "09:41"
    assert tr[0].px_out == pytest.approx(117.0)  # bar opened through the 116 stop


def test_fade_flat_at_close():
    px = [100] * 10 + [90, 89] + [89] * 400
    g = _day(px)
    tr = ivr.fade_day(g, 10.0, ivr.Params(k=1.0, stop=2.0, target="open", first_entry="09:35", flat="15:55"),
                      pd.Timestamp("2026-06-01"))
    assert len(tr) == 1 and tr[0].side == 1 and tr[0].why == "time"
    assert tr[0].t_out.strftime("%H:%M") == "15:55"


def test_breakout_long_holds_to_flat_and_fills_next_bar():
    px = [100] * 10 + [111, 112, 115] + [118] * 400   # close beyond 110 at 09:40 -> long at 09:41 open
    g = _day(px)
    tr = ivr.breakout_day(g, 10.0, ivr.BreakoutParams(k=1.0, stop=0.5, ext=0.0), pd.Timestamp("2026-06-01"))
    assert len(tr) == 1 and tr[0].side == 1 and tr[0].px_in == 112
    assert tr[0].why == "time" and tr[0].px_out == 118


def test_breakout_stop_gap_fills_at_open():
    px = [100] * 10 + [111, 112, 100] + [100] * 400   # long 112, stop 107; next bar opens 100 -> filled 100
    g = _day(px)
    tr = ivr.breakout_day(g, 10.0, ivr.BreakoutParams(k=1.0, stop=0.5), pd.Timestamp("2026-06-01"))
    assert tr[0].why == "stop" and tr[0].px_out == 100


def test_target_rule_goes_with_move_and_takes_band():
    px = [100] * 30 + [104] + [105, 107, 110, 111] + [111] * 400   # 09:59 close 100? -> set move before 10:00
    px[29] = 104                                                   # 09:59 close 104 = +0.4 sigma
    g = _day(px)
    tr = ivr.target_day(g, 10.0, ivr.TargetParams(entry="10:00", m=0.25, k=1.0, stop=0.5), pd.Timestamp("2026-06-01"))
    assert len(tr) == 1 and tr[0].side == 1 and tr[0].px_in == 104
    assert tr[0].why == "target" and tr[0].px_out == 110


def test_target_rule_skips_small_move():
    g = _day([100] * 30 + [101] * 400)
    assert ivr.target_day(g, 10.0, ivr.TargetParams(m=0.25), pd.Timestamp("2026-06-01")) == []
