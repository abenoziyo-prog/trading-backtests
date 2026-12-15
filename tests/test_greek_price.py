"""ES price against the dealer greeks (quant.live.greek_price) and its HTML report (scripts/greek_price_report.py)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from quant.live import greek_price as gp

ROOT = Path(__file__).resolve().parents[1]


def report_module():
    spec = importlib.util.spec_from_file_location("greek_price_report", ROOT / "scripts" / "greek_price_report.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_frame_reads_the_recorder_files_one_row_per_cash_minute(tmp_path):
    gp.synthetic_recording(tmp_path, days=("2026-12-15", "2026-12-16"))
    f = gp.frame("SPX", "2026-12-15", "2026-12-16", root=tmp_path)
    assert f.day.nunique() == 2 and len(f) == 2 * 390
    assert f.t_ny.dt.strftime("%H:%M").iloc[0] == "09:31" and f.t_ny.dt.strftime("%H:%M").iloc[-1] == "16:00"
    assert set(gp.greek_keys(f)) == set(gp.GREEKS) and (f.greeks_src == "all expiries").all()
    assert f.gamma_flip.notna().all() and f.cell_kind.dropna().isin(["amplify", "damp", "fight", "one", "none"]).all()
    # 0DTE scope reads the snapshot totals instead
    z = gp.frame("SPX", "2026-12-15", root=tmp_path, scope="0dte")
    assert (z.greeks_src == "0DTE").all() and np.allclose(z.gamma, z.gamma_0dte)


def test_a_minute_holds_the_last_values_known_by_its_end(tmp_path):
    gp.synthetic_recording(tmp_path, days=("2026-12-15",))
    s = pd.read_parquet(sorted((tmp_path / "snap" / "SPX" / "2026-12-15").glob("*.parquet"))[0])
    f = gp.frame("SPX", "2026-12-15", root=tmp_path)
    end = f.t_ny.iloc[3]
    seen = s[s.t_recv_utc < end.tz_convert("UTC")]
    assert f.es.iloc[3] == seen.futLast.iloc[-1]
    inside = seen[seen.t_recv_utc >= (end - pd.Timedelta(minutes=1)).tz_convert("UTC")]
    assert f.es_hi.iloc[3] == inside.futLast.max() and f.es_lo.iloc[3] == inside.futLast.min()


def test_returns_and_changes_never_cross_a_day_or_a_gap():
    t = list(pd.date_range("2026-12-15 09:31", periods=5, freq="1min", tz=gp.NY)) + \
        list(pd.date_range("2026-12-16 09:31", periods=5, freq="1min", tz=gp.NY))
    f = pd.DataFrame(dict(t_ny=t, es=np.arange(10.0) + 100, gamma=np.arange(10.0) - 3))
    f["es_hi"], f["es_lo"], f["day"] = f.es + 1, f.es - 1, f.t_ny.dt.strftime("%Y-%m-%d")
    f = f.drop(index=7).reset_index(drop=True)   # a missing minute on day 2
    out = gp.add_returns(f, horizons=(1, 2), change=1)
    day1 = out[out.day == "2026-12-15"]
    assert day1.fwd_1m.iloc[-1] != day1.fwd_1m.iloc[-1]                     # last minute: no next minute in the day
    assert np.isclose(day1.fwd_1m.iloc[0], np.log(101 / 100) * 1e4)
    assert np.isclose(day1.range_2m.iloc[0], 103 - 100)                      # highs/lows of the next 2 minutes
    d2 = out[out.day == "2026-12-16"].reset_index(drop=True)                # minutes 09:31, :32, :34, :35
    assert np.isnan(d2.fwd_1m.iloc[1]) and np.isnan(d2.ret_1m.iloc[2])       # across the gap: empty
    assert np.isnan(d2.ret_1m.iloc[0]) and np.isnan(d2.d_gamma.iloc[0])      # nothing reaches back into day 1
    assert d2.d_gamma.iloc[1] == 1.0


def test_stats_carry_sample_sizes_and_refuse_to_conclude_on_few_days(tmp_path):
    gp.synthetic_recording(tmp_path, days=("2026-12-15", "2026-12-16"))
    f = gp.frame("SPX", "2026-12-15", "2026-12-16", root=tmp_path)
    ll = gp.lead_lag(f)
    assert set(ll.horizon) == set(gp.HORIZONS) and (ll.n > 0).all()
    assert (ll.verdict == "too little data").all()
    row = ll[(ll.greek == "gamma") & (ll.feature == "level") & (ll.horizon == 15)].iloc[0]
    assert np.isclose(row.n_eff, row.n / 15)
    rs = gp.regime_stats(f)
    assert (rs.verdict == "descriptive only").all()
    g = rs[rs.greek == "gamma"]
    assert g.minutes.sum() == f.gamma.notna().sum() and np.isclose(g.share.sum(), 1)
    # the synthetic rule: ES moves about twice as much below the gamma flip
    assert g[g.side != "+"].vol_ann_pct.iloc[0] > 1.5 * g[g.side == "+"].vol_ann_pct.iloc[0]
    cc = gp.cross_corr(f, "gamma_0dte")
    assert cc.r[cc.lag == 0].iloc[0] > 0.3      # mechanical: the 0DTE total is recomputed at each price


def test_report_is_one_self_contained_page(tmp_path):
    gp.synthetic_recording(tmp_path, days=("2026-12-15",))
    f = gp.frame("SPX", "2026-12-15", root=tmp_path)
    m = report_module()
    page = m.render(f, dict(range="2026-12-15", symbol="SPX", synthetic=True, made="now"))
    assert "SYNTHETIC DATA" in page and "%%" not in page
    assert "<script src" not in page and "http://" not in page.replace("http://www.w3.org/2000/svg", "")
    data = json.loads(page.split('<script id="d" type="application/json">')[1].split("</script>")[0])
    assert len(data["es"]) == len(f) and {g["key"] for g in data["greeks"]} == set(gp.GREEKS)
    assert m.money(-1.5e9) == "-$1.50B" and m.money(float("nan")) == "–"


def test_vwap_restarts_at_the_open_and_uses_only_finished_bars():
    start = pd.date_range("2026-12-15 09:28", periods=6, freq="1min", tz=gp.NY)   # bar starts 09:28 .. 09:33
    bars = pd.DataFrame(dict(open=1.0, high=[10, 10, 12, 14, 16, 18.0], low=[8, 8, 10, 12, 14, 16.0],
                             close=[9, 9, 11, 13, 15, 17.0], volume=[50, 50, 100, 300, 100, 100.0]), index=start)
    bars.index = (bars.index + pd.Timedelta(minutes=1)).tz_convert("UTC")              # as ld.es_1min: indexed by bar END
    t = pd.date_range("2026-12-15 09:31", periods=3, freq="1min", tz=gp.NY)            # minute ends 09:31 .. 09:33
    f = pd.DataFrame(dict(t_ny=t, es=[11.0, 13, 15]))
    out = gp.add_indicators(f, bars, wmas=(3,))
    # 09:31 holds only the 09:30 bar; the 09:28 and 09:29 bars (before the open) are left out
    assert out.vwap.iloc[0] == 11.0
    assert np.isclose(out.vwap.iloc[1], (11 * 100 + 13 * 300) / 400)
    assert (out.vwap_src == "1min archive").all()
    # the WMA runs over every archive close, the pre-open bars included: weights 1, 2, 3 (newest heaviest)
    c = [9, 9, 11, 13, 15, 17.0]
    assert np.allclose(out.wma_3, [(c[i - 2] + 2 * c[i - 1] + 3 * c[i]) / 6 for i in (2, 3, 4)])
    none = gp.add_indicators(f, None, wmas=(3,))
    assert none.vwap.isna().all() and (none.vwap_src == "none").all() and none.wma_src.iloc[0] == "recorded minutes"
    assert none.wma_3.isna().iloc[:2].all() and np.isclose(none.wma_3.iloc[2], (11 + 2 * 13 + 3 * 15) / 6)


def test_yahoo_volume_fetch_keeps_the_contract_that_matches_the_recording(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("fetch_es_volume", ROOT / "scripts" / "fetch_es_volume.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.contracts("2026-12-14") == ["ESZ26.CME", "ESH27.CME"]
    assert m.contracts("2026-12-19") == ["ESH27.CME", "ESM27.CME"]    # the day after December's 3rd Friday
    rec = tmp_path / "rec"
    gp.synthetic_recording(rec, days=("2026-12-15",))
    real = pd.read_parquet(rec / "ES_1min.parquet")                     # the recording's own minutes, as Yahoo bars
    real.index = real.index.tz_convert("America/Chicago")
    real.columns = [c.title() for c in real.columns]

    def fake(ticker, **kw):
        if ticker == "ESZ26.CME":   # the expiring contract: 60 points off, thin volume
            return real.assign(Close=real.Close + 60, Volume=5.0)
        return real if ticker == "ESH27.CME" else pd.DataFrame()
    import yfinance
    monkeypatch.setattr(yfinance, "download", fake)
    out = tmp_path / "yahoo"
    monkeypatch.setattr(sys, "argv", ["x", "--day", "2026-12-15", "--root", str(rec), "--out", str(out)])
    m.main()
    saved = pd.read_parquet(out / "ES_1min.parquet")
    assert len(saved) == len(real) and str(saved.index.tz) == gp.NY and saved.volume.iloc[0] > 5
    assert pd.read_csv(out / "ES_1min_source.csv").ticker.iloc[0] == "ESH27.CME"
    f = gp.frame("SPX", "2026-12-15", root=rec, archive=out)
    assert f.vwap.notna().all() and (f.vwap_src == "1min archive").all()


def test_globex_vwap_starts_at_18_the_evening_before_and_needs_its_first_bar():
    start = pd.date_range("2026-12-13 18:00", "2026-12-14 09:59", freq="1min", tz=gp.NY)
    px = np.linspace(100, 110, len(start))
    bars = pd.DataFrame(dict(open=px, high=px, low=px, close=px, volume=1.0), index=start)
    bars.loc[bars.index >= "2026-12-14 09:30", "volume"] = 3.0
    bars.index = (bars.index + pd.Timedelta(minutes=1)).tz_convert("UTC")
    t = pd.date_range("2026-12-14 09:31", periods=29, freq="1min", tz=gp.NY)
    out = gp.add_indicators(pd.DataFrame(dict(t_ny=t, es=px[-29:])), bars, wmas=())
    seen = bars[bars.index <= t[-1].tz_convert("UTC")]
    assert np.isclose(out.vwap_eth.iloc[-1], np.average(seen.close, weights=seen.volume))
    cash = seen[seen.index > pd.Timestamp("2026-12-14 09:30", tz=gp.NY)]
    assert np.isclose(out.vwap.iloc[-1], np.average(cash.close, weights=cash.volume))
    late = gp.add_indicators(pd.DataFrame(dict(t_ny=t, es=px[-29:])), bars.iloc[60:], wmas=())   # missing 18:00-19:00
    assert late.vwap_eth.isna().all() and late.vwap.notna().all()


def test_minutes_the_recorder_missed_get_the_es_price_from_the_1min_archive(tmp_path):
    gp.synthetic_recording(tmp_path, days=("2026-12-15",))
    for stream in ("snap", "term_exp"):   # the recorder started at 11:00: drop its 09:xx and 10:xx files
        for hh in ("09", "10"):
            (tmp_path / stream / "SPX" / "2026-12-15" / f"{hh}.parquet").unlink()
    f = gp.frame("SPX", "2026-12-15", root=tmp_path, archive=tmp_path)
    assert len(f) == 390 and f.t_ny.dt.strftime("%H:%M").iloc[0] == "09:31"
    early = f.t_ny.dt.hour * 60 + f.t_ny.dt.minute <= 11 * 60
    assert (f.es_src[early] == "1min archive").all() and (f.es_src[~early] == "recorded").all()
    assert f.loc[early, gp.greek_keys(f)].isna().all().all() and f.loc[~early, "gamma"].notna().all()
    bars = pd.read_parquet(tmp_path / "ES_1min.parquet")   # indexed by bar start: the 09:30 bar ends 09:31
    assert f.es.iloc[0] == bars.close.iloc[0] and f.es_hi.iloc[0] == bars.high.iloc[0]
    assert f.vwap.iloc[0] > 0 and f.fwd_1m.iloc[0] == f.fwd_1m.iloc[0]   # VWAP and returns run from 09:31
    # the stats only count minutes with greeks, and the page says where the early prices came from
    rs = gp.regime_stats(f, 15)
    assert rs[rs.greek == "gamma"].minutes.sum() == (~early).sum()
    page = report_module().render(f, dict(range="2026-12-15", symbol="SPX", made="now"))
    assert "from the 1-minute archive for 90 minutes" in page
