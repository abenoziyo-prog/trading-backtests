"""ES price against the dealer greeks (quant.live.greek_price) and its HTML report (scripts/greek_price_report.py)."""
import importlib.util
import json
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
