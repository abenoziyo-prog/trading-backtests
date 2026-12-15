"""Systematic intraday models and their sweep (quant.live.algo_models, scripts/algo_sweep.py)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from quant.live import algo_models as am

ROOT = Path(__file__).resolve().parents[1]
DAY = "2026-12-14"
NY = am.NY


def bars_from(closes, day=DAY, start="09:31", vol=1000.0):
    """1-minute bars indexed by bar END with open = previous close, high/low = +/- 0.25 around open/close."""
    t = pd.date_range(pd.Timestamp(f"{day} {start}", tz=NY), periods=len(closes), freq="1min")
    c = np.asarray(closes, float)
    o = np.r_[c[0], c[:-1]]
    b = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.25, "low": np.minimum(o, c) - 0.25, "close": c,
                      "volume": vol}, index=t)
    b.index.name = "t_ny"
    return b


def test_resample_buckets_align_to_the_clock_and_keep_ohlcv():
    b = bars_from(np.arange(10.0))
    r = am.resample(b, 5)
    assert list(r.index.strftime("%H:%M")) == ["09:35", "09:40"]
    assert r.open.iloc[0] == b.open.iloc[0] and r.close.iloc[0] == b.close.iloc[4]
    assert r.high.iloc[1] == b.high.iloc[5:].max() and r.volume.iloc[0] == 5000


def test_vwap_and_sd_from_the_open():
    b = bars_from([100.0, 102.0])
    vw, sd = am.session_vwap(b, DAY, warmup=0)
    tp = (b.high + b.low + b.close) / 3
    assert np.isclose(vw.iloc[1], tp.mean()) and np.isclose(sd.iloc[1], tp.std(ddof=0))


def test_signals_never_read_a_later_bar():
    b = am.synthetic_day(DAY)
    ind = am.indicators(b, DAY, 1, "ema", (9, 21, 50), None)
    m = am.Model("stack_vwap", side="both")
    full = am.signals(ind, m, -1)["entry"]
    cut = am.signals(am.indicators(b[b.index <= ind.index[200]], DAY, 1, "ema", (9, 21, 50), None), m, -1)["entry"]
    assert (full[:len(cut)] == cut).all()


def test_short_fills_next_open_with_costs_and_closes_at_the_end():
    # flat, then a steady fall: the bearish stack appears, the trade enters on the NEXT bar's open
    closes = np.r_[np.full(60, 100.0), 100 - np.arange(1, 331) * 0.1]
    b = bars_from(closes)
    ind = am.indicators(b, DAY, 1, "ema", (3, 8, 21), None)
    m = am.Model("stack_vwap", lens=(3, 8, 21), exit="bull_stack", reentry=False)
    tr = am.run(ind, m, am.Costs(slip_pts=0.25, commission=2.5))
    assert len(tr) == 1
    x = tr[0]
    sig = np.flatnonzero(am.signals(ind, m, -1)["entry"])[0]
    assert x["entry_t"] == ind.index[sig + 1] and np.isclose(x["entry"], ind.open.iloc[sig + 1] - 0.25)
    assert x["why"] == "close" and np.isclose(x["exit"], ind.close.iloc[-1] + 0.25)
    assert np.isclose(x["usd"], (x["entry"] - x["exit"]) * 50 - 5.0) and x["usd"] > 0


def test_stop_beats_target_in_the_same_bar_and_target_fills_at_the_band():
    closes = np.r_[np.full(60, 100.0), 100 - np.arange(1, 101) * 0.2, np.full(230, 80.0)]
    b = bars_from(closes)
    ind = am.indicators(b, DAY, 1, "ema", (3, 8, 21), None)
    m = am.Model("regime_cross", lens=(3, 8, 21), tp_sd=0.5, stop="none", exit="bull_stack")
    tr = am.run(ind, m)
    hit = [x for x in tr if x["why"] == "target"]
    assert hit, tr
    # a giant bar that touches both: the stop wins
    ind2 = ind.copy()
    i = ind2.index.get_loc(pd.Timestamp(hit[0]["exit_t"]))
    ind2.iloc[i, ind2.columns.get_loc("high")] = 1e6
    m2 = am.Model("regime_cross", lens=(3, 8, 21), tp_sd=0.5, stop="pts:5", exit="bull_stack")
    tr2 = am.run(ind2, m2)
    assert any(x["why"] == "stop" and x["exit_t"] == hit[0]["exit_t"] for x in tr2)


def test_long_side_mirrors_the_short_side():
    closes = np.r_[np.full(60, 100.0), 100 + np.arange(1, 331) * 0.1]
    b = bars_from(closes)
    ind = am.indicators(b, DAY, 1, "ema", (3, 8, 21), None)
    short = am.run(ind, am.Model("stack_vwap", lens=(3, 8, 21), side="short"))
    both = am.run(ind, am.Model("stack_vwap", lens=(3, 8, 21), side="both", reentry=False))
    assert not short and both and both[0]["side"] == "long" and both[0]["usd"] > 0


def test_greek_filter_blocks_bars_without_greeks():
    b = am.synthetic_day(DAY)
    g = pd.DataFrame({"gamma": -1.0, "vanna": 1.0, "cell_kind": "amplify"},
                     index=pd.date_range(pd.Timestamp(f"{DAY} 12:00", tz=NY), pd.Timestamp(f"{DAY} 16:00", tz=NY), freq="1min"))
    ind = am.indicators(b, DAY, 1, "ema", (9, 21, 50), g)
    m = am.Model("stack_vwap", greek="gamma_neg")
    e = am.signals(ind, m, -1)["entry"]
    assert not e[ind.index < pd.Timestamp(f"{DAY} 12:00", tz=NY)].any()


def test_sweep_ranks_and_labels_in_sample(tmp_path):
    b = am.synthetic_day(DAY)
    models = [am.Model("stack_vwap"), am.Model("band_break", k=1.0, exit="vwap", tp_sd=2.0),
              am.Model("orb_vwap", k=15, exit="none", stop="or_high"), am.Model("pullback", level="sd1", stop="pts:6", exit="fast_mid")]
    res, trades = am.sweep(b, DAY, models=models)
    assert len(res) == 4 and res.net_usd.is_monotonic_decreasing and list(res["rank"]) == [1, 2, 3, 4]
    assert res["sample"].str.contains("IN-SAMPLE").all()
    assert set(trades.model_id) <= set(res.model_id)
    fam = am.robustness(res)
    assert set(fam.family) == {"stack_vwap", "band_break", "orb_vwap", "pullback"}


def test_script_demo_writes_the_csvs(tmp_path):
    spec = importlib.util.spec_from_file_location("algo_sweep", ROOT / "scripts" / "algo_sweep.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # a small grid keeps the test fast
    orig, top = am.grid, am.OVERLAY_TOP
    am.grid, am.OVERLAY_TOP = (lambda *a, **k: orig()[::25]), 2
    try:
        assert mod.main(["--demo", "--out", str(tmp_path)]) == 0
    finally:
        am.grid, am.OVERLAY_TOP = orig, top
    for f in ("models.csv", "top_models.csv", "families.csv"):
        assert (tmp_path / f).exists()
    m = pd.read_csv(tmp_path / "models.csv")
    assert m.model_id.iloc[0].startswith("BENCH")


def test_sheet_csv_has_sections_pnl_and_top_10_trades(tmp_path):
    import csv
    spec = importlib.util.spec_from_file_location("algo_sweep", ROOT / "scripts" / "algo_sweep.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    orig, top = am.grid, am.OVERLAY_TOP
    am.grid, am.OVERLAY_TOP = (lambda *a, **k: orig()[::25]), 2
    try:
        assert mod.main(["--demo", "--out", str(tmp_path), "--account", "25000"]) == 0
    finally:
        am.grid, am.OVERLAY_TOP = orig, top
    rows = list(csv.reader(open(tmp_path / "algo_2026-12-14.csv")))
    titles = [r[0] for i, r in enumerate(rows) if r and (i == 0 or not rows[i - 1])]
    assert titles[0] == "SUMMARY" and any(x.startswith("TOP 10 TRADES") for x in titles)
    for want in ("GREEK SIGNALS", "SWAP SUMMARY", "SWAP DECISIONS PER OPEN TRADE", "SWAP RULES", "SWAP CEILING",
                 "NESTED MODELS", "HANDOVER MATRIX, NET", "MODELS USED IN THE SCHEDULES", "HINDSIGHT TARGET", "TOP 20 MODELS", "BEST MODEL OF EACH TYPE", "TRADES OF THE MODELS ABOVE",
                 "GREEK FILTERS AND EXITS", "GREEK REGIMES"):
        assert any(x.startswith(want) for x in titles), want
    assert not any("Settings with this trade" in r for r in rows)
    i = next(i for i, r in enumerate(rows) if r and r[0].startswith("TOP 10 TRADES"))
    head = rows[i + 1]
    assert "PnL $" in head and "PnL % of account" in head
    body = []
    for r in rows[i + 2:]:
        if not r:
            break
        body.append(r)
    assert 0 < len(body) <= 10
    pnl = [float(r[head.index("PnL $")]) for r in body]
    assert pnl == sorted(pnl, reverse=True)
    assert np.isclose(float(body[0][head.index("PnL % of account")]), pnl[0] / 25000 * 100, atol=1e-3)
    t = pd.read_csv(tmp_path / "trades.csv")
    assert {"pnl_usd", "pnl_pct", "balance_usd"} <= set(t.columns)


def test_hindsight_matches_brute_force():
    rng = np.random.default_rng(1)
    rt = 2 * 0.25 + 2 * 2.5 / 50
    for _ in range(10):
        c = 100 + np.cumsum(rng.normal(0, 1, 10))
        b = bars_from(c)
        p = np.r_[b.open.iloc[0], c]
        n = len(p)
        best1 = max(0, max(abs(p[z] - p[a]) - rt for a in range(n) for z in range(a + 1, n)))
        best2 = best1
        for a in range(n):
            for z in range(a + 1, n):
                for a2 in range(z + 1, n):
                    for z2 in range(a2 + 1, n):
                        best2 = max(best2, abs(p[z] - p[a]) + abs(p[z2] - p[a2]) - 2 * rt)
        rows, trs = am.hindsight(b, DAY, am.Costs(), kmax=2)
        assert abs(rows.net_pts[0] - best1) < 0.01 and abs(rows.net_pts[1] - best2) < 0.01
        for k in (1, 2):
            assert abs((trs[trs.k == k].pts - rt).sum() - rows.net_pts[k - 1]) < 0.05


def test_swing_shorts_flips_long_and_reshorts():
    # down, up, down: a both-sides swing model takes short, long, short
    closes = np.r_[np.full(60, 100.0), 100 - np.arange(1, 101) * 0.2, 80 + np.arange(1, 81) * 0.2,
                   96 - np.arange(1, 91) * 0.2]
    b = bars_from(closes)
    ind = am.indicators(b, DAY, 1, "ema", (3, 8, 21), None)
    tr = am.run(ind, am.Model("swing", lens=(3, 8, 21), side="both", short_vwap=False, exit="fast_mid"))
    sides = [x["side"] for x in tr]
    assert sides[:3] == ["short", "long", "short"] and sum(x["usd"] for x in tr) > 0
    # the long starts on the bar the short ends (stop-and-reverse)
    assert tr[1]["entry_t"] == tr[0]["exit_t"]


def test_greek_filter_tokens_and_exit():
    b = am.synthetic_day(DAY)
    g = am.synthetic_greeks(b, DAY)
    ind = am.indicators(b, DAY, 1, "ema", (9, 21, 50), g)
    assert "d_gamma" in ind and "d_vega" in ind
    ok = am.greek_ok(ind, "gamma:neg&vega:with", -1)
    exp = (ind.gamma < 0) & (ind.d_vega < 0)
    assert (ok == exp.fillna(False)).all()
    assert (am.greek_ok(ind, "gamma:with", 1) == (ind.d_gamma > 0).fillna(False)).all()
    m = am.Model("swing", side="short", short_vwap=False, gexit="gamma")
    ex = am.signals(ind, m, -1)["exit"]
    assert ex[(ind.d_gamma > 0).to_numpy()].all()
    r = am.greek_regimes(b, DAY, g)
    assert {"level signs gamma / vega", "5-min change gamma / vega", "lead / lag"} <= set(r.config)


def test_sd_bands_wait_for_the_warmup():
    b = bars_from(100 + np.sin(np.arange(30)))
    _, sd = am.session_vwap(b, DAY)
    t = b.index
    assert sd[t <= pd.Timestamp(f"{DAY} 09:40", tz=NY)].isna().all() and sd[t > pd.Timestamp(f"{DAY} 09:40", tz=NY)].notna().all()


def test_replay_reruns_the_same_settings_with_their_ids(tmp_path):
    spec = importlib.util.spec_from_file_location("algo_sweep", ROOT / "scripts" / "algo_sweep.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    orig, top = am.grid, am.OVERLAY_TOP
    am.grid, am.OVERLAY_TOP = (lambda *a, **k: orig()[::50]), 1
    try:
        assert mod.main(["--demo", "--out", str(tmp_path / "a")]) == 0
        picked = pd.read_csv(tmp_path / "a" / "top_models.csv")
        assert mod.main(["--demo", "--day", "2026-12-15", "--replay", str(tmp_path / "a" / "top_models.csv"),
                         "--out", str(tmp_path / "b")]) == 0
    finally:
        am.grid, am.OVERLAY_TOP = orig, top
    m = pd.read_csv(tmp_path / "b" / "models.csv")
    m = m[m.family != "benchmark"]
    assert set(m.model_id) == set(picked.model_id) and m["sample"].str.contains("REPLAY").all()
    assert (m.spec.isin(picked.spec)).all() and m.picked_day_net_usd.notna().all()
    for s_ in picked.spec:
        assert am.spec_of(am.from_spec(s_)) == s_
    sheet = open(tmp_path / "b" / "algo_2026-12-15.csv").read()
    assert "NESTED MODELS REPLAYED" in sheet and "SWAP RULES REPLAYED" in sheet


def test_htf_colors_are_causal_and_match_candles():
    b = am.synthetic_day("2026-12-14")
    full = am.htf_colors(b)
    cut = b[b.index <= pd.Timestamp("2026-12-14 11:20", tz=am.NY)]
    part = am.htf_colors(cut)
    for k in full:                       # adding later bars never changes an earlier value
        assert (full[k].loc[cut.index] == part[k]).all(), k
    t = pd.Timestamp("2026-12-14 11:20", tz=am.NY)
    c4 = b[(b.index > pd.Timestamp("2026-12-14 06:00", tz=am.NY)) & (b.index <= pd.Timestamp("2026-12-14 10:00", tz=am.NY))]
    assert full["htf_c_4h"][t] == np.sign(c4.close.iloc[-1] - c4.open.iloc[0])
    c1 = b[(b.index > pd.Timestamp("2026-12-14 11:00", tz=am.NY)) & (b.index <= t)]
    assert full["htf_l_1h"][t] == np.sign(c1.close.iloc[-1] - c1.open.iloc[0])


def test_htf_filter_only_keeps_aligned_trades():
    bars = am.synthetic_day("2026-12-14")
    m = am.Model("swing", tf=5, ma="wma", lens=(5, 13, 34), side="both", exit="fast_mid")
    b = am.indicators(bars, "2026-12-14", 5, "wma", (5, 13, 34), None)
    for spec in ("4h&1h", "live:2h&1h"):
        f = am.Model(**{**am.asdict(m), "htf": spec, "extra": {}})
        kind, tfs = am.htf_dirs(spec)
        for tr in am.run(b, f):
            sig_t = b.index[b.index.get_loc(tr["entry_t"]) - 1]      # signal bar = the bar before the entry
            want = -1 if tr["side"] == "short" else 1
            assert all(b.loc[sig_t, f"htf_{kind}_{t}"] == want for t in tfs)
        assert "candles" in am.describe(f)
        assert am.from_spec(am.spec_of(f)).htf == spec
