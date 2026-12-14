"""The gamma x vanna grid and the other greek combinations of the live map (quant.live.greek_matrix)."""
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from quant.live.gex import atm_iv, contracts, exposures, strike_table, term_greeks, zero_dte
from quant.live.greek_matrix import cell, combos, gamma_vanna, hours_to_close

NY = ZoneInfo("America/New_York")
T0 = datetime(2026, 12, 14, 10, 0, tzinfo=NY)


def grid(gamma, vanna):
    """{(price, vol): (gamma flow, vanna flow, label)}."""
    return {(c["price"], c["vol"]): (c["g"], c["v"], c["label"], c["agree"]) for c in
            (cell(gamma, vanna, p, v) for p in (-1, 1) for v in (-1, 1))}


def test_short_gamma_short_vanna_reproduces_the_reference_grid():
    g = grid(-1e9, -1e8)
    assert g[(-1, 1)] == ("SELL", "BUY", "Flows fight: choppy drop", False)     # price falling, vol rising
    assert g[(1, 1)] == ("BUY", "BUY", "Both push up: squeeze", True)
    assert g[(-1, -1)] == ("SELL", "SELL", "Both push down", True)
    assert g[(1, -1)] == ("BUY", "SELL", "Flows fight: rally stalls", False)


def test_the_flows_follow_the_actual_signs():
    # long gamma: dealers sell rallies and buy dips; long vanna: vol up -> sell, vol down -> buy
    g = grid(2e9, 3e8)
    assert g[(1, 1)][:2] == ("SELL", "SELL") and g[(1, 1)][3] and "capped" in g[(1, 1)][2]
    assert g[(-1, -1)][:2] == ("BUY", "BUY") and "dip bought" in g[(-1, -1)][2]
    assert g[(-1, 1)][:2] == ("BUY", "SELL") and not g[(-1, 1)][3]
    # short gamma, long vanna (the usual index chain on a red day): falling price with rising vol is the crash cell
    g = grid(-2e9, 3e8)
    assert g[(-1, 1)] == ("SELL", "SELL", "Both push down", True)
    assert g[(1, -1)] == ("BUY", "BUY", "Both push up: squeeze", True)


def test_dealer_vanna_is_positive_on_a_normal_skewed_chain():
    """Under the map's convention (dealers long calls, short puts) both the short OTM puts and the long OTM calls give
    positive dealer vanna, so vol up makes dealers sell. Checked against a finite difference of dealer delta."""
    from quant.live.gex import bs_greeks
    s, rows = 6800.0, []
    for exp in ("2026-12-15", "2026-12-18", "2026-12-31"):
        for k in range(6300, 7201, 25):
            m = np.log(k / s)
            for side in ("CALL", "PUT"):
                otm = (side == "PUT" and k < s) or (side == "CALL" and k > s)
                rows.append(dict(put_call=side, expiry=exp, strike=float(k), iv=15 - 60 * m + 80 * m * m, delta=np.nan,
                                 open_interest=(3000 if side == "PUT" else 1500) * np.exp(-abs(m) / 0.03) if otm else 300,
                                 multiplier=100.0, vega_schwab=np.nan, theta_schwab=np.nan, settlement="P"))
    x = exposures(pd.DataFrame(rows), s, T0)
    assert x[(x.put_call == "PUT") & (x.strike < s)].vanna.sum() > 0 and x[(x.put_call == "CALL") & (x.strike > s)].vanna.sum() > 0

    def dealer_delta(bump):
        g = bs_greeks(s, x.strike, x.iv + bump, x.t, (x.put_call == "CALL").to_numpy())
        return float((np.where(x.put_call == "CALL", 1, -1) * x.open_interest * 100 * g["delta"] * s).sum())
    assert x.vanna.sum() == pytest.approx(dealer_delta(0.5) - dealer_delta(-0.5), rel=1e-3)


def series(start, step_s, values):
    return [(start + timedelta(seconds=i * step_s), v) for i, v in enumerate(values)]


def test_gamma_vanna_places_the_market_and_sizes_the_flows():
    prices = series(T0, 60, np.linspace(6840.0, 6826.32, 21))             # -0.20% over 20 minutes
    ivs = series(T0, 60, np.linspace(14.0, 14.8, 21))                     # +0.8 vol points
    now = prices[-1][0]
    g = gamma_vanna(-2e9, 3e8, prices, ivs, "2026-12-15", now, minutes=15)
    assert g["cur"] == dict(price=-1, vol=1, weak=False)
    assert g["px"]["minutes"] == pytest.approx(15) and g["px"]["pct"] == pytest.approx(-0.15, abs=1e-3)
    assert g["iv"]["chg"] == pytest.approx(0.6, abs=1e-6)
    assert g["flows"]["gamma"] == pytest.approx(-2e9 * 0.15, rel=1e-2) and g["flows"]["gamma"] < 0   # short gamma: sell the drop
    assert g["flows"]["vanna"] == pytest.approx(-3e8 * 0.6) and g["flows"]["bigger"] == "gamma"
    assert "Both push down" in g["read"] and "15 minutes" in g["read"] and g["gammaSide"] == "short" and g["vannaSide"] == "long"


def test_a_small_move_is_only_a_lean_and_short_history_uses_what_there_is():
    prices = series(T0, 60, [6840.0, 6840.5, 6841.0])
    ivs = series(T0, 60, [14.0, 14.02, 14.03])
    g = gamma_vanna(1e9, 2e8, prices, ivs, "2026-12-15", prices[-1][0], minutes=15)
    assert g["cur"]["weak"] and g["px"]["flat"] and g["iv"]["flat"] and g["px"]["minutes"] == pytest.approx(2)
    assert "lean" in g["read"]
    assert gamma_vanna(1e9, 2e8, prices[:1], ivs, None, T0)["cur"] is None


def test_atm_iv_interpolates_between_the_strikes_around_the_price():
    x = pd.DataFrame(dict(strike=[6790.0, 6790.0, 6800.0, 6800.0], iv=[15.0, 15.4, 14.0, 14.2]))
    assert atm_iv(x, 6797.5) == pytest.approx(15.2 * 0.25 + 14.1 * 0.75)
    assert atm_iv(x, 6800.0) == pytest.approx(14.1) and atm_iv(x, 6900.0) == pytest.approx(14.1)


def test_combos_each_carry_a_price_action_statement():
    out = combos(-1.5e9, 3e8, -4e7, 6800.0, 6830.0, 18.0, -0.5, T0)
    names = [c["name"] for c in out]
    assert names == ["Gamma × time (charm)", "Gamma × expected move", "Passive flow (charm + vanna)"]
    assert all(c["impact"] for c in out)
    assert "dealers buy" in out[0]["impact"].lower() and "short gamma" in out[0]["impact"]   # charm < 0 -> dealers buy
    mv = 18.0 * (6 / (365 * 24)) ** 0.5
    assert out[1]["value"].startswith(f"±{mv:.2f}%") and "inside" in out[1]["impact"]   # flip 0.44% away
    assert "$190M per hour" in out[2]["value"]   # 40M charm buying + 150M vanna buying as vol falls 0.5/h
    assert hours_to_close(T0.replace(hour=16, minute=30)) == 0 and combos(1e9, 1e8, 1e7, 6800.0, None, 15.0, None, T0.replace(hour=17)) == []


def test_no_cell_is_picked_without_an_implied_vol_direction():
    prices = series(T0, 60, [6840.0, 6835.0, 6830.0])
    g = gamma_vanna(4.3e9, 2.2e8, prices, [(T0, 14.0)], "2026-12-15", prices[-1][0], minutes=15)
    assert g["cur"] is None and g["iv"] is None and g["flows"]["vanna"] is None and g["flows"]["gamma"] > 0
    assert "Waiting for a second implied-vol reading" in g["read"] and "the window is 15 minutes" in g["read"]


def test_one_cell_from_the_first_snapshots_like_the_screenshot():
    """09:27 ET, one all-expiries fetch so far, ES down 0.02% over the minute since the run started: exactly one
    cell, a lean (not beyond the bands yet), with the anchor and the hold shown."""
    from test_greeks import chain
    from quant.live.gex_map import Session, render
    c = contracts(chain())
    ses, t = Session("/ES", 1.0), datetime(2026, 12, 14, 9, 26, 44, tzinfo=NY)
    ses.set_term(t, term_greeks(c, 6800.0, t), 6800.0, 14, 60.0)
    for i in range(61):
        now, spot = t + timedelta(seconds=i), 6800.0 - 1.36 * i / 60
        d = ses.add(now, zero_dte(c, spot, now, "$SPX"), strike_table(c, spot, now), spot + 1, 1.0, "test", atm_iv=14.0 + 0.004 * i)
    g = d["GV"]
    b = g["stable"]
    assert g["provisional"] and b["state"]["ivSrc"] == "2026-12-14" and g["source"] == "all"   # one fetch: 0DTE vol stands in
    assert b["cur"]["price"] == -1 and b["cur"]["weak"] and b["state"]["flips"] == 0
    assert "at the start of the run, 09:26)" in b["read"] and "Lean only" in b["read"]
    assert g["cur"]["price"] == -1 and g["cur"]["vol"] == 1   # version A: the window's sign
    assert {lv["name"] for lv in g["levels"]} >= {"Gamma flip, today\u2019s expiry"}
    assert '"GV":{' in render(d)


def test_the_cell_holds_through_noise_and_changes_on_a_held_move():
    from quant.live.greek_matrix import CellTracker
    tr, t = CellTracker(), datetime(2026, 12, 14, 9, 30, tzinfo=NY)
    rng = np.random.default_rng(1)
    st = None
    for i in range(1800):            # 30 minutes of noise inside the bands around the open
        st = tr.update(t + timedelta(seconds=i), 7000 * (1 + rng.uniform(-0.0012, 0.0012)), 14 + rng.uniform(-0.25, 0.25), "2026-12-15")
    assert st["flips"] == 0 and st["price"] is not None and st["anchorLabel"] == "cash open, 09:30"
    side = st["price"]
    # beyond the band on the other side for 2 minutes only: no change
    for i in range(120):
        st = tr.update(t + timedelta(seconds=1800 + i), 7000 * (1 - side * 0.002), 14.0, "2026-12-15")
    for i in range(30):
        st = tr.update(t + timedelta(seconds=1920 + i), 7000.0, 14.0, "2026-12-15")
    assert st["price"] == side and st["flips"] == 0
    # held for 3 minutes: one change, timed
    for i in range(200):
        st = tr.update(t + timedelta(seconds=1950 + i), 7000 * (1 - side * 0.002), 14.0, "2026-12-15")
    assert st["price"] == -side and st["flips"] == 1 and st["since"] == "10:05:30" and len(st["log"]) == 2


def test_the_cash_open_becomes_the_anchor_and_a_new_iv_source_keeps_the_row():
    from quant.live.greek_matrix import CellTracker
    tr, t = CellTracker(), datetime(2026, 12, 14, 9, 20, tzinfo=NY)
    st = tr.update(t, 7000.0, 15.0, "2026-12-14")
    assert st["anchorLabel"] == "start of the run, 09:20" and st["vol"] is None
    st = tr.update(t + timedelta(minutes=10), 6990.0, 16.0, "2026-12-14")
    assert st["anchorLabel"] == "cash open, 09:30" and st["anchorPx"] == 6990.0 and st["pxGap"] == 0
    st = tr.update(t + timedelta(minutes=11), 6985.0, 15.9, "2026-12-14")
    assert st["vol"] == -1 and st["price"] == -1 and not st["firm"]["vol"] and st["firm"]["price"] is False
    st = tr.update(t + timedelta(minutes=12), 6985.0, 13.0, "2026-12-15")   # the steadier expiry takes over
    assert st["ivSrc"] == "2026-12-15" and st["anchorIv"] == 13.0 and st["vol"] == -1 and not st["firm"]["vol"]


def test_flips_finds_the_gamma_and_vanna_flips():
    from quant.live.gex import flips
    s, rows = 6800.0, []
    for k in range(6500, 7101, 25):
        m = np.log(k / s)
        for side in ("CALL", "PUT"):
            otm = (side == "PUT" and k < s) or (side == "CALL" and k > s)
            rows.append(dict(put_call=side, expiry="2026-12-18", strike=float(k), iv=15 - 60 * m + 80 * m * m, delta=np.nan,
                             open_interest=(4000 if side == "PUT" else 1200) * np.exp(-abs(m) / 0.02) if otm else 200,
                             multiplier=100.0, vega_schwab=np.nan, theta_schwab=np.nan, settlement="P"))
    x = exposures(pd.DataFrame(rows), s, T0)
    f = flips(x, s)
    assert f["gamma_flip"] is not None and f["vanna_flip"] is not None and f["vanna_above"] in (1, -1)
    # the sign of net vanna on each side of the flip agrees with exposures() at those prices
    for px, sign in ((f["vanna_flip"] + 15, f["vanna_above"]), (f["vanna_flip"] - 15, -f["vanna_above"])):
        assert np.sign(exposures(pd.DataFrame(rows), px, T0).vanna.sum()) == sign


def test_the_grid_shows_from_the_first_snapshots_without_the_greeks_fetch():
    from test_greeks import chain
    from quant.live.gex_map import Session, render
    c = contracts(chain())
    ses, t = Session("/ES", 1.0), datetime(2026, 12, 14, 9, 17, tzinfo=NY)
    for i, spot in enumerate((6800.0, 6801.0)):
        now = t + timedelta(seconds=i)
        d = ses.add(now, zero_dte(c, spot, now, "$SPX"), strike_table(c, spot, now), spot + 1, 1.0, "test", atm_iv=14.0 - 0.2 * i)
    g = d["GV"]
    assert g["source"] == "today" and g["provisional"] and g["cur"]["price"] == 1 and g["cur"]["weak"]
    assert '"GV":{' in render(d)


def test_both_versions_are_on_the_page_and_logged(tmp_path):
    import importlib.util
    from test_greeks import chain
    from quant.live.gex_map import Session, render
    spec = importlib.util.spec_from_file_location("gex_live_grid", Path(__file__).parents[1] / "bots" / "gex_live.py")
    live = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)
    c = contracts(chain())
    ses, t = Session("/ES", 1.0), datetime(2026, 12, 14, 9, 32, tzinfo=NY)
    for i in range(240):
        now, spot = t + timedelta(seconds=i), 6800.0 + 0.1 * i
        d = ses.add(now, zero_dte(c, spot, now, "$SPX"), strike_table(c, spot, now), spot + 1, 1.0, "test", atm_iv=14.0 - 0.003 * i)
        live.append_row(tmp_path / "gex_grid.csv", live.grid_row(d["M"], d["GV"]))
    g = d["GV"]
    assert g["cur"]["price"] == 1 and g["cur"]["vol"] == -1 and g["stable"]["cur"]["price"] == 1
    log = pd.read_csv(tmp_path / "gex_grid.csv")
    assert len(log) == 240 and log.a_cell.iloc[-1] == "+1,-1" and log.b_cell.iloc[-1] == "+1,-1"
    assert log.b_anchor.iloc[-1] == "cash open, 09:32" and log.a_label.iloc[-1] == g["cells"][3]["label"]
    html = render(d)
    assert "gvA()" in html and "gvB()" in html and '"stable":{' in html
