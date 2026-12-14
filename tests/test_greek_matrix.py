"""The gamma x vanna grid and the other greek combinations of the live map (quant.live.greek_matrix)."""
from datetime import datetime, timedelta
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


def test_the_map_carries_the_grid_after_two_greeks_fetches(tmp_path):
    from test_greeks import chain   # the SPX-like multi-expiry chain of the greeks tests
    from quant.live.gex_map import Session, render
    c = contracts(chain())
    ses = Session("/ES", 1.0, lookback_min=15)
    t = datetime(2026, 12, 14, 9, 45, tzinfo=NY)
    for i, (spot, bump) in enumerate(((6800.0, 0.0), (6790.0, 0.5))):
        now = t + timedelta(minutes=15 * i)
        cc = c.assign(iv=c.iv + bump)
        if i == 0:   # before the first all-expiries fetch the grid is drawn from today's expiry, without a current cell
            g0 = ses.add(now, zero_dte(cc, spot, now, "$SPX"), strike_table(cc, spot, now), spot + 40, 40.0, "test")["GV"]
            assert g0["source"] == "today" and len(g0["cells"]) == 4 and g0["cur"] is None and "Needs two price" in g0["read"]
        ses.set_term(now, term_greeks(cc, spot, now), spot, 14, 60.0)
        d = ses.add(now, zero_dte(cc, spot, now, "$SPX"), strike_table(cc, spot, now), spot + 40, 40.0, "test")
    g = d["GV"]
    assert g["ivExpiry"] == "2026-12-15" and g["iv"]["chg"] == pytest.approx(0.5) and g["px"]["chg"] == pytest.approx(-10.0)
    assert g["cur"]["price"] == -1 and g["cur"]["vol"] == 1 and len(g["cells"]) == 4 and len(g["combos"]) == 3
    html = render(d)
    assert '"GV":{' in html and "gamma &times; vanna" in html


def test_no_cell_is_picked_without_an_implied_vol_direction():
    prices = series(T0, 60, [6840.0, 6835.0, 6830.0])
    g = gamma_vanna(4.3e9, 2.2e8, prices, [(T0, 14.0)], "2026-12-15", prices[-1][0], minutes=15)
    assert g["cur"] is None and g["iv"] is None and g["flows"]["vanna"] is None and g["flows"]["gamma"] > 0
    assert "Waiting for a second implied-vol reading" in g["read"] and "the window is 15 minutes" in g["read"]


def test_one_cell_from_the_first_snapshots_like_the_screenshot():
    """09:27 ET, one all-expiries fetch so far (so its implied vol has no direction yet), ES down 0.02% over the minute
    since the run started: exactly one cell, from today's expiry's ATM vol, marked provisional."""
    from test_greeks import chain
    from quant.live.gex_map import Session, render
    c = contracts(chain())
    ses, t = Session("/ES", 1.0), datetime(2026, 12, 14, 9, 26, 44, tzinfo=NY)
    ses.set_term(t, term_greeks(c, 6800.0, t), 6800.0, 14, 60.0)
    for i in range(61):
        now, spot = t + timedelta(seconds=i), 6800.0 - 1.36 * i / 60
        d = ses.add(now, zero_dte(c, spot, now, "$SPX"), strike_table(c, spot, now), spot + 1, 1.0, "test", atm_iv=14.0 + 0.004 * i)
    g = d["GV"]
    assert g["provisional"] and g["ivExpiry"] == "2026-12-14" and g["source"] == "all"
    assert g["cur"] == dict(price=-1, vol=1, weak=True)          # 0.02% and 0.24 points: price under the flat threshold
    assert g["px"]["pct"] == pytest.approx(-0.02, abs=1e-3) and g["iv"]["chg"] == pytest.approx(0.24)
    assert "the last 1 minute (all the data so far; the window is 15 minutes)" in g["read"]
    assert set(g["today"]) == {"gamma", "vanna"} and isinstance(g["today"]["gamma"], float)
    html = render(d)
    assert html.count('"provisional":true') == 1
    # the second all-expiries fetch takes over the implied vol: the nearest expiry at least a day out
    ses.set_term(now + timedelta(seconds=1), term_greeks(c.assign(iv=c.iv + 0.3), 6800.0, now), 6800.0, 14, 60.0)
    g = ses.add(now + timedelta(seconds=1), zero_dte(c, spot, now, "$SPX"), strike_table(c, spot, now), spot + 1, 1.0, "test",
                atm_iv=14.3)["GV"]
    assert not g["provisional"] and g["ivExpiry"] == "2026-12-15" and g["iv"]["chg"] == pytest.approx(0.3)


def test_the_grid_shows_from_the_first_snapshots_without_the_greeks_fetch():
    from test_greeks import chain
    from quant.live.gex_map import Session, render
    c = contracts(chain())
    ses, t = Session("/ES", 1.0), datetime(2026, 12, 14, 9, 17, tzinfo=NY)
    for i, spot in enumerate((6800.0, 6801.0)):
        now = t + timedelta(seconds=i)
        d = ses.add(now, zero_dte(c, spot, now, "$SPX"), strike_table(c, spot, now), spot + 1, 1.0, "test", atm_iv=14.0 - 0.2 * i)
    g = d["GV"]
    assert g["source"] == "today" and g["cur"] == dict(price=1, vol=-1, weak=True) and g["provisional"] and len(g["combos"]) == 2
    assert g["read"].startswith("Over the last 1 second (all the data so far")
    assert '"GV":{' in render(d)
