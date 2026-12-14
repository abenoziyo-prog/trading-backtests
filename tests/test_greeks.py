"""The live map's other greeks: the Black-Scholes formulas, the dealer exposures, the all-expiries fetch and its page data."""
import importlib.util
import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from quant.live.gex import bs_greeks, contracts, exposures, greek_check, strike_table, term_greeks, zero_dte
from quant.live.schwab_feed import ReadOnlyClient

NY = ZoneInfo("America/New_York")


def price(s, k, iv, t, call):
    """Black-Scholes price, zero rate and dividend."""
    n = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))  # noqa: E731
    sd = iv / 100 * math.sqrt(t)
    d1 = (math.log(s / k) + 0.5 * sd * sd) / sd
    c = s * n(d1) - k * n(d1 - sd)
    return c if call else c - s + k


@pytest.mark.parametrize("s,k,iv,days,call", [(6800, 6850, 14, 5, True), (6800, 6700, 18, 0.3, False),
                                              (21000, 21500, 22, 30, True), (6800, 6760, 12, 2, False)])
def test_greeks_match_finite_differences_of_the_price(s, k, iv, days, call):
    t, h, ds, dt = days / 365, 1e-4, s * 1e-4, 1e-6
    g = {n: float(v) for n, v in bs_greeks(s, k, iv, t, call).items()}

    def delta(s_, iv_, t_):
        return (price(s_ * (1 + 1e-6), k, iv_, t_, call) - price(s_ * (1 - 1e-6), k, iv_, t_, call)) / (2e-6 * s_)
    fd = dict(delta=delta(s, iv, t),
              gamma=(price(s + ds, k, iv, t, call) - 2 * price(s, k, iv, t, call) + price(s - ds, k, iv, t, call)) / ds ** 2,
              vega=(price(s, k, iv + h, t, call) - price(s, k, iv - h, t, call)) / (2 * h),          # per vol point
              theta=-(price(s, k, iv, t + dt, call) - price(s, k, iv, t - dt, call)) / (2 * dt) / 365,  # per day passing
              vanna=(delta(s, iv + h, t) - delta(s, iv - h, t)) / (2 * h),
              charm=-(delta(s, iv, t + dt) - delta(s, iv, t - dt)) / (2 * dt) / 365)
    for n, v in fd.items():
        assert g[n] == pytest.approx(v, rel=5e-3, abs=1e-9), n


def chain(today="2026-12-14", expiries=(("2026-12-14", 0), ("2026-12-15", 1), ("2026-12-18", 4), ("2026-12-31", 17)),
          sides=("CALL", "PUT"), am=None):
    """An SPX-like multi-expiry chain: strikes 6700-6900 by 50, IV 15%, Schwab's vega and theta as BS gives them
    (per 1% and per day) at 6800 and 09:45, open interest 1000 on every contract."""
    out = {"symbol": "$SPX", "underlyingPrice": 6800.0, "callExpDateMap": {}, "putExpDateMap": {}}
    asof = datetime(2026, 12, 14, 9, 45, tzinfo=NY)
    for side in sides:
        m = out["callExpDateMap" if side == "CALL" else "putExpDateMap"]
        for exp, dte in expiries:
            t = max((datetime.fromisoformat(exp).replace(hour=16, tzinfo=NY) - asof).total_seconds() / 60, 15) / (365 * 24 * 60)
            for k in range(6700, 6901, 50):
                g = bs_greeks(6800.0, k, 15.0, t, side == "CALL")
                o = dict(putCall=side, strikePrice=k, expirationDate=f"{exp}T21:00:00.000+00:00", daysToExpiration=dte,
                         openInterest=1000, totalVolume=10, volatility=15.0, gamma=float(g["gamma"]), delta=float(g["delta"]),
                         vega=float(g["vega"]), theta=float(g["theta"]), bid=1, ask=1.1, mark=1.05, multiplier=100.0)
                rows = [o]
                if am and exp == am:   # the monthly AM-settled series next to the PM one
                    rows.append({**o, "settlementType": "A", "openInterest": 50000})
                m.setdefault(f"{exp}:{dte}", {})[f"{k:.1f}"] = rows
    return out


def test_contracts_keep_schwabs_vega_theta_and_settlement():
    ch = chain(am="2026-12-18")
    ch["callExpDateMap"]["2026-12-14:0"]["6700.0"][0]["vega"] = -999.0
    c = contracts(ch)
    assert {"vega_schwab", "theta_schwab", "settlement"} <= set(c.columns)
    assert (c.settlement == "A").sum() == 10 and c.vega_schwab.isna().sum() == 1
    assert (c.theta_schwab.dropna() < 0).all()


def test_exposures_signs_and_the_am_series_on_its_expiry_day():
    now = datetime(2026, 12, 14, 9, 45, tzinfo=NY)
    x = exposures(contracts(chain(am="2026-12-14")), 6800.0, now)
    assert "A" not in set(x.get("settlement", []))
    assert len(x) == 2 * 5 * 4                                            # the 12-14 AM series has settled at the open
    calls, puts = x[x.put_call == "CALL"], x[x.put_call == "PUT"]
    assert (calls.gex > 0).all() and (puts.gex < 0).all() and (calls.vega > 0).all() and (puts.vega < 0).all()
    assert (calls.theta < 0).all() and (puts.theta > 0).all()          # dealers long calls lose time value, short puts gain it
    assert (calls.dex > 0).all() and (puts.dex > 0).all()               # short a put = long delta
    # on another day the AM series is live and counted
    later = exposures(contracts(chain(am="2026-12-18")), 6800.0, now)
    assert len(later) == 2 * 5 * 4 + 10 and later.open_interest.sum() == 40 * 1000 + 10 * 50000
    # one contract by hand: vega exposure = sign x vega per vol point x OI x 100
    r = x[(x.put_call == "PUT") & (x.strike == 6750) & (x.expiry == "2026-12-18")].iloc[0]
    v = float(bs_greeks(6800.0, 6750.0, 15.0, r.t, False)["vega"])
    assert r.vega == pytest.approx(-v * 1000 * 100)
    th = float(bs_greeks(6800.0, 6750.0, 15.0, r.t, False)["theta"])
    assert r.theta == pytest.approx(-th / 24 * 1000 * 100)


def test_greek_check_agrees_with_schwab_when_the_units_match():
    now = datetime(2026, 12, 14, 9, 45, tzinfo=NY)
    k = greek_check(exposures(contracts(chain()), 6800.0, now))
    assert k["n"] > 0 and k["vega_ratio"] == pytest.approx(1.0, abs=1e-3) and k["theta_ratio"] == pytest.approx(1.0, abs=1e-3)
    assert abs(k["delta_diff"]) < 1e-4
    # vega quoted per 1.00 of volatility instead of per 1%: the ratio shows it
    ch = chain()
    for m in (ch["callExpDateMap"], ch["putExpDateMap"]):
        for strikes in m.values():
            for rows in strikes.values():
                rows[0]["vega"] *= 100
    assert greek_check(exposures(contracts(ch), 6800.0, now))["vega_ratio"] == pytest.approx(0.01, abs=1e-4)


def test_strike_table_greeks_add_up_to_todays_exposures():
    now = datetime(2026, 12, 14, 9, 45, tzinfo=NY)
    c = contracts(chain())
    t, z = strike_table(c, 6800.0, now), zero_dte(c, 6800.0, now, "$SPX")
    x = exposures(c[c.expiry == "2026-12-14"], 6800.0, now)
    for k in ("dex", "vanna", "charm", "vega", "theta"):
        assert t[k].sum() == pytest.approx(x[k].sum(), abs=1.0)
    assert round(t.call_gex.sum()) == z["call_gex"] and round(t.put_gex.sum()) == z["put_gex"]


def test_term_greeks_by_strike_and_expiry():
    now = datetime(2026, 12, 14, 9, 45, tzinfo=NY)
    g = term_greeks(contracts(chain()), 6800.0, now)
    assert g["totals"]["expiries"] == 4 and g["totals"]["contracts"] == 40
    assert list(g["expiries"].index) == ["2026-12-14", "2026-12-15", "2026-12-18", "2026-12-31"]
    assert list(g["expiries"].dte) == [0, 1, 4, 17] and (g["expiries"].atm_iv == 15.0).all()
    for k in ("gex", "dex", "vanna", "charm", "vega", "theta"):
        assert g["strikes"][k].sum() == pytest.approx(g["totals"][k], abs=1.0) == pytest.approx(g["expiries"][k].sum(), abs=1.0)
    assert (g["strikes"].call_oi == 4000).all()
    # nothing with open interest yet (before about 06:30 New York): empty, no error
    e = term_greeks(contracts(chain()).assign(open_interest=0.0), 6800.0, now)
    assert e["totals"]["contracts"] == 0 and e["check"]["vega_ratio"] is None


def load_live(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "bots" / "gex_live.py")
    live = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)
    return live


class Resp:
    def __init__(self, d):
        self.d = d

    def raise_for_status(self):
        pass

    def json(self):
        return json.loads(json.dumps(self.d))


def test_fetch_term_asks_in_chunks_and_fills_a_missing_side():
    live = load_live("gex_live_term")
    asked = []

    class Fake:
        def get_option_chain(self, symbol, contract_type=None, from_date=None, to_date=None, strike_count=None, **k):
            asked.append((contract_type.value, from_date.isoformat(), to_date.isoformat(), strike_count))
            exps = [(e, d) for e, d in (("2026-12-14", 0), ("2026-12-15", 1), ("2026-12-18", 4), ("2026-12-28", 14))
                    if from_date.isoformat() <= e <= to_date.isoformat()]
            if contract_type.value == "ALL":
                return Resp(chain(expiries=exps, sides=("CALL",) if from_date.isoformat() == "2026-12-28" else ("CALL", "PUT")))
            return Resp(chain(expiries=exps, sides=(contract_type.value,)))

    client = ReadOnlyClient(Fake(), extra=ReadOnlyClient.MARKET_DATA)
    c, spot = live.fetch_term(client, "$SPX", datetime(2026, 12, 14, 9, 45, tzinfo=NY), days=14, strikes=160)
    assert spot == 6800.0 and live.greek_requests(14) == 3
    assert [a[:3] for a in asked] == [("ALL", "2026-12-14", "2026-12-20"), ("ALL", "2026-12-21", "2026-12-27"),
                                      ("ALL", "2026-12-28", "2026-12-28"), ("PUT", "2026-12-28", "2026-12-28")]
    assert all(a[3] == 160 for a in asked)
    assert c.expiry.nunique() == 4 and set(c[c.expiry == "2026-12-28"].put_call) == {"CALL", "PUT"}


def test_greeks_cycle_feeds_the_page_csv_and_snapshots(tmp_path):
    live = load_live("gex_live_term2")
    from quant.live.gex_map import Session, render, write
    now = datetime(2026, 12, 14, 9, 45, tzinfo=NY)
    ses, state = Session("/ES", 1.0), dict(spot=6800.0)
    a = SimpleNamespace(greeks_days=14, greeks_every=60.0, greeks_strikes=160)
    c = contracts(chain())
    g = live.greeks_cycle(None, ses, "$SPX", now, state, tmp_path, a, (c, 6799.0))
    assert g["totals"]["contracts"] == 40 and ses.term["spot"] == 6800.0 and ses.term["expiries"] == 4
    assert ses.term["last"] == "2026-12-31" and len(ses.term["X"]) == 4 and ses.term["R"][0]["k"] == 6700.0
    assert set(ses.term["tot"]) == {"gx", "dx", "vx", "ch", "vg", "th"} and ses.term["check"]["vega_ratio"] == pytest.approx(1.0, abs=1e-3)
    row = pd.read_csv(tmp_path / "gex_greeks.csv").iloc[-1]
    assert row.contracts == 40 and row.net_vega == round(g["totals"]["vega"]) and row.vega_vs_schwab == pytest.approx(1.0, abs=1e-3)
    assert len(list((tmp_path / "SPX_IDX_TERM" / "live" / "2026-12-14").glob("*.parquet"))) == 1
    live.greeks_cycle(None, ses, "$SPX", now + timedelta(seconds=60), state, tmp_path, a, (c, 6799.0))
    assert len(list((tmp_path / "SPX_IDX_TERM" / "live" / "2026-12-14").glob("*.parquet"))) == 1   # saved every 5 minutes
    assert len(pd.read_csv(tmp_path / "gex_greeks.csv")) == 2 and len(ses.term["H"]) == 2
    # the map's data carries it, with today's delta / vega / theta per strike
    d = ses.add(now, zero_dte(c, 6800.0, now, "$SPX"), strike_table(c, 6800.0, now), 6840.0, 40.0, "test", 6800.0, 0.5)
    assert d["T"] is ses.term and {"dx", "vg", "th"} <= set(d["R"][0]) and d["M"]["vgx"] is not None
    html = render(d)
    assert '"T":{' in html and "All expiries" in html
    write(tmp_path / "live" / "es_map.html", d)


def test_the_greeks_fetch_is_paid_for_out_of_the_request_budget():
    live = load_live("gex_live_term3")
    assert live.greek_requests(14) * 60.0 / live.GREEKS_EVERY == 3.0
    assert live.greek_requests(0) == 1 and live.greek_requests(6) == 1 and live.greek_requests(7) == 2


def test_run_loop_fetches_the_greeks_on_their_own_interval(tmp_path, monkeypatch):
    """The live loop with --greeks-every: the multi-expiry fetch runs in its own thread, its result reaches the page
    data and gex_greeks.csv, and the 0DTE snapshots keep going meanwhile."""
    import threading
    import time as _time
    live = load_live("gex_live_term_run")
    monkeypatch.setattr(live.snap, "OUT", tmp_path)
    today = datetime.now(NY).date()

    def rows(expiries, spot):
        out = []
        for e in expiries:
            for k in range(6800, 7210, 25):
                for side in ("CALL", "PUT"):
                    out.append(dict(put_call=side, expiry=f"{e}", dte=(e - today).days, strike=float(k), open_interest=100.0,
                                    volume=5.0, iv=18.0, gamma_schwab=0.0, delta=0.5, bid=1.0, ask=1.1, mark=1.05,
                                    multiplier=100.0, vega_schwab=np.nan, theta_schwab=np.nan, settlement=""))
        return pd.DataFrame(out), spot

    term_calls = []

    def fake_term(client, symbol, now, days, strikes):
        term_calls.append((symbol, days, strikes))
        return rows([today + timedelta(days=1), today + timedelta(days=8)], 7000.0)

    monkeypatch.setattr(live, "fetch", lambda client, symbol, now, state, out, pool=None: (state.update(day=today) or rows([today], 7000.0)))
    monkeypatch.setattr(live, "fetch_term", fake_term)
    monkeypatch.setattr(live, "last_price", lambda client, future, now: (7012.0, now))
    monkeypatch.setattr(live, "start_basis", lambda client, future, idx, now: (12.0, "test"))
    monkeypatch.setattr(live, "save_next_oi", lambda *a, **k: [])
    client = SimpleNamespace(token_metadata=SimpleNamespace(token={"expires_at": _time.time() + 3600}))
    a = SimpleNamespace(stream=False, price_every_snapshot=False, rate=110.0, every=0.2, until="23:59", verbose=False,
                        greeks_every=600.0, greeks_days=10, greeks_strikes=120)
    files = live.claim(["/ES"])
    halt = threading.Event()
    t = threading.Thread(target=live.run, args=(a, client, "/ES", ["$SPX"], halt, None, ""))
    t.start()
    data = tmp_path / "live" / "es_map.data.js"
    deadline = _time.monotonic() + 30
    csv = tmp_path / "gex_live.csv"
    while _time.monotonic() < deadline and not (data.exists() and '"T":{' in data.read_text()
                                                and csv.exists() and len(pd.read_csv(csv)) >= 3):
        _time.sleep(0.1)
    halt.set()
    t.join(10)
    for f in files:
        f.unlink()
    assert not t.is_alive() and '"T":{' in data.read_text()
    assert term_calls == [("$SPX", 10, 120)]          # once: the next one is 600 seconds later
    g = pd.read_csv(tmp_path / "gex_greeks.csv")
    assert len(g) == 1 and g.expiries.iloc[0] == 2 and pd.isna(g.vega_vs_schwab.iloc[0])
    assert len(pd.read_csv(tmp_path / "gex_live.csv")) >= 3   # the 0DTE snapshots went on
