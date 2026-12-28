import numpy as np
import pandas as pd

from quant.live import algo_track as at
from quant.live import algo_twoday as tw
from quant.live import levels as lv
from quant.live import paper as p
from quant.live import soft_lock as sl
from quant.live import vwap_library as vl
from test_vwap_library import bars


def _same_so_far(run, full, cuts):
    F = full.set_index(p.KEY)
    for n in cuts:
        t = run(n).set_index(p.KEY)
        assert set(t.index) == {k for k in F.index if k[1] < n}                 # every trade entered so far, none from the future
        shut = t[~t.open.astype(bool)]
        np.testing.assert_allclose(shut.usd, F.usd.reindex(shut.index), atol=.01)   # a closed trade never changes


def test_nq_partial_day_agrees_with_the_whole_day():
    b = bars(days=40, seed=5)
    day = b.index[-1].strftime("%Y-%m-%d")
    d0 = pd.Timestamp(day, tz=p.NY) + pd.Timedelta(minutes=570)
    M = {x.library_id: vl.from_spec(x.spec) for x in vl.load().iloc[::60].itertuples()} | {k: e["model"] for k, e in sl.load().items() if e["engine"] == "vwap"}
    full = p.nq_trades(b, day, M)
    assert len(full) > 20 and not full.open.any()
    _same_so_far(lambda n: p.nq_trades(b[b.index <= d0 + pd.Timedelta(minutes=n)], day, M), full, (31, 47, 90, 200, 389))
    band = {k: x for k, x in M.items() if x[0] == "band"}
    want = np.nansum([vl.Runner(b, day).run(*x)[0][0] for x in band.values()])
    assert abs(full[full.model.isin(band)].usd.sum() - want) < .5


def test_es_partial_day_agrees_and_the_book_logs_each_trade_once():
    day = "2026-12-16"
    b, g = tw.synthetic_runs(("2026-12-15", day))
    es, d0 = b[day], pd.Timestamp(day, tz=p.NY) + pd.Timedelta(minutes=570)
    M = {k: x[2] for k, x in at.candidates().items()} | {k: e["model"] for k, e in sl.load().items() if e["engine"] == "algo"}
    levels = lv.frame(es, day, None)
    run = lambda n: p.es_trades(es[es.index <= d0 + pd.Timedelta(minutes=n)], day, g[day], levels, M)
    full = run(390)
    assert len(full)
    _same_so_far(run, full, (20, 75, 150, 301))
    book, log = None, []
    for n in (*range(30, 390, 30), 390):
        book, ev = p.update(book, run(n).assign(market="ES"), {"ES": n}, d0 + pd.Timedelta(minutes=n + 2), day)
        log.append(ev)
    ev = pd.concat(log)
    assert ev.event.value_counts().to_dict() == {"OPEN": len(full), "CLOSE": len(full)}
    assert abs(book.usd.sum() - full.usd.sum()) < .01 and 0 < book.live.sum() < len(book)


def test_book_flags_changed_and_vanished_trades():
    day, t = "2026-12-16", pd.Timestamp("2026-12-16 10:05", tz=p.NY)
    row = dict(market="NQ", model="X", entry_bar=30, side="long", size=1.0, entry=100.0, exit_bar=33, exit=101.0, usd=15.0, open=False, why="")
    book, ev = p.update(None, pd.DataFrame([row, {**row, "model": "Y", "exit_bar": -1, "open": True}]), {"NQ": 35}, t, day)
    assert list(ev.event) == ["OPEN", "CLOSE", "OPEN"] and book.live.all()
    book, ev = p.update(book, pd.DataFrame([{**row, "usd": 20.0}]), {"NQ": 36}, t, day)
    assert list(ev.event) == ["REVISED", "WITHDRAWN"]
    assert p.by_model(book).loc["X", "net"] == 20.0 and "Y" not in p.by_model(book).index


def test_summary_and_page_show_live_trades_only():
    day, t = "2026-12-16", pd.Timestamp("2026-12-16 10:05", tz=p.NY)
    row = dict(market="NQ", model="X", entry_bar=30, side="long", size=1.0, entry=100.0, exit_bar=33, exit=101.0, usd=1234.0, open=False, why="")
    book, _ = p.update(None, pd.DataFrame([row, {**row, "entry_bar": 5, "exit_bar": 9, "usd": 777.0}]), {"NQ": 35}, t, day)
    for f in (p.summary, p.page):
        text = f(book, {"Soft locks": ["X", "Z"]}, {"G": ("X",)}, "head <b>", {"X": "it's"})
        assert "+$1,234" in text and "no trades yet" in text and "+$2,011" not in text
    assert "head &lt;b&gt;" in text and "class=warn" not in text
    assert "class=warn" in p.page(book, {}, {}, "x  WARNING: no new prices", {})


def _script():
    import importlib.util
    from pathlib import Path
    sp = importlib.util.spec_from_file_location("algo_paper_script", Path(__file__).resolve().parents[1] / "scripts" / "algo_paper.py")
    s = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(s)
    return s


def test_interrupted_session_is_finished_with_the_real_exits(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    s = _script()
    b = bars(days=30, seed=9)
    day = b.index[-1].strftime("%Y-%m-%d")
    d0 = pd.Timestamp(day, tz=p.NY) + pd.Timedelta(minutes=570)
    es, levels = b[b.index > d0 - pd.Timedelta(days=4)], lv.frame(b, day, None)
    s.M["es"] = {k: x[2] for k, x in at.candidates().items()}
    s.M["nq"] = {x.library_id: vl.from_spec(x.spec) for x in vl.load().iloc[::60].itertuples()}
    ex = NS(submit=lambda f, a: NS(result=lambda: f(a)))
    a, no_g = NS(archive="", root="", out=str(tmp_path), workers=1, step=60, page=None), pd.DataFrame()
    x, known = s.cycle(ex, 1, day, es[es.index <= d0 + pd.Timedelta(minutes=115)], b[b.index <= d0 + pd.Timedelta(minutes=115)], None, levels)
    S = s.Session(day, tmp_path)
    S.step(x, known, d0 + pd.Timedelta(minutes=117))
    n_open = int((S.book.status == "open").sum())
    S.book = p.close_all(S.book, known, d0 + pd.Timedelta(minutes=400))              # what the first version did at the close
    S.write("h", {}, {})
    assert n_open and s.unfinished(tmp_path, "2099-01-01") == [day]
    monkeypatch.setattr(s, "read_all", lambda *q: (es[es.index <= d0 + pd.Timedelta(minutes=300)], b, no_g, levels))
    assert not s.finish(a, ex, {}, {}, lambda q: tmp_path, day)                      # bars still missing: nothing changes
    monkeypatch.setattr(s, "read_all", lambda *q: (es, b, no_g, levels))
    assert s.finish(a, ex, {}, {}, lambda q: tmp_path, day) and s.unfinished(tmp_path, "2099-01-01") == []
    whole, _ = s.cycle(ex, 1, day, es, b, None, levels)
    got = s.Session(day, tmp_path).book
    j = got.merge(whole, on=p.KEY, suffixes=("", "_w"), how="outer", indicator=True)
    assert (j._merge == "both").all() and (j.usd - j.usd_w).abs().max() < .02
    assert not got[got.entry_bar >= 115].live.any() and got.live.any()
    assert "REVISED" not in set(pd.read_csv(tmp_path / f"{day}_events.csv").event)


def test_cron_start_stops_at_once_outside_a_session(tmp_path):
    s = _script()
    t = lambda x: pd.Timestamp(x, tz=p.NY)
    assert not s.nothing_today(tmp_path, t("2026-12-28 09:25")) and not s.nothing_today(tmp_path, t("2026-12-28 16:30"))
    assert all(s.nothing_today(tmp_path, t(x)) for x in ("2026-12-28 09:00", "2026-12-28 17:05", "2026-12-27 12:00"))
    pd.DataFrame({"day": ["2026-12-28"]}).to_csv(tmp_path / "ledger.csv")
    assert s.nothing_today(tmp_path, t("2026-12-28 16:10")) and not s.nothing_today(tmp_path, t("2026-12-29 10:00"))


def test_no_order_code():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    text = "".join((root / f).read_text().lower() for f in ("scripts/algo_paper.py", "src/quant/live/paper.py"))
    assert not any(w in text for w in ("place_order", "/orders", "schwab_feed", "accountnumber"))
