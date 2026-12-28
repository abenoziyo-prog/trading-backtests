"""Paper trading of every kept model on the recorder's live 1-minute bars: simulated fills only, no order code.

Each cycle reruns the models on today's session so far. The minutes still to come are filled with flat bars at the last
price (no volume), so the rules see exactly what they saw live, and a position whose exit falls in the filled part is
open and marked at the last price. A signal at a bar's close fills at the next bar's open, one tick worse, and is taken
only when that bar is complete, so a trade shows up one bar late plus the time the data takes to arrive. `seen_open`
and `seen_close` are the wall-clock times the engine first knew; `live` is False for trades that were found more than
LATE minutes after their entry (engine started late, Mac asleep, feed down), and the live totals leave those out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.live import algo_models as am
from quant.live import levels as lv
from quant.live import vwap_library as vl
from quant.live import vwap_models as vm
from quant.live import vwap_plans as pl
from quant.live import vwap_retest as v
from quant.live.calendar import EARLY_CLOSES

NY, N, LATE = am.NY, 390, 6
COLS = ["model", "entry_bar", "side", "size", "entry", "exit_bar", "exit", "usd", "open", "why"]
KEY = ["model", "entry_bar", "side"]


def fill_day(bars: pd.DataFrame, day: str, shift: float = 0.0) -> tuple[pd.DataFrame, int]:
    """(bars with the rest of the cash session as flat bars, number of cash minutes known). Bars are indexed by END."""
    d0 = pd.Timestamp(day, tz=NY)
    idx = pd.date_range(d0 + pd.Timedelta(minutes=571), d0 + pd.Timedelta(minutes=960), freq="1min")
    b = bars[bars.index <= idx[-1]]
    cash = b[b.index >= idx[0]]
    if not len(cash):
        return b, 0
    rest = idx[idx > cash.index[-1]]
    c = float(cash.close.iloc[-1]) + shift
    pad = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 0.0}, index=rest)
    return (pd.concat([b, pad]) if len(rest) else b), N - len(rest)


def es_trades(bars: pd.DataFrame, day: str, greeks: pd.DataFrame | None, levels: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Today's trades of ES models so far. Bar numbers count minutes from 09:31 = 0 (bar END)."""
    b, n = fill_day(bars, day)
    if not n or not models:
        return pd.DataFrame(columns=COLS)
    _, t = am.sweep(b, day, greeks=lv.with_levels(greeks, levels), costs=am.Costs(), models=list(models.values()), ids=list(models))
    if not len(t):
        return pd.DataFrame(columns=COLS)
    k = lambda x: (pd.to_datetime(x).dt.hour * 60 + pd.to_datetime(x).dt.minute - 571).to_numpy()
    t = pd.DataFrame({"model": t.model_id, "entry_bar": k(t.entry_t), "side": t.side, "size": t["size"].astype(float), "entry": t.entry,
                      "exit_bar": k(t.exit_t), "exit": t.exit, "usd": t.usd, "why": t.why})
    t = t[t.entry_bar < n]
    t["open"] = t.exit_bar >= n
    return t[COLS].reset_index(drop=True)


def _nq_rows(R: vl.Runner, models: dict, cache: dict) -> list[tuple]:
    """(model, entry bar, side, exit bar or -1, net $) on the runner's single day."""
    out = []
    for k, (kind, r, side) in models.items():
        if kind == "band":
            for s in ("long", "short"):
                if side in (s, "both"):
                    if (r, s) not in cache:
                        log: list = []
                        vm.run_side(getattr(R.B, s), r, R.mk, log=log)
                        cache[r, s] = np.concatenate(log) if log else np.zeros((0, 7))
                    out += [(k, int(x[1]), int(x[3]), int(x[2]), float(x[6])) for x in cache[r, s]]
        elif kind == "retest":
            out += [(k, i, s, -1, usd) for i, s, usd in v.run_day(R.days[0], r, R.mk)]
        elif kind == "plan":
            if r.plan not in cache:
                cache[r.plan] = pl.run_day(R.days[0], r.plan, R.mk)
            for x in cache[r.plan]:
                usd, on, _ = pl.price(np.array([[0.0, x[0], x[2], x[3]]]), r, R.plans.slow, R.mk)
                if on[0]:
                    out.append((k, int(x[4]), int(x[3]), -1, float(usd[0])))
        else:
            usd, on = R._clocked(kind, r)
            if on[0] and np.isfinite(usd[0]):
                way, bar = -R.days[0].side, v.TEN + r.at + 1
                if kind == "asym":
                    X = R._clock
                    way = -way if r.way == "join" else way
                    bar = int(X.entry(r.at, r.style, r.way)[1][np.searchsorted(X.day, R.days[0].day)]) + 1
                out.append((k, bar, way, -1, float(usd[0])))
    return out


def nq_trades(bars: pd.DataFrame, day: str, models: dict) -> pd.DataFrame:
    """Today's trades of NQ models so far. Only the band engine reports its exit bar. For the others the day is run a
    second time with the unknown minutes one tick higher: a result that moves is still open."""
    b, n = fill_day(bars, day)
    if not n or not models:
        return pd.DataFrame(columns=COLS)
    R = vl.Runner(b, day)
    if not len(R.days):
        return pd.DataFrame(columns=COLS)
    rows = _nq_rows(R, models, {})
    other = {k: x for k, x in models.items() if x[0] != "band"}
    moved = set()
    if n < N and other:
        first = {(q[0], q[1], q[2]): q[4] for q in rows if q[3] < 0}
        again = {(q[0], q[1], q[2]): q[4] for q in _nq_rows(vl.Runner(fill_day(bars, day, R.mk.tick)[0], day), other, {})}
        moved = {k for k, u in first.items() if abs(again.get(k, np.inf) - u) > 1e-6}
    t = pd.DataFrame(rows, columns=["model", "entry_bar", "way", "exit_bar", "usd"])
    t = t[t.entry_bar < n]
    if not len(t):
        return pd.DataFrame(columns=COLS)
    key = list(zip(t.model, t.entry_bar, t.way))
    t["open"] = np.where(t.exit_bar >= 0, t.exit_bar >= n, [k in moved for k in key])
    if n == N:
        t["open"] = False
    t["side"] = np.where(t.way > 0, "long", "short")
    t["size"] = 1.0
    t["entry"] = R.days[0].o[t.entry_bar.to_numpy()] + t.way * R.mk.tick
    t["exit"] = t.entry + t.way * (t.usd + 2 * R.mk.commission) / R.mk.point      # average exit when it left in parts
    t["why"] = ""
    return t[COLS].drop_duplicates(KEY).reset_index(drop=True)


def session_minutes(day: str) -> int:
    """Cash minutes of the day: 390, or 210 on an early close."""
    return 210 if day in EARLY_CLOSES else N


def reopen(book: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Trades marked closed without a logged CLOSE were only marked at the last price known: open again."""
    b = book.copy()
    e = events[events.event == "CLOSE"]
    shut = set(zip(e.model, e.entry_bar_end, e.side))
    k = (b.status == "closed").to_numpy() & np.array([(m, clock(i), s) not in shut for m, i, s in zip(b.model, b.entry_bar, b.side)], bool)
    b.loc[k, ["status", "seen_close"]] = ["open", ""]
    return b


def clock(bar) -> str:
    """A bar's END as HH:MM New York."""
    return "" if pd.isna(bar) or bar < 0 else f"{int(bar + 571) // 60:02d}:{int(bar + 571) % 60:02d}"


def update(book: pd.DataFrame | None, now: pd.DataFrame, known: dict, seen: pd.Timestamp, day: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(book, events). The book is one row per trade with the times it was first seen; events are what changed in this
    cycle: OPEN, CLOSE, and REVISED or WITHDRAWN when a later version of the bars changed a trade already logged.
    known: {"ES": minutes known, "NQ": ...}; now has a `market` column."""
    if book is None or not len(book):
        book = pd.DataFrame(columns=["market", *COLS, "status", "live", "seen_open", "seen_close"])
    old = {k: r for k, r in zip(zip(book.model, book.entry_bar, book.side), book.to_dict("records"))}
    stamp, d0 = f"{seen:%Y-%m-%d %H:%M:%S}", pd.Timestamp(day, tz=NY)
    out, ev = [], []

    def event(what, r):
        ev.append({"seen": stamp, "event": what, **{c: r[c] for c in ("market", "model", "side", "size")}, "entry_bar_end": clock(r["entry_bar"]), "entry": r["entry"],
                   "exit_bar_end": "" if r["status"] == "open" else clock(r["exit_bar"]), "exit": np.nan if r["status"] == "open" else r["exit"], "usd": r["usd"], "live": r["live"]})

    for r in now.to_dict("records"):
        k = (r["model"], r["entry_bar"], r["side"])
        o = old.pop(k, None)
        shut = not r.pop("open")
        if shut and r["exit_bar"] < 0:                        # known only as "by now"
            r["exit_bar"] = o["exit_bar"] if o and o["status"] == "closed" else known[r["market"]] - 1
        late = (seen - (d0 + pd.Timedelta(minutes=571 + int(r["entry_bar"])))).total_seconds() / 60
        r |= {"status": "closed" if shut else "open", "live": bool(o["live"]) if o else late <= LATE, "seen_open": o["seen_open"] if o else stamp,
              "seen_close": (o["seen_close"] if o and o["status"] == "closed" else stamp) if shut else ""}
        if o is None:
            event("OPEN", {**r, "status": "open"})
        elif abs(o["entry"] - r["entry"]) > 1e-6 or o["size"] != r["size"] or o["status"] == "withdrawn" or (o["status"] == "closed" and (not shut or abs(o["usd"] - r["usd"]) > .01)):
            event("REVISED", r)
        if shut and (o is None or o["status"] == "open"):
            event("CLOSE", r)
        out.append(r)
    for r in old.values():
        if r["status"] != "withdrawn":
            r = {**r, "status": "withdrawn"}
            event("WITHDRAWN", r)
        out.append(r)
    b = pd.DataFrame(out, columns=["market", *[c for c in COLS if c != "open"], "status", "live", "seen_open", "seen_close"])
    return b.sort_values(["entry_bar", "market", "model"], ignore_index=True), pd.DataFrame(ev)


def close_all(book: pd.DataFrame, known: dict, seen: pd.Timestamp) -> pd.DataFrame:
    """End of the session (also an early close): positions still open leave at the last price they are marked at."""
    b, k = book.copy(), (book.status == "open").to_numpy()
    b.loc[k, "exit_bar"] = b.loc[k, "market"].map(known) - 1
    b.loc[k, ["status", "seen_close"]] = ["closed", f"{seen:%Y-%m-%d %H:%M:%S}"]
    return b


def by_model(book: pd.DataFrame, live_only: bool = True) -> pd.DataFrame:
    """Per model: trades, win rate, longs, closed and open $, drawdown on closed trades."""
    x = book[(book.status != "withdrawn") & (book.live.astype(bool) | (not live_only))]
    if not len(x):
        return pd.DataFrame(columns=["trades", "wins", "longs", "net", "open_usd", "dd"])
    x = x.sort_values(["model", "exit_bar", "entry_bar"], kind="stable")
    shut = x.status == "closed"
    x = x.assign(win=shut & (x.usd > 0), long=x.side == "long", net=x.usd.where(shut, 0.0), open_usd=x.usd.where(~shut, 0.0))
    g = x.groupby("model")
    k = g.agg(trades=("usd", "size"), wins=("win", "sum"), longs=("long", "sum"), net=("net", "sum"), open_usd=("open_usd", "sum"))
    c = g.net.cumsum()
    k["dd"] = (c - c.groupby(x.model).cummax().clip(lower=0)).groupby(x.model).min().clip(upper=0)
    return k


def summary(book: pd.DataFrame, sets: dict, groups: dict, head: str, words: dict) -> str:
    """The session in plain text. sets: {name: model ids}; groups: {name: member ids} traded as one."""
    k, usd = by_model(book), lambda x: f"{'-' if x < 0 else '+'}${abs(x):,.0f}"
    late = book[(book.status != "withdrawn") & ~book.live.astype(bool)]
    out = [head, "", f"Counted: {len(book) - len(late) - (book.status == 'withdrawn').sum():,} trades followed live. Left out: {len(late):,} found too late to have been taken"
           f" ({usd(late.usd.sum())}), {(book.status == 'withdrawn').sum()} withdrawn after a data correction.", ""]
    for name, ids in sets.items():
        x = k.reindex([i for i in ids if i in k.index])
        t = x.net + x.open_usd
        out.append(f"{name}: {len(x):,} of {len(ids):,} models traded" + (f", {int((t > 0).sum()):,} ahead, median {usd(t.median())}, best {usd(t.max())}, worst {usd(t.min())}" if len(x) else ""))
    line = lambda i, r: f"  {i:<24}{int(r.trades):>4} trades {int(r.wins):>3} wins {int(r.longs):>3} long  closed {usd(r.net):>9}  open {usd(r.open_usd):>8}  drawdown {usd(r.dd):>8}"
    out += ["", "Combinations (one contract per member)"]
    for g, ids in groups.items():
        x = book[book.model.isin(ids)]
        z = by_model(x.assign(model=g))
        out.append(line(g, z.iloc[0]) if len(z) else f"  {g:<24}no trades yet")
    out += ["", "Soft locks"] + [line(i, k.loc[i]) if i in k.index else f"  {i:<24}no trades yet" for i in sets.get("Soft locks", [])]
    if len(k):
        o = (k.net + k.open_usd).sort_values(ascending=False)
        out += ["", "Ten best today (chosen after the fact)"] + [line(i, k.loc[i]) + f"  {words.get(i, '')[:90]}" for i in o.index[:10]]
    return "\n".join(out) + "\n"


def page(book: pd.DataFrame, sets: dict, groups: dict, head: str, words: dict) -> str:
    """The session as one web page that reloads itself every 30 seconds."""
    from html import escape
    k, usd = by_model(book), lambda x: f"{'-' if x < 0 else '+'}${abs(x):,.0f}"
    money = lambda x: f"<td class='{'up' if x > 0 else 'dn' if x < 0 else ''}'>{usd(x)}</td>"
    top = "<tr><th>Model<th>Trades<th>Wins<th>Long<th>Closed<th>Open now<th>Total<th>Drawdown</tr>"

    def line(name, r, note=""):
        n = f"<td title='{escape(note, quote=True)}'>{escape(name)}</td>"
        if r is None:
            return f"<tr>{n}<td colspan=7 class=no>no trades yet</td></tr>"
        return f"<tr>{n}<td>{int(r.trades)}</td><td>{int(r.wins)}</td><td>{int(r.longs)}</td>{money(r.net)}{money(r.open_usd)}{money(r.net + r.open_usd)}{money(r.dd)}</tr>"

    def group(g, ids):
        z = by_model(book[book.model.isin(ids)].assign(model=g))
        return line(g, z.iloc[0] if len(z) else None, " + ".join(ids))
    lib = ""
    for name, ids in sets.items():
        t = (k.net + k.open_usd).reindex([i for i in ids if i in k.index])
        lib += f"<tr><td>{escape(name)}</td><td>{len(t):,} of {len(ids):,}</td>" + (f"<td>{int((t > 0).sum()):,}</td>{money(t.median())}{money(t.max())}{money(t.min())}</tr>" if len(t) else "<td colspan=4 class=no>no trades yet</td></tr>")
    best = (k.net + k.open_usd).sort_values(ascending=False).index[:15]
    live = book[(book.status != "withdrawn") & book.live.astype(bool)]
    return ("<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=30><meta name=viewport content='width=device-width'><title>Paper engine</title><style>"
            ":root{color-scheme:light dark}body{font:14px/1.5 system-ui;margin:24px auto;max-width:900px;padding:0 16px}h1{font-size:20px;margin:0}h2{font-size:15px;margin:26px 0 6px}"
            "div{overflow-x:auto}table{border-collapse:collapse;width:100%}td,th{padding:4px 10px 4px 0;text-align:right;border-bottom:1px solid #8883;font-variant-numeric:tabular-nums;white-space:nowrap}"
            "td:first-child,th:first-child{text-align:left}th{font-weight:500;opacity:.65}.up{color:light-dark(#127a3d,#5fd08a)}.dn{color:light-dark(#b3261e,#ff8a80)}.no{opacity:.55}p{margin:4px 0}"
            ".warn{background:#b3261e;color:#fff;padding:8px 12px;border-radius:6px;font-weight:600}</style>"
            + (f"<p class=warn>{escape(head[head.index('WARNING'):])}</p>" if "WARNING" in head else "") +
            f"<h1>Paper engine</h1><p>{escape(head)}</p><p>{len(live):,} trades followed live, {int((live.status == 'open').sum()):,} open. "
            f"{int((book.status != 'withdrawn').sum()) - len(live):,} trades were found too late and are not counted. Simulated fills, no orders. "
            "<a href=paper_trades.csv>Trades (CSV)</a></p>"
            f"<h2>Combinations, one contract per member</h2><div><table>{top}{''.join(group(g, i) for g, i in groups.items())}</table></div>"
            f"<h2>Soft locks</h2><div><table>{top}{''.join(line(i, k.loc[i] if i in k.index else None, words.get(i, '')) for i in sets.get('Soft locks', []))}</table></div>"
            f"<h2>Libraries</h2><div><table><tr><th>Set<th>Models traded<th>Ahead<th>Median<th>Best<th>Worst</tr>{lib}</table></div>"
            f"<h2>Best today, chosen after the fact</h2><div><table>{top}{''.join(line(i, k.loc[i], words.get(i, '')) for i in best)}</table></div>")
