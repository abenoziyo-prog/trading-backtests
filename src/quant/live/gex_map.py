"""Live dealer map (ES from SPX, NQ from NDX): turns successive 0DTE chain snapshots into one HTML page that updates in place.

Session keeps the snapshots of one run and, for each new one, builds the page data: the levels moved onto the future
(index: level + basis; ETF: strike x ratio), gamma / delta / vanna / charm / vega / theta per strike, and what changed since the previous snapshot, about five minutes
ago and the first snapshot. set_term() adds the slower fetch of every expiry a few weeks ahead (the "All expiries"
section): the same greeks per strike and per expiry, their totals through the session and a check against Schwab's. Open interest does not change during the day, so "new positioning" is read from volume:
contracts traded per strike between two snapshots. Volume does not say who bought and who sold.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from quant.live.greek_matrix import LOOKBACK_MIN, CellTracker, cell, combos, describe, gamma_vanna

TEMPLATE = Path(__file__).with_name("gex_map_template.html")
HALF_WIDTH = 0.0265  # share of the index price each side of it shown on the strike ladders (200 points on SPX)
MAX_ROWS = 90        # strikes on a ladder: the nearest ones with open interest or volume when the window holds more
THIN_OI = 20000      # contracts of open interest below which the page warns that the levels are unreliable
TOP = 8              # strikes listed in the "what changed" table
KEEP_S = 420         # seconds of snapshots kept for the "last 5 minutes" comparison (the first one is always kept)
HIST = 480           # points drawn on the level history; a longer run is thinned evenly
POLL_MS = 250        # how often the open page looks for new data
# "what changed" notes: the least move worth a line, per future (flip and future in points, net gamma in $bn). NQ
# moves about 3.5 times as many points as ES; NDX 0DTE open interest is a small fraction of SPX's, so its net gamma
# is smaller too. The NQ figures are first settings, to be tuned on real runs.
MOVES = {"/ES": dict(flip=3.0, fut=5.0, net=0.25), "/NQ": dict(flip=10.0, fut=20.0, net=0.05)}
# page values shown with their change against the previous fetch
DELTA_KEYS = ("futLast", "spot", "indexQuote", "flip", "callWall", "putWall", "cwSize", "pwSize", "net", "cg", "pg", "vex", "chx",
              "dxx", "vgx", "thx", "callVol", "putVol")
TERM_HALF_WIDTH = 0.06   # share of the price each side of it shown on the all-expiries ladder
TERM_ROWS = 120          # strikes on that ladder at most (the nearest ones with open interest)
TERM_GREEKS = dict(gex="gx", dex="dx", vanna="vx", charm="ch", vega="vg", theta="th")   # column -> short page key


def _lvl(snap: dict, key: str) -> float | None:
    """One level of a snapshot's summary row on the future: level * ratio + basis."""
    v = snap["z"].get(key)
    return None if v is None or pd.isna(v) else float(v) * snap["ratio"] + snap["basis"]


def _f(x, nd=2):
    return None if x is None or pd.isna(x) else round(float(x), nd)


class Session:
    def __init__(self, future: str = "/ES", every_s: float = 60, index: str = "SPX", lookback_min: float = LOOKBACK_MIN):
        self.future, self.every_s, self.index, self.lookback_min = future, every_s, index, float(lookback_min)
        # series for the gamma x vanna grid (greek_matrix): the future's price at every snapshot, and at every greeks
        # fetch the ATM implied vol per expiry and the net gamma, vanna and charm of all expiries ($)
        self.px_ser: list[tuple[datetime, float]] = []
        self.term_ser: list[dict] = []
        self.iv0_ser: list[tuple[datetime, float]] = []   # today's expiry's ATM implied vol at every snapshot
        self.iv0_exp: str | None = None
        self.cells = CellTracker()        # the grid's current cell, with a dead band and a minimum hold
        self.snaps: list[dict] = []   # the first snapshot, then the last KEEP_S seconds: dict(t, z, vol, fut, basis, ratio)
        self.n = 0                    # snapshots taken in this run
        self.hist: list[dict] = []    # one point per snapshot for the level history
        self.last_m: dict | None = None   # the previous snapshot's page values, for the per-fetch deltas
        self.term: dict | None = None     # the latest all-expiries greeks, as the page shows them (set_term)
        self.term_hist: list[dict] = []   # their totals at every fetch

    def set_term(self, now: datetime, g: dict, spot: float, days: int, every_s: float) -> dict:
        """Keep the latest multi-expiry greeks (quant.live.gex.term_greeks at `spot`) for the page: the strikes near
        the price, every expiry, the totals and their history, in $M (delta and gamma in $M as well)."""
        st, ex, tot = g["strikes"], g["expiries"], g["totals"]
        near = st[(st.index >= spot * (1 - TERM_HALF_WIDTH)) & (st.index <= spot * (1 + TERM_HALF_WIDTH))]
        if len(near) > TERM_ROWS:
            keep = (near.index.to_series() - spot).abs().sort_values(kind="stable").index[:TERM_ROWS]
            near = near.loc[sorted(keep)]
        rows = [dict(k=float(k), co=int(r.call_oi), po=int(r.put_oi), **{v: _f(r[c] / 1e6) for c, v in TERM_GREEKS.items()})
                for k, r in near.iterrows()]
        exps = [dict(e=str(e)[:10], dte=int(r.dte), oi=int(r.oi), iv=_f(r.atm_iv), **{v: _f(r[c] / 1e6) for c, v in TERM_GREEKS.items()})
                for e, r in ex.iterrows()]
        tm = {v: _f(tot[c] / 1e6) for c, v in TERM_GREEKS.items()}
        self.term_ser.append(dict(t=now, gex=float(tot["gex"]), vanna=float(tot["vanna"]), charm=float(tot["charm"]),
                                  iv={str(e)[:10]: float(r.atm_iv) for e, r in ex.iterrows() if pd.notna(r.atm_iv)},
                                  dte={str(e)[:10]: int(r.dte) for e, r in ex.iterrows()}, flips=dict(g.get("flips") or {})))
        self.term_ser = self._trim(self.term_ser, now)
        self.term_hist.append(dict(t=now.strftime("%H:%M:%S"), **tm))
        step = -(-len(self.term_hist) // HIST)
        self.term = dict(asof=now.isoformat(timespec="seconds"), clock=now.strftime("%H:%M:%S"), spot=_f(spot), days=days,
                         every=_f(every_s, 0), contracts=tot["contracts"], expiries=tot["expiries"], last=exps[-1]["e"] if exps else None,
                         tot=tm, check=g["check"], R=rows, X=exps, H=self.term_hist[::-1][::step][::-1])
        return self.term

    def _trim(self, ser: list, now: datetime) -> list:
        """Keep the points of the last lookback window plus a margin (the grid only looks that far back)."""
        keep = (self.lookback_min + 10) * 60
        return [p for p in ser if (now - (p["t"] if isinstance(p, dict) else p[0])).total_seconds() <= keep]

    def matrix(self, now: datetime, flip: float | None, spot: float, today_gamma: float = 0.0, today_vanna: float = 0.0,
               today_charm: float = 0.0) -> dict:
        """The gamma x vanna grid, its one current cell and the other greek combinations (greek_matrix).
        Gamma and vanna: the latest all-expiries totals (and their gamma and vanna flips), or today's expiry (`today_*`,
        $) before the first all-expiries fetch. The current cell comes from CellTracker: the future's price and the ATM
        implied vol against their values at the cash open, with a dead band and a minimum hold. The implied vol is the
        ATM vol of the nearest expiry at least one day out from the all-expiries fetch (today's is dominated by the
        hours left); before that fetch, today's expiry's ATM vol from the map snapshots stands in (provisional). The
        dollar size of the hedges is measured over the lookback window."""
        zero = dict(gamma=today_gamma, vanna=today_vanna)
        last = self.term_ser[-1] if self.term_ser else None
        ref = ivs = None
        if last:
            ref = next((e for e in sorted(last["iv"]) if last["dte"].get(e, 0) >= 1), None) or next(iter(sorted(last["iv"])), None)
            ivs = [(p["t"], p["iv"][ref]) for p in self.term_ser if ref in p["iv"]] if ref else None
        provisional = not ivs or len(ivs) < 2   # one reading has no direction yet: today's expiry stands in
        if provisional:
            ref, ivs = (self.iv0_exp or "today's"), self.iv0_ser
        g, v, ch = (last["gex"], last["vanna"], last["charm"]) if last else (today_gamma, today_vanna, today_charm)
        gv = gamma_vanna(g, v, self.px_ser, ivs, ref, now, self.lookback_min,
                         gammas=[(p["t"], p["gex"]) for p in self.term_ser] if last else None,
                         vannas=[(p["t"], p["vanna"]) for p in self.term_ser] if last else None)
        st = self.cells.update(now, self.px_ser[-1][1], ivs[-1][1] if ivs else None, ref if ivs else None)
        # version A (cur / read, from gamma_vanna): the sign of the change over the lookback window; version B
        # (stable): CellTracker, against the cash-open anchor with a dead band and a hold. Both are shown and logged.
        sb = dict(state=st, cur=None, read="Waiting for an implied vol reading to pick the cell.")
        if st["price"] is not None and st["vol"] is not None:
            c = cell(g, v, st["price"], st["vol"])
            sb.update(cur=dict(price=st["price"], vol=st["vol"], weak=not (st["firm"]["price"] and st["firm"]["vol"])),
                      read=describe(st, g, v, c, {}, self.future.lstrip("/")))
        gv["stable"] = sb
        trend = None   # vol points per hour: the implied vol's move from its anchor, once 15 minutes have passed
        mins = (now - self.cells.anchor_t).total_seconds() / 60 if self.cells.anchor_t else 0.0
        if st["ivGap"] is not None and mins >= 15:
            trend = st["ivGap"] / mins * 60
        iv_today = (next((last["iv"][e] for e in sorted(last["iv"]) if last["dte"].get(e) == 0), None) if last
                    else (self.iv0_ser[-1][1] if self.iv0_ser else None))
        gv["levels"] = self.level_notes(spot, (last or {}).get("flips") or {}, flip)
        gv["combos"] = combos(g, v, ch, spot, flip, iv_today, trend, now)
        gv.update(fetched=last["t"].strftime("%H:%M:%S") if last else None, source="all" if last else "today", today=zero,
                  provisional=bool(provisional and gv.get("cur")))
        return gv

    def level_notes(self, spot: float, fl: dict, flip0: float | None) -> list[dict]:
        """The levels the grid's gamma and vanna signs turn on, on the future, each with where the future is and what
        crossing it does to price action."""
        cur = self.snaps[-1] if self.snaps else dict(basis=0.0, ratio=1.0, fut=spot)
        on = lambda k: k * cur["ratio"] + cur["basis"]   # noqa: E731
        fut, name, out = cur["fut"], self.future.lstrip("/"), []
        g = fl.get("gamma_flip")
        if g is not None:
            d = fut - on(g)
            out.append(dict(name="Gamma flip, all expiries", level=round(on(g), 2), dist=round(d, 2),
                            impact=(f"{name} is {abs(d):,.1f} points {'above' if d >= 0 else 'below'}: dealers are "
                                    + ("long gamma here, selling rallies and buying dips (range, mean reversion). Below it they chase moves."
                                       if d >= 0 else "short gamma here, chasing moves (trend, wider ranges). Above it they damp them."))))
        if flip0 is not None:
            d = fut - on(flip0)
            out.append(dict(name="Gamma flip, today\u2019s expiry", level=round(on(flip0), 2), dist=round(d, 2),
                            impact=f"{name} is {abs(d):,.1f} points {'above' if d >= 0 else 'below'}: the same-day options "
                                   + ("damp moves here." if d >= 0 else "amplify moves here.")))
        vf, above = fl.get("vanna_flip"), fl.get("vanna_above")
        if vf is not None and above:
            d = fut - on(vf)
            here = above if d >= 0 else -above   # sign of net vanna where the future is
            out.append(dict(name="Vanna flip, all expiries", level=round(on(vf), 2), dist=round(d, 2),
                            impact=(f"{name} is {abs(d):,.1f} points {'above' if d >= 0 else 'below'}: here a rise in implied "
                                    f"vol makes dealers {'sell' if here > 0 else 'buy'} and a fall makes them {'buy' if here > 0 else 'sell'}. "
                                    f"Across it the vanna row of the grid reverses.")))
        return out

    def _back(self, minutes: float) -> dict | None:
        """The snapshot closest to `minutes` before the latest one (None when the run is younger than that)."""
        now = self.snaps[-1]["t"]
        old = [s for s in self.snaps[:-1] if (now - s["t"]).total_seconds() >= minutes * 60 - 20]
        return old[-1] if old else None

    def add(self, now: datetime, z: dict, table: pd.DataFrame, fut_last: float, basis: float, basis_note: str,
            index_quote: float | None = None, fetch_s: float | None = None, ratio: float = 1.0, oi_note: str | None = None,
            atm_iv: float | None = None) -> dict:
        """Register one snapshot (z = zero_dte row and table = strike_table, both computed at the index price
        (fut_last - basis) / ratio) and return the data the page shows. A level on the future is level * ratio + basis:
        an index uses ratio 1 and its basis, an ETF (SPY, QQQ) basis 0 and the price ratio future / ETF."""
        vol = table[["call_volume", "put_volume"]].copy()
        cur = dict(t=now, z=z, vol=vol, fut=fut_last, basis=basis, ratio=ratio)
        self.snaps = self.snaps[:1] + [s for s in self.snaps[1:] if (now - s["t"]).total_seconds() <= KEEP_S] + [cur]
        self.n += 1
        self.px_ser = self._trim(self.px_ser + [(now, float(fut_last))], now)
        if atm_iv is not None and atm_iv == atm_iv:   # today's expiry's ATM vol (`atm_iv`, percent), not NaN
            if self.iv0_exp != z.get("expiry"):   # a new expiry (the next day's after the close): start over
                self.iv0_ser, self.iv0_exp = [], z.get("expiry")
            self.iv0_ser = self._trim(self.iv0_ser + [(now, float(atm_iv))], now)
        self.hist.append(dict(t=now.strftime("%H:%M:%S"), fut=_f(fut_last), net=_f((z.get("net_gex") or 0) / 1e9, 3),
                              flip=_f(_lvl(cur, "gamma_flip")), cw=_f(_lvl(cur, "call_wall")), pw=_f(_lvl(cur, "put_wall"))))
        first, prev, five = self.snaps[0], (self.snaps[-2] if len(self.snaps) > 1 else None), self._back(5)

        def dv(old: dict | None, col: str) -> pd.Series:
            if old is None:
                return pd.Series(0.0, index=table.index)
            return (table[col] - old["vol"][col].reindex(table.index).fillna(0.0)).clip(lower=0.0)

        t = table.copy()
        for tag, old in (("1", prev), ("5", five), ("0", first if len(self.snaps) > 1 else None)):
            t["dc" + tag], t["dp" + tag] = dv(old, "call_volume"), dv(old, "put_volume")
        spot = float(z["spot"])
        near = t[(t.index >= spot * (1 - HALF_WIDTH)) & (t.index <= spot * (1 + HALF_WIDTH))]
        if len(near) > MAX_ROWS:   # a dense chain (NDX lists a strike every 5 points): keep the nearest live strikes
            live = near[(near.call_oi + near.put_oi + near.call_volume + near.put_volume) > 0]
            keep = (live.index.to_series() - spot).abs().sort_values(kind="stable").index[:MAX_ROWS]
            near = near.loc[sorted(keep)]
        rows = [dict(k=float(k), cg=_f(r.call_gex / 1e6, 1), pg=_f(r.put_gex / 1e6, 1), net=_f((r.call_gex + r.put_gex) / 1e6, 1),
                     vx=_f(r.vanna / 1e6), ch=_f(r.charm / 1e6), dx=_f(r.dex / 1e6), vg=_f(r.vega / 1e6), th=_f(r.theta / 1e6),
                     co=int(r.call_oi), po=int(r.put_oi), cv=int(r.call_volume),
                     pv=int(r.put_volume), dc1=int(r.dc1), dp1=int(r.dp1), dc5=int(r.dc5), dp5=int(r.dp5), dc0=int(r.dc0), dp0=int(r.dp0))
                for k, r in near.iterrows()]
        win = "5" if five is not None else "1"
        act = (t["dc" + win] + t["dp" + win]).sort_values(ascending=False, kind="stable")
        movers = [dict(k=float(k), dc=int(t.at[k, "dc" + win]), dp=int(t.at[k, "dp" + win]), dc0=int(t.at[k, "dc0"]), dp0=int(t.at[k, "dp0"]),
                       cv=int(t.at[k, "call_volume"]), pv=int(t.at[k, "put_volume"]), co=int(t.at[k, "call_oi"]), po=int(t.at[k, "put_oi"]))
                  for k in act.index[:TOP] if act[k] > 0]
        step = -(-len(self.hist) // HIST)   # a long run is thinned, counted back from the newest point
        hist = self.hist[::-1][::step][::-1]
        m = dict(asof=now.isoformat(timespec="seconds"), clock=now.strftime("%H:%M:%S"), day=now.strftime("%a %d %b %Y"),
                 expiry=z.get("expiry"), spot=_f(spot), indexQuote=_f(index_quote), basis=_f(basis), ratio=_f(ratio, 5), basisNote=basis_note,
                 oiNote=oi_note, future=self.future, index=self.index, thin=bool((z.get("call_oi") or 0) + (z.get("put_oi") or 0) < THIN_OI),
                 futLast=_f(fut_last), flip=_f(z.get("gamma_flip")), callWall=_f(z.get("call_wall")),
                 putWall=_f(z.get("put_wall")), cwSize=z.get("call_wall_size"), pwSize=z.get("put_wall_size"), net=_f(z.get("net_gex"), 0), regime=z.get("regime"),
                 callOi=int(z.get("call_oi") or 0), putOi=int(z.get("put_oi") or 0),
                 callVol=int(table.call_volume.sum()), putVol=int(table.put_volume.sum()),
                 topCall=z.get("top_call_oi") or "", topPut=z.get("top_put_oi") or "",
                 cg=_f(table.call_gex.sum() / 1e6, 1), pg=_f(table.put_gex.sum() / 1e6, 1), vex=_f(table.vanna.sum() / 1e6),
                 chx=_f(table.charm.sum() / 1e6), dxx=_f(table.dex.sum() / 1e6), vgx=_f(table.vega.sum() / 1e6),
                 thx=_f(table.theta.sum() / 1e6), fetchS=_f(fetch_s, 1), every=_f(self.every_s, 1),
                 snaps=self.n, first=first["t"].strftime("%H:%M"), win=("5 minutes" if win == "5" else "1 snapshot"),
                 prevClock=prev["t"].strftime("%H:%M:%S") if prev else None)
        m["prev"] = {k: self.last_m.get(k) for k in DELTA_KEYS} if self.last_m else None
        self.last_m = m
        return dict(M=m, R=rows, movers=movers, H=hist, notes=self.notes(win), T=self.term,
                    GV=self.matrix(now, z.get("gamma_flip"), spot, float(z.get("net_gex") or 0.0),
                                   float(table.vanna.sum()), float(table.charm.sum())))

    def notes(self, win: str) -> list[str]:
        """Plain sentences on what moved: against five minutes ago when the run is that old, and against the start."""
        cur = self.snaps[-1]
        mv = MOVES.get(self.future, MOVES["/ES"])
        out: list[str] = []
        for label, old in (("in the last 5 minutes", self._back(5)), (f"since {self.snaps[0]['t']:%H:%M}", self.snaps[0] if len(self.snaps) > 1 else None)):
            if old is None or old is cur:
                continue
            z, o = cur["z"], old["z"]
            if z.get("regime") != o.get("regime") and z.get("regime") and o.get("regime"):
                out.append(f"Regime changed from {o['regime']} to {z['regime']} {label}.")
            for key, name in (("call_wall", "Call wall"), ("put_wall", "Put wall")):
                if z.get(key) is not None and o.get(key) is not None and z[key] != o[key]:
                    out.append(f"{name} moved from {_lvl(old, key):,.2f} to {_lvl(cur, key):,.2f} {label}.")
            if z.get("gamma_flip") is not None and o.get("gamma_flip") is not None:
                d = _lvl(cur, "gamma_flip") - _lvl(old, "gamma_flip")
                if abs(d) >= mv["flip"]:
                    out.append(f"Gamma flip moved {d:+,.2f} points to {_lvl(cur, 'gamma_flip'):,.2f} {label}.")
            if z.get("net_gex") is not None and o.get("net_gex") is not None:
                d = (z["net_gex"] - o["net_gex"]) / 1e9
                if abs(d) >= mv["net"]:
                    out.append(f"Net gamma changed {d:+.2f}bn to {z['net_gex'] / 1e9:+.2f}bn {label}.")
            d = cur["fut"] - old["fut"]
            if abs(d) >= mv["fut"]:
                out.append(f"{self.future.lstrip(chr(47))} moved {d:+,.2f} points {label}.")
        seen, uniq = set(), []
        for s in out:
            if s not in seen:
                seen.add(s)
                uniq.append(s)
        return uniq


def data_name(page: str) -> str:
    """The data file an open page polls: es_map.html -> es_map.data.js."""
    return page.rsplit(".", 1)[0] + ".data.js"


def _blob(data: dict) -> str:
    return json.dumps(data, separators=(",", ":")).replace("</", "<\\/")


def render(data: dict, page: str = "es_map.html") -> str:
    """The page as one standalone HTML file holding the latest data. Once open it does not reload: it loads the data
    file next to it every POLL_MS and redraws when that holds a new snapshot."""
    html = TEMPLATE.read_text(encoding="utf-8")
    return html.replace("/*DATA*/null", _blob(data)).replace("__DATA_JS__", data_name(page)).replace("__POLL__", str(POLL_MS))


def _put(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write(path: Path, data: dict) -> None:
    """Write the data file (what an open page reads) and the page itself (for a fresh open). Each in one step, a
    temporary file then a rename, so the browser never loads half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _put(path.with_name(data_name(path.name)), "__gex(" + _blob(data) + ");")
    _put(path, render(data, path.name))


def page_name(future: str, index: str = "") -> str:
    """File name of one map: /ES from SPX -> es_map.html (the same for /NQ from NDX), /ES from SPY -> es_spy_map.html."""
    etf = "" if index.upper() in ("", "SPX", "NDX") else "_" + index.lower()
    return future.strip("/").lower() + etf + "_map.html"


def write_frame(path: Path, maps: list[tuple[str, str]]) -> None:
    """One page that shows the maps, given as (future, index), two to a row: the first on the left. Each updates itself.
    With more than one map, a bar on top shows them all side by side or one at a time, full width (the choice is kept
    in the browser; the buttons also answer the keys 0 for all and 1, 2, ... for one)."""
    names = [f"{f.strip('/')}" + ("" if i.upper() in ("SPX", "NDX") else f" ({i})") for f, i in maps]
    panes = "".join(f'<iframe src="{page_name(f, i)}" title="{f.strip("/")} dealer map from {i}" data-n="{n}"></iframe>'
                    for n, (f, i) in enumerate(maps, 1))
    title = " and ".join(dict.fromkeys(f.strip("/") for f, _ in maps))
    many = len(maps) > 1
    bar = ("" if not many else '<nav class="bar" aria-label="Maps shown">'
           + '<button type="button" data-show="0">Side by side</button>'
           + "".join(f'<button type="button" data-show="{n}">{name}</button>' for n, name in enumerate(names, 1))
           + "</nav>")
    script = ("" if not many else """<script>
(function(){
  var KEY = "gexFrameShow", panes = document.querySelector(".panes"), btns = document.querySelectorAll(".bar button");
  function show(n){
    n = String(n || "0");
    if (!document.querySelector('.bar button[data-show="' + n + '"]')) n = "0";
    panes.dataset.show = n;
    document.querySelectorAll(".panes iframe").forEach(function(f){ f.hidden = n !== "0" && f.dataset.n !== n; });
    btns.forEach(function(b){ b.setAttribute("aria-pressed", b.dataset.show === n ? "true" : "false"); });
    try { localStorage.setItem(KEY, n); } catch (e) {}
  }
  btns.forEach(function(b){ b.addEventListener("click", function(){ show(b.dataset.show); }); });
  document.addEventListener("keydown", function(e){ if (/^[0-9]$/.test(e.key)) show(e.key); });
  var saved = null;
  try { saved = localStorage.getItem(KEY); } catch (e) {}
  show(saved);
})();
</script>""")
    cols = "1fr 1fr" if many else "1fr"
    top = "calc(100vh - 34px)" if many else "100vh"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} dealer maps (live)</title>
<style>
:root{{--bg:#f6f6f4;--ink:#1f1f1d;--line:#8a898455;--on:#1f1f1d;--onink:#f6f6f4}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111110;--ink:#e8e7e3;--on:#e8e7e3;--onink:#111110}}}}
html,body{{margin:0;height:100%;background:var(--bg);color:var(--ink);font:13px/1.2 system-ui,sans-serif}}
.bar{{display:flex;gap:6px;align-items:center;height:34px;box-sizing:border-box;padding:4px 8px;border-bottom:1px solid var(--line)}}
.bar button{{font:inherit;color:inherit;background:transparent;border:1px solid var(--line);border-radius:6px;padding:3px 10px;cursor:pointer}}
.bar button[aria-pressed=true]{{background:var(--on);color:var(--onink);border-color:var(--on)}}
.panes{{display:grid;grid-template-columns:{cols};gap:1px;background:var(--line)}}
.panes:not([data-show="0"]){{grid-template-columns:1fr}}
iframe{{width:100%;min-width:0;height:{top};border:0;background:var(--bg);display:block}}
iframe[hidden]{{display:none}}
@media (max-width:900px){{.panes{{grid-template-columns:1fr}}iframe{{height:92vh}}}}
</style></head><body>{bar}<div class="panes" data-show="0">{panes}</div>{script}</body></html>
""", encoding="utf-8")
