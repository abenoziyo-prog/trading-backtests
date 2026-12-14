"""Greeks combined with price and implied volatility, for the live dealer map: where the dealers' hedging flows point
right now, and what that means for price action.

gamma_vanna() is the 2x2 grid "price falling / rising" x "implied vol rising / falling": in each cell, which way the
dealers' gamma hedge and vanna hedge trade, whether they agree, and a one-line read on price. The cell flows come from
the signs of the dealers' actual net gamma and net vanna (not from a fixed picture). The current cell comes from
CellTracker, read like a gamma flip: price and at-the-money implied vol against their values at the cash open, with a
dead band and a minimum hold, so it changes a few times a day rather than every minute. flips() in quant.live.gex
gives the levels the signs turn on (all-expiries gamma flip and vanna flip).

combos() adds the other combinations the map shows, each with one sentence on its impact on price action:
  gamma x time      charm hedge flow per hour and to the close, read with the gamma regime
  gamma x expected move   what dealers would trade over a one-standard-deviation move to the close, and whether the
                    gamma flip lies within that move
  passive flow      charm plus vanna at the current implied-vol trend: dealer flow per hour with the price unchanged

Conventions (those of quant.live.gex.exposures): dealers long the calls and short the puts customers hold.
  gamma  $ of dealer delta gained per +1% move of the index -> hedge trade for a move of p% is -gamma * p
  vanna  $ of dealer delta gained per +1 point of implied vol -> hedge trade for a change of v points is -vanna * v
  charm  $ of dealer delta gained per hour of time passing  -> hedge trade per hour is -charm
A positive hedge trade is buying. With this convention dealers short out-of-the-money puts and long out-of-the-money
calls both have positive vanna, so on a normal index chain net dealer vanna is positive (vol up -> dealers sell,
vol down -> dealers buy): the opposite vanna row of a "dealers short vanna" picture.
"""
from __future__ import annotations

import math
from datetime import datetime, time

LOOKBACK_MIN = 15.0   # minutes over which the dollar size of the hedging flows is measured
PX_FLAT = 0.05        # a price change smaller than this (percent) counts as flat (flow sizes)
IV_FLAT = 0.10        # an implied-vol change smaller than this (vol points) counts as flat (flow sizes)
CLOSE = time(16, 0)
OPEN = time(9, 30)
# The current cell (CellTracker): price and ATM implied vol against the session anchor (their values at the 09:30
# cash open; before it, at the start of the run), with a dead band and a minimum hold before a side changes.
PX_BAND = 0.15        # percent of price beyond the anchor, on the new side, before the column may change (~10 ES points)
IV_BAND = 0.30        # vol points beyond the anchor, on the new side, before the row may change
DWELL_S = 180.0       # seconds the new side must hold beyond the band before the cell changes


def _sgn(x: float | None) -> int:
    return 0 if x is None or x == 0 or (isinstance(x, float) and math.isnan(x)) else (1 if x > 0 else -1)


def _word(d: int) -> str:
    return "BUY" if d > 0 else "SELL" if d < 0 else "NONE"


def _money(x: float) -> str:
    """Dollars, short: $1.2bn, $350M."""
    a = abs(x)
    return ("−" if x < 0 else "") + (f"${a / 1e9:.2f}bn" if a >= 1e9 else f"${a / 1e6:.0f}M")


def cell(gamma: float, vanna: float, price_dir: int, vol_dir: int) -> dict:
    """One cell of the grid: price moving `price_dir` (+1 rising, -1 falling) while implied vol moves `vol_dir`."""
    g = -_sgn(gamma) * price_dir            # dealers hedge gamma against their delta change: -gamma * move
    v = -_sgn(vanna) * vol_dir
    up = price_dir > 0
    if g == 0 or v == 0:
        one = g or v
        label = "One flow only" if one else "No hedge flow"
        impact = (f"Only the {'gamma' if g else 'vanna'} hedge trades: dealers {_word(one).lower()}." if one
                  else "Neither greek makes dealers trade.")
        agree = False
    elif g == v:
        agree = True
        with_price = (g > 0) == up
        if with_price:
            label = "Both push up: squeeze" if up else "Both push down"
            impact = ("Dealers buy into the rally on both greeks: moves extend, shorts get squeezed." if up
                      else "Dealers sell into the drop on both greeks: moves extend, selling accelerates.")
        else:
            label = "Both lean on it: rally capped" if up else "Both lean on it: dip bought"
            impact = ("Dealers sell the rally on both greeks: upside fades, mean reversion." if up
                      else "Dealers buy the dip on both greeks: downside is absorbed, mean reversion.")
    else:
        agree = False
        label = "Flows fight: rally stalls" if up else "Flows fight: choppy drop"
        impact = ("Gamma and vanna hedges offset: the rally loses steam and chops; the larger flow wins." if up
                  else "Gamma and vanna hedges offset: the drop is choppy, not clean; the larger flow wins.")
    return dict(price=price_dir, vol=vol_dir, g=_word(g), v=_word(v), agree=agree, label=label, impact=impact)


def _change(series: list[tuple[datetime, float]], now: datetime, minutes: float) -> tuple[float, float, float] | None:
    """(value now, value about `minutes` ago, minutes actually spanned) from a time-ordered series; the oldest point
    when the series is younger than the window. None with fewer than two points."""
    pts = [(t, v) for t, v in series if v is not None and not math.isnan(v)]
    if len(pts) < 2:
        return None
    t1, v1 = pts[-1]
    cut = [(t, v) for t, v in pts[:-1] if (t1 - t).total_seconds() >= minutes * 60 - 20]
    t0, v0 = cut[-1] if cut else pts[0]
    return v1, v0, (t1 - t0).total_seconds() / 60


def _span(m: float, window: float) -> str:
    """'the last 15 minutes', or for a run younger than the window 'the last 40 seconds (all the data so far; the
    window is 15 minutes)'."""
    n = round(m * 60) if m < 1 else round(m)
    t = f"{n} {'second' if m < 1 else 'minute'}{'' if n == 1 else 's'}"
    return f"the last {t}" + (f" (all the data so far; the window is {window:.0f} minutes)" if m < window - 0.5 else "")


def gamma_vanna(gamma: float, vanna: float, prices: list[tuple[datetime, float]], ivs: list[tuple[datetime, float]],
                iv_expiry: str | None, now: datetime, minutes: float = LOOKBACK_MIN, gammas=None, vannas=None) -> dict:
    """The grid for the dealers' net `gamma` ($ per 1%) and net `vanna` ($ per vol point), with the current cell from
    the change of `prices` (the future) and `ivs` (at-the-money implied vol of `iv_expiry`, percent) over `minutes`.
    `gammas` / `vannas` (time series of the totals) give their change over the same window when passed."""
    cells = [cell(gamma, vanna, p, v) for v in (1, -1) for p in (-1, 1)]   # rows: vol rising, vol falling
    px, iv = _change(prices, now, minutes), _change(ivs, now, minutes)
    out = dict(window=minutes, pxFlat=PX_FLAT, ivFlat=IV_FLAT, ivExpiry=iv_expiry, cells=cells,
               gamma=gamma, vanna=vanna, gammaSide="long" if gamma >= 0 else "short", vannaSide="long" if vanna >= 0 else "short")
    out["regime"] = (f"Dealers are {out['gammaSide']} gamma ({_money(gamma)} per 1% move) and {out['vannaSide']} vanna "
                     f"({_money(vanna)} of delta per vol point), all expiries in the fetch.")
    for name, ser in (("gammaChg", gammas), ("vannaChg", vannas)):
        ch = _change(ser or [], now, minutes)
        out[name] = None if ch is None else ch[0] - ch[1]
    if px is None:
        out.update(cur=None, px=None, iv=None, flows=None, read="Needs two price snapshots to place the market on the grid.")
        return out
    pct = (px[0] / px[1] - 1) * 100 if px[1] else 0.0
    if iv is None:   # no implied-vol direction yet: no cell is picked (one cell or none, never a column)
        out["px"] = dict(now=px[0], then=px[1], chg=px[0] - px[1], pct=pct, minutes=px[2], flat=abs(pct) < PX_FLAT)
        out.update(iv=None, cur=None, flows=dict(gamma=-gamma * pct, vanna=None, net=None, bigger=None))
        out["read"] = (f"Waiting for a second implied-vol reading to pick the cell. Over {_span(px[2], minutes)} price is "
                       f"{'up' if pct >= 0 else 'down'} {abs(pct):.2f}%; dealer gamma hedging of {_money(-gamma * pct)}.")
        return out
    div = iv[0] - iv[1]
    pdir, vdir = (1 if pct >= 0 else -1), (1 if div >= 0 else -1)
    out["px"] = dict(now=px[0], then=px[1], chg=px[0] - px[1], pct=pct, minutes=px[2], flat=abs(pct) < PX_FLAT)
    out["iv"] = dict(now=iv[0], then=iv[1], chg=div, minutes=iv[2], flat=abs(div) < IV_FLAT)
    cur = next(c for c in cells if c["price"] == pdir and c["vol"] == vdir)
    out["cur"] = dict(price=pdir, vol=vdir, weak=out["px"]["flat"] or out["iv"]["flat"])
    # the dollar size of each hedge over the window: which flow is larger decides a "fight" cell
    gf, vf = -gamma * pct, -vanna * div
    out["flows"] = dict(gamma=gf, vanna=vf, net=gf + vf, bigger="gamma" if abs(gf) >= abs(vf) else "vanna")
    lead = (f"Over {_span(min(px[2], iv[2]), minutes)} price is {'up' if pdir > 0 else 'down'} {abs(pct):.2f}% and ATM implied vol "
            f"{'up' if vdir > 0 else 'down'} {abs(div):.2f} points: {cur['label']}. ")
    size = (f"That implies dealer gamma hedging of {_money(gf)} and vanna hedging of {_money(vf)} (net {_money(gf + vf)}, "
            f"{'buying' if gf + vf >= 0 else 'selling'}); the {out['flows']['bigger']} flow is larger.")
    weak = (" The move is under the flat threshold, so the cell is only a lean." if out["cur"]["weak"] else "")
    out["read"] = lead + cur["impact"] + " " + size + weak
    return out


def hours_to_close(now: datetime) -> float:
    """Hours left until the 16:00 New York close (0 after it)."""
    end = now.replace(hour=CLOSE.hour, minute=CLOSE.minute, second=0, microsecond=0)
    return max(0.0, (end - now).total_seconds() / 3600)


def combos(gamma: float, vanna: float, charm: float, spot: float, flip: float | None, iv_today: float | None,
           iv_trend_per_hour: float | None, now: datetime) -> list[dict]:
    """The other greek combinations, each as dict(name, value, small, impact). `charm` in $ of dealer delta per hour,
    `flip` the gamma flip on the index, `iv_today` the at-the-money implied vol of today's expiry (percent) and
    `iv_trend_per_hour` the vol points per hour the ATM vol moved since its anchor (None before 15 minutes)."""
    out: list[dict] = []
    long_g = gamma >= 0
    hrs = hours_to_close(now)
    # gamma x time: charm makes dealers trade with no price change; gamma decides whether moves are damped or amplified
    ch = -charm
    if hrs > 0:
        if ch >= 0:
            impact = ("Time passing makes dealers buy, and long gamma damps moves: supportive drift, pin-like into the close."
                      if long_g else "Time passing makes dealers buy, but short gamma amplifies moves: a bid underneath, still volatile.")
        else:
            impact = ("Time passing makes dealers sell, and long gamma damps moves: slow drift lower, contained."
                      if long_g else "Time passing makes dealers sell into short gamma: risk of afternoon weakness that feeds on itself.")
        out.append(dict(name="Gamma × time (charm)", value=f"{_money(ch)} per hour",
                        small=f"{_money(ch * hrs)} to the close ({hrs:.1f} h), dealers {'buying' if ch >= 0 else 'selling'}",
                        impact=impact))
    # gamma x expected move: size of the hedge over a typical move, and whether the flip is within reach today
    if iv_today and hrs > 0 and spot:
        mv = iv_today * math.sqrt(hrs / (365 * 24))      # percent; calendar time, as the greeks are computed
        hedge = gamma * mv
        reach = flip is not None and abs(spot - flip) / spot * 100 <= mv
        impact = (("Long gamma: dealers would trade against a 1-sd move, " if long_g else "Short gamma: dealers would chase a 1-sd move, ")
                  + f"about {_money(abs(hedge))} each way. "
                  + ("The gamma flip is inside today's expected move: a regime change is in play, watch it."
                     if reach else "The gamma flip is outside today's expected move: the regime should hold."))
        out.append(dict(name="Gamma × expected move", value=f"±{mv:.2f}% ({spot * mv / 100:,.0f} pts)",
                        small=f"1-sd to the close from today's ATM IV {iv_today:.1f}%; flip {('%+.2f%%' % ((flip / spot - 1) * 100)) if flip else 'n/a'} away",
                        impact=impact))
    # passive flow: charm plus vanna at the current vol trend, the dealer flow per hour with the price standing still
    if iv_trend_per_hour is not None:
        vf = -vanna * iv_trend_per_hour
        tot = ch + vf
        impact = (f"With price unchanged, dealers {'buy' if tot >= 0 else 'sell'} about {_money(abs(tot))} per hour "
                  f"(charm {_money(ch)}, vanna {_money(vf)}): a {'tailwind' if tot >= 0 else 'headwind'} for price"
                  + (", amplified by short gamma." if not long_g else ", damped by long gamma."))
        out.append(dict(name="Passive flow (charm + vanna)", value=f"{_money(tot)} per hour",
                        small=f"ATM vol trend {iv_trend_per_hour:+.2f} pts per hour", impact=impact))
    return out


class CellTracker:
    """Picks the grid's current cell the way a gamma flip is read: a side changes only when the market has moved
    through a level by a margin and stayed there, so the cell changes rarely and means something.

    Column (price falling / rising): the future's price against the price at the 09:30 cash open (before the open, at
    the start of the run): "falling" below it. Row (implied vol rising / falling): the ATM implied vol against its
    value at the same moment. A side changes only when the reading has been beyond the anchor on the other side by more
    than its band (PX_BAND, IV_BAND) for DWELL_S seconds. The first pick takes the side the reading is on (or rising /
    falling vol for an exact tie) and is marked weak (a lean) until the reading is beyond the band once; while it is a
    lean, the side follows the reading's sign, still only after the hold. The implied vol anchor
    is kept per source (today's expiry, or an expiry from the all-expiries fetch), so a change of source starts that
    side over instead of comparing two different expiries."""

    def __init__(self, px_band: float = PX_BAND, iv_band: float = IV_BAND, dwell_s: float = DWELL_S):
        self.px_band, self.iv_band, self.dwell_s = px_band, iv_band, dwell_s
        self.day = None
        self.anchor_px = self.anchor_t = None
        self.anchor_label = ""
        self.anchor_iv: dict[str, float] = {}
        self.side = dict(price=None, vol=None)
        self.firm = dict(price=False, vol=False)
        self.pending: dict[str, tuple[int, datetime] | None] = dict(price=None, vol=None)
        self.since: datetime | None = None
        self.flips = 0
        self.iv_src: str | None = None
        self.log: list[tuple[str, str]] = []   # (time, cell label) of each change today
        self.opened = False

    def _reset(self, now: datetime, px: float, label: str) -> None:
        self.anchor_px, self.anchor_t, self.anchor_label = px, now, label
        self.anchor_iv = {}
        self.side, self.firm, self.pending = dict(price=None, vol=None), dict(price=False, vol=False), dict(price=None, vol=None)
        self.since, self.flips, self.log = None, 0, []

    def _step(self, dim: str, gap: float | None, band: float, now: datetime) -> bool:
        """Move one side; True when it changed."""
        if gap is None:
            return False
        raw = 1 if gap > 0 else -1 if gap < 0 else (self.side[dim] or 1)   # a tie keeps the side (or "rising")
        if self.side[dim] is None:
            if gap == 0:   # the anchor itself: no side yet
                return False
            self.side[dim] = raw
            self.firm[dim] = abs(gap) >= band
            return True
        # before the reading has once been beyond the band (a lean) the side follows its sign, still after the hold
        need = band if self.firm[dim] else 1e-12
        if abs(gap) >= band:
            self.firm[dim] = True
        if raw == self.side[dim] or abs(gap) < need:
            self.pending[dim] = None
            return False
        p = self.pending[dim]
        if p is None or p[0] != raw:
            self.pending[dim] = (raw, now)
            return False
        if (now - p[1]).total_seconds() >= self.dwell_s:
            self.side[dim], self.pending[dim] = raw, None
            return True
        return False

    def update(self, now: datetime, px: float, iv: float | None, iv_src: str | None) -> dict:
        if self.day != now.date():
            self.day = now.date()
            at_open = OPEN <= now.time() < time(9, 35)
            self._reset(now, px, f"cash open, {now:%H:%M}" if at_open else f"start of the run, {now:%H:%M}")
            self.opened = now.time() >= OPEN
        if not self.opened and now.time() >= OPEN:   # the cash open becomes the anchor of the day
            self.opened = True
            self._reset(now, px, f"cash open, {now:%H:%M}")
        before = (self.side["price"], self.side["vol"])
        pgap = (px / self.anchor_px - 1) * 100 if self.anchor_px else None
        changed = self._step("price", pgap, self.px_band, now)
        igap = None
        if iv is not None and iv == iv and iv_src:
            if iv_src != self.iv_src:   # another expiry: its own anchor (its first reading); the row keeps its side
                self.iv_src = iv_src     # until the new source has moved beyond the band for the dwell time
                self.firm["vol"], self.pending["vol"] = False, None
            self.anchor_iv.setdefault(iv_src, iv)
            igap = iv - self.anchor_iv[iv_src]
            changed = self._step("vol", igap, self.iv_band, now) or changed
        after = (self.side["price"], self.side["vol"])
        if None not in after and after != before:
            if None not in before:
                self.flips += 1
            self.since = now
            self.log.append((now.strftime("%H:%M"), f"{'rising' if after[0] > 0 else 'falling'} price, "
                                                   f"{'rising' if after[1] > 0 else 'falling'} vol"))
            self.log = self.log[-12:]
        pend = {d: (None if self.pending[d] is None else dict(side=self.pending[d][0],
                    secs=round((now - self.pending[d][1]).total_seconds()))) for d in ("price", "vol")}
        return dict(price=self.side["price"], vol=self.side["vol"], firm=dict(self.firm), pxGap=pgap, ivGap=igap,
                    anchorPx=self.anchor_px, anchorIv=self.anchor_iv.get(self.iv_src) if self.iv_src else None,
                    anchorLabel=self.anchor_label, ivSrc=self.iv_src, pxBand=self.px_band, ivBand=self.iv_band,
                    dwell=self.dwell_s, since=self.since.strftime("%H:%M:%S") if self.since else None,
                    held=round((now - self.since).total_seconds() / 60, 1) if self.since else None,
                    flips=self.flips, pending=pend, log=list(self.log))


def describe(st: dict, gamma: float, vanna: float, cell_: dict, levels: dict, fut: str = "ES") -> str:
    """The plain read of the current cell: where price and implied vol stand against the anchor and why the cell is
    what it is, then its impact on price action."""
    p, v = st["pxGap"], st["ivGap"]
    side = lambda d, w: ("above" if d > 0 else "below")   # noqa: E731
    txt = (f"{fut} is {abs(p):.2f}% {side(p, 0)} its anchor ({st['anchorPx']:,.2f} at the {st['anchorLabel']})"
           + (f" and ATM implied vol {abs(v):.2f} points {side(v, 0)} its anchor ({st['anchorIv']:.2f}%)" if v is not None else "")
           + f": {cell_['label']}. {cell_['impact']}")
    if not (st["firm"]["price"] and st["firm"]["vol"]):
        txt += (f" Lean only: the market has not yet moved {st['pxBand']}% (price) and {st['ivBand']} vol points "
                f"beyond the anchor.")
    for d, name in (("price", "column"), ("vol", "row")):
        q = st["pending"][d]
        if q:
            txt += (f" The {name} would change if the {'price' if d == 'price' else 'implied vol'} stays on the other "
                    f"side another {max(0, st['dwell'] - q['secs']):.0f} seconds.")
    return txt
