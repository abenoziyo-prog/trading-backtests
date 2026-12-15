"""Systematic intraday ES models built from VWAP, moving averages, VWAP standard-deviation bands and the dealer greeks,
on 1-minute and 5-minute bars, with a parameter sweep that ranks every setting by realised profit after costs.

    from quant.live import algo_models as am
    bars = am.load_bars("2026-12-14", archive=Path("data/yahoo"))          # 1-minute ES bars with volume
    g = am.load_greeks("2026-12-14", root=Path("data/schwab/gex_cloud/rec"))   # optional
    res, trades = am.sweep(bars, "2026-12-14", greeks=g)                    # one row per model, one per trade

Model families (each runs short-only or long-and-short, on 1-minute or 5-minute bars, EMA or WMA, with an optional
greek filter):
  stack_vwap      all MAs stacked bearish (fast < mid < slow) and close below VWAP -> short; exit on the chosen
                  signal (full bullish stack, fast back over mid, close back over VWAP or over the slow MA).
  regime_cross    all MAs below VWAP and close below VWAP; short each (or only the first) bearish cross of the fast
                  MA under the mid MA; take profit at the VWAP - k SD band, exit early if the close goes back over
                  VWAP or the full stack turns bullish.
  pullback        bearish regime (stack bearish, close under VWAP); short when a bar rallies into the fast or mid MA
                  (or VWAP - 1 SD) and closes back under it; take profit at a band.
  band_break      close crosses under VWAP - k SD; take profit at a lower band, exit if the close regains VWAP.
  orb_vwap        close breaks the opening range low (first 15 or 30 minutes) while under VWAP; stop at the range
                  high or middle; take profit at a band or hold to the close.
  Long-and-short runs mirror every rule (above for below, + for - bands).

Greek filters: none, gamma_neg (net dealer gamma below zero), cell_amplify (the gamma x vanna grid says both hedges
push with the move). The recorder starts when the live map starts, so a filter blocks every bar without greeks.

Fills, all causal (signals are read at a bar's close, nothing reads a later bar):
  - entries and signal exits fill at the NEXT bar's open, plus slippage against us;
  - a stop fills at its price (or the open if the bar opens through it), plus slippage; a take-profit is a resting
    limit at the band value known at the previous bar's close, filled at that price (or a better open), no slippage;
  - a bar that touches both stop and target counts as a stop (the worse case);
  - no new entry in the last ENTRY_CUTOFF minutes; anything open is closed at the last bar's close (plus slippage).
Costs default: 1 tick (0.25 pt) slippage per market fill and $2.50 commission per side per contract, ES $50 a point.
"""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

NY = "America/New_York"
POINT = 50.0               # ES $ per point
TICK = 0.25
ENTRY_CUTOFF = 15          # minutes before 16:00 with no new entries

MA_SETS = ((9, 21, 50), (5, 13, 34), (8, 21, 55), (3, 8, 21), (5, 10, 20), (9, 20, 200), (13, 34, 89))


@dataclass
class Costs:
    slip_pts: float = TICK          # per market fill
    commission: float = 2.50        # $ per side per contract
    contracts: int = 1

    @property
    def label(self) -> str:
        n = self.contracts
        return (f"slippage {self.slip_pts:g} pt per fill; commission ${self.commission:.2f} per side per contract; "
                f"ES ${POINT:.0f} per point; {n} contract{'s' if n != 1 else ''}")


@dataclass
class Model:
    family: str
    tf: int = 1                     # bar minutes: 1 or 5
    ma: str = "ema"                 # ema or wma
    lens: tuple = (9, 21, 50)
    side: str = "short"             # short or both
    exit: str = "bull_stack"        # bull_stack, fast_mid, vwap, slow, none
    tp_sd: float | None = None      # take profit at VWAP -/+ k SD
    stop: str = "none"              # none, pts:<n>, vwap, or_high, or_mid
    reentry: bool = True            # stack_vwap: re-enter while the condition holds; regime_cross: every cross
    level: str = "fast"             # pullback: fast, mid, sd1
    k: float = 1.0                  # band_break: entry band; orb_vwap: opening range minutes
    greek: str = "none"             # none, gamma_neg, cell_amplify
    extra: dict = field(default_factory=dict)

    def params(self) -> str:
        p = [f"tf={self.tf}m", f"ma={self.ma}{'/'.join(map(str, self.lens))}", f"side={self.side}"]
        if self.family in ("stack_vwap", "regime_cross", "band_break", "pullback"):
            p.append(f"exit={self.exit}")
        if self.tp_sd is not None:
            p.append(f"tp={self.tp_sd:g}sd")
        p.append(f"stop={self.stop}")
        if self.family in ("stack_vwap", "regime_cross"):
            p.append(f"{'reentry' if self.family == 'stack_vwap' else 'every_cross'}={self.reentry}")
        if self.family == "pullback":
            p.append(f"level={self.level}")
        if self.family == "band_break":
            p.append(f"entry_band={self.k:g}sd")
        if self.family == "orb_vwap":
            p.append(f"range={self.k:g}min")
        p.append(f"greek={self.greek}")
        return " ".join(p)


# ---------------------------------------------------------------- data

def load_bars(day: str, archive: Path, future: str = "ES") -> pd.DataFrame:
    """1-minute bars of the future from the archive file <archive>/<future>_1min.parquet (index = bar START, New York),
    re-indexed by bar END (New York), all hours kept (the MAs warm up on the prior session; VWAP resets at 09:30).
    Columns open, high, low, close, volume. Only bars up to the day's 16:00 are kept."""
    f = Path(archive) / f"{future}_1min.parquet"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: run scripts/fetch_es_volume.py --day {day} first")
    b = pd.read_parquet(f)
    idx = b.index if b.index.tz is not None else b.index.tz_localize(NY)
    b.index = idx.tz_convert(NY) + pd.Timedelta(minutes=1)
    b.index.name = "t_ny"
    b = b[["open", "high", "low", "close", "volume"]].astype(float)
    end = pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=16)
    return b[(b.index <= end) & (b.index > end - pd.Timedelta(days=4))].sort_index()


def load_greeks(day: str, root: Path, symbol: str = "SPX") -> pd.DataFrame:
    """Per-minute dealer greeks from the recorder (quant.live.greek_price.frame), indexed by minute END (New York):
    gamma, vanna, cell_kind. Empty when nothing was recorded."""
    from quant.live import greek_price as gp
    f = gp.frame(symbol, day, root=Path(root), archive=Path("/nonexistent"))
    if f.empty:
        return pd.DataFrame()
    keep = [c for c in ("gamma", "vanna", "cell_kind") if c in f]
    g = f.set_index("t_ny")[keep]
    has = g["gamma"].notna() if "gamma" in g else pd.Series(False, index=g.index)
    return g[has]


# ---------------------------------------------------------------- indicators

def ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False).mean()


def wma(x: pd.Series, n: int) -> pd.Series:
    w = np.arange(1, n + 1, dtype=float)
    return x.rolling(n).apply(lambda v: float(np.dot(v, w) / w.sum()), raw=True)


def resample(bars: pd.DataFrame, tf: int) -> pd.DataFrame:
    """tf-minute bars from 1-minute bars (both indexed by bar END); buckets aligned to the clock (09:30 is a boundary)."""
    if tf == 1:
        return bars
    start = bars.index - pd.Timedelta(minutes=1)
    key = start.floor(f"{tf}min") + pd.Timedelta(minutes=tf)
    g = bars.groupby(key)
    out = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(), "close": g.close.last(),
                        "volume": g.volume.sum()})
    out.index.name = "t_ny"
    return out


def session_vwap(b: pd.DataFrame, day: str) -> tuple[pd.Series, pd.Series]:
    """VWAP from 09:30 of `day` and its volume-weighted standard deviation, on the bars given (typical price)."""
    t0 = pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=9, minutes=30)
    m = b.index > t0
    x = b[m]
    tp = (x.high + x.low + x.close) / 3
    v = x.volume.cumsum()
    v = v.where(v > 0)
    vw = (tp * x.volume).cumsum() / v
    var = (tp * tp * x.volume).cumsum() / v - vw * vw
    sd = np.sqrt(var.clip(lower=0))
    return vw.reindex(b.index), sd.reindex(b.index)


def indicators(bars1: pd.DataFrame, day: str, tf: int, ma: str, lens: tuple, greeks: pd.DataFrame | None) -> pd.DataFrame:
    """The bars of the day's cash session (09:30-16:00) at `tf` minutes with VWAP, sd, the three MAs (warmed up on all
    earlier bars), ATR(14) and the greeks as known at each bar's end."""
    b = resample(bars1, tf).copy()
    f = ema if ma == "ema" else wma
    for name, n in zip(("fast", "mid", "slow"), lens):
        b[name] = f(b.close, n)
    b["vwap"], b["sd"] = session_vwap(b, day)
    t0 = pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=9, minutes=30)
    b = b[(b.index > t0) & (b.index <= t0 + pd.Timedelta(hours=6, minutes=30))].copy()
    if greeks is not None and len(greeks):
        g = greeks.sort_index()
        g = g.reindex(g.index.union(b.index)).ffill(limit=5).reindex(b.index)   # last value known at the bar's end
        for c in g:
            b[c] = g[c]
    return b


# ---------------------------------------------------------------- signals

def _cross_below(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a < b) & (a.shift(1) >= b.shift(1))


def signals(b: pd.DataFrame, m: Model, d: int) -> dict:
    """Entry / exit booleans (read at the bar's close) and take-profit / stop levels for direction d (-1 short, +1
    long). Rules are written for the short side; the long side flips every comparison."""
    s = -d                                    # +1 for short: "below" means x*s < y*s ... flip via multiplying by s
    c, fa, mi, sl, vw, sd = (b[k] * s for k in ("close", "fast", "mid", "slow", "vwap", "sd"))
    hi = (b.high if d < 0 else b.low) * s       # the bar's extreme AGAINST the trade, in short-space
    bear_stack = (fa < mi) & (mi < sl)
    bull_stack = (fa > mi) & (mi > sl)
    below_vwap = c < vw
    entry = pd.Series(False, index=b.index)
    tp = pd.Series(np.nan, index=b.index)
    if m.family == "stack_vwap":
        cond = bear_stack & below_vwap
        entry = cond if m.reentry else cond & ~cond.shift(1, fill_value=False)
    elif m.family == "regime_cross":
        regime = (fa < vw) & (mi < vw) & (sl < vw) & below_vwap
        x = _cross_below(fa, mi) & regime
        if not m.reentry:                     # only the first cross of each regime stretch
            stretch = (regime != regime.shift(1)).cumsum()
            x = x & (x.astype(int).groupby(stretch).cumsum() == 1)
        entry = x
    elif m.family == "pullback":
        lvl = {"fast": fa, "mid": mi, "sd1": (b.vwap + d * b.sd) * s}[m.level]      # sd1, short: VWAP - 1 SD
        entry = bear_stack & below_vwap & (hi >= lvl) & (c < lvl)
    elif m.family == "band_break":
        band = (b.vwap + d * m.k * b.sd) * s
        entry = _cross_below(c, band)
    elif m.family == "orb_vwap":
        n = int(m.k)
        t0 = b.index[0] - pd.Timedelta(minutes=m.tf)
        rng = b[b.index <= t0 + pd.Timedelta(minutes=n)]
        if len(rng):
            r_lo, r_hi = rng.low.min(), rng.high.max()
            brk = (r_lo if d < 0 else r_hi) * s
            after = b.index > t0 + pd.Timedelta(minutes=n)
            entry = after & _cross_below(c, pd.Series(brk, index=b.index)) & below_vwap
            m.extra = {"or_lo": r_lo, "or_hi": r_hi}
    if m.tp_sd is not None:
        tp = b.vwap + d * m.tp_sd * b.sd           # short: vwap - k sd
    # exits (signal at close, fill next open)
    ex = {"bull_stack": bull_stack, "fast_mid": fa > mi, "vwap": c > vw, "slow": c > sl,
          "none": pd.Series(False, index=b.index)}[m.exit]
    if m.family in ("regime_cross", "band_break"):
        ex = ex | (c > vw)                       # back over VWAP ends the short thesis
    # greek filter on entries
    if m.greek != "none":
        if m.greek == "gamma_neg":
            ok = b["gamma"] < 0 if "gamma" in b else pd.Series(False, index=b.index)
        elif m.greek == "cell_amplify":
            ok = (b["cell_kind"] == "amplify") if "cell_kind" in b else pd.Series(False, index=b.index)
        else:
            raise ValueError(m.greek)
        entry = entry & ok.fillna(False).astype(bool)
    return {"entry": entry.fillna(False).to_numpy(bool), "exit": ex.fillna(False).to_numpy(bool),
            "tp": tp.to_numpy(float)}


def stop_level(m: Model, b: pd.DataFrame, i: int, entry: float, d: int) -> float:
    """Stop price for a trade entered at bar i's open in direction d (nan = no stop)."""
    if m.stop == "none":
        return np.nan
    if m.stop.startswith("pts:"):
        return entry - d * float(m.stop[4:])
    if m.stop == "vwap":                               # VWAP at the signal bar's close, plus a tick
        return b.vwap.iloc[max(i - 1, 0)] - d * TICK
    if m.stop in ("or_high", "or_mid"):
        lo, hi = m.extra.get("or_lo", np.nan), m.extra.get("or_hi", np.nan)
        far = hi if d < 0 else lo
        return far if m.stop == "or_high" else (lo + hi) / 2
    raise ValueError(m.stop)


# ---------------------------------------------------------------- engine

def run(b: pd.DataFrame, m: Model, costs: Costs = Costs()) -> list[dict]:
    """Trades of one model on one session's bars (see the module text for the fill rules)."""
    dirs = (-1,) if m.side == "short" else (-1, 1)
    sig = {d: signals(b, m, d) for d in dirs}
    o, h, lo, cl = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    t = b.index
    n = len(b)
    cutoff = t[-1] - pd.Timedelta(minutes=ENTRY_CUTOFF)
    trades: list[dict] = []
    pos, entry_px, entry_t, stop, tp_prev = 0, np.nan, None, np.nan, np.nan
    pend_entry, pend_exit = 0, False

    def close_trade(i, px, why, slip=True):
        nonlocal pos
        px_eff = px - pos * (costs.slip_pts if slip else 0.0)     # a short buys back higher, a long sells lower
        pts = pos * (px_eff - entry_px)
        trades.append(dict(side="short" if pos < 0 else "long", entry_t=entry_t, entry=entry_px, exit_t=t[i],
                           exit=px_eff, why=why, pts=pts, usd=(pts * POINT - 2 * costs.commission) * costs.contracts))
        pos = 0

    for i in range(n):
        if pend_exit and pos:
            close_trade(i, o[i], "signal")
        pend_exit = False
        if pend_entry and not pos:
            pos = pend_entry
            entry_px = o[i] + pos * costs.slip_pts                   # a short sells lower, a long buys higher
            entry_t = t[i]
            stop = stop_level(m, b, i, entry_px, pos)
            tp_prev = sig[pos]["tp"][i - 1] if i > 0 else np.nan
        pend_entry = 0
        if pos:
            d = pos
            hit_stop = np.isfinite(stop) and ((d < 0 and h[i] >= stop) or (d > 0 and lo[i] <= stop))
            hit_tp = np.isfinite(tp_prev) and ((d < 0 and lo[i] <= tp_prev) or (d > 0 and h[i] >= tp_prev))
            if hit_stop:
                px = max(stop, o[i]) if d < 0 else min(stop, o[i])
                close_trade(i, px, "stop")
            elif hit_tp:
                px = min(tp_prev, o[i]) if d < 0 else max(tp_prev, o[i])
                close_trade(i, px, "target", slip=False)
        last = i == n - 1
        if pos:
            if last:
                close_trade(i, cl[i], "close")
                continue
            if sig[pos]["exit"][i]:
                pend_exit = True
            tp_prev = sig[pos]["tp"][i]
        if last or t[i] >= cutoff:
            continue
        for d in dirs:
            if sig[d]["entry"][i] and d != pos:             # flat, or a reversal (exit and enter at the next open)
                if pos:
                    pend_exit = True
                pend_entry = d
                break
    return trades


def describe(m: Model) -> str:
    """The model's rules in plain words (for the spreadsheet)."""
    ma = m.ma.upper()
    f, mi, sl = m.lens
    stack = f"{ma} {f} < {mi} < {sl}"
    side = "Short only" if m.side == "short" else "Short and long (long = mirror image)"
    exits = {"bull_stack": f"{ma} {f} > {mi} > {sl} (full bullish stack)", "fast_mid": f"{ma} {f} closes back above {ma} {mi}",
             "vwap": "a close back above VWAP", "slow": f"a close above {ma} {sl}", "none": ""}
    tp = f"take profit at VWAP - {m.tp_sd:g} SD" if m.tp_sd is not None else ""
    stop = {"none": "no stop", "vwap": "stop just above VWAP", "or_high": "stop at the opening-range high",
            "or_mid": "stop at the opening-range middle"}.get(m.stop, f"stop {m.stop[4:]} pts" if m.stop.startswith("pts:") else m.stop)
    if m.family == "stack_vwap":
        entry = f"Short when {stack} and close below VWAP" + ("" if m.reentry else " (only when it first turns true)")
        out = [entry, f"exit on {exits[m.exit]}"]
    elif m.family == "regime_cross":
        entry = (f"When {ma} {f}/{mi}/{sl} and price are all below VWAP, short {'every' if m.reentry else 'the first'} "
                 f"{ma} {f} cross under {ma} {mi}")
        out = [entry, f"exit on {exits[m.exit]} or a close above VWAP"]
    elif m.family == "pullback":
        lvl = {"fast": f"{ma} {f}", "mid": f"{ma} {mi}", "sd1": "VWAP - 1 SD"}[m.level]
        out = [f"When {stack} and price is below VWAP, short a bar that rallies into {lvl} and closes back under it"]
        if m.exit != "none":
            out.append(f"exit on {exits[m.exit]}")
    elif m.family == "band_break":
        out = [f"Short a close under VWAP - {m.k:g} SD", "exit on a close back above VWAP"]
    elif m.family == "orb_vwap":
        out = [f"Short a close under the first {m.k:g}-minute range low while below VWAP"]
    else:
        out = [m.family]
    out += [x for x in (tp, stop) if x]
    if m.greek == "gamma_neg":
        out.append("only when net dealer gamma is negative")
    elif m.greek == "cell_amplify":
        out.append("only when the gamma x vanna grid says amplify")
    out.append(f"{m.tf}-min bars; {side}; flat by 16:00")
    return "; ".join(out)


def summarize(trades: list[dict]) -> dict:
    if not trades:
        return dict(trades=0, wins=0, win_rate=np.nan, net_pts=0.0, net_usd=0.0, gross_usd=0.0, avg_usd=np.nan,
                     best_usd=np.nan, worst_usd=np.nan, max_dd_usd=0.0, profit_factor=np.nan, first_entry="", last_exit="")
    u = np.array([x["usd"] for x in trades])
    eq = np.cumsum(u)
    dd = float((eq - np.maximum.accumulate(np.r_[0.0, eq])[1:]).min())
    wins = int((u > 0).sum())
    gain, loss = u[u > 0].sum(), -u[u < 0].sum()
    return dict(trades=len(u), wins=wins, win_rate=round(wins / len(u), 3), net_pts=round(sum(x["pts"] for x in trades), 2),
                net_usd=round(float(u.sum()), 2), gross_usd=round(sum(x["pts"] for x in trades) * POINT, 2),
                avg_usd=round(float(u.mean()), 2), best_usd=round(float(u.max()), 2), worst_usd=round(float(u.min()), 2),
                max_dd_usd=round(min(dd, 0.0), 2), profit_factor=round(gain / loss, 2) if loss > 0 else np.inf,
                first_entry=f"{trades[0]['entry_t']:%H:%M}", last_exit=f"{trades[-1]['exit_t']:%H:%M}")


# ---------------------------------------------------------------- sweep

def grid(greek_filters=("none", "gamma_neg", "cell_amplify")) -> list[Model]:
    """Every model setting of the sweep."""
    out: list[Model] = []
    base = itertools.product((1, 5), ("ema", "wma"), MA_SETS, ("short", "both"), greek_filters)
    for tf, ma, lens, side, gk in base:
        kw = dict(tf=tf, ma=ma, lens=lens, side=side, greek=gk)
        for ex, stop, re in itertools.product(("bull_stack", "fast_mid", "vwap", "slow"), ("none", "pts:6", "pts:10", "pts:15"), (True, False)):
            out.append(Model("stack_vwap", exit=ex, stop=stop, reentry=re, **kw))
        for tp, stop, re, ex in itertools.product((None, 1.5, 2.0, 2.5, 3.0), ("none", "vwap", "pts:10"), (True, False), ("bull_stack", "fast_mid")):
            out.append(Model("regime_cross", exit=ex, tp_sd=tp, stop=stop, reentry=re, **kw))
        for lvl, tp, stop in itertools.product(("fast", "mid", "sd1"), (None, 2.0, 3.0), ("pts:6", "pts:10", "vwap")):
            out.append(Model("pullback", level=lvl, exit="fast_mid" if tp is None else "none", tp_sd=tp, stop=stop, **kw))
        if lens == MA_SETS[0]:              # these two do not use the MAs: run them once per timeframe / side / filter
            for k, tp, stop in itertools.product((1.0, 1.5, 2.0), (2.0, 2.5, 3.0, None), ("none", "pts:10")):
                out.append(Model("band_break", k=k, exit="vwap", tp_sd=tp, stop=stop, **kw))
            for k, tp, stop in itertools.product((15, 30), (2.0, 3.0, None), ("or_high", "or_mid", "pts:10")):
                if k % tf == 0:
                    out.append(Model("orb_vwap", k=k, exit="none", tp_sd=tp, stop=stop, **kw))
    return out


def benchmarks(bars1: pd.DataFrame, day: str, costs: Costs = Costs()) -> list[dict]:
    """Reference rows: short the 09:30 open and cover at 16:00, and the perfect-hindsight drop (highest high before the
    lowest low), so the models can be read as a share of what the day offered."""
    t0 = pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=9, minutes=30)
    b = bars1[(bars1.index > t0) & (bars1.index <= t0 + pd.Timedelta(hours=6, minutes=30))]
    if b.empty:
        return []
    o, c = b.open.iloc[0], b.close.iloc[-1]
    i_lo = b.low.idxmin()
    pre = b[b.index <= i_lo]
    hi = pre.high.max()
    lo = b.low.min()
    rt = 2 * costs.commission + 2 * costs.slip_pts * POINT
    n = costs.contracts
    return [dict(model_id="BENCH-open-close", family="benchmark", params="short 09:30 open, cover 16:00 close",
                 trades=1, net_pts=round(o - c, 2), net_usd=round(((o - c) * POINT - rt) * n, 2)),
            dict(model_id="BENCH-hindsight", family="benchmark",
                 params=f"hindsight: short the high before the low ({pre.high.idxmax():%H:%M}), cover the low ({i_lo:%H:%M}); not tradable",
                 trades=1, net_pts=round(hi - lo, 2), net_usd=round((hi - lo) * POINT * n, 2))]


def sweep(bars1: pd.DataFrame, day: str, greeks: pd.DataFrame | None = None, models: list[Model] | None = None,
          costs: Costs = Costs()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every model on `day`. Returns (results: one row per model, ranked by net $; trades: one row per trade)."""
    has_g = greeks is not None and len(greeks)
    models = models if models is not None else grid(("none", "gamma_neg", "cell_amplify") if has_g else ("none",))
    cache: dict = {}
    rows, all_trades = [], []
    for j, m in enumerate(models):
        key = (m.tf, m.ma, m.lens)
        if key not in cache:
            cache[key] = indicators(bars1, day, m.tf, m.ma, m.lens, greeks if has_g else None)
        b = cache[key]
        tr = run(b, m, costs)
        mid = f"M{j + 1:05d}"
        rows.append(dict(model_id=mid, family=m.family, timeframe=f"{m.tf}m", ma_type=m.ma, ma_lengths="/".join(map(str, m.lens)),
                         side=m.side, exit_rule=m.exit, take_profit=f"{m.tp_sd:g}sd" if m.tp_sd is not None else "",
                         stop=m.stop, reentry=m.reentry if m.family in ("stack_vwap", "regime_cross") else "",
                         level=m.level if m.family == "pullback" else "",
                         entry_band=f"{m.k:g}sd" if m.family == "band_break" else (f"{m.k:g}min" if m.family == "orb_vwap" else ""),
                         greek_filter=m.greek, params=m.params(), description=describe(m), **summarize(tr)))
        for x in tr:
            all_trades.append(dict(model_id=mid, **x))
    res = pd.DataFrame(rows)
    res = res.sort_values(["net_usd", "max_dd_usd"], ascending=[False, False], kind="stable").reset_index(drop=True)
    res.insert(0, "rank", np.arange(1, len(res) + 1))
    res["day"] = day
    res["sample"] = "IN-SAMPLE, 1 day: descriptive only, not a validated edge"
    res["costs"] = costs.label
    trades = pd.DataFrame(all_trades)
    if len(trades):
        for c in ("entry_t", "exit_t"):
            trades[c] = pd.to_datetime(trades[c]).dt.strftime("%Y-%m-%d %H:%M")
    return res, trades


def robustness(res: pd.DataFrame) -> pd.DataFrame:
    """Per family and timeframe: how many settings, the share profitable after costs, median and best net $. A family
    whose median setting loses is not a model: its best row is luck of the parameters."""
    r = res[res.family != "benchmark"]
    g = r.groupby(["family", "timeframe"])
    out = pd.DataFrame({"settings": g.size(), "profitable_share": g.net_usd.apply(lambda x: round((x > 0).mean(), 3)),
                        "median_net_usd": g.net_usd.median().round(2), "best_net_usd": g.net_usd.max().round(2),
                        "worst_net_usd": g.net_usd.min().round(2), "median_trades": g.trades.median()})
    return out.reset_index().sort_values("median_net_usd", ascending=False, ignore_index=True)


def synthetic_day(day: str = "2026-12-14", seed: int = 7) -> pd.DataFrame:
    """SYNTHETIC 1-minute ES bars (prior day 18:00 to `day` 16:00) with a drift down after 11:00, for tests and --demo."""
    rng = np.random.default_rng(seed)
    t = pd.date_range(pd.Timestamp(day, tz=NY) - pd.Timedelta(hours=6), pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=16),
                      freq="1min", inclusive="right")
    hm = t.hour * 60 + t.minute
    drift = np.where((t.day == pd.Timestamp(day).day) & (hm > 11 * 60) & (hm < 13 * 60), -0.12, 0.0)
    r = drift + rng.normal(0, 0.5, len(t))
    c = 7180 + np.cumsum(r)
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + rng.uniform(0, 0.75, len(t))
    lo = np.minimum(o, c) - rng.uniform(0, 0.75, len(t))
    v = rng.integers(200, 2000, len(t)).astype(float) * np.where((hm >= 9 * 60 + 30) & (hm < 16 * 60), 5, 1)
    b = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": v}, index=t)
    b.index.name = "t_ny"
    return b
