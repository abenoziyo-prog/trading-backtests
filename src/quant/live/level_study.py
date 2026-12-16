"""Level, time-of-day and context study for the ES algo models (scripts/level_study.py).

Four parts, all on the cash session (09:30-16:00 New York) and all past-data-only at each bar's close:
  events()        every test of a level (quant.live.levels, plus VWAP): did price break it or hold, and where was it
                  15 / 30 / 60 minutes later, in points THROUGH the level (> 0 = it kept going)
  tod_profile()   each 30-minute block: net move and high-low range per day
  trade_context() each trade of the base settings with its context at the signal bar: side of the 0DTE flip, room to
                  the nearest level ahead, distance past VWAP in SDs, time block, gamma sign
  rule_sets()     the new entry filters, exits and sizing written on the base settings, one axis at a time
  score()         each rule against its own base setting: share improved, share improved on every day, median change

The rules are tokens of algo_models.Model fields: entry filters in `greek` (see algo_models.greek_ok: "<level>:with",
"room:<pts>", "tod:HHMM-HHMM", "ext:<sd>"), exits in `dexit` ("lvtp:<pts>", "lvstop:<pts>") and sizing in `lsize`.
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from quant.live import algo_models as am
from quant.live import levels as lv

NY = am.NY
TOUCH_GAP = 15        # minutes before the same level can be tested again
APPROACH_MIN = 2.0    # pts: the 5 closes before the test must average at least this far from the level
BREAK_PTS = 3.0       # a close this far through the level (within 15 min) = break
HOLD_PTS = 6.0        # a close this far back from the level, before any break = hold

# Base settings: the 30 best base settings of the 12-14 / 12-15 comparison (reports/algo/compare_2026-12-14_2026-12-15,
# PER BASE SETTING), which include the four the tracker follows (B02272, B04021, B04022, B03202)
BASES = ("B02272", "B01558", "B02153", "B01557", "B01439", "B01438", "B01550", "B03308", "B01549", "B02283",
         "B02620", "B03307", "B04489", "B02271", "B02033", "B02035", "B02739", "B04022", "B04406", "B01269",
         "B01347", "B01559", "B02034", "B02402", "B04021", "B01025", "B01270", "B02775", "B01788", "B04023", "B03202")

ENTRY_RULES = (
    "flip:with", "flip:against", "vflip_all:with", "cwall:with", "pwall:with", "pwall:against",
    "onl:with", "asia_l:with", "lon_l:with", "orl:with", "orh:with",
    "room:5", "room:10", "room:15", "room:20", "room:30",
    "tod:0930-1100", "tod:0930-1130", "tod:0945-1200", "tod:0930-1400", "tod:1000-1530", "tod:1130-1600",
    "ext:1", "ext:2", "ext:3",
    "flip:with&room:10", "flip:with&room:20", "gamma:neg&flip:with", "flip:with&orl:with",
)
EXIT_RULES = ("lvtp:2", "lvtp:5", "lvtp:10", "lvtp:20", "lvstop:1", "lvstop:3", "lvstop:6", "lvtp:10&lvstop:3",
              "lvtp:20&lvstop:3")
SIZE_RULES = ("tod:0000-2400",   # control: 2 contracts on EVERY trade (a rule must beat this per extra contract)
              "flip:with", "orl:with", "onl:with", "pwall:with", "room:20", "room:30", "tod:0930-1130",
              "tod:1130-1600", "flip:with&room:20", "flip:with&orl:with", "gamma:neg&flip:with", "ext:1")


def rth(bars1: pd.DataFrame, day: str) -> pd.DataFrame:
    t0 = pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=9, minutes=30)
    return bars1[(bars1.index > t0) & (bars1.index <= t0 + pd.Timedelta(hours=6, minutes=30))]


def events(bars1: pd.DataFrame, day: str, levels: pd.DataFrame) -> pd.DataFrame:
    """One row per test of a level: the bar's range reaches it (or a close crosses it) after the 5 prior closes
    averaged at least APPROACH_MIN pts away; the same level again only after TOUCH_GAP minutes."""
    b = rth(bars1, day).copy()
    vw, _ = am.session_vwap(bars1, day)
    lvls = levels.reindex(b.index).copy()
    lvls["vwap"] = vw.reindex(b.index)
    c, h, lo = (b[k].to_numpy(float) for k in ("close", "high", "low"))
    flip = lvls["flip"].to_numpy(float) if "flip" in lvls else np.full(len(b), np.nan)
    n, rows = len(b), []
    for name in [x for x in lvls.columns if x not in ("flip_all",)]:
        L = lvls[name].to_numpy(float)
        last = -10 ** 6
        for i in range(5, n):
            if not np.isfinite(L[i]) or i - last < TOUCH_GAP:
                continue
            crossed = np.isfinite(L[i - 1]) and (c[i - 1] - L[i]) * (c[i] - L[i]) < 0
            if not (lo[i] <= L[i] <= h[i] or crossed):
                continue
            pre = float(np.mean(c[i - 5:i]))
            if abs(pre - L[i]) < APPROACH_MIN:
                continue
            last = i
            side = 1 if pre > L[i] else -1                  # +1: price came down into the level
            outcome = "undecided"
            for k in range(i, min(n, i + 16)):
                if (c[k] - L[i]) * side <= -BREAK_PTS:
                    outcome = "break"
                    break
                if (c[k] - L[i]) * side >= HOLD_PTS:
                    outcome = "hold"
                    break
            fwd = {f"through_{m}m": round(-side * (c[min(n - 1, i + m)] - L[i]), 2) for m in (15, 30, 60)}
            rows.append(dict(day=day, time=b.index[i].strftime("%H:%M"), level=name, level_name=lv.NAMES.get(name, "VWAP"),
                             price=round(float(L[i]), 2), approach="from above" if side > 0 else "from below",
                             outcome=outcome, **fwd,
                             vs_flip=("below" if c[i] < flip[i] else "above") if np.isfinite(flip[i]) else "n/a"))
    return pd.DataFrame(rows)


def event_summary(ev: pd.DataFrame) -> pd.DataFrame:
    """Per level and approach: tests, breaks, holds, mean points through the level after 15 / 30 / 60 min."""
    if ev.empty:
        return ev
    g = ev.groupby(["level", "approach"])
    out = g.agg(tests=("outcome", "size"), breaks=("outcome", lambda x: int((x == "break").sum())),
                holds=("outcome", lambda x: int((x == "hold").sum())),
                mean_through_15m=("through_15m", "mean"), mean_through_30m=("through_30m", "mean"),
                mean_through_60m=("through_60m", "mean")).round(2).reset_index()
    out["level_name"] = out.level.map(lambda k: lv.NAMES.get(k, "VWAP"))
    return out.sort_values(["level", "approach"], ignore_index=True)


def tod_profile(bars1: pd.DataFrame, day: str) -> pd.DataFrame:
    b = rth(bars1, day)
    t0 = pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=9, minutes=30)
    k = ((b.index - t0 - pd.Timedelta(minutes=1)).total_seconds() // 1800).astype(int)
    rows = []
    for j, g in b.groupby(k):
        rows.append(dict(day=day, block=f"{t0 + pd.Timedelta(minutes=30 * j):%H:%M}", move_pts=round(g.close.iloc[-1] - g.open.iloc[0], 2),
                         range_pts=round(g.high.max() - g.low.min(), 2)))
    return pd.DataFrame(rows)


def trade_context(bars1: pd.DataFrame, day: str, greeks: pd.DataFrame, trades: pd.DataFrame, models: dict) -> pd.DataFrame:
    """The context of each trade at its signal bar (the bar before the entry)."""
    out = []
    cache = {}
    for x in trades.itertuples():
        m = models[x.model_id]
        key = (m.tf, m.ma, m.lens)
        if key not in cache:
            cache[key] = am.indicators(bars1, day, m.tf, m.ma, m.lens, greeks)
        b = cache[key]
        t = pd.Timestamp(x.entry_t, tz=NY) - pd.Timedelta(minutes=m.tf)
        if t not in b.index:
            continue
        r = b.loc[t]
        d = -1 if x.side == "short" else 1
        room = float(am.level_room(b.loc[[t]], d).iloc[0])
        flip = r.get("flip", np.nan)
        ext = (r.close - r.vwap) * d / r.sd if np.isfinite(r.get("sd", np.nan)) and r.sd > 0 else np.nan
        hm = t.hour * 100 + t.minute
        out.append(dict(day=day, model_id=x.model_id, side=x.side, entry_t=x.entry_t, usd=x.usd, pts=x.pts, why=x.why,
                        flip_side=("trade side" if (r.close - flip) * d > 0 else "far side") if np.isfinite(flip) else "n/a",
                        room_pts=room if np.isfinite(room) else np.nan,
                        room_bin=("none ahead" if not np.isfinite(room) else "<10" if room < 10 else "10-20" if room < 20 else ">=20"),
                        ext_sd=round(float(ext), 2) if np.isfinite(ext) else np.nan,
                        ext_bin=("n/a" if not np.isfinite(ext) else "<1 SD" if ext < 1 else "1-2 SD" if ext < 2 else ">=2 SD"),
                        block="09:30-11:30" if hm <= 1130 else "11:30-13:30" if hm <= 1330 else "13:30-16:00",
                        gamma=("neg" if r.get("gamma", np.nan) < 0 else "pos") if np.isfinite(r.get("gamma", np.nan)) else "n/a"))
    return pd.DataFrame(out)


def context_table(ctx: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ("flip_side", "room_bin", "ext_bin", "block", "gamma"):
        for v, g in ctx.groupby(col):
            rows.append(dict(context=col, value=v, trades=len(g), win_rate=round(float((g.usd > 0).mean()), 2),
                             total_usd=round(float(g.usd.sum()), 2), avg_usd=round(float(g.usd.mean()), 2),
                             avg_pts=round(float(g.pts.mean()), 2)))
    return pd.DataFrame(rows)


LEVEL_SETS = ("or", "on", "asia", "lon", "wall", "flip", "pd", "or+on+asia+lon", "any")


def level_models() -> list[am.Model]:
    """The new level entries: a break of a level and a retest of a level, with VWAP / MA / level exits and stops."""
    out = []
    for fam, lvl, side, ex, stop, dx in __import__("itertools").product(
            ("level_break", "level_retest"), LEVEL_SETS, ("short", "both"), ("vwap", "bull_stack", "none"),
            ("none", "pts:6", "pts:10"), ("none", "lvtp:5", "lvstop:3")):
        if ex == "none" and stop == "none" and dx == "none":
            continue                                      # nothing would close the trade before 16:00 but the bell
        out.append(am.Model(fam, tf=1, ma="ema", lens=(9, 21, 50), side=side, level=lvl, exit=ex, stop=stop, dexit=dx,
                            k=1.0 if fam == "level_retest" else 0.0, reentry=True))
    return out


def with_(m: am.Model, **kw) -> am.Model:
    return am.Model(**{**asdict(m), **kw, "extra": {}})


def rule_sets(bases: dict) -> dict:
    """{model id: (base id, axis, rule, Model)} for every base x rule (one axis at a time)."""
    out = {}
    for bid, m in bases.items():
        out[bid] = (bid, "base", "none", m)
        for j, r in enumerate(ENTRY_RULES):
            out[f"{bid}|E{j:02d}"] = (bid, "entry filter", r, with_(m, greek=r))
        for j, r in enumerate(EXIT_RULES):
            dx = r if m.dexit == "none" else f"{m.dexit}&{r}"
            out[f"{bid}|X{j:02d}"] = (bid, "exit", r, with_(m, dexit=dx))
        for j, r in enumerate(SIZE_RULES):
            out[f"{bid}|S{j:02d}"] = (bid, "sizing", r, with_(m, lsize=r))
    return out


def rule_words(axis: str, rule: str) -> str:
    if axis == "entry filter":
        return "enter only when " + am.greek_words(rule)
    if axis == "exit":
        return am.dexit_words(rule)
    if axis == "sizing":
        return f"trade 2 contracts when {am.greek_words(rule)}"
    return ""


def sizing_edge(trades: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Per sizing rule: do the trades it doubles earn more per contract than the trades it leaves at 1? (Doubling
    winners always adds $ on a day the models win; the rule is worth having only if it picks the better trades.)"""
    rows = []
    t = trades.assign(rule=trades.model_id.map(lambda k: spec[k][2] if k in spec and spec[k][1] == "sizing" else None))
    t = t[t.rule.notna()]
    for rule, g in t.groupby("rule"):
        per = g.usd / g["size"]
        two, one = per[g["size"] > 1], per[g["size"] == 1]
        rows.append(dict(rule=rule, words=rule_words("sizing", rule), doubled_trades=len(two), single_trades=len(one),
                         avg_usd_per_contract_doubled=round(float(two.mean()), 2) if len(two) else np.nan,
                         avg_usd_per_contract_single=round(float(one.mean()), 2) if len(one) else np.nan,
                         win_rate_doubled=round(float((two > 0).mean()), 2) if len(two) else np.nan,
                         win_rate_single=round(float((one > 0).mean()), 2) if len(one) else np.nan))
    out = pd.DataFrame(rows)
    if len(out):
        out["edge_usd_per_contract"] = (out.avg_usd_per_contract_doubled - out.avg_usd_per_contract_single).round(2)
        out = out.sort_values("edge_usd_per_contract", ascending=False, ignore_index=True)
    return out


def family_table(stats: pd.DataFrame, models: dict) -> pd.DataFrame:
    """The new level entries by family and level set: settings, share profitable, median and best total."""
    s = stats[stats.model_id.isin(list(models))].copy()
    s["family"] = s.model_id.map(lambda k: models[k].family)
    s["levels"] = s.model_id.map(lambda k: models[k].level)
    g = s.groupby(["family", "levels"])
    return g.agg(settings=("total_usd", "size"), share_profitable=("total_usd", lambda x: round(float((x > 0).mean()), 2)),
                 median_total_usd=("total_usd", "median"), best_total_usd=("total_usd", "max"),
                 median_max_dd_usd=("max_dd_usd", "median")).round(2).reset_index().sort_values(
        "median_total_usd", ascending=False, ignore_index=True)


def score(stats: pd.DataFrame, spec: dict, days: list[str]) -> pd.DataFrame:
    """Each rule against its own base setting (stats: tw.equity_stats rows, one per model id)."""
    s = stats.set_index("model_id")
    rows = []
    rules = sorted({(a, r) for (_, a, r, _) in spec.values() if a != "base"}, key=lambda x: (x[0], x[1]))
    for axis, rule in rules:
        ch = {d: [] for d in days}
        tot, dd, every, better, tot_rule = [], [], [], [], []
        for mid, (bid, a, r, _) in spec.items():
            if (a, r) != (axis, rule) or mid not in s.index or bid not in s.index:
                continue
            x, base = s.loc[mid], s.loc[bid]
            per = [float(x[f"pnl_{d}"] - base[f"pnl_{d}"]) for d in days]
            for d, v in zip(days, per):
                ch[d].append(v)
            tot.append(float(x.total_usd - base.total_usd))
            dd.append(float(x.max_dd_usd - base.max_dd_usd))           # > 0: a smaller drawdown
            every.append(all(v > 0 for v in per))
            better.append(tot[-1] > 0)
            tot_rule.append(float(x.total_usd))
        if not tot:
            continue
        rows.append(dict(axis=axis, rule=rule, words=rule_words(axis, rule), settings=len(tot),
                         share_improved=round(float(np.mean(better)), 3), share_improved_every_day=round(float(np.mean(every)), 3),
                         median_change_usd=round(float(np.median(tot)), 2),
                         **{f"median_change_{d}": round(float(np.median(ch[d])), 2) for d in days},
                         median_dd_change_usd=round(float(np.median(dd)), 2),
                         median_total_usd=round(float(np.median(tot_rule)), 2), best_total_usd=round(float(np.max(tot_rule)), 2)))
    out = pd.DataFrame(rows)
    return out.sort_values(["share_improved_every_day", "median_change_usd"], ascending=False, ignore_index=True)
