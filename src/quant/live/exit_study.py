"""Dynamic exits for the algo models over many days: calibration of ATR / VWAP SD / distance from VWAP, and a study
of each exit (ATR trail, SD trail, band step, VWAP-distance targets, profit giveback) on the entries of chosen models.

    days = exit_study.sessions(bars1)                       # full cash sessions in the 1-minute file
    cal, touches = exit_study.calibrate(bars1, days)        # per day: range, ATR, SD, max distance from VWAP; band touches
    res, daily = exit_study.study(bars1, days, models)      # model x exit: PnL per day and totals

The entries are the models' own (picked on one day); the exits are compared across every day in the file. Exits are
chosen in-sample here (the best exit is the best on these days), so read the medians and the share of days, and keep
the original exit as the baseline every row is compared with.
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from quant.live import algo_models as am

NY = am.NY
EXITS = ("none", "atr:1", "atr:1.5", "atr:2", "atr:3", "sdtrail:0.5", "sdtrail:1", "sdtrail:1.5", "bandstep",
         "vwapsd:2", "vwapsd:2.5", "vwapsd:3", "vwaprange:0.5", "vwaprange:0.75", "vwaprange:1",
         "giveback:0.3", "giveback:0.5", "atr:2&vwapsd:3", "bandstep&vwapsd:3", "sdtrail:1&vwaprange:0.75")
MODES = ("add", "replace")   # add: on top of the model's own exit / stop / target; replace: the dynamic exit alone


def sessions(bars1: pd.DataFrame, min_bars: int = 300) -> list[str]:
    """New York dates with a full cash session (at least min_bars 1-minute bars ending 09:31-16:00)."""
    hm = bars1.index.hour * 60 + bars1.index.minute
    r = bars1[(hm > 9 * 60 + 30) & (hm <= 16 * 60)]
    n = r.groupby(r.index.strftime("%Y-%m-%d")).size()
    return list(n[n >= min_bars].index)


def calibrate(bars1: pd.DataFrame, days: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per day: cash range, mean ATR(14) on 1- and 5-minute bars, VWAP SD at the close, the furthest close from VWAP in
    points / SDs / 5-min ATRs / share of the range, and for k = 1, 2, 3 SD: touched?, when, and afterwards whether price
    came back to VWAP or went on to the next band the same day."""
    rows, touch = [], []
    for day in days:
        b1 = am.indicators(bars1, day, 1, "ema", (9, 21, 50), None)
        b5 = am.indicators(bars1, day, 5, "ema", (9, 21, 50), None)
        if b1.empty:
            continue
        dist = b1.close - b1.vwap
        z = dist / b1.sd
        i_max = dist.abs().idxmax()
        rng = b1.high.max() - b1.low.min()
        rows.append(dict(day=day, open=b1.open.iloc[0], close=b1.close.iloc[-1], range_pts=round(rng, 2),
                         atr_1m=round(b1.atr.mean(), 2), atr_5m=round(b5.atr.mean(), 2),
                         sd_at_close=round(b1.sd.iloc[-1], 2), max_dist_pts=round(float(dist.loc[i_max]), 2),
                         max_dist_time=f"{i_max:%H:%M}", max_dist_sd=round(float(z.abs().max()), 2),
                         max_dist_atr5=round(float(dist.abs().max() / b5.atr.mean()), 2),
                         max_dist_share_of_range=round(float(dist.abs().max() / rng), 3) if rng > 0 else np.nan,
                         close_vs_vwap_sd=round(float(z.iloc[-1]), 2), prior10_avg_range=round(b1.avg_range.iloc[0], 2)))
        for k in (1, 2, 3):
            for side, hit in (("above", z >= k), ("below", z <= -k)):
                if not hit.any():
                    touch.append(dict(day=day, band=k, side=side, touched=False))
                    continue
                t = hit.idxmax()
                after = z[z.index > t]
                back = bool(((after <= 0) if side == "above" else (after >= 0)).any())
                nxt = bool(((after >= k + 1) if side == "above" else (after <= -(k + 1))).any())
                touch.append(dict(day=day, band=k, side=side, touched=True, first_touch=f"{t:%H:%M}",
                                  back_to_vwap=back, reached_next_band=nxt))
    return pd.DataFrame(rows), pd.DataFrame(touch)


def calibration_summary(cal: pd.DataFrame, touch: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Percentiles of the per-day numbers, and per band: share of days touched, then back to VWAP / on to the next."""
    cols = ["range_pts", "atr_1m", "atr_5m", "sd_at_close", "max_dist_sd", "max_dist_atr5", "max_dist_share_of_range"]
    q = cal[cols].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).T.round(2) if len(cal) else pd.DataFrame()
    if len(q):
        q.columns = ["p10", "p25", "median", "p75", "p90"]
        q.insert(0, "days", len(cal))
        q = q.reset_index().rename(columns={"index": "measure"})
    if touch.empty:
        return q, pd.DataFrame()
    g = touch.groupby(["band", "side"])
    t = pd.DataFrame({"days": g.size(), "share_touched": g.touched.mean().round(3)})
    hit = touch[touch.touched]
    if len(hit):
        h = hit.groupby(["band", "side"])
        t["after_touch_back_to_vwap"] = h.back_to_vwap.mean().round(3)
        t["after_touch_next_band"] = h.reached_next_band.mean().round(3)
    return q, t.reset_index()


def variants(m: am.Model) -> list[tuple[str, str, am.Model]]:
    """The model with each exit of EXITS, added on top of its own exit or replacing it."""
    out = [("original", "none", m)]
    base = asdict(m)
    base.pop("extra", None)
    for mode in MODES:
        for ex in EXITS[1:]:
            kw = dict(base, dexit=ex, extra={})
            if mode == "replace":
                kw.update(exit="none", tp_sd=None, stop="none", gexit="none")
            out.append((mode, ex, am.Model(**kw)))
    return out


def study(bars1: pd.DataFrame, days: list[str], models: dict, costs: am.Costs = am.Costs(),
          greeks_by_day: dict | None = None, variants_fn=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every model x exit on every day. models: {model_id: Model}. Returns (one row per model x exit with totals over
    the days, one row per model x exit x day)."""
    daily = []
    for day in days:
        cache = {}
        g = (greeks_by_day or {}).get(day)
        for mid, m in models.items():
            key = (m.tf, m.ma, m.lens)
            if key not in cache:
                cache[key] = am.indicators(bars1, day, m.tf, m.ma, m.lens, g)
            b = cache[key]
            if b.empty:
                continue
            for mode, ex, v in (variants_fn or variants)(m):
                tr = am.run(b, v, costs)
                daily.append(dict(model_id=mid, mode=mode, exit=ex, day=day, trades=len(tr),
                                  pnl_usd=round(sum(x["usd"] for x in tr), 2)))
    d = pd.DataFrame(daily)
    if d.empty:
        return d, d
    def agg(x):
        eq = x.sort_values("day").pnl_usd.cumsum()
        dd = float((eq - np.maximum.accumulate(np.r_[0.0, eq.to_numpy()])[1:]).min())
        return pd.Series(dict(days=len(x), total_usd=round(x.pnl_usd.sum(), 2), mean_day_usd=round(x.pnl_usd.mean(), 2),
                              median_day_usd=round(x.pnl_usd.median(), 2), share_days_up=round((x.pnl_usd > 0).mean(), 3),
                              worst_day_usd=round(x.pnl_usd.min(), 2), best_day_usd=round(x.pnl_usd.max(), 2),
                              max_dd_usd=round(min(dd, 0.0), 2), trades_per_day=round(x.trades.mean(), 1)))
    res = d.groupby(["model_id", "mode", "exit"]).apply(agg, include_groups=False).reset_index()
    base = res[res["mode"] == "original"].set_index("model_id")
    res["original_total_usd"] = res.model_id.map(base.total_usd)
    res["gain_vs_original_usd"] = (res.total_usd - res.original_total_usd).round(2)
    res["original_max_dd_usd"] = res.model_id.map(base.max_dd_usd)
    # day by day: did the exit beat the original that day?
    o = d[d["mode"] == "original"].set_index(["model_id", "day"]).pnl_usd
    d["original_usd"] = [o.get((r.model_id, r.day), np.nan) for r in d.itertuples()]
    share = d.assign(better=d.pnl_usd > d.original_usd).groupby(["model_id", "mode", "exit"]).better.mean().round(3)
    res = res.merge(share.rename("share_days_beat_original").reset_index(), on=["model_id", "mode", "exit"])
    return res.sort_values("total_usd", ascending=False, ignore_index=True), d


def exit_types(res: pd.DataFrame) -> pd.DataFrame:
    """Per exit and mode, across the models: median gain over each model's own exit, share of models improved, median
    change in max drawdown, median share of days it beat the original."""
    r = res[res["mode"] != "original"].copy()
    if r.empty:
        return r
    r["dd_change"] = r.max_dd_usd - r.original_max_dd_usd           # positive = smaller drawdown
    g = r.groupby(["mode", "exit"])
    out = pd.DataFrame({"models": g.size(), "share_models_improved": g.gain_vs_original_usd.apply(lambda x: round(float((x > 0).mean()), 3)),
                        "median_gain_usd": g.gain_vs_original_usd.median().round(2),
                        "median_drawdown_change_usd": g.dd_change.median().round(2),
                        "median_share_days_beat_original": g.share_days_beat_original.median().round(3)})
    out = out.reset_index()
    out["exit_rule"] = out.exit.map(am.dexit_words)
    return out.sort_values("median_gain_usd", ascending=False, ignore_index=True)


def synthetic_days(days=("2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14")) -> pd.DataFrame:
    """SYNTHETIC multi-day 1-minute bars for tests and --demo."""
    parts = [am.synthetic_day(d, seed=i + 1) for i, d in enumerate(days)]
    b = pd.concat(parts)
    b = b[~b.index.duplicated(keep="last")].sort_index()
    return b
