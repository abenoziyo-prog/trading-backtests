"""Higher-timeframe candle filter for the algo models: trade only in the direction of the 1h / 2h / 4h candles
(short when they are all red, long when they are all green), tested over many days.

    tab = htf_study.alignment(bars1, days)               # how often each combo is aligned, and the next-60-min move
    res, daily = exit_study.study(bars1, days, models, variants_fn=htf_study.variants)

Two readings of a candle's colour, both known at the bar's close (nothing from the future):
  closed  - the last candle that has finished (e.g. at 11:20 the 4h candle is the 06:00-10:00 one)
  live    - the candle still forming: price now vs the candle's open (e.g. at 11:20, price vs the 10:00 open)
Hourly candles start on the hour; 2h and 4h candles are anchored at the 18:00 Globex open.
The models' entries were picked on 2026-12-14; the best filter is picked here on all days (in-sample).
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from quant.live import algo_models as am

COMBOS = ("1h", "2h", "4h", "2h&1h", "4h&1h", "4h&2h", "4h&2h&1h")
FILTERS = tuple(COMBOS) + tuple(f"live:{c}" for c in COMBOS)
RANGE_EXIT = "vwaprange:1"          # best exit of the exit study (replace mode), the second baseline


def label(spec: str) -> str:
    kind, tfs = am.htf_dirs(spec)
    return ("live " if kind == "l" else "closed ") + "+".join(tfs)


def variants(m: am.Model) -> list[tuple[str, str, am.Model]]:
    """(base, filter, model): the model with its own exit, and with the range exit of the exit study, each without a
    filter and with every higher-timeframe filter; the own-exit version also with the flip exit."""
    base = asdict(m)
    base.pop("extra", None)
    rng = dict(base, exit="none", tp_sd=None, stop="none", gexit="none", dexit=RANGE_EXIT)
    out = [("own exit", "none", m), ("range exit", "none", am.Model(**dict(rng, extra={})))]
    for f in FILTERS:
        out.append(("own exit", f, am.Model(**dict(base, htf=f, extra={}))))
        out.append(("own exit + flip exit", f, am.Model(**dict(base, htf=f, htf_exit=True, extra={}))))
        out.append(("range exit", f, am.Model(**dict(rng, htf=f, extra={}))))
    return out


def alignment(bars1: pd.DataFrame, days: list[str], horizon: int = 60) -> pd.DataFrame:
    """Per filter, over the cash-session minutes (09:31-15:00, so the next `horizon` minutes stay in the session): share
    of minutes aligned red / green / mixed, and the ES move over the next `horizon` minutes when aligned (points, with
    the share of times it went the candles' way). A filter is only worth using if the aligned move has the right sign."""
    rows = []
    for day in days:
        t_end = pd.Timestamp(day, tz=am.NY) + pd.Timedelta(hours=16)
        near = bars1[(bars1.index > t_end - pd.Timedelta(days=4)) & (bars1.index <= t_end)]
        cols = am.htf_colors(near)
        t0 = pd.Timestamp(day, tz=am.NY) + pd.Timedelta(hours=9, minutes=30)
        sess = near[(near.index > t0) & (near.index <= t_end)]
        fwd = sess.close.shift(-horizon) - sess.close
        keep = sess.index <= t_end - pd.Timedelta(minutes=horizon)
        for f in FILTERS:
            kind, tfs = am.htf_dirs(f)
            c = np.column_stack([cols[f"htf_{kind}_{t}"].reindex(sess.index).to_numpy() for t in tfs])
            red, green = (c == -1).all(axis=1), (c == 1).all(axis=1)
            rows.append(pd.DataFrame({"filter": f, "day": day, "red": red[keep], "green": green[keep],
                                      "fwd": fwd.to_numpy()[keep]}))
    if not rows:
        return pd.DataFrame()
    d = pd.concat(rows, ignore_index=True)
    out = []
    for f, x in d.groupby("filter", sort=False):
        r, g = x[x.red], x[x.green]
        out.append(dict(filter=f, rule=label(f), minutes=len(x), share_red=round(x.red.mean(), 3),
                        share_green=round(x.green.mean(), 3), share_mixed=round(1 - x.red.mean() - x.green.mean(), 3),
                        next60_pts_when_red=round(r.fwd.mean(), 2) if len(r) else np.nan,
                        share_down_when_red=round((r.fwd < 0).mean(), 3) if len(r) else np.nan,
                        next60_pts_when_green=round(g.fwd.mean(), 2) if len(g) else np.nan,
                        share_up_when_green=round((g.fwd > 0).mean(), 3) if len(g) else np.nan,
                        edge_pts=round(((-r.fwd).sum() + g.fwd.sum()) / max(len(r) + len(g), 1), 2),
                        days_with_red=int(r.day.nunique()), days_with_green=int(g.day.nunique())))
    return pd.DataFrame(out).sort_values("edge_pts", ascending=False, ignore_index=True)


def filter_types(res: pd.DataFrame) -> pd.DataFrame:
    """Per base and filter, across the models: share of models improved vs the same base without a filter, median gain,
    median drawdown change (positive = smaller), median trades per day."""
    r = res.copy()
    base = r[r.exit == "none"].set_index(["model_id", "mode"])
    r["unfiltered_usd"] = [base.total_usd.get((a, m), np.nan) for a, m in zip(r.model_id, r["mode"])]
    r["unfiltered_dd"] = [base.max_dd_usd.get((a, m if m != "own exit + flip exit" else "own exit"), np.nan)
                          for a, m in zip(r.model_id, r["mode"])]
    r.loc[r["mode"] == "own exit + flip exit", "unfiltered_usd"] = [
        base.total_usd.get((a, "own exit"), np.nan) for a in r.loc[r["mode"] == "own exit + flip exit", "model_id"]]
    r = r[r.exit != "none"]
    r["gain"] = r.total_usd - r.unfiltered_usd
    r["dd_change"] = r.max_dd_usd - r.unfiltered_dd
    g = r.groupby(["mode", "exit"])
    out = pd.DataFrame({"models": g.size(), "share_models_improved": g.gain.apply(lambda x: round(float((x > 0).mean()), 3)),
                        "median_gain_usd": g.gain.median().round(2), "median_total_usd": g.total_usd.median().round(2),
                        "median_drawdown_change_usd": g.dd_change.median().round(2),
                        "median_share_days_up": g.share_days_up.median().round(3),
                        "median_trades_per_day": g.trades_per_day.median().round(1)}).reset_index()
    out.insert(2, "rule", out.exit.map(label))
    return out.sort_values("median_gain_usd", ascending=False, ignore_index=True)
