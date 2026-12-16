"""The algo model candidates, frozen, and their day-by-day out-of-sample record.

The candidates were picked on 2026-12-14 and 2026-12-15 (scripts/algo_compare.py, ari 2026-12-16): the best base
settings, charm sizing (2 contracts when charm moves with the trade), the charm breakeven stop, and the gamma
negative + vega falling entry filter. Every candidate is listed with the base setting it was built on, so each new day
says whether the charm / greek part added anything to that same setting. Days up to FROZEN_AFTER are in-sample; only
later days count as the out-of-sample record.

    python scripts/algo_track.py --day 2026-12-16 --archive data/schwab --root data/schwab/gex_cloud/rec
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from quant.live import algo_models as am

FROZEN_AFTER = "2026-12-15"      # the last day the candidates were picked on

_GRID: list | None = None


def _base(bid: str) -> am.Model:
    """Base setting B##### of the sweep grid (the ids scripts/algo_compare.py prints)."""
    global _GRID
    if _GRID is None:
        _GRID = am.grid()
    return _GRID[int(bid[1:]) - 1]


def _with(m: am.Model, **kw) -> am.Model:
    return am.Model(**{**asdict(m), **kw, "extra": {}})


# id -> (role, base id, what the candidate adds); built lazily by candidates()
SPEC = {
    "B02272": ("base", "B02272", {}),
    "B04021": ("base", "B04021", {}),
    "B04022": ("base", "B04022", {}),
    "B03202": ("base", "B03202", {}),
    "C00018": ("charm sizing", "B02272", {"csize": "z15:1"}),
    "C00719": ("charm sizing + breakeven stop", "B04021", {"csize": "z15:1", "cexit": "z15:1:be"}),
    "C00516": ("charm sizing + breakeven stop", "B04022", {"csize": "z15:1", "cexit": "z15:1:be"}),
    "C03196": ("charm sizing", "B03202", {"csize": "z1:1"}),
    "B02272+BE": ("charm breakeven stop", "B02272", {"cexit": "z15:1:be"}),
    "B04021+BE": ("charm breakeven stop", "B04021", {"cexit": "z15:1:be"}),
    "B02272+GV": ("gamma neg + vega falling filter", "B02272", {"greek": "gamma:neg&vega:with"}),
    "B04021+GV": ("gamma neg + vega falling filter", "B04021", {"greek": "gamma:neg&vega:with"}),
}


def candidates() -> dict:
    """{id: (role, base id, Model)}."""
    return {k: (role, b, _with(_base(b), **kw)) for k, (role, b, kw) in SPEC.items()}


def day_rows(day: str, res: pd.DataFrame, stats: pd.DataFrame, cands: dict) -> pd.DataFrame:
    """One ledger row per candidate for `day`: PnL, trades, intraday drawdown, its base's PnL, short-and-hold."""
    r = res.set_index("model_id")
    st = stats.set_index("model_id")
    sh = float(st.total_usd.get("SHORT_HOLD", np.nan))
    rows = []
    for k, (role, b, m) in cands.items():
        rows.append(dict(day=day, model_id=k, role=role, base=b,
                         sample="in-sample" if day <= FROZEN_AFTER else "out-of-sample",
                         pnl_usd=round(float(r.net_usd.get(k, 0.0)), 2), trades=int(r.trades.get(k, 0)),
                         intraday_dd_usd=round(float(st.max_dd_usd.get(k, 0.0)), 2),
                         base_pnl_usd=round(float(r.net_usd.get(b, 0.0)), 2), short_hold_usd=round(sh, 2)))
    return pd.DataFrame(rows)


def merge_ledger(old: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """The ledger with `new` days replacing any earlier rows of the same days (re-running a day is safe)."""
    if old is None or old.empty:
        out = new
    else:
        out = pd.concat([old[~old.day.isin(set(new.day))], new], ignore_index=True)
    return out.sort_values(["day", "model_id"], ignore_index=True)


def scorecard(ledger: pd.DataFrame) -> pd.DataFrame:
    """Per candidate over the out-of-sample days: total, vs its base, days it beat its base, drawdown of the daily
    closing equity, worst intraday drawdown, and the same totals for the in-sample days for reference."""
    rows = []
    for k, g in ledger.groupby("model_id", sort=False):
        o, i = g[g["sample"] == "out-of-sample"], g[g["sample"] == "in-sample"]
        eq = o.pnl_usd.cumsum().to_numpy()
        dd = float((eq - np.maximum.accumulate(np.r_[0.0, eq])[1:]).min()) if len(eq) else 0.0
        diff = o.pnl_usd - o.base_pnl_usd
        rows.append(dict(model_id=k, role=g.role.iloc[0], base=g.base.iloc[0], oos_days=len(o),
                         oos_total_usd=round(float(o.pnl_usd.sum()), 2),
                         oos_base_total_usd=round(float(o.base_pnl_usd.sum()), 2),
                         oos_vs_base_usd=round(float(diff.sum()), 2),
                         oos_days_beat_base=int((diff > 0).sum()), oos_days_same_as_base=int((diff == 0).sum()),
                         oos_days_up=int((o.pnl_usd > 0).sum()),
                         oos_closing_dd_usd=round(min(dd, 0.0), 2),
                         oos_worst_intraday_dd_usd=round(float(o.intraday_dd_usd.min()), 2) if len(o) else 0.0,
                         oos_short_hold_usd=round(float(o.short_hold_usd.sum()), 2),
                         in_sample_total_usd=round(float(i.pnl_usd.sum()), 2)))
    order = {k: j for j, k in enumerate(SPEC)}
    out = pd.DataFrame(rows)
    return out.sort_values("model_id", key=lambda c: c.map(order), ignore_index=True) if len(out) else out
