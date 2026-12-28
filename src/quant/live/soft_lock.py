"""The algo-soft-lock environment: working copies of promising models that are followed every day but not frozen.

envs/algo-soft-lock/models.json holds each model's settings and in_sample_through, the last day its settings were
chosen on. scripts/algo_track.py runs the set every time and keeps its own ledger under reports/algo/algo-soft-lock/.
Every ledger row carries a short hash of the settings: when a model's settings change, its earlier rows stay in the file
but no longer count, so the out-of-sample record is always of the current settings.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.live import algo_models as am

NAME = "algo-soft-lock"
CONFIG = Path(__file__).resolve().parents[3] / "envs" / NAME / "models.json"


def settings_hash(settings: dict) -> str:
    return hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]


def load(path: Path = CONFIG) -> dict:
    """{id: dict(model, in_sample_through, version)}."""
    cfg = json.loads(Path(path).read_text())
    out = {}
    for k, v in cfg["models"].items():
        s = v["settings"]
        out[k] = dict(model=am.Model(**{**s, "lens": tuple(s["lens"])}), in_sample_through=v["in_sample_through"],
                      version=settings_hash(s))
    return out


def day_rows(day: str, res: pd.DataFrame, stats: pd.DataFrame, env: dict, long_hold: float) -> pd.DataFrame:
    r, st = res.set_index("model_id"), stats.set_index("model_id")
    return pd.DataFrame([dict(day=day, model_id=k, version=e["version"],
                              sample="in-sample" if day <= e["in_sample_through"] else "out-of-sample",
                              pnl_usd=round(float(r.net_usd.get(k, 0.0)), 2), trades=int(r.trades.get(k, 0)),
                              intraday_dd_usd=round(float(st.max_dd_usd.get(k, 0.0)), 2),
                              long_hold_usd=round(long_hold, 2)) for k, e in env.items()])


def merge_ledger(old: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """`new` replaces earlier rows of the same day, model and version."""
    x = new if old is None or old.empty else pd.concat([old, new], ignore_index=True)
    return (x.drop_duplicates(["day", "model_id", "version"], keep="last")
            .sort_values(["day", "model_id"], ignore_index=True))


def scorecard(ledger: pd.DataFrame, env: dict) -> pd.DataFrame:
    """Per model, current settings only: in-sample and out-of-sample days, total, closing drawdown, long-and-hold."""
    rows = []
    for k, e in env.items():
        g = ledger[(ledger.model_id == k) & (ledger.version == e["version"])]
        for tag in ("in-sample", "out-of-sample"):
            # in_sample_through may have moved since a row was written: judge by the date, not the stored label
            late = g.day > e["in_sample_through"]
            o = g[late if tag == "out-of-sample" else ~late].sort_values("day")
            eq = np.r_[0.0, o.pnl_usd.cumsum().to_numpy()]
            rows.append(dict(model_id=k, sample=tag, days=len(o), total_usd=round(float(o.pnl_usd.sum()), 2),
                             days_up=int((o.pnl_usd > 0).sum()),
                             closing_dd_usd=round(float((eq - np.maximum.accumulate(eq)).min()), 2),
                             long_hold_usd=round(float(o.long_hold_usd.sum()), 2)))
    return pd.DataFrame(rows)
