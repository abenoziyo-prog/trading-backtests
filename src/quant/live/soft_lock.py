"""The algo-soft-lock environment: working copies of promising models that are followed every day but not frozen.

envs/algo-soft-lock/models.json holds each model's settings and in_sample_through, the last day its settings were
chosen on. scripts/algo_track.py runs the set every time and keeps its own ledger under reports/algo/algo-soft-lock/.
Every ledger row carries a short hash of the settings: when a model's settings change, its earlier rows stay in the file
but no longer count, so the out-of-sample record is always of the current settings.

Most models trade ES through quant.live.algo_models. An entry with "engine": "vwap" trades one NQ contract through
quant.live.vwap_library (keys kind, side, spec). "groups" names sets of models that are followed as one, one row per set
in the scorecard. A model that needs greeks gets no row on a day without them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.live import algo_models as am
from quant.live import vwap_library as vl

NAME = "algo-soft-lock"
CONFIG = Path(__file__).resolve().parents[3] / "envs" / NAME / "models.json"


def settings_hash(settings: dict) -> str:
    return hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]


def load(path: Path = CONFIG) -> dict:
    """{id: dict(engine, model, in_sample_through, version)}; model is an algo_models.Model, or for the "vwap" engine
    the (kind, settings, side) that vwap_library.Runner.run takes."""
    cfg = json.loads(Path(path).read_text())
    out = {}
    for k, v in cfg["models"].items():
        s = v["settings"]
        if v.get("engine") == "vwap":
            out[k] = dict(engine="vwap", model=(s["kind"], vl.model(s["kind"], s["spec"]), s["side"]),
                          in_sample_through=v["in_sample_through"], version=settings_hash(s))
            continue
        out[k] = dict(engine="algo", model=am.Model(**{**s, "lens": tuple(s["lens"])}), in_sample_through=v["in_sample_through"],
                      version=settings_hash(s))
    return out


def groups(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text()).get("groups", {})


def needs_greeks(m: am.Model) -> bool:
    """True when a rule reads the greeks or a level made from them (gamma flip, walls)."""
    rules = "&".join((m.greek, m.lsize, m.dexit)).split("&")
    return any(x != "none" for x in (m.gexit, m.csize, m.cexit)) or any(
        w in r for r in rules for w in ("flip", "wall", "gamma", "charm", "vanna", "delta", "vega", "theta"))


def day_rows(day: str, res: pd.DataFrame, stats: pd.DataFrame, env: dict, long_hold: float) -> pd.DataFrame:
    r, st = res.set_index("model_id"), stats.set_index("model_id")
    return pd.DataFrame([dict(day=day, model_id=k, version=e["version"],
                              sample="in-sample" if day <= e["in_sample_through"] else "out-of-sample",
                              pnl_usd=round(float(r.net_usd.get(k, 0.0)), 2), trades=int(r.trades.get(k, 0)),
                              intraday_dd_usd=round(float(st.max_dd_usd.get(k, 0.0)), 2),
                              long_hold_usd=round(long_hold, 2)) for k, e in env.items()])


def vwap_rows(days: list[str], bars: pd.DataFrame, env: dict, costs: am.Costs = am.Costs()) -> pd.DataFrame:
    """Ledger rows of the NQ VWAP models. Days without a whole NQ cash session (early closes, missing bars) give none, and
    neither do days with too little history for a model that needs it."""
    if not len(bars) or not env:
        return pd.DataFrame()
    R = vl.Runner(bars, min(days))
    rows = []
    for k, e in env.items():
        p, n = R.run(*e["model"])
        for i, d in enumerate(R.day):
            if d in days and np.isfinite(p[i]):
                x = R.days[i]
                hold = (x.c[-1] - x.o[0] - 2 * costs.slip_pts) * R.mk.point - 2 * costs.commission
                rows.append(dict(day=d, model_id=k, version=e["version"],
                                 sample="in-sample" if d <= e["in_sample_through"] else "out-of-sample",
                                 pnl_usd=round(float(p[i]), 2), trades=int(n[i]), intraday_dd_usd=np.nan,
                                 long_hold_usd=round(float(hold), 2)))
    return pd.DataFrame(rows)


def merge_ledger(old: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """`new` replaces earlier rows of the same day, model and version."""
    x = new if old is None or old.empty else pd.concat([old, new], ignore_index=True)
    return (x.drop_duplicates(["day", "model_id", "version"], keep="last")
            .sort_values(["day", "model_id"], ignore_index=True))


def group_ledger(ledger: pd.DataFrame, env: dict, sets: dict) -> tuple[pd.DataFrame, dict]:
    """(rows, env) of each set as if it were one model: only days on which every member has a row count."""
    rows, out = [], {}
    for name, ids in sets.items():
        out[name] = dict(version="group", in_sample_through=max(env[i]["in_sample_through"] for i in ids))
        x = ledger[ledger.model_id.isin(ids) & (ledger.version == ledger.model_id.map({i: env[i]["version"] for i in ids}))]
        for d, g in x.groupby("day"):
            if g.model_id.nunique() == len(ids):
                rows.append(dict(day=d, model_id=name, version="group", pnl_usd=g.pnl_usd.sum(), long_hold_usd=g.long_hold_usd.sum()))
    return pd.DataFrame(rows, columns=["day", "model_id", "version", "pnl_usd", "long_hold_usd"]), out


def scorecard(ledger: pd.DataFrame, env: dict, sets: dict | None = None) -> pd.DataFrame:
    """Per model and set of models, current settings only: in-sample and out-of-sample days, total, closing drawdown,
    long-and-hold (for a set: one contract of each member)."""
    rows = []
    if sets:
        more, extra = group_ledger(ledger, env, sets)
        ledger, env = pd.concat([ledger, more], ignore_index=True), {**env, **extra}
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
