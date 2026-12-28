"""The NQ VWAP section of the model library, and the NQ models of algo-soft-lock.

envs/nq-vwap-library/library.csv.gz holds every distinct VWAP model that made money on the last 18 months after costs
(scripts/build_vwap_library.py). A model is (kind, spec, side): kind "band" is a quant.live.vwap_models.Spec, kind
"retest" a quant.live.vwap_retest.Rule, kind "plan" a quant.live.vwap_plans.Sized (ari's five strategies). Two more kinds
are followed in algo-soft-lock but are not in the library file: "timed" (quant.live.vwap_timed) and "asym"
(quant.live.vwap_asym, whose half off means ten micros instead of one contract). All of them trade one NQ contract, use
price and volume only, and are flat at 16:00. Days after a model's picked_through date are its out-of-sample record (scripts/algo_track.py).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quant.live import vwap_asym as va
from quant.live import vwap_models as m
from quant.live import vwap_plans as pl
from quant.live import vwap_retest as v
from quant.live import vwap_timed as vt

NAME = "nq-vwap-library"
PATH = Path(__file__).resolve().parents[3] / "envs" / NAME / "library.csv.gz"
DD_FLOOR, CORR = 250.0, 0.7                      # as in quant.live.model_library


@dataclass(frozen=True)
class TimedRule:
    at: int
    entry: str
    stop: str
    target: str
    end: str
    flip: bool
    days: tuple                                  # one of vwap_timed.FILTERS

    def words(self) -> str:
        return vt.words(self.at, self.entry, self.stop, self.target, self.end, self.flip, self.days)


@dataclass(frozen=True)
class AsymRule:
    at: int
    style: str
    way: str
    path: tuple                                  # one of vwap_asym.PATHS
    days: tuple

    def words(self) -> str:
        return va.words(self.at, self.style, self.way, self.path, self.days)


def model(kind: str, spec: dict):
    if kind == "band":
        return m.Spec(**spec)
    if kind == "retest":
        return v.Rule(**{k: tuple(x) if isinstance(x, list) else x for k, x in spec.items()})
    if kind == "plan":
        return pl.Sized(pl.Plan(**spec["plan"]), tuple(spec["size"]), spec["slow"], spec["side"])
    if kind in ("timed", "asym"):
        return {"timed": TimedRule, "asym": AsymRule}[kind](**{k: tuple(x) if isinstance(x, list) else x for k, x in spec.items()})
    raise ValueError(kind)


def spec_of(kind: str, r, side: str = "both") -> str:
    """Canonical JSON: the settings that differ from the defaults, with the kind and side."""
    if kind == "plan":
        d = asdict(r)
        d["plan"] = {k: x for k, x in d["plan"].items() if x != asdict(pl.Plan())[k]}
        return json.dumps({"kind": kind, "side": r.side, "spec": d}, sort_keys=True)
    d = asdict(r)
    base = asdict(type(r)(r.family))
    s = {k: x for k, x in d.items() if k == "family" or x != base[k]}
    return json.dumps({"kind": kind, "side": r.side if kind == "retest" else side, "spec": s}, sort_keys=True)


def from_spec(text: str):
    d = json.loads(text)
    return d["kind"], model(d["kind"], d["spec"]), d["side"]


def lib_id(spec: str) -> str:
    return "V-" + hashlib.sha1(spec.encode()).hexdigest()[:8]


def family(kind: str, r) -> str:
    """Family name; the plans are named after the strategy they come from."""
    if kind != "plan":
        return r.family
    p = r.plan
    if p.after:
        return "plan 4 after the retest"
    if p.confirm:
        return "plan 5 confirmation"
    if p.stop == "bands" and r.size[0] > r.size[1] > 0:
        return "plan 3 scaled"
    return "plan 2 delayed" if p.at else "plan 1 10:00 fade"


def words(kind: str, r, side: str) -> str:
    return m.words(r, side) if kind == "band" else r.words()


class Runner:
    """Runs models on whole cash sessions of 1-minute NQ bars (indexed by bar END, real or estimated volume)."""

    def __init__(self, b: pd.DataFrame, start: str, mk: v.Market = v.NQ):
        self.B, self.mk = m.Bars(b, start), mk
        self.day = self.B.day
        want = set(self.day)
        self.days = [d for d in v.make_days(b[b.index >= pd.Timestamp(start, tz=v.NY)]) if d.day in want]
        self._side: dict = {}
        self.plans = pl.Table(self.days, mk)
        self._bars, self._clock = b, None

    def _clocked(self, kind: str, r) -> tuple[np.ndarray, np.ndarray]:
        """The timed and asym rules compare the opening range with the 20 sessions before, so they run on all the bars.
        A day without five earlier sessions has no such average: NaN, not "no trade"."""
        if self._clock is None:
            self._clock = va.Asym(v.make_days(self._bars), self.mk)
        X = self._clock
        T = X.T
        if kind == "timed":
            usd, on = next((x[4], x[5]) for x in T.paths(r.at, r.entry) if x[:4] == (r.stop, r.target, r.end, r.flip))
        else:
            R, D, on = (x[va.PATHS.index(r.path)] for x in X.run(r.at, r.style, r.way))
            usd = R * D * self.mk.point
        on = on & T.filters(r.at)[:, vt.FILTERS.index(r.days)]
        usd = np.where(np.isnan(T.usual), np.nan, np.where(on, usd, 0.0))
        k = np.searchsorted(T.day, [d.day for d in self.days])
        return usd[k], on[k].astype(int)

    def _one(self, r, s: str):
        if (r, s) not in self._side:
            self._side[r, s] = m.run_side(getattr(self.B, s), r, self.mk)[:2]
        return self._side[r, s]

    def run(self, kind: str, r, side: str) -> tuple[np.ndarray, np.ndarray]:
        """(net $, trades) per day; NaN $ where the history is too short to know."""
        if kind == "band":
            x = [self._one(r, s) for s in ("long", "short") if side in (s, "both")]
            return sum(a[0] for a in x), sum(a[1] for a in x)
        if kind == "plan":
            return self.plans.run(r)[:2]
        if kind in ("timed", "asym"):
            return self._clocked(kind, r)
        t = [v.run_day(d, r, self.mk) for d in self.days]
        return np.array([sum(q[2] for q in x) for x in t], float), np.array([len(x) for x in t])


def cluster(P: np.ndarray, ratio: np.ndarray, corr: float = CORR) -> tuple[np.ndarray, np.ndarray]:
    """Leader clustering on daily results, best profit per drawdown first. Returns (cluster number, is leader)."""
    order = np.argsort(-ratio, kind="stable")
    Z = P - P.mean(1, keepdims=True)
    Z = (Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)).astype(np.float32)
    cl, lead, k = np.zeros(len(P), int), np.zeros(len(P), bool), 0
    for i in order:
        if cl[i]:
            continue
        k += 1
        cl[(cl == 0) & (Z @ Z[i] >= corr)] = k
        cl[i], lead[i] = k, True
    return cl, lead


def load(path: Path = PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def day_rows(lib: pd.DataFrame, b: pd.DataFrame, days: list[str]) -> pd.DataFrame:
    """One ledger row per library model and day; days without a whole cash session (early closes) give no rows."""
    if not len(b):
        return pd.DataFrame()
    R = Runner(b, min(days))
    at = [i for i, d in enumerate(R.day) if d in set(days)]
    if not at:
        return pd.DataFrame()
    out = []
    for x in lib.itertuples():
        p, n = R.run(*from_spec(x.spec))
        out += [(R.day[i], x.library_id, x.family, x.cluster, x.leader, "out-of-sample" if R.day[i] > x.picked_through else "in-sample",
                 round(float(p[i]), 2), int(n[i])) for i in at]
    return pd.DataFrame(out, columns=["day", "library_id", "family", "cluster", "leader", "sample", "pnl_usd", "trades"])


def scorecard(ledger: pd.DataFrame, lib: pd.DataFrame) -> pd.DataFrame:
    """Every model over its out-of-sample days, next to its 18-month result."""
    o = ledger[ledger["sample"] == "out-of-sample"].sort_values("day")
    g = o.groupby("library_id")
    s = pd.DataFrame({"oos_days": g.size(), "oos_total_usd": g.pnl_usd.sum().round(2), "oos_trades": g.trades.sum(),
                      "oos_closing_dd_usd": g.pnl_usd.apply(lambda x: round(float((np.r_[0, x.cumsum()] - np.maximum.accumulate(np.r_[0, x.cumsum()])).min()), 2))})
    c = lib.set_index("library_id")[["family", "cluster", "leader", "net_18m", "max_dd_18m", "rules"]].join(s, how="left")
    return c.fillna({k: 0 for k in s}).reset_index().sort_values(["oos_days", "oos_total_usd"], ascending=False, ignore_index=True)
