"""Every dynamic sizing rule of the ES library (2 contracts when a signal agrees, else 1) against the SAME trades at a
flat size, on the recorded sessions, for all base settings and not only the ones that made the library.

    python scripts/algo_sizing_check.py --since 2026-12-02
    python scripts/algo_sizing_check.py --demo

`gain` compares at equal average size (quant.live.sizing.score): positive only if the second contract went on the better
trades. Greek rules cannot size up on days without greeks. The rules were chosen on 2026-12-14 and 15.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

np.seterr(invalid="ignore", divide="ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from quant.live import algo_models as am  # noqa: E402
from quant.live import algo_twoday as tw  # noqa: E402
from quant.live import levels as lv  # noqa: E402
from quant.live import livedata as ld  # noqa: E402
from quant.live import model_library as ml  # noqa: E402
from quant.live import sizing as sz  # noqa: E402


def _day(args) -> pd.DataFrame:
    d, bars, g, models = args
    ids = list(models)
    _, t = am.sweep(bars, d, greeks=g, costs=am.Costs(), models=[models[i] for i in ids], ids=ids)
    return t.assign(day=d)[["model_id", "day", "side", "entry_t", "exit_t", "size", "usd"]] if len(t) else t


def compare(t: pd.DataFrame, days: list) -> dict:
    """One model or one rule over `days`; t holds one row per trade."""
    t = t[t.day.isin(days)]
    one, big = (t.usd / t["size"]).to_numpy(), (t["size"] > 1).to_numpy()
    if not big.any():
        return {"trades": len(t), "sized_up": 0.0}
    s = sz.score(one, t["size"].to_numpy(float), t.day.map({d: i for i, d in enumerate(days)}).to_numpy(), len(days))
    return {"trades": len(t), "sized_up": big.mean(), "usd_when_2": one[big].mean(), "usd_when_1": one[~big].mean() if (~big).any() else np.nan,
            "flat": s["flat"], "gain": s["gain"], "t": s["t"] if len(days) > 2 else np.nan, "dd_flat": s["dd_flat"], "dd_sized": s["dd_sized"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="2026-12-02")
    ap.add_argument("--until", default="2026-12-24")
    ap.add_argument("--archive", default="data/schwab")
    ap.add_argument("--root", default="data/schwab/gex_cloud/rec")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args(argv)
    p = lambda x: Path(x) if Path(x).is_absolute() else ROOT / x
    models = {k: x[2] for k, x in ml.pool().items() if (x[2].lsize != "none") != (x[2].csize != "none") and x[2].cexit == "none"}
    rule = {k: f"charm {m.csize}" if m.csize != "none" else m.lsize for k, m in models.items()}
    if a.demo:
        days = ["2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16"]
        bars, g = tw.synthetic_runs(tuple(days))
        g = {d: lv.with_levels(g[d], lv.frame(bars[d], d, None)) for d in days}
    else:
        b = ld.bars_1min("ES", p(a.archive), p(a.root))
        x = b[(b.index.hour * 60 + b.index.minute >= 570) & (b.index.hour < 16)]
        n = pd.Series(1, index=x.index.strftime("%Y-%m-%d")).groupby(level=0).size()
        days = sorted(d for d in n.index[n >= 200] if a.since <= d <= a.until)
        bars, g = {}, {}
        for d in days:
            bars[d] = am.load_bars(d, p(a.archive), rec=p(a.root))
            q = am.load_greeks(d, p(a.root))
            g[d] = lv.with_levels(q if len(q) else None, lv.frame(bars[d], d, p(a.root)))
    with ProcessPoolExecutor(a.workers) as ex:
        t = pd.concat([x for x in ex.map(_day, [(d, bars[d], g[d], models) for d in days]) if len(x)], ignore_index=True)
    t["rule"] = t.model_id.map(rule)
    W = {"picked 14-15 Dec": [d for d in days if d in ("2026-12-14", "2026-12-15")], "after": [d for d in days if d > "2026-12-15"], "before": [d for d in days if d < "2026-12-14"]}
    pd.set_option("display.width", 260, "display.max_columns", 30, "display.max_colwidth", 60)
    print(f"{len(models)} sized models, {len(set(rule.values()))} rules on {len(set(k.split('|')[0] for k in models))} base settings; {len(t):,} trades; $ per trade are per contract")
    for name, w in W.items():
        rows = []
        for r, x in t[t.day.isin(w)].groupby("rule"):
            z = compare(x, w)
            if z["sized_up"]:
                gains = [compare(y, w).get("gain") for _, y in x.groupby("model_id")]
                gains = [q for q in gains if q is not None]
                k = x.model_id.nunique()
                rows.append({"rule": r, "bases": k, **{q: v / k if q in ("trades", "flat", "gain", "dd_flat", "dd_sized") else v for q, v in z.items()}, "bases_better": f"{sum(q > 0 for q in gains)}/{len(gains)}"})
        print(f"\n{name}: {len(w)} sessions; averages per base setting")
        print(pd.DataFrame(rows).drop(columns=["dd_flat", "dd_sized"]).sort_values("gain", ascending=False).round(2).to_string(index=False) if rows else "no trade sized up")
    unseen = W["after"] + W["before"]
    rows = []
    for k, x in t.groupby("model_id"):
        z, u = compare(x, [d for d in days if d >= "2026-12-14"]), compare(x, sorted(unseen))
        if z["sized_up"]:
            y = x[x.day >= "2026-12-14"]
            rows.append({"model": k, "rule": rule[k], "trades": len(y), "win": (y.usd > 0).mean(), "long": (y.side == "long").mean(), "pf": y.usd.clip(lower=0).sum() / max(-y.usd.clip(upper=0).sum(), 1e-9), "net_1_contract": z["flat"],
                         "net_sized": y.usd.sum(), "dd_sized": sz.drawdown(y.sort_values("exit_t").usd.to_numpy()), "dd_1_contract": sz.drawdown((y.sort_values("exit_t").usd / y.sort_values("exit_t")["size"]).to_numpy()), "gain": z["gain"], "unseen_gain": u.get("gain", np.nan)})
    r = pd.DataFrame(rows)
    r["net_per_dd"], r["flat_per_dd"] = r.net_sized / r.dd_sized.abs().clip(lower=2000), r.net_1_contract / r.dd_1_contract.abs().clip(lower=1000)
    print("\nbest sized models from 14 Dec, by net per $ of drawdown"); print(r.sort_values("net_per_dd", ascending=False).head(15).round(2).to_string(index=False))
    print("\nB03202 with every rule"); print(r[r.model.str.startswith("B03202")].sort_values("gain", ascending=False).round(2).to_string(index=False))
    print(f"\nsized better per $ of drawdown than its own one-contract trades: {(r.net_per_dd > r.flat_per_dd).sum()} of {len(r)}; gain > 0 from 14 Dec {(r.gain > 0).mean():.0%}, on unseen days {(r.unseen_gain > 0).mean():.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
