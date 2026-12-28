"""Every model we keep, on the recorded sessions: the ES model library and tracker candidates, the NQ VWAP library and
algo-soft-lock, then combinations of up to four of them (one contract each).

    python scripts/algo_all_models.py --since 2026-12-14          # every recorded session from that day
    python scripts/algo_all_models.py --demo                      # SYNTHETIC data

Ranking: net $ after costs / largest drawdown (at least $1,000 per contract), with a minimum number of trades.
Drawdown is on closed trades in time order, so it leaves out open losses. The models were chosen partly on these days:
HOLD OUT picks the ten best on the first half of the sessions and scores them on the second half, FRESH counts only
trades on days a model was not picked on (after its picked_through day, and before 2026-12-14 for ES models).
Writes singles.csv, combos.csv and trades.csv.gz to --out (default reports/algo/all_models).
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from quant.live import algo_models as am  # noqa: E402
from quant.live import algo_track as at  # noqa: E402
from quant.live import algo_twoday as tw  # noqa: E402
from quant.live import levels as lv  # noqa: E402
from quant.live import livedata as ld  # noqa: E402
from quant.live import model_library as ml  # noqa: E402
from quant.live import soft_lock as sl  # noqa: E402
from quant.live import vwap_library as vl  # noqa: E402
from quant.live import vwap_models as m  # noqa: E402
from quant.live import vwap_plans as pl  # noqa: E402
from quant.live import vwap_retest as v  # noqa: E402

SLOTS, FLOOR = 78, 1000.0                         # five-minute blocks of a cash session; $ per contract
ES_PICKED = "2026-12-14"                          # the first day any ES model was picked on
COLS = ["model", "day", "side", "minute", "usd"]


def _es_day(args) -> pd.DataFrame:
    day, bars, greeks, models = args
    ids = list(models)
    _, t = am.sweep(bars, day, greeks=greeks, costs=am.Costs(), models=[models[i] for i in ids], ids=ids)
    if not len(t):
        return pd.DataFrame(columns=COLS)
    x = pd.to_datetime(t.exit_t)
    return pd.DataFrame({"model": t.model_id, "day": day, "side": np.where(t.side == "long", 1, -1), "minute": x.dt.hour * 60 + x.dt.minute - 571, "usd": t.usd})


def nq_trades(R: vl.Runner, kind: str, r, side: str, cache: dict) -> np.ndarray:
    """Rows of (day number, side, minute, net $). The minute is the exit for band models, else the entry."""
    if kind == "band":
        out = []
        for s in ("long", "short"):
            if side in (s, "both"):
                if (r, s) not in cache:
                    log: list = []
                    m.run_side(getattr(R.B, s), r, R.mk, log=log)
                    cache[r, s] = np.concatenate(log)[:, [0, 3, 2, 6]] if log else np.zeros((0, 4))
                out.append(cache[r, s])
        return np.concatenate(out)
    if kind == "retest":
        return np.array([(q, s, i, usd) for q, d in enumerate(R.days) for i, s, usd in v.run_day(d, r, R.mk)], float).reshape(-1, 4)
    if kind == "plan":
        if r.plan not in cache:
            cache[r.plan] = np.array([(q, x[0], x[2], x[3], x[4]) for q, d in enumerate(R.days) for x in pl.run_day(d, r.plan, R.mk)], float).reshape(-1, 5)
        t = cache[r.plan]
        if not len(t):
            return np.zeros((0, 4))
        one = t.copy()
        one[:, 0] = np.arange(len(t))                 # every trade priced on its own
        usd, on, _ = pl.price(one, r, R.plans.slow[t[:, 0].astype(int)], R.mk)
        return np.column_stack([t[:, 0], t[:, 3], t[:, 4], usd])[on > 0]
    usd, on = R._clocked(kind, r)                     # one row a day; a later joining trade is counted with the first
    way = np.array([d.side for d in R.days]) * (1 if kind == "asym" and r.way == "join" else -1)
    k = np.flatnonzero((on > 0) & np.isfinite(usd))
    return np.column_stack([k, way[k], np.full(len(k), 31 + r.at), usd[k]]).astype(float)


def table(t: pd.DataFrame) -> pd.DataFrame:
    """One row per model: trades, win rate, share of longs, profit factor, net $, drawdown on closed trades."""
    t = t.sort_values(["model", "day", "minute"], kind="stable")
    g = t.assign(win=t.usd > 0, long=t.side > 0, up=t.usd.clip(lower=0), down=-t.usd.clip(upper=0)).groupby("model")
    k = g.agg(trades=("usd", "size"), win=("win", "mean"), long=("long", "mean"), up=("up", "sum"), down=("down", "sum"), net=("usd", "sum"))
    c = g.usd.cumsum()
    dd = (c - c.groupby(t.model).cummax().clip(lower=0)).groupby(t.model).min()
    k["pf"] = np.where(k.down > 0, k.up / k.down.where(k.down > 0, 1), np.inf)
    k["dd"] = dd.clip(upper=0)
    d = t.groupby(["model", "day"]).usd.sum()
    k["days_up"], k["days_traded"] = (d > 0).groupby("model").sum(), d.groupby("model").size()
    return k.drop(columns=["up", "down"])


def flows(t: pd.DataFrame, ids: list, days: list) -> np.ndarray:
    """(blocks x models) $ booked per five-minute block."""
    P = np.zeros((len(days) * SLOTS, len(ids)))
    t = t[t.model.isin(set(ids))]
    np.add.at(P, (t.day.map({d: i for i, d in enumerate(days)}).to_numpy() * SLOTS + (t.minute.clip(0, 389) // 5).astype(int).to_numpy(), t.model.map({k: i for i, k in enumerate(ids)}).to_numpy()), t.usd.to_numpy())
    return P


def drawdown(P: np.ndarray) -> np.ndarray:
    c = P.cumsum(0)
    return np.minimum((c - np.maximum(np.maximum.accumulate(c, 0), 0)).min(0), 0)


def score(net, dd, k):
    return net / np.maximum(np.abs(dd), FLOOR * k)


def combine(P: np.ndarray, top: int = 150, corr: float = .5, most: int = 4, beam: int = 400) -> list[tuple[float, tuple]]:
    """[(score, members)]: beam search over sets of 2 to `most` columns whose pairwise correlation stays under `corr`."""
    s = score(P.sum(0), drawdown(P), 1)
    use = np.argsort(-s, kind="stable")[:top]
    Q = P[:, use]
    Z = Q - Q.mean(0)
    Z /= np.maximum(np.linalg.norm(Z, axis=0), 1e-9)
    ok = Z.T @ Z < corr
    front, best = [(i,) for i in range(len(use))], []
    for k in range(2, most + 1):
        sets = sorted({tuple(sorted((*f, j))) for f in front for j in np.flatnonzero(ok[list(f)].all(0))})
        if not sets:
            break
        x = np.array(sets)
        sc = np.concatenate([score(X.sum(0), drawdown(X), k) for a in range(0, len(x), 4000) for X in [Q[:, x[a:a + 4000]].sum(2)]])
        o = np.argsort(-sc, kind="stable")[:beam]
        front = [sets[i] for i in o]
        best += [(float(sc[i]), tuple(int(use[j]) for j in sets[i])) for i in o]
    return sorted(best, key=lambda q: -q[0])


def choose(t: pd.DataFrame, days: list, min_trades: int, n: int = 10, alike: float = .8) -> tuple[pd.DataFrame, list]:
    """The best n of all singles and combinations, skipping one that moves almost like a better one."""
    k = table(t)
    k = k[(k.trades >= min_trades / 2) & (k.net > 0)]              # a member of a combination may trade half as often
    k = k.assign(score=score(k.net, k.dd, 1)).sort_values("score", ascending=False, kind="stable")
    ids = list(k.index)
    if not ids:
        return k, []
    P = flows(t, ids, days)
    _, first = np.unique(P.round(2), axis=1, return_index=True)          # same trades, same results: keep one
    keep = np.sort(first)
    ids, P, k = [ids[i] for i in keep], P[:, keep], k.iloc[keep]
    pool = [(s, (i,)) for i, s in enumerate(k.score) if k.trades.iloc[i] >= min_trades] + combine(P)
    out, seen = [], []
    for s, c in sorted(pool, key=lambda q: -q[0]):
        z = P[:, list(c)].sum(1)
        z = (z - z.mean()) / max(np.linalg.norm(z - z.mean()), 1e-9)
        if all(z @ y < alike for y in seen):
            seen.append(z)
            out.append(tuple(ids[i] for i in c))
        if len(out) == n:
            break
    return k, out


def show(t: pd.DataFrame, picks: list, fresh_from: dict, words: dict) -> pd.DataFrame:
    rows = []
    for c in picks:
        x = t[t.model.isin(c)]
        r = table(x.assign(model="+".join(c))).iloc[0].to_dict() if len(x) else {}
        es = np.array([w.startswith("ES") for w in x.model.map(words)], bool)
        f = x[(x.day > x.model.map(fresh_from)) | (es & (x.day < ES_PICKED))]
        rows.append({"model": " + ".join(c), "contracts": len(c), **r, "fresh_trades": len(f), "fresh_net": f.usd.sum(), "rules": " || ".join(words[i] for i in c)})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="2026-12-14")
    ap.add_argument("--until", default="2099-01-01")
    ap.add_argument("--archive", default="data/schwab")
    ap.add_argument("--root", default="data/schwab/gex_cloud/rec")
    ap.add_argument("--library", default="reports/algo/library/library.csv")
    ap.add_argument("--min-trades", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="reports/algo/all_models")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args(argv)
    p = lambda x: Path(x) if Path(x).is_absolute() else ROOT / x
    es, fresh, words = {}, {}, {}
    if p(a.library).exists():
        lib, es = ml.load_library(p(a.library))
        fresh.update(dict(zip(lib.library_id, lib.picked_through.astype(str))))
    n_lib = len(es)
    es.update({k: x[2] for k, x in at.candidates().items()})
    soft = sl.load()
    es.update({k: e["model"] for k, e in soft.items() if e["engine"] == "algo"})
    if a.demo:
        days = ["2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17"]
        bars, g = tw.synthetic_runs(tuple(days))
        nb = pd.concat([bars[d][bars[d].index.strftime("%Y-%m-%d") == d] for d in days])
        g = {d: lv.with_levels(g[d], lv.frame(bars[d], d, None)) for d in days}
    else:
        raw = {f: ld.bars_1min(f, p(a.archive), p(a.root)) for f in ("ES", "NQ")}
        h = {}
        for f, b in raw.items():
            x = b[(b.index.hour * 60 + b.index.minute >= 570) & (b.index.hour < 16)]
            n = pd.Series(1, index=x.index.strftime("%Y-%m-%d")).groupby(level=0).size()
            h[f] = n[(n.index >= a.since) & (n.index <= a.until)]
        days = sorted(h["ES"].index[h["ES"] >= 200])       # an early close has 210 minutes; the ES models handle it
        print("ES minutes per session:", dict(h["ES"]), "\nNQ minutes per session:", dict(h["NQ"]))
        bars, g = {}, {}
        for d in days:
            bars[d] = am.load_bars(d, p(a.archive), rec=p(a.root))
            q = am.load_greeks(d, p(a.root))
            g[d] = lv.with_levels(q if len(q) else None, lv.frame(bars[d], d, p(a.root)))
            print(f"{d}: greeks on {len(q)} minutes")
        nb = raw["NQ"][["open", "high", "low", "close", "volume"]].astype(float)
        nb.index = nb.index + pd.Timedelta(minutes=1)
        nb = nb[(nb.index >= pd.Timestamp(a.since, tz=am.NY) - pd.Timedelta(days=45)) & (nb.index < pd.Timestamp(min(a.until, "2099-01-01"), tz=am.NY) + pd.Timedelta(days=1))]
    words.update({k: f"ES {am.describe(x)}" for k, x in es.items()})
    with ProcessPoolExecutor(min(a.workers, os.cpu_count() or 1)) as ex:
        parts = list(ex.map(_es_day, [(d, bars[d], g[d], es) for d in days]))
    nlib = vl.load()
    R = vl.Runner(nb, days[0])
    spec = {x.library_id: vl.from_spec(x.spec) for x in nlib.itertuples()} | {k: e["model"] for k, e in soft.items() if e["engine"] == "vwap"}
    fresh.update(dict(zip(nlib.library_id, nlib.picked_through.astype(str))))
    fresh.update({k: "2026-12-15" for k in at.candidates()} | {k: e["in_sample_through"] for k, e in soft.items()})
    words.update({k: f"NQ {vl.words(*x)}" for k, x in spec.items()})
    cache, new = {}, []
    for k, x in spec.items():
        q = nq_trades(R, *x, cache)
        new.append(pd.DataFrame({"model": k, "day": R.day[q[:, 0].astype(int)], "side": q[:, 1].astype(int), "minute": q[:, 2].astype(int), "usd": q[:, 3]}))
    t = pd.concat([x for x in parts + new if len(x)], ignore_index=True)
    all_days = sorted(set(days) | set(R.day))
    print(f"\n{len(es):,} ES models ({n_lib:,} library) on {len(days)} sessions, {len(spec):,} NQ models on {len(R.day)} whole sessions; {len(t):,} trades")
    k = table(t)
    print(f"traded {len(k):,}, made money {int((k.net > 0).sum()):,}, median ${k.net.median():,.0f}")

    pd.set_option("display.width", 300, "display.max_columns", 40, "display.max_colwidth", 400)
    out = p(a.out)
    out.mkdir(parents=True, exist_ok=True)
    singles, picks = choose(t, all_days, a.min_trades)
    r = show(t, picks, fresh, words)
    print(f"\nTOP 10, singles and combinations, at least {a.min_trades} trades"); print(r.drop(columns="rules").round(2).to_string(index=False)); print("\n".join(f"  {i + 1}. {w}" for i, w in enumerate(r.rules)) if len(r) else "none")
    s = show(t, [(i,) for i in singles[singles.trades >= a.min_trades].head(15).index], fresh, words)
    print("\nBEST SINGLE MODELS by the same score"); print(s.drop(columns="rules").round(2).to_string(index=False)); print("\n".join(f"  {i + 1}. {w}" for i, w in enumerate(s.rules)) if len(s) else "none")
    s = show(t, [(i,) for i in k[k.trades >= a.min_trades].sort_values("net", ascending=False).head(10).index], fresh, words)
    print("\nMOST NET $"); print(s.drop(columns="rules").round(2).to_string(index=False)); print("\n".join(f"  {i + 1}. {w}" for i, w in enumerate(s.rules)) if len(s) else "none")
    print("\nSOFT LOCKS"); print(show(t, [(i,) for i in soft], fresh, words).drop(columns="rules").round(2).to_string(index=False))
    if len(all_days) >= 4:
        a1, a2 = all_days[:len(all_days) // 2], all_days[len(all_days) // 2:]
        _, early = choose(t[t.day.isin(a1)], a1, max(a.min_trades // 2, 4))
        e1, e2 = (show(t[t.day.isin(q)], early, fresh, words).drop(columns=["rules", "fresh_trades", "fresh_net"]) for q in (a1, a2))
        print(f"\nHOLD OUT: the ten best on {a1[0]} to {a1[-1]}"); print(e1.round(2).to_string(index=False))
        print(f"... and the same on {a2[0]} to {a2[-1]}"); print(e2.round(2).to_string(index=False))
        print(f"per contract: picked days ${(e1.net / e1.contracts).mean():,.0f}, later days ${(e2.get('net', pd.Series(0.0, e2.index)).fillna(0) / e2.contracts).mean():,.0f}")
    x = pd.DataFrame([{"model": f"long and hold {f}", "net": sum((c.close.iloc[-1] - c.open.iloc[0]) * pt - 5 for d in all_days for c in [b[(b.index > pd.Timestamp(d, tz=am.NY) + pd.Timedelta(hours=9.5)) & (b.index <= pd.Timestamp(d, tz=am.NY) + pd.Timedelta(hours=16))]] if len(c))}
                      for f, pt, b in (("ES", 50, pd.concat(bars.values()).pipe(lambda q: q[~q.index.duplicated()]).sort_index()), ("NQ", 20, nb))])
    print("\n" + x.round(0).to_string(index=False))
    k.join(pd.Series(words, name="rules")).sort_values("net", ascending=False).to_csv(out / "singles.csv")
    r.to_csv(out / "combos.csv", index=False)
    t.to_csv(out / "trades.csv.gz", index=False)
    print(f"files: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
