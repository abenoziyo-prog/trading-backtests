"""Build the NQ VWAP section of the model library: every distinct setting that made money over the last 18 months.

    python scripts/build_vwap_library.py --bars FILE [FILE ...] --volume-from NQ_FILE [--end 2026-12-23] [--min-trades 60]

ari's five strategies (quant.live.vwap_plans) add one model per rule and direction: the sizes and weekday setting with
the best profit for its drawdown.

Same rule as scripts/build_library.py: a positive total after costs, one model per distinct list of daily results.
Writes envs/nq-vwap-library/library.csv.gz (tracked in git, read by scripts/algo_track.py --library).

    python scripts/build_vwap_library.py --bars FILE ... --volume-from NQ_FILE --history 2018-01-01

adds what each library model made from that date up to the start of its 18 months: net_before, years_up_before and
years_before (calendar years, the last one partial). The models were not chosen on those days.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import algo_vwap as A  # noqa: E402
import algo_vwap_models as S  # noqa: E402
from quant.live import soft_lock as sl  # noqa: E402
from quant.live import vwap_library as L  # noqa: E402
from quant.live import vwap_models as m  # noqa: E402
from quant.live import vwap_plans as pl  # noqa: E402
from quant.live import vwap_retest as v  # noqa: E402


_T = None


def _best_sizes(q) -> list:
    """The best profitable size and weekday setting of one plan for each direction, with its results."""
    t, out = _T.trades(q), []
    for sd in pl.SIDES:
        best = None
        for z in pl.SIZES:
            for w in pl.SLOWS:
                r = pl.Sized(q, z, w, sd)
                x = pl.price(t, r, _T.slow)
                net = x[0].sum()
                if net <= 0 or x[1].sum() < _T.min_trades:
                    continue
                score = net / max(-A.dd(x[0]), L.DD_FLOOR)
                if best is None or score > best[0]:
                    best = score, r, x
        if best:
            out.append(best[1:])
    return out


def build(b: pd.DataFrame, end: str, min_trades: int, extra: list, procs: int = 4) -> pd.DataFrame:
    cut = {n: str((pd.Timestamp(end) - pd.DateOffset(months=n) + pd.Timedelta(days=1)).date()) for n in (6, 12, 18)}
    b = b[(b.index >= pd.Timestamp(cut[18], tz=v.NY) - pd.Timedelta(days=45)) & (b.index < pd.Timestamp(end, tz=v.NY) + pd.Timedelta(days=1))]
    S._BARS, S._MK = m.Bars(b, cut[18]), v.NQ
    day = S._BARS.day
    A._D, A._MK = [d for d in v.make_days(b) if d.day in set(day)], v.NQ
    global _T
    _T = pl.Table(A._D)
    _T.min_trades = min_trades
    Q = [q for k in pl.plans().values() for q in k]
    G, H = m.grid(), v.grid() + extra
    rows, P, C, W = [], [], [], []
    def add(kind, r, side, x):
        if x[1].sum() >= min_trades and x[0].sum() > 0:
            rows.append((kind, r, side)); P.append(np.asarray(x[0], np.float32)); C.append(int(x[1].sum())); W.append(int(np.sum(x[2])))
    with S.FORK.Pool(procs) as p:
        for r, (a, c) in zip(G, p.imap(S._one, G, chunksize=32)):
            for side, x in zip(S.SIDES, (a, c, a + c)):
                add("band", r, side, x)
        for r, x in zip(H, p.imap(A._grid, H, chunksize=16)):
            add("retest", r, r.side, x)
        for best in p.imap(_best_sizes, Q, chunksize=16):
            for r, x in best:
                add("plan", r, r.side, x)
        for e in sl.load().values():                       # the soft-locked sizes stay in the library as they are
            if e["engine"] == "vwap" and e["model"][0] == "plan":
                r = e["model"][1]
                add("plan", r, r.side, _T.run(r))
    P = np.stack(P)
    print(f"{3 * len(G) + len(H) + len(Q) * len(pl.SIDES) * len(pl.SIZES) * len(pl.SLOWS):,} settings, {len(P):,} profitable over 18 months with at least {min_trades} trades")
    _, first, inv = np.unique(P.round(2), axis=0, return_index=True, return_inverse=True)
    same = np.bincount(inv.ravel())[inv.ravel()]
    keep = np.sort(first)
    P = P[keep]
    dd = np.array([A.dd(x) for x in P])
    net = P.sum(1)
    q = {n: day >= cut[n] for n in cut}
    blocks = [day < cut[12], (day >= cut[12]) & (day < cut[6]), day >= cut[6]]
    ratio = net / np.maximum(-dd, L.DD_FLOOR)
    cl, lead = L.cluster(P, ratio)
    spec = [L.spec_of(*rows[i]) for i in keep]
    lib = pd.DataFrame(dict(library_id=[L.lib_id(s) for s in spec], market="NQ", family=[L.family(*rows[i][:2]) for i in keep], side=[rows[i][2] for i in keep],
                            trades_18m=[C[i] for i in keep], win_18m=[round(W[i] / C[i], 3) for i in keep],
                            **{f"net_{n}m": P[:, q[n]].sum(1).round(2) for n in (6, 12, 18)}, t_18m=S.tstats(P).round(2), max_dd_18m=dd.round(2), ratio=ratio.round(2),
                            up_in_every_half_year=np.all([P[:, k].sum(1) > 0 for k in blocks], axis=0), cluster=cl, leader=lead, same_results=same[keep],
                            picked_through=end, rules=[L.words(*rows[i]) for i in keep], spec=spec))
    assert lib.library_id.is_unique
    return lib.sort_values("ratio", ascending=False, ignore_index=True)


_RUN = None


def _one_model(spec: str) -> np.ndarray:
    return _RUN.run(*L.from_spec(spec))[0]


def history(lib: pd.DataFrame, b: pd.DataFrame, start: str, procs: int = 4) -> pd.DataFrame:
    """The library with each model's result from `start` to the day before its 18 months."""
    global _RUN
    cut = pd.Timestamp(lib.picked_through.min()) - pd.DateOffset(months=18) + pd.Timedelta(days=1)
    _RUN = L.Runner(b[b.index < cut.tz_localize(v.NY)], start)
    with S.FORK.Pool(procs) as p:
        P = np.stack(p.map(_one_model, lib.spec, chunksize=32))
    yr = np.array([d[:4] for d in _RUN.day])
    Y = np.stack([P[:, yr == y].sum(1) for y in np.unique(yr)], 1)
    print(f"{len(_RUN.day):,} sessions {_RUN.day[0]} to {_RUN.day[-1]}: {(P.sum(1) > 0).mean():.0%} of {len(lib):,} models made money")
    return lib.assign(net_before=P.sum(1).round(2), years_up_before=(Y > 0).sum(1), years_before=Y.shape[1])


# frozen from the 10:00 probability model (scripts/algo_vwap_clock.py): at 10:30 the chance of a retest by 12:00 is worth
# taking when price is 1 to 2 SD away; the clock is the exit
CLOCK = [v.Rule("back", 30, bd, st, tg, 149, "both") for bd in ((0.0, 2.0), (1.0, 2.0)) for st in (0.5, 1.0, 1.5, 2.0, 0.0) for tg in (1.0, 0.5)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bars", nargs="+", required=True)
    ap.add_argument("--volume-from", nargs="+", required=True)
    ap.add_argument("--end", default="2026-12-23")
    ap.add_argument("--min-trades", type=int, default=60)
    ap.add_argument("--history", metavar="FROM")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default=str(L.PATH))
    a = ap.parse_args(argv)
    b = A.with_volume(A.read(a.bars), A.read(a.volume_from))
    save(history(L.load(Path(a.out)), b, a.history, a.procs) if a.history else build(b, a.end, a.min_trades, extra(), a.procs), Path(a.out))
    return 0


def extra() -> list:
    have = set(v.grid())
    return [r for r in CLOCK if r not in have]


def save(lib: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lib.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0} if str(path).endswith(".gz") else None)
    print(f"{len(lib):,} distinct models in {lib.cluster.nunique():,} clusters, {int(lib.up_in_every_half_year.sum()):,} up in every half year -> {path}")
    print(lib.groupby("family").agg(models=("net_18m", "size"), best=("net_18m", "max"), median=("net_18m", "median")).round(0).to_string())


if __name__ == "__main__":
    sys.exit(main())
