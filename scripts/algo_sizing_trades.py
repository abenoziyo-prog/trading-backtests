"""One-contract trades of the main algo models on every session since December 2024, for the sizing study.

    python scripts/algo_sizing_trades.py [--check FOLDER_WITH_schwab_AND_yahoo_ES_FILES]

Bars: Dukascopy 1-minute S&P 500 (scripts/iv_range_test.py downloads it), read by bar END like the live engine. It has
no real volume, so VWAP uses an estimate from the minute of the day and the bar's range, fitted on the ES files. --check runs the same
models on the real ES bars and volume where both exist and prints how well the trades and daily PnL agree.
Models are the ones the library and tracker lead with; those that need recorded dealer greeks cannot be run here.
Output: data/free/algo_sizing_trades.parquet and algo_sizing_days.parquet.
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant.live import algo_models as am  # noqa: E402
from quant.live import algo_track as at  # noqa: E402
from quant.live import day_models as dm  # noqa: E402
from quant.live import levels as lv  # noqa: E402
from quant.live import model_library as ml  # noqa: E402

FORK = get_context("fork")          # the workers read the bars from this process; macOS would start them empty
NY = am.NY
DATA = ROOT / "data" / "free"
WARM = pd.Timedelta(days=6)           # calendar days of earlier bars: MA warm-up and the prior session's levels


def models() -> dict:
    out = {k: at._base(k) for k in ("B03202", "B04021", "B04022", "B02272", "B03206")}
    for b in ("B01942", "B02936"):
        out[f"{b}|E07"] = dm.stage2({b: at._base(b)})[f"{b}|E07"][1]
    # the two day-search swing models that were up on all 7 days, and three level models that led clusters
    want = {"M-7c35d3c3", "M-0b0b26d6"}
    swings = {k: v[1] for k, v in dm.stage1().items() if v[1].family == "swing" and v[1].tf == 1}
    for m in dm.stage2(swings).values():
        if ml.lib_id(m[1]) in want:
            out[ml.lib_id(m[1])] = m[1]
    pool = ml.pool()
    for k in ("L0054", "L0470", "L0782"):
        out[k] = pool[k][2]
    return out


def fit_volume(es: pd.DataFrame) -> dict:
    """ES volume from what a price-only feed has: the minute of the day and the bar's range, plus how persistent the
    leftover is. log(volume) = profile[minute] + beta * log(range / usual range of that minute). A flat time-of-day
    profile alone makes the VWAP bands too narrow (real volume bunches in the wide bars), so 3 SD targets fill early."""
    x = es[(es.volume > 0) & (es.high > es.low)]
    m = (x.index - pd.Timedelta(minutes=1)).hour * 60 + (x.index - pd.Timedelta(minutes=1)).minute
    lv_, lr = np.log(x.volume), np.log(x.high - x.low)
    pv, pr = lv_.groupby(m).mean(), lr.groupby(m).mean()
    dv, dr = lv_ - pv.reindex(m).to_numpy(), lr - pr.reindex(m).to_numpy()
    beta = float((dv * dr).sum() / (dr * dr).sum())
    fill = lambda p: p.reindex(range(1440)).interpolate(limit_direction="both")
    return dict(pv=fill(pv), pr=fill(pr), beta=beta, r2=float(np.corrcoef(dv, dr)[0, 1] ** 2))


def proxy_volume(b: pd.DataFrame, fit: dict) -> np.ndarray:
    """Estimated volume of bars indexed by bar END (uses only the bar itself)."""
    t = b.index - pd.Timedelta(minutes=1)
    m = t.hour * 60 + t.minute
    lr = np.log((b.high - b.low).clip(lower=0.25))
    return np.exp(fit["pv"].reindex(m).to_numpy() + fit["beta"] * (lr.to_numpy() - fit["pr"].reindex(m).to_numpy()))


def load_dukascopy(fit: dict) -> pd.DataFrame:
    b = pd.concat([pd.read_parquet(f) for f in sorted((DATA / "dukascopy").glob("USA500IDXUSD_*.parquet"))]).sort_index()
    b = b[~b.index.duplicated()].tz_convert(NY)
    b.index = b.index + pd.Timedelta(minutes=1)
    b.index.name = "t_ny"
    b["volume"] = proxy_volume(b, fit)
    return b


def load_es(f: Path) -> pd.DataFrame:
    b = pd.read_parquet(f)[["open", "high", "low", "close", "volume"]].tz_convert(NY)
    b.columns.name = None
    b.index = b.index + pd.Timedelta(minutes=1)
    return b


def real_es(folder: Path) -> pd.DataFrame:
    es, es2 = load_es(folder / "yahoo" / "ES_hist_1min.parquet"), load_es(folder / "schwab" / "ES_1min.parquet")
    return pd.concat([es[es.index < es2.index[0]], es2]).sort_index()


def sessions(b: pd.DataFrame) -> list[str]:
    """Days with a (possibly shortened) cash session: at least 150 bars, the first by 09:32."""
    m = b.index.hour * 60 + b.index.minute
    c = b[(m > 570) & (m <= 960)]
    g = pd.Series(c.index, index=c.index).groupby(c.index.strftime("%Y-%m-%d")).agg(["count", "min"])
    return [d for d, r in g.iterrows() if r["count"] >= 150 and (r["min"].hour, r["min"].minute) <= (9, 32)]


_B: pd.DataFrame | None = None
_M: dict = {}


def _day(day: str):
    t = pd.Timestamp(day, tz=NY)
    b = _B.loc[t - WARM:t + pd.Timedelta(hours=16)]
    f = lv.frame(b, day, None)
    _, tr = am.sweep(b, day, greeks=f, models=list(_M.values()), ids=list(_M))
    cash = b[b.index > t + pd.Timedelta(minutes=570)]
    info = dict(day=day, open=cash.open.iloc[0], high=cash.high.max(), low=cash.low.min(), close=cash.close.iloc[-1],
                last=cash.index[-1], bars=len(cash), asia_hi=f.asia_h.iloc[0], asia_lo=f.asia_l.iloc[0],
                lon_hi=f.lon_h.iloc[0], lon_lo=f.lon_l.iloc[0], on_hi=f.onh.iloc[0], on_lo=f.onl.iloc[0])
    return info, (tr.assign(day=day) if len(tr) else None)


def run(b: pd.DataFrame, days: list[str], ms: dict, procs: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    global _B, _M
    _B, _M = b, ms
    with FORK.Pool(procs) as p:                                  # forked: the workers share the bars
        out = p.map(_day, days, chunksize=4)
    return pd.DataFrame([i for i, _ in out]), pd.concat([t for _, t in out if t is not None], ignore_index=True)


def check(b: pd.DataFrame, folder: Path, ms: dict) -> pd.DataFrame:
    es = real_es(folder)
    days = [d for d in sessions(es) if d in set(sessions(b)) and d >= str((es.index[0] + pd.Timedelta(days=4)).date())]
    _, te = run(es, days, ms)
    _, td = run(b, days, ms)
    x = pd.DataFrame({"es": te.groupby(["model_id", "day"]).usd.sum(), "duka": td.groupby(["model_id", "day"]).usd.sum()})
    x = x.reindex(pd.MultiIndex.from_product([list(ms), days], names=["model_id", "day"])).fillna(0.0)
    g = x.groupby("model_id")
    out = g.sum()
    out["daily_corr"] = g.apply(lambda y: y.es.corr(y.duka))
    out["n_es"], out["n_duka"] = te.groupby("model_id").size(), td.groupby("model_id").size()
    out["days"] = len(days)
    return out.round(2)


# The engine's day runs 09:30 to 16:00. To trade another session its open is moved to 09:30; the 6.5 hours that follow
# are traded with the same rules. The Asia-low filter and the level models are tied to the New York day: left out.
SESSION_SHIFT = {"london": pd.Timedelta(hours=6.5), "asia": pd.Timedelta(hours=13.5)}     # 03:00 and 20:00 New York


def session_models() -> dict:
    out = {k: m for k, m in models().items() if "|" not in k and not k.startswith(("L", "M-"))}
    return out | {k: at._base(k) for k in ("B01942", "B02936")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--es", required=True, help="folder with schwab/ES_1min.parquet and yahoo/ES_hist_1min.parquet")
    ap.add_argument("--check", action="store_true", help="only compare with the real ES bars")
    ap.add_argument("--session", choices=["asia", "london"], help="trade that session instead of New York")
    a = ap.parse_args(argv)
    f = Path(a.es)
    fit = fit_volume(real_es(f))
    print(f"volume model: beta {fit['beta']:.2f}, explains {fit['r2']:.0%} of the volume around its time-of-day average")
    b = load_dukascopy(fit)
    ms = models()
    print(f"{len(ms)} models: {', '.join(ms)}")
    if a.check:
        print(check(b, f, ms).to_string())
        return 0
    if a.session:
        ms = session_models()
        b.index = b.index + SESSION_SHIFT[a.session]
        days = [d for d in sessions(b) if d >= "2025-01-02"]
        _, tr = run(b, days, ms)
        tr.to_parquet(DATA / f"algo_sizing_trades_{a.session}.parquet")
        g = tr.groupby("model_id").usd
        print(f"{a.session}: {len(days)} sessions\n{pd.DataFrame(dict(trades=g.size(), net=g.sum(), per_trade=g.mean())).round(1)}")
        return 0
    days = [d for d in sessions(b) if d >= "2025-01-02"]
    info, tr = run(b, days, ms)
    info.to_parquet(DATA / "algo_sizing_days.parquet")
    tr.to_parquet(DATA / "algo_sizing_trades.parquet")
    s = tr.groupby("model_id").usd.agg(["size", "sum"])
    print(f"{len(days)} sessions {days[0]} to {days[-1]}\n{s.round(0).to_string()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
