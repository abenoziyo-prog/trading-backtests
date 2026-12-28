"""Stress test of one frozen VWAP model (default: the leader of scripts/algo_vwap_models.py).

    python scripts/algo_vwap_stress.py --bars FILE [FILE ...] --volume-from NQ_FILE [--market NQ] [--start 2018-01-01] [--spec JSON --side both]

Prints: results by period and year, long and short, by entry hour and exit; every setting that differs in one parameter;
extra slippage; trades a day; the result without the best days; a yearly and quarterly count; and the same trades with
a fixed $ risk per trade in micro contracts, which is what stops one high-volatility year from dominating.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import algo_vwap as A  # noqa: E402
from quant.live import vwap_models as m  # noqa: E402
from quant.live import vwap_retest as v  # noqa: E402

LEADER = m.Spec("ride", level=1.0, ema="5m", vol="falling", stop=2.0, target="r2")


def trades(B, r, side, mk, cap=2) -> pd.DataFrame:
    log = []
    for s, w in (("long", B.long), ("short", B.short)):
        if side in (s, "both"):
            m.run_side(w, r, mk, cap, log)
    t = pd.DataFrame(np.concatenate(log) if log else np.zeros((0, 7)), columns=["d", "i", "j", "side", "entry", "risk", "usd"])
    t["day"] = B.day[t.d.astype(int)]
    return t.sort_values(["d", "i"], ignore_index=True)


def daily(B, t, col="usd") -> np.ndarray:
    return np.bincount(t.d.astype(int), t[col], minlength=len(B.day))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bars", nargs="+", required=True)
    ap.add_argument("--volume-from", nargs="+", required=True)
    ap.add_argument("--volume-series")
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--market", choices=["NQ", "ES"], default="NQ")
    ap.add_argument("--spec")
    ap.add_argument("--side", default="both")
    ap.add_argument("--risk", type=float, default=500.0, help="$ risked per trade in the micro contract test")
    ap.add_argument("--out", help="folder for trades.csv")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    mk = getattr(v, a.market)
    b = A.with_volume(A.read(a.bars), A.read(a.volume_from))
    if a.volume_series:
        s = A.read([a.volume_series]).volume.reindex(b.index)
        good = (s > 0).groupby(b.index.normalize()).transform("sum") >= 380
        b["volume"] = np.where(good, s.fillna(0), b.volume)
    b = b[b.index >= pd.Timestamp(a.start, tz=v.NY) - pd.Timedelta(days=45)]
    B = m.Bars(b, a.start)
    r = m.Spec(**json.loads(a.spec)) if a.spec else LEADER
    day, yr = B.day, pd.Series(B.day).str[:4].to_numpy()
    P = {"search": day < "2024", "confirm": (day >= "2024") & (day < "2026"), "final": day >= "2026", "all": day > ""}

    def line(name, x, n=None):
        d = dict(what=name) | ({"trades": n} if n is not None else {})
        for k, q in P.items():
            if q.sum() > 2:
                d |= {f"net_{k}": round(x[q].sum()), f"t_{k}": round(A.tstat(x[q]), 2)}
        return d | {"max_dd": round(A.dd(x)), "years_up": f"{sum(x[yr == y].sum() > 0 for y in set(yr))}/{len(set(yr))}"}
    show = lambda title, rows: print(f"\n{title}\n" + pd.DataFrame(rows).to_string(index=False))

    t = trades(B, r, a.side, mk)
    x = daily(B, t)
    print(f"{a.market} {len(day)} sessions {day[0]} to {day[-1]}\n{m.words(r, a.side)}")
    show("overall", [line("both sides", x, len(t))] + [line(n, daily(B, t[t.side == s]), int((t.side == s).sum())) for n, s in (("long", 1), ("short", -1))])
    hold = (t.j - t.i + 1)
    print(f"wins {np.mean(t.usd > 0):.0%}, average win {t.usd[t.usd > 0].mean():,.0f}, average loss {t.usd[t.usd <= 0].mean():,.0f}, median hold {hold.median():.0f} minutes, "
          f"risk per trade median {t.risk.median() * mk.point:,.0f} (2026: {t.risk[t.day >= '2026'].median() * mk.point:,.0f}); worst day {x.min():,.0f}; "
          f"without the best 5 / 10 / 20 days: " + " / ".join(f"{np.sort(x)[:-k].sum():,.0f}" for k in (5, 10, 20)))
    q = pd.Series(x, pd.PeriodIndex(day, freq="Q")).groupby(level=0).sum()
    mo = pd.Series(x, pd.PeriodIndex(day, freq="M")).groupby(level=0).sum()
    print(f"quarters up {np.mean(q > 0):.0%} of {len(q)}, months up {np.mean(mo > 0):.0%} of {len(mo)}")
    hr = 9 + (t.i + 30) // 60
    show("by entry hour", [line(f"{int(h)}:00", daily(B, t[hr == h]), int((hr == h).sum())) for h in sorted(set(hr))])
    show("extra slippage per trade (ticks each side)", [line(f"+{k}", daily(B, t.assign(usd=t.usd - 2 * k * mk.tick * mk.point)), len(t)) for k in (1, 2, 4)])
    show("most trades a day per side", [line(str(k), daily(B, u), len(u)) for k in (1, 2, 3, 5) for u in [trades(B, r, a.side, mk, k)]])

    G = set(m.grid())
    rows = [line("AS CHOSEN", x, len(t))]
    for f in fields(m.Spec)[1:]:
        for val in sorted({getattr(g, f.name) for g in G if g.family == r.family}, key=str):
            g = replace(r, **{f.name: val})
            if g != r and g in G:
                u = trades(B, g, a.side, mk)
                rows.append(line(f"{f.name} = {val}", daily(B, u), len(u)))
    show("one parameter changed at a time", rows)

    # micro contracts: a tenth of the point value; $0.75 a side assumed for commission and fees
    n = np.floor(a.risk / (t.risk * mk.point / 10))
    gross = (t.usd + 2 * mk.commission) / 10
    t["micro_n"], t["micro_usd"] = n, n * (gross - 1.5)
    y = daily(B, t, "micro_usd")
    show(f"fixed risk of ${a.risk:,.0f} a trade in micro contracts (skipped when one micro risks more)", [line("fixed risk", y, int((n > 0).sum()))])
    print("by year:", {k: round(y[yr == k].sum()) for k in sorted(set(yr))}, f"worst day {y.min():,.0f}")
    print("one contract by year:", {k: round(x[yr == k].sum()) for k in sorted(set(yr))})
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        t["entry_time"] = [f"{(570 + int(i)) // 60:02d}:{(570 + int(i)) % 60:02d}" for i in t.i]
        t.drop(columns="d").round(2).to_csv(Path(a.out) / "trades.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
