"""Higher-timeframe candle filter over many days: take a model's trade only when the 1h / 2h / 4h candles agree with
it (short when they are all red, long when they are all green), on the entries of the top algo models.

    python scripts/fetch_es_history.py                                   # once: ~30 days of 1-min ES from Yahoo
    python scripts/htf_study.py --models reports/algo/2026-12-14/top_models.csv
    python scripts/htf_study.py --demo                                   # SYNTHETIC bars, to see the output

Writes reports/htf/htf_study_<first>_<last>.csv, one comma-separated file for Google Sheets, in sections:
  SUMMARY; CANDLE ALIGNMENT (per filter: share of session minutes aligned red / green / mixed, and the ES move over the
  next 60 minutes when aligned: does the regime point the right way at all?); FILTER TYPES (each filter across the
  models: gain over the same model without it, drawdown change, trades per day); BEST FILTER PER MODEL (vs the model
  unfiltered, with its own exit and with the range exit from the exit study); ALL RESULTS; DAILY PnL.

Filters: 1h, 2h, 4h and the combos 2h+1h, 4h+1h, 4h+2h, 4h+2h+1h, each read two ways: "closed" = the last finished
candle, "live" = the candle still forming (price vs its open). Each is applied to the model with its own exit, with
its own exit plus a flip exit (close when all the candles turn the other colour), and with the range exit (take profit
1 x the prior-10-day range from VWAP, no stop).

Honesty: the entries were picked on one day (2026-12-14), so every other day is out-of-sample for them; the filter is
picked here on all days (in-sample). Models with greek filters are left out (greeks exist only from 2026-12-14).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from quant.live import algo_models as am  # noqa: E402
from quant.live import exit_study as es  # noqa: E402
from quant.live import htf_study as hs  # noqa: E402
from exit_study import load, pick_models, write_sections  # noqa: E402

N_MODELS = 10


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", default="data/yahoo")
    ap.add_argument("--file", default="ES_hist_1min.parquet")
    ap.add_argument("--models", default="reports/algo/2026-12-14/top_models.csv")
    ap.add_argument("--n", type=int, default=N_MODELS, help="top models (no greek filters) whose entries are used")
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--to", dest="end", default=None)
    ap.add_argument("--account", type=float, default=25_000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args(argv)

    if a.demo:
        bars = es.synthetic_days()
        models = {"D1": am.Model("swing", tf=5, ma="wma", lens=(5, 13, 34), side="both", exit="fast_mid"),
                  "D2": am.Model("pullback", lens=(5, 13, 34), side="both", level="fast", tp_sd=3.0, stop="vwap", exit="none"),
                  "D3": am.Model("stack_vwap", lens=(9, 21, 50), exit="bull_stack")}
    else:
        arch = Path(a.archive) if Path(a.archive).is_absolute() else ROOT / a.archive
        bars = load(arch, a.file)
        mp = Path(a.models) if Path(a.models).is_absolute() else ROOT / a.models
        models = pick_models(mp, a.n)
    days = es.sessions(bars)
    days = [d for d in days if (a.start is None or d >= a.start) and (a.end is None or d <= a.end)]
    if not days:
        print("no full cash sessions in the data")
        return 1
    nv = len(hs.variants(next(iter(models.values()))))
    print(f"{len(days)} sessions {days[0]} .. {days[-1]}; {len(models)} models x {nv} versions ...")
    align = hs.alignment(bars, days)
    res, daily = es.study(bars, days, models, variants_fn=hs.variants)
    res = res.drop(columns=[c for c in ("original_total_usd", "gain_vs_original_usd", "original_max_dd_usd",
                                        "share_days_beat_original") if c in res])
    res = res.rename(columns={"mode": "base", "exit": "filter"})
    daily = daily.rename(columns={"mode": "base", "exit": "filter"}).drop(columns=["original_usd"], errors="ignore")
    types = hs.filter_types(res.rename(columns={"base": "mode", "filter": "exit"})).rename(columns={"mode": "base", "exit": "filter"})
    unf = res[res["filter"] == "none"].set_index(["model_id", "base"]).total_usd
    res["unfiltered_usd"] = [unf.get((m, b if b != "own exit + flip exit" else "own exit"), float("nan"))
                             for m, b in zip(res.model_id, res.base)]
    res["gain_vs_unfiltered_usd"] = (res.total_usd - res.unfiltered_usd).round(2)
    res["rule"] = res["filter"].map(lambda f: "no filter" if f == "none" else hs.label(f))
    desc = {mid: am.describe(m) for mid, m in models.items()}
    res["model"] = res.model_id.map(desc)
    res["return_pct_of_account"] = (res.total_usd / a.account * 100).round(2)
    filt = res[res["filter"] != "none"].sort_values("total_usd", ascending=False).drop_duplicates("model_id")
    plain = res[res["filter"] == "none"]
    bm = pd.concat([plain, filt]).sort_values(["model_id", "filter", "base"])
    keep = set(zip(bm.model_id, bm.base, bm["filter"]))
    dd = daily[[k in keep for k in zip(daily.model_id, daily.base, daily["filter"])]].sort_values(["model_id", "base", "filter", "day"])

    out = Path(a.out) if a.out else ROOT / "reports" / "htf"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"htf_study_{days[0]}_{days[-1]}{'-DEMO' if a.demo else ''}.csv"
    summ = pd.DataFrame([("Sessions", f"{len(days)} ({days[0]} .. {days[-1]})"), ("Models (entries)", ", ".join(models)),
                         ("Filters tested", f"{len(hs.FILTERS)} (1h, 2h, 4h and combos; closed or live candles) x 3 bases"),
                         ("Candles", "1h on the hour; 2h and 4h anchored at the 18:00 Globex open (4h: 18, 22, 02, 06, 10, 14)"),
                         ("Account $", f"{a.account:.0f}"), ("Costs", am.Costs().label),
                         ("Sample", "entries picked on 2026-12-14 (other days out-of-sample for them); filters picked "
                                    "here on all days (in-sample)"),
                         ("Synthetic", "YES - demo data" if a.demo else "no")], columns=["Item", "Value"])
    write_sections(f, [
        ("SUMMARY", summ),
        ("CANDLE ALIGNMENT: share of session minutes aligned, and the ES move over the next 60 min when aligned "
         "(edge_pts = average points in the candles' direction)", align),
        ("FILTER TYPES across the models (gain and drawdown change vs the same model without a filter; drawdown "
         "change > 0 = smaller drawdown)", types),
        ("BEST FILTER PER MODEL (with the unfiltered model for comparison)", bm),
        ("ALL RESULTS: model x base x filter, totals over the days", res),
        ("DAILY PnL OF THE ROWS IN 'BEST FILTER PER MODEL'", dd),
    ])
    pd.set_option("display.width", 220)
    print(align.to_string(index=False) if len(align) else "")
    print(types.head(15).to_string(index=False) if len(types) else "")
    print(f"\nGoogle Sheets file: {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
