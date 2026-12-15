"""Dynamic exits over many days: ATR trailing stops, SD trailing / band-step stops, take profit at a distance from
VWAP (in SDs, or as a share of the typical daily range), and profit giveback, on the entries of the top algo models.

    python scripts/fetch_es_history.py                                   # once: ~30 days of 1-min ES from Yahoo
    python scripts/exit_study.py --models reports/algo/2026-12-14/top_models.csv
    python scripts/exit_study.py --demo                                  # SYNTHETIC bars, to see the output

Writes reports/exits/exit_study_<first>_<last>.csv, one comma-separated file for Google Sheets, in sections:
  SUMMARY; CALIBRATION (percentiles over the days of the cash range, ATR(14) on 1- and 5-min bars, VWAP SD, and the
  furthest ES went from VWAP in SDs / 5-min ATRs / share of the day's range); BAND TOUCHES (per 1/2/3 SD band above
  and below VWAP: share of days touched, and after the first touch, how often price came back to VWAP vs went on to
  the next band); CALIBRATION PER DAY; EXIT TYPES (each exit across the models: median gain over the model's own exit,
  share of models improved, drawdown change); BEST EXIT PER MODEL; ALL RESULTS (model x exit, totals over the days);
  DAILY PnL OF THE BEST EXITS.

Two ways to apply each exit: "add" keeps the model's own exit / stop / target and adds the dynamic one (whichever
comes first); "replace" removes them and uses the dynamic exit alone (plus the 16:00 close).

Honesty: the entries were picked on one day (2026-12-14), so every other day is out-of-sample for them; the exits are
picked here on all days (in-sample). Models with greek filters are left out (greeks exist only from 2026-12-14).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant.live import algo_models as am  # noqa: E402
from quant.live import exit_study as es  # noqa: E402

N_MODELS = 10


def load(archive: Path, name: str) -> pd.DataFrame:
    f = archive / name
    if not f.exists():
        alt = archive / "ES_1min.parquet"
        if not alt.exists():
            raise FileNotFoundError(f"{f} not found: run scripts/fetch_es_history.py first")
        print(f"{f.name} not found, using {alt.name}")
        f = alt
    b = pd.read_parquet(f)
    idx = b.index if b.index.tz is not None else b.index.tz_localize(am.NY)
    b.index = idx.tz_convert(am.NY) + pd.Timedelta(minutes=1)       # bar END
    b.index.name = "t_ny"
    return b[["open", "high", "low", "close", "volume"]].astype(float).sort_index()


def pick_models(path: Path, n: int) -> dict:
    t = pd.read_csv(path)
    if "spec" not in t:
        raise SystemExit(f"{path} has no `spec` column: re-run scripts/algo_sweep.py with the current version first")
    t = t[(t.get("greek_filter", "none").fillna("none") == "none") & (t.get("greek_exit", "none").fillna("none") == "none")]
    t = t[t.trades > 0].sort_values("net_usd", ascending=False)
    if "description" in t:
        t = t.drop_duplicates(["net_usd", "trades", "family"])
    return {r.model_id: am.from_spec(r.spec) for r in t.head(n).itertuples()}


def write_sections(path: Path, sections) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        for i, (title, df) in enumerate(sections):
            if i:
                w.writerow([])
            w.writerow([title])
            if df is None or df.empty:
                w.writerow(["(none)"])
                continue
            w.writerow(list(df.columns))
            for row in df.itertuples(index=False):
                w.writerow(["" if (isinstance(v, float) and np.isnan(v)) else v for v in row])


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
                  "D2": am.Model("pullback", lens=(5, 13, 34), level="fast", tp_sd=3.0, stop="vwap", exit="none"),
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
    print(f"{len(days)} sessions {days[0]} .. {days[-1]}; {len(models)} models x {len(es.variants(next(iter(models.values()))))} exits ...")
    cal, touch = es.calibrate(bars, days)
    q, t = es.calibration_summary(cal, touch)
    res, daily = es.study(bars, days, models)
    types = es.exit_types(res)
    desc = {mid: am.describe(m) for mid, m in models.items()}
    res["exit_rule"] = res.exit.map(lambda x: "model's own exit" if x == "none" else am.dexit_words(x))
    res["model"] = res.model_id.map(desc)
    pct = lambda usd: round(usd / a.account * 100, 2)  # noqa: E731
    res["return_pct_of_account"] = res.total_usd.map(pct)
    best = res[res["mode"] != "original"].sort_values("total_usd", ascending=False).drop_duplicates("model_id")
    orig = res[res["mode"] == "original"]
    bm = pd.concat([orig, best]).sort_values(["model_id", "mode"])
    keep = set(zip(best.model_id, best["mode"], best.exit)) | set(zip(orig.model_id, orig["mode"], orig.exit))
    dd = daily[[k in keep for k in zip(daily.model_id, daily["mode"], daily.exit)]].sort_values(["model_id", "mode", "day"])

    out = Path(a.out) if a.out else ROOT / "reports" / "exits"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"exit_study_{days[0]}_{days[-1]}{'-DEMO' if a.demo else ''}.csv"
    summ = pd.DataFrame([("Sessions", f"{len(days)} ({days[0]} .. {days[-1]})"), ("Models (entries)", ", ".join(models)),
                         ("Exits tested", f"{len(es.EXITS) - 1} dynamic exits x 2 modes (add / replace) + the model's own"),
                         ("Account $", f"{a.account:.0f}"), ("Costs", am.Costs().label),
                         ("Sample", "entries picked on 2026-12-14 (other days out-of-sample for them); exits picked here "
                                    "on all days (in-sample)"),
                         ("Synthetic", "YES - demo data" if a.demo else "no")], columns=["Item", "Value"])
    write_sections(f, [
        ("SUMMARY", summ),
        ("CALIBRATION: percentiles over the days", q),
        ("BAND TOUCHES: VWAP SD bands, share of days touched; after the first touch, share that came back to VWAP / "
         "went on to the next band the same day", t),
        ("CALIBRATION PER DAY", cal),
        ("EXIT TYPES across the models (gain and drawdown change vs each model's own exit; drawdown change > 0 = "
         "smaller drawdown)", types),
        ("BEST EXIT PER MODEL (with the model's own exit for comparison)", bm),
        ("ALL RESULTS: model x exit, totals over the days", res),
        ("DAILY PnL OF THE ROWS IN 'BEST EXIT PER MODEL'", dd),
    ])
    pd.set_option("display.width", 220)
    print(q.to_string(index=False) if len(q) else "")
    print(t.to_string(index=False) if len(t) else "")
    print(types.head(12)[["mode", "exit", "models", "share_models_improved", "median_gain_usd",
                          "median_drawdown_change_usd"]].to_string(index=False) if len(types) else "")
    print(f"\nGoogle Sheets file: {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
