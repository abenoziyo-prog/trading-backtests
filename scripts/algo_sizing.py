"""Dynamic sizing study on the two years of one-contract trades from scripts/algo_sizing_trades.py (see quant.live.sizing).

    python scripts/algo_sizing.py --out reports/algo/sizing

Needs data/free: algo_sizing_trades.parquet, algo_sizing_days.parquet, cboe_VIX|VIX9D|VIX1D_daily.csv and
SPX_daily_yahoo.parquet (daily S&P since 1990 for the seasonal averages). Tables written:
  models.csv      each model at a fixed 1 contract
  rules.csv       every rule on every model: flat vs sized at equal average size, by year, t of the daily gain
  chosen.csv      the best rule per variable chosen on one year and scored on the other, and the three combined
  combined.csv    the hypothesis stated in advance: low VIX x busy hours x wide-day calendar, alone and together
  filters.csv     the same variables as on/off filters (no trade outside the condition), 1 contract, by year
  conditions.csv  net $ per trade by VIX third, hour, weekday, month and event day (what the rules rest on)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant.live import sizing as z  # noqa: E402

DATA = ROOT / "data" / "free"
CLOSED = ("2026-11-26",)                 # after the S&P daily file ends: days futures trade but the cash market is shut
ALL = "all 12 together"                   # every model's trades pooled, 1 contract each
PRESET = ("vix_low", "open_close", "season_wide")


def load():
    s = pd.read_parquet(DATA / "algo_sizing_days.parquet")
    s.index = pd.to_datetime(s.day)
    spx = pd.read_parquet(DATA / "SPX_daily_yahoo.parquet")[["open", "high", "low", "close"]]
    spx.index = pd.DatetimeIndex(spx.index).tz_localize(None).normalize()
    keep = s.index.isin(spx.index) | ((s.index > spx.index[-1]) & ~s.index.isin(pd.to_datetime(CLOSED)))
    s = s[keep]                          # US market holidays out
    spx = pd.concat([spx, s.loc[s.index > spx.index[-1], ["open", "high", "low", "close"]]])
    rd = lambda n: pd.read_csv(DATA / f"cboe_{n}_daily.csv", index_col=0, parse_dates=True).close
    f = z.day_features(s, rd("VIX"), rd("VIX9D"), rd("VIX1D"), spx)
    t = pd.read_parquet(DATA / "algo_sizing_trades.parquet")
    t["day"] = pd.to_datetime(t.day)
    t = t[t.day.isin(s.index)].reset_index(drop=True)
    t["t"] = pd.to_datetime(t.entry_t)
    t["bucket"] = z.bucket(t.t)
    t = pd.concat([t, t.assign(model_id=ALL)], ignore_index=True)
    return s, f, t


def multipliers(f: pd.DataFrame, t: pd.DataFrame) -> dict:
    """{rule: (variable, words, multiplier per trade)}."""
    out = {k: (v, w, m.reindex(t.day).to_numpy()) for k, (v, w, m) in z.day_rules(f).items()}
    for k, (w, d) in z.TIME_RULES.items():
        out[k] = ("Time", w, t.bucket.map(lambda b: d.get(b, 1.0)).to_numpy())
    return out


def combine(ms: list[np.ndarray]) -> np.ndarray:
    return np.clip(np.prod(ms, axis=0), z.DOWN, z.UP)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="reports/algo/sizing")
    a = ap.parse_args(argv)
    out = ROOT / a.out if not Path(a.out).is_absolute() else Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s, f, t = load()
    mult = multipliers(f, t)
    year = s.index.year.to_numpy()
    code = pd.Series(range(len(s)), index=s.index)
    t["dc"] = code.reindex(t.day).to_numpy()
    ids = list(dict.fromkeys(t.model_id))
    half = {y: (year == y) for y in (2025, 2026)}

    models, rules, chosen, preset = [], [], [], []
    for k in ids:
        x = t.model_id.to_numpy() == k
        usd, dc = t.usd.to_numpy()[x], t.dc.to_numpy()[x]
        yr = year[dc]
        d = z.daily(usd, dc, len(s))
        models.append(dict(model_id=k, trades=len(usd), net=usd.sum(), cost=len(usd) * 30, per_trade=usd.mean(),
                           max_dd=z.drawdown(d), t=z.tstat(d), days_up=(d > 0).mean(),
                           **{f"net_{y}": d[h].sum() for y, h in half.items()}))

        def ev(m, sel=None):
            sel = np.ones(len(usd), bool) if sel is None else sel
            days = np.unique(dc[sel]) if sel.all() else np.flatnonzero(half[int(yr[sel][0])])
            r = z.score(usd[sel], m[sel], dc[sel], len(s))
            fl, sz = z.daily(usd[sel], dc[sel], len(s)), z.daily(usd[sel] * m[sel] / m[sel].mean(), dc[sel], len(s))
            r["t"] = z.tstat((sz - fl)[days] if not sel.all() else sz - fl)
            return r

        res = {}
        for name, (var, words, m_all) in mult.items():
            m = m_all[x]
            r = ev(m)
            y5, y6 = ev(m, yr == 2025), ev(m, yr == 2026)
            res[name] = dict(model_id=k, variable=var, rule=name, words=words, **r, gain_2025=y5["gain"], t_2025=y5["t"],
                             gain_2026=y6["gain"], t_2026=y6["t"], big_share=float((m > 1).mean()))
            rules.append(res[name])
        # choose on one year, score on the other
        for pick, test in ((2025, 2026), (2026, 2025)):
            best = {}
            for var in ("VIX", "Time", "Season"):
                best[var] = max((r for r in res.values() if r["variable"] == var), key=lambda r: r[f"t_{pick}"])["rule"]
            sel = yr == test
            for var, name in [*best.items(), ("All three", None)]:
                m = mult[name][2][x] if name else combine([mult[n][2][x] for n in best.values()])
                r = ev(m, sel)
                chosen.append(dict(model_id=k, chosen_on=pick, tested_on=test, variable=var,
                                   rule=name or " x ".join(best.values()), **r))
        for var, names in (("VIX", PRESET[:1]), ("Time", PRESET[1:2]), ("Season", PRESET[2:]), ("All three", PRESET)):
            r = ev(combine([mult[n][2][x] for n in names]))
            preset.append(dict(model_id=k, variable=var, rule=" x ".join(names), **r))

    models, rules, chosen, preset = map(pd.DataFrame, (models, rules, chosen, preset))
    # luck check: slide the whole table of day multipliers against the days, same slide for every model, and see how
    # often the best |t| anywhere reaches what we found (keeps the rules' and the models' overlap intact)
    rng = np.random.default_rng(0)
    ids = [k for k in ids if k != ALL]
    D = np.stack([z.daily(t.usd.to_numpy()[t.model_id == k], t.dc.to_numpy()[t.model_id == k], len(s)) for k in ids], 1)
    N = np.stack([np.bincount(t.dc.to_numpy()[t.model_id == k], minlength=len(s)) for k in ids], 1).astype(float)
    R = np.stack([m.reindex(s.index).to_numpy() for _, _, m in z.day_rules(f).values()], 1)

    def tmat(R_):
        w = R_[:, None, :] / ((R_[:, None, :] * N[:, :, None]).sum(0) / N.sum(0)[:, None])[None]
        g = D[:, :, None] * (w - 1)
        sd = g.std(0, ddof=1)
        return np.where(sd > 1e-9, g.mean(0) / np.where(sd > 1e-9, sd, 1) * np.sqrt(len(g)), 0.0)
    obs = tmat(R)
    null = np.array([tmat(np.roll(R, int(k), 0)).max() for k in rng.integers(20, len(s) - 20, 400)])
    luck = dict(best_t=float(obs.max()), p=float((null >= obs.max()).mean()), null_median=float(np.median(null)),
                null_95=float(np.quantile(null, .95)))

    # on/off filters: ari asked for VIX "as a volatility filter"
    dayf = lambda col: f[col].reindex(t.day).to_numpy()
    on = {"no filter": np.ones(len(t), bool), "VIX top third": dayf("vix_pct") > 2 / 3, "VIX not in bottom third": ~(dayf("vix_pct") < 1 / 3),
          "VIX bottom third": dayf("vix_pct") < 1 / 3,
          "entries 09:30-10:30": (t.bucket == "open").to_numpy(), "entries 09:30-11:30": t.bucket.isin(["open", "late morning"]).to_numpy(),
          "no entries after 14:00": ~t.bucket.isin(["afternoon", "close"]).to_numpy(), "skip FOMC days": ~dayf("fomc").astype(bool),
          "calendar bottom third (narrow)": dayf("season_pct") < 1 / 3}
    on["VIX not bottom + no entries after 14:00"] = on["VIX not in bottom third"] & on["no entries after 14:00"]
    on["VIX top + no entries after 14:00"] = on["VIX top third"] & on["no entries after 14:00"]
    filt = []
    for k in ids + [ALL]:
        x = (t.model_id == k).to_numpy()
        for name, ok in on.items():
            d = z.daily((t.usd.to_numpy() * ok)[x], t.dc.to_numpy()[x], len(s))
            filt.append(dict(model_id=k, filter=name, trades=int((ok & x).sum()), net=d.sum(), t=z.tstat(d), max_dd=z.drawdown(d),
                             net_2025=d[half[2025]].sum(), net_2026=d[half[2026]].sum()))
    filt = pd.DataFrame(filt)
    filt.round(2).to_csv(out / "filters.csv", index=False)
    pd.DataFrame([luck]).to_csv(out / "luck.csv", index=False)

    cond = []
    third = lambda p: np.select([p < 1 / 3, p > 2 / 3], ["low", "high"], "middle")
    j = t.join(f, on="day")
    cuts = {"VIX third": third(j.vix_pct), "VIX1D third": third(j.vix1d_pct), "implied/realized third": third(j.iv_rv_pct),
            "entry hour": j.bucket, "weekday": j.t.dt.day_name(), "month": j.t.dt.strftime("%m"),
            "event": np.select([j.fomc, j.cpi, j.jobs, j.opex], ["FOMC", "CPI", "jobs", "OPEX Friday"], "none"),
            "seasonal range third": third(j.season_pct)}
    for name, c in cuts.items():
        g = t.assign(c=np.asarray(c)).groupby(["model_id", "c"]).usd.agg(["size", "mean", "sum"]).reset_index()
        for y in half:
            q = t.assign(c=np.asarray(c))[t.day.dt.year == y].groupby(["model_id", "c"]).usd.sum()
            g[f"net_{y}"] = pd.MultiIndex.from_frame(g[["model_id", "c"]]).map(q)
        cond.append(g.assign(cut=name))
    cond = pd.concat(cond, ignore_index=True)
    for n, df in dict(models=models, rules=rules, chosen=chosen, combined=preset, conditions=cond).items():
        df.round(3).to_csv(out / f"{n}.csv", index=False)

    pd.set_option("display.width", 220, "display.max_rows", 400)
    print(f"{len(s)} sessions {s.day.iloc[0]} to {s.day.iloc[-1]}, {len(t):,} trades, {len(mult)} rules x {len(ids)} models")
    print(models.round(1).to_string(index=False))
    print(rules[rules.model_id == ALL][["rule", "flat", "sized", "gain", "t", "t_2025", "t_2026", "dd_flat", "dd_sized"]].round(1).to_string(index=False))
    print(chosen[chosen.model_id == ALL][["chosen_on", "variable", "rule", "flat", "sized", "gain", "t"]].round(1).to_string(index=False))
    rules, chosen, preset = (df[df.model_id != ALL] for df in (rules, chosen, preset))
    g = rules.groupby(["variable", "rule"], sort=False)
    summ = g.agg(models_helped=("gain", lambda v: int((v > 0).sum())), mean_t=("t", "mean"), max_t=("t", "max"),
                 min_t=("t", "min"), mean_gain=("gain", "mean")).round(2)
    summ["both_years"] = g.apply(lambda q: int(((q.gain_2025 > 0) & (q.gain_2026 > 0)).sum()))
    summ.to_csv(out / "rules_summary.csv")
    print(summ.to_string())
    print("luck check on day rules:", {k: round(v, 3) for k, v in luck.items()})
    print("\nchosen on one year, tested on the other")
    c = chosen.groupby(["chosen_on", "variable"], sort=False)
    print(c.agg(helped=("gain", lambda v: int((v > 0).sum())), mean_gain=("gain", "mean"), mean_t=("t", "mean")).round(2).to_string())
    print("\nstated in advance")
    print(preset.pivot(index="model_id", columns="variable", values="gain").round(0).to_string())
    print(preset.pivot(index="model_id", columns="variable", values="t").round(1).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
