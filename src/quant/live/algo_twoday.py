"""Several days at once for the algo models: a combined equity curve, and how the entry signals line up with the rate
of change of the dealer greeks.

    runs = algo_twoday.run_days(days, bars, greeks, models)       # trades and minute paths per day
    eq = algo_twoday.equity(runs, ids)                            # minute mark-to-market equity over all the days
    ev = algo_twoday.entry_events(runs, bars, greeks)              # one row per distinct entry, greek features, outcomes
    tables = algo_twoday.greek_entry_tables(ev)                    # buckets, correlations, candidate filters

Greek features at each entry are known at the signal (the close of the bar before the fill), from the greeks
recorded up to then:
  raw z     a greek's change over 1 / 5 / 15 minutes, divided by the spread of that change over the last hour
  resid z   the part of the 5-minute change that ES's own 5-minute move does not explain (rolling one-hour beta):
            the greeks are recomputed at the moving price, so most of their change mirrors price. The residual is
            the part that could carry information of its own (open interest, implied vol, time)
"with" means the greek moved the trade's way (falling for a short), as in the models' greek filters.
Everything is descriptive: two days, a few dozen distinct entries.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.live import algo_combo as combo
from quant.live import algo_models as am

NY = am.NY
SESSION_MIN = combo.SESSION_MIN
GREEKS = ("gamma", "vanna", "vega", "delta", "charm")
WINDOWS = (1, 5, 15)
Z_WINDOW = 60             # minutes of past changes a z-score is measured against
MIN_OBS = 20
HORIZONS = (15, 30, 60)   # minutes after the entry for the forward ES move
THRESHOLDS = (1.0, 1.5, 2.0)
MIN_REMOVED = 3           # a candidate filter must remove at least this many distinct entries


# ---------------------------------------------------------------- models over several days

def run_days(days: list[str], bars: dict, greeks: dict, models: dict, costs: am.Costs = am.Costs()) -> dict:
    """{day: dict(trades=DataFrame, paths={model_id: combo.Path}, res=DataFrame)} for every day."""
    out = {}
    ids = list(models)
    for day in days:
        g = greeks.get(day)
        res, tr = am.sweep(bars[day], day, greeks=g if g is not None and len(g) else None, costs=costs,
                           models=[models[i] for i in ids], ids=ids)
        tfs = {i: models[i].tf for i in ids}
        paths = combo.model_paths(bars[day], day, tr, tfs, costs) if len(tr) else {combo.FLAT: None}
        flat = paths.get(combo.FLAT) or combo.Path(np.zeros(SESSION_MIN), np.zeros(SESSION_MIN), np.zeros(SESSION_MIN + 1))
        for i in ids:
            paths.setdefault(i, flat)
        paths["SHORT_HOLD"] = short_hold_path(bars[day], day, costs)
        # targets fill at the limit with no slippage (as in the trades); the paths charge slippage on every fill
        t0 = pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=9, minutes=30)
        back = {}
        for x in (tr[tr.why == "target"].itertuples() if len(tr) else []):
            k = min(max(0, combo._minute(pd.Timestamp(x.exit_t, tz=NY), t0)), SESSION_MIN - 1)   # where the exit's cost is
            back.setdefault(x.model_id, np.zeros(SESSION_MIN))[k] += costs.slip_pts * am.POINT * costs.contracts
        out[day] = dict(target_rebate=back, trades=tr.assign(day=day) if len(tr) else tr, paths=paths, res=res.assign(day=day))
    return out


def short_hold_path(bars1: pd.DataFrame, day: str, costs: am.Costs = am.Costs()) -> combo.Path:
    """The benchmark: short at the 09:30 open, cover at the 16:00 close."""
    t0 = pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=9, minutes=30)
    b = bars1[(bars1.index > t0) & (bars1.index <= t0 + pd.Timedelta(minutes=SESSION_MIN))]
    if b.empty:
        return combo.Path(np.zeros(SESSION_MIN), np.zeros(SESSION_MIN), np.zeros(SESSION_MIN + 1))
    tr = pd.DataFrame([dict(model_id="SHORT_HOLD", side="short", entry_t=f"{b.index[0]:%Y-%m-%d %H:%M}",
                            entry=b.open.iloc[0] - costs.slip_pts, exit_t=f"{b.index[-1]:%Y-%m-%d %H:%M}",
                            exit=b.close.iloc[-1] + costs.slip_pts, why="close")])
    return combo.model_paths(bars1, day, tr, {"SHORT_HOLD": 1}, costs)["SHORT_HOLD"]


def equity(runs: dict, ids: list[str], costs: am.Costs = am.Costs()) -> pd.DataFrame:
    """Minute mark-to-market equity ($, after costs, 1 contract unless costs say otherwise) of each model, the days
    joined end to end. Columns: day, minute, time ('MM-DD HH:MM', minute END), one column per model id."""
    unit = combo._unit(costs) * costs.contracts
    parts, carry = [], {i: 0.0 for i in ids}
    for day, r in runs.items():
        t0 = pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=9, minutes=30)
        cols = {}
        for i in ids:
            p = r["paths"][i]
            flow = p.inc * am.POINT * costs.contracts - p.fills[:SESSION_MIN] * unit
            flow[-1] -= p.fills[SESSION_MIN] * unit
            flow = flow + r.get("target_rebate", {}).get(i, 0.0)
            cols[i] = carry[i] + np.cumsum(flow)
            carry[i] = float(cols[i][-1])
        f = pd.DataFrame(cols)
        f.insert(0, "time", [f"{t0 + pd.Timedelta(minutes=k + 1):%m-%d %H:%M}" for k in range(SESSION_MIN)])
        f.insert(0, "minute", np.arange(SESSION_MIN))
        f.insert(0, "day", day)
        parts.append(f)
    return pd.concat(parts, ignore_index=True)


def equity_stats(eq: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """Per model: PnL per day, total, max drawdown of the joined minute equity, worst day."""
    rows = []
    for i in ids:
        x = eq[i].to_numpy(float)
        dd = float((x - np.maximum.accumulate(np.r_[0.0, x])[1:]).min())
        per = eq.groupby("day")[i].last().diff().fillna(eq.groupby("day")[i].last())
        rows.append(dict(model_id=i, total_usd=round(float(x[-1]), 2), max_dd_usd=round(min(dd, 0.0), 2),
                         **{f"pnl_{d}": round(float(v), 2) for d, v in per.items()},
                         days_up=int((per > 0).sum()), worst_day_usd=round(float(per.min()), 2)))
    return pd.DataFrame(rows).sort_values("total_usd", ascending=False, ignore_index=True)


def top_trades(runs: dict, n: int = 10, ids: list[str] | None = None) -> pd.DataFrame:
    """The best trades of all the days, each trade once (same side, entry and exit within the same 15 minutes)."""
    t = pd.concat([r["trades"] for r in runs.values() if len(r["trades"])], ignore_index=True)
    if ids is not None:
        t = t[t.model_id.isin(ids)]
    if t.empty:
        return t
    t = t.copy()
    t["_k"] = (t.side + pd.to_datetime(t.entry_t).dt.floor("15min").astype(str)
               + pd.to_datetime(t.exit_t).dt.floor("15min").astype(str))
    return t.sort_values("usd", ascending=False, kind="stable").drop_duplicates("_k").head(n).drop(columns="_k")


# ---------------------------------------------------------------- greek rate of change at the entries

def greek_features(g: pd.DataFrame, bars1: pd.DataFrame, day: str) -> pd.DataFrame:
    """Per minute (minute END, New York) of the session: raw z of each greek's 1/5/15-minute change, the residual z
    of its 5-minute change after ES's own 5-minute move, and ES's past 5-minute change. Past data only."""
    t0 = pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=9, minutes=30)
    idx = pd.date_range(t0 + pd.Timedelta(minutes=1), periods=SESSION_MIN, freq="1min", tz=NY)
    es = bars1.close.reindex(bars1.index.union(idx)).ffill().reindex(idx)
    out = pd.DataFrame(index=idx)
    es5 = es.diff(5)
    out["es_d5"] = es5
    if g is None or not len(g):
        return out
    g = g.sort_index()
    for c in GREEKS:
        if c not in g or not pd.to_numeric(g[c], errors="coerce").notna().any():
            continue
        x = pd.to_numeric(g[c], errors="coerce")
        x = x.reindex(x.index.union(idx)).ffill(limit=5).reindex(idx)
        for w in WINDOWS:
            d = x.diff(w)
            sd = d.rolling(Z_WINDOW, min_periods=MIN_OBS).std().shift(1)
            out[f"{c}_z{w}"] = d / sd.where(sd > 0)
        d5 = x.diff(5)
        cov = (d5 * es5).rolling(Z_WINDOW, min_periods=MIN_OBS).mean() - d5.rolling(Z_WINDOW, min_periods=MIN_OBS).mean() * es5.rolling(Z_WINDOW, min_periods=MIN_OBS).mean()
        var = es5.rolling(Z_WINDOW, min_periods=MIN_OBS).var(ddof=0)
        beta = (cov / var.where(var > 0)).shift(1)
        res = d5 - beta * es5
        sd = res.rolling(Z_WINDOW, min_periods=MIN_OBS).std().shift(1)
        out[f"{c}_rz5"] = res / sd.where(sd > 0)
    return out


def feature_names(ev: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(column, greek, label) of the greek features present."""
    out = []
    for c in GREEKS:
        for w in WINDOWS:
            if f"{c}_z{w}" in ev:
                out.append((f"{c}_z{w}", c, f"{c} {w}-min change (raw z)"))
        if f"{c}_rz5" in ev:
            out.append((f"{c}_rz5", c, f"{c} 5-min change beyond what ES explains (residual z)"))
    return out


def entry_events(runs: dict, bars: dict, greeks: dict, ids: list[str] | None = None) -> pd.DataFrame:
    """One row per distinct entry (day, side, entry time) of the models: the greek features at the signal, signed so
    that > 0 = moving the trade's way ("with"), the average PnL of that entry over the models that took it, its
    forward ES move in the trade's direction after 15 / 30 / 60 minutes, and the best / worst excursion in 30."""
    rows = []
    for day, r in runs.items():
        tr = r["trades"]
        if not len(tr):
            continue
        if ids is not None:
            tr = tr[tr.model_id.isin(ids)]
        feats = greek_features(greeks.get(day), bars[day], day)
        b = bars[day]
        tf = {m: int(str(x).rstrip("m")) for m, x in zip(r["res"].model_id, r["res"].timeframe)}
        tr = tr.assign(sig_t=[pd.Timestamp(t, tz=NY) - pd.Timedelta(minutes=tf.get(m, 1)) for t, m in zip(tr.entry_t, tr.model_id)])
        for (side, sig_t), grp in tr.groupby(["side", "sig_t"]):
            d = -1 if side == "short" else 1
            row = dict(day=day, side=side, signal_time=f"{sig_t:%H:%M}", models=grp.model_id.nunique(),
                       avg_pnl_usd=round(float(grp.usd.mean()), 2), win=float((grp.usd > 0).mean()),
                       entry_px=float(grp.entry.mean()))
            px0 = b.close.asof(sig_t) if len(b) else np.nan
            for h in HORIZONS:
                t1 = min(sig_t + pd.Timedelta(minutes=h), pd.Timestamp(day, tz=NY) + pd.Timedelta(hours=16))
                row[f"fwd{h}_pts"] = round(float(d * (b.close.asof(t1) - px0)), 2)
            w = b[(b.index > sig_t) & (b.index <= sig_t + pd.Timedelta(minutes=30))]
            row["mfe30_pts"] = round(float(d * ((w.low.min() if d < 0 else w.high.max()) - px0)), 2) if len(w) else np.nan
            row["mae30_pts"] = round(float(d * ((w.high.max() if d < 0 else w.low.min()) - px0)), 2) if len(w) else np.nan
            if sig_t in feats.index:
                f = feats.loc[sig_t]
                row["es_past5_with"] = round(float(d * f["es_d5"]), 2) if pd.notna(f["es_d5"]) else np.nan
                for c in feats.columns:
                    if c != "es_d5":
                        row[c] = float(d * f[c]) if pd.notna(f[c]) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def _spearman(a: pd.Series, b: pd.Series) -> float:
    ok = a.notna() & b.notna()
    if ok.sum() < 5 or a[ok].nunique() < 2 or b[ok].nunique() < 2:
        return np.nan
    return float(np.corrcoef(a[ok].rank(), b[ok].rank())[0, 1])


def greek_entry_tables(ev: pd.DataFrame) -> dict:
    """buckets: per feature, entries where the greek moved strongly with (z > 1) / neutral / against (z < -1) the
    trade, with win rate, average PnL and forward moves; corr: Spearman of each feature with the outcomes, per day
    and pooled; filters: each 'skip the entry when the greek moved against the trade beyond z' and 'take only entries
    where it moved with the trade beyond z', with the PnL kept and removed per day."""
    if ev.empty:
        return dict(buckets=pd.DataFrame(), corr=pd.DataFrame(), filters=pd.DataFrame())
    feats = feature_names(ev)
    b_rows, c_rows, f_rows = [], [], []
    days = sorted(ev.day.unique())
    for col, g, label in feats:
        x = ev[col]
        have = ev[x.notna()]
        if len(have) < 5:
            continue
        for name, m in (("with (z > 1)", x > 1), ("neutral", x.between(-1, 1)), ("against (z < -1)", x < -1)):
            s = ev[m]
            b_rows.append(dict(feature=label, column=col, bucket=name, entries=len(s),
                               win_rate=round(float((s.avg_pnl_usd > 0).mean()), 3) if len(s) else np.nan,
                               avg_pnl_usd=round(float(s.avg_pnl_usd.mean()), 2) if len(s) else np.nan,
                               sum_pnl_usd=round(float(s.avg_pnl_usd.sum()), 2),
                               avg_fwd15_pts=round(float(s.fwd15_pts.mean()), 2) if len(s) else np.nan,
                               avg_fwd30_pts=round(float(s.fwd30_pts.mean()), 2) if len(s) else np.nan,
                               avg_mae30_pts=round(float(s.mae30_pts.mean()), 2) if len(s) else np.nan))
        row = dict(feature=label, column=col, entries=len(have))
        for out in ("avg_pnl_usd", "fwd15_pts", "fwd30_pts", "fwd60_pts"):
            row[f"rho_{out}"] = round(_spearman(x, ev[out]), 3)
        for d in days:
            e = ev[ev.day == d]
            row[f"rho_fwd30_{d}"] = round(_spearman(e[col], e.fwd30_pts), 3)
        if "es_past5_with" in ev:
            row["rho_with_es_past5"] = round(_spearman(x, ev.es_past5_with), 3)
        c_rows.append(row)
        for th in THRESHOLDS:
            for mode, drop in ((f"skip if against (z < -{th:g})", x < -th), (f"only if with (z > {th:g})", ~(x > th))):
                drop = drop.fillna(False) if mode.startswith("skip") else drop.fillna(True)
                if drop.sum() < MIN_REMOVED or (~drop).sum() < MIN_REMOVED:
                    continue
                r = dict(feature=label, column=col, rule=mode, entries_kept=int((~drop).sum()),
                         entries_removed=int(drop.sum()),
                         pnl_removed_usd=round(float(ev.avg_pnl_usd[drop].sum()), 2),
                         win_rate_kept=round(float((ev.avg_pnl_usd[~drop] > 0).mean()), 3),
                         win_rate_removed=round(float((ev.avg_pnl_usd[drop] > 0).mean()), 3))
                for d in days:
                    r[f"change_{d}_usd"] = round(-float(ev.avg_pnl_usd[drop & (ev.day == d)].sum()), 2)
                r["change_usd"] = round(-r["pnl_removed_usd"], 2)
                r["helps_every_day"] = all(r[f"change_{d}_usd"] > 0 for d in days)
                f_rows.append(r)
    filt = pd.DataFrame(f_rows)
    if len(filt):
        filt = filt.sort_values(["helps_every_day", "change_usd"], ascending=[False, False], ignore_index=True)
    corr = pd.DataFrame(c_rows)
    if len(corr):
        corr = corr.reindex(corr.rho_fwd30_pts.abs().sort_values(ascending=False).index).reset_index(drop=True)
    return dict(buckets=pd.DataFrame(b_rows), corr=corr, filters=filt)


def lead_lag(bars: dict, greeks: dict, days: list[str]) -> pd.DataFrame:
    """Over every session minute: Spearman of each greek feature with ES's PAST 5-min move and its NEXT 15-min move,
    per day. High with the past and ~0 with the next = the greek mirrors price; the reverse would be a lead."""
    rows = []
    for day in days:
        f = greek_features(greeks.get(day), bars[day], day)
        b = bars[day]
        es = b.close.reindex(b.index.union(f.index)).ffill().reindex(f.index)
        nxt = es.shift(-15) - es
        for col in [c for c in f.columns if c != "es_d5"]:
            rows.append(dict(day=day, column=col, minutes=int(f[col].notna().sum()),
                             rho_es_past5=round(_spearman(f[col], f.es_d5), 3),
                             rho_es_next15=round(_spearman(f[col], nxt), 3)))
    return pd.DataFrame(rows)


def summary_points(ev: pd.DataFrame, tables: dict, ll: pd.DataFrame, days: list[str]) -> list[str]:
    """Plain-words conclusions from the tables (what the numbers say, with their sample size)."""
    pts = []
    n = len(ev)
    if not n:
        return ["No entries with greeks recorded on these days: nothing to analyse."]
    with_g = ev[[c for c in ev.columns if c.endswith("_z5")]].notna().any(axis=1).sum() if any(c.endswith("_z5") for c in ev) else 0
    pts.append(f"Sample: {n} distinct entries over {len(days)} days ({', '.join(days)}); {with_g} have greeks recorded at "
               "the signal. Two trend-down days: read every number as descriptive, not as a tested edge.")
    if len(ll):
        raw = ll[ll.column.str.endswith("_z5")]
        res = ll[ll.column.str.endswith("_rz5")]
        if len(raw):
            pts.append(f"Raw greek changes mirror price: median correlation of the 5-min greek change with ES's PAST 5 min "
                       f"{raw.rho_es_past5.abs().median():.2f}, with ES's NEXT 15 min {raw.rho_es_next15.abs().median():.2f}. "
                       "Filtering entries on the raw change mostly re-uses price momentum the models already see.")
        if len(res):
            best = res.reindex(res.rho_es_next15.abs().sort_values(ascending=False).index).iloc[0]
            pts.append(f"Residual changes (the part ES does not explain) are the only candidates for information of their "
                       f"own: the strongest link to ES's next 15 min was {best.column} on {best.day} "
                       f"(rho {best.rho_es_next15:+.2f} over {best.minutes} minutes).")
    corr = tables.get("corr", pd.DataFrame())
    if len(corr):
        c = corr.iloc[0]
        pts.append(f"Strongest link to the entries' outcome: {c.feature}: Spearman {c.rho_fwd30_pts:+.2f} with the "
                   f"30-min move after the entry ({c.entries} entries; > 0 = entries were better when the greek moved "
                   "the trade's way).")
        days_cols = [k for k in corr.columns if k.startswith("rho_fwd30_2")]
        if len(days_cols) >= 2:
            same = corr[(np.sign(corr[days_cols]).nunique(axis=1) == 1) & (corr[days_cols].abs().min(axis=1) >= 0.3)]
            if len(same):
                pts.append("Same sign on every day with |rho| >= 0.3: " + "; ".join(
                    f"{r['feature']} ({', '.join(f'{r[k]:+.2f}' for k in days_cols)})" for _, r in same.head(4).iterrows()))
            else:
                pts.append("No greek feature had the same sign on every day with |rho| >= 0.3: nothing consistent yet.")
    filt = tables.get("filters", pd.DataFrame())
    if len(filt):
        good = filt[filt.helps_every_day & (filt.entries_removed >= 5)]
        thin = filt[filt.helps_every_day & (filt.entries_removed < 5)]
        if len(thin) and not len(good):
            r = thin.iloc[0]
            pts.append(f"Only thin hints: {r.feature}, {r.rule} helped on every day but removes just {r.entries_removed} "
                       f"entries ({r.change_usd:+,.0f} $). Too few to act on.")
        if len(good):
            for r in good.head(3).itertuples():
                pts.append(f"Point of improvement: {r.feature}, {r.rule}: removes {r.entries_removed} of "
                           f"{r.entries_removed + r.entries_kept} entries, +${r.change_usd:,.0f} over the days "
                           f"(win rate of the removed entries {r.win_rate_removed:.0%}), and helped on every day. "
                           "Next step: add it to the models' greek filters and confirm on new days.")
        else:
            b = filt.iloc[0]
            pts.append(f"No greek filter helped on every day. Best overall: {b.feature}, {b.rule} "
                       f"({b.change_usd:+,.0f} $), which is too thin to use.")
        worst = filt.sort_values("change_usd").iloc[0]
        if worst.change_usd < 0:
            pts.append(f"Costliest filter: {worst.feature}, {worst.rule} ({worst.change_usd:+,.0f} $): blocking on that "
                       "greek removes the good entries.")
    pts.append("Ways to use the greeks better, given the above: (1) use residual changes, not raw ones, so the filter "
               "adds something price does not already show; (2) use them to size or exit rather than to block entries "
               "on trend days; (3) collect choppy and up days before trusting any rule: two down days cannot tell a "
               "regime signal from the trend itself.")
    return pts


def synthetic_runs(days=("2026-12-14", "2026-12-15")):
    """SYNTHETIC bars and greeks for tests and --demo."""
    bars, greeks = {}, {}
    for i, d in enumerate(days):
        b = am.synthetic_day(d, seed=7 + i)
        bars[d] = b
        greeks[d] = am.synthetic_greeks(b, d, start="09:31", seed=3 + i)
    return bars, greeks
