"""ES price against the dealer greeks: one self-contained HTML report for a day or a range of days.

    python scripts/greek_price_report.py --day 2026-12-15                       # one day, SPX greeks, ES price
    python scripts/greek_price_report.py --day 2026-12-15 --to 2026-12-19       # a range (overnight gaps are cut out)
    python scripts/greek_price_report.py --day 2026-12-15 --root data/schwab/gex_cloud/rec   # files pulled from the VM
    python scripts/greek_price_report.py --demo                                 # SYNTHETIC data, to see the layout
    python scripts/greek_price_report.py --list                                 # which days are recorded

What is in the report (quant.live.greek_price does the numbers):
  1. ES price per minute with session VWAP (from 09:30, needs the 1-minute archive's volume: run
     bots/schwab_archiver.py first) and weighted moving averages (WMA 9 / 21 / 50) of 1-minute closes, shaded blue where net dealer gamma is positive and red where negative, with the gamma
     flip and the vanna flip drawn on the future's price.
  2. A band with the gamma x vanna grid cell (the map's fast version): green-blue = both hedges lean against the
     move (damp), pink = both push with it (amplify), yellow = they fight. Faded = the move is under the flat line.
  3. One panel per greek total (gamma, gamma 0DTE only, vanna, charm, vega, delta, theta): blue above zero, red
     below. A switch shows the change over 5 minutes instead of the level.
  4. ES behaviour in each sign regime (realised vol, 1-minute move, range and return over the next 15 minutes).
  5. Lead-lag: each greek's level and 5-minute change against the ES return over the next 1, 5 and 15 minutes,
     and the cross-correlogram of 1-minute changes (does the greek move first, or price?).
Every number shows its sample size, and with fewer than 10 separate days the report says it is descriptive only.

The recorder runs where the live map runs (the cloud VM since 2026-12-14). Pull its files to the Mac first
(scripts/pull_from_vm.sh), then point --root at them, or run this script on the VM itself.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
import tempfile
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant.live import greek_price as gp  # noqa: E402
from quant.live import livedata as ld  # noqa: E402

KIND_NAME = {"amplify": "Both push with the move (amplify)", "damp": "Both lean against it (damp)",
             "fight": "Hedges fight (chop)", "one": "One flow only", "none": "No hedge flow", "other": "Other"}


def money(v: float) -> str:
    if v is None or not np.isfinite(v):
        return "–"
    a = abs(v)
    for div, suf in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= div:
            return f"{'-' if v < 0 else ''}${a / div:.2f}{suf}"
    return f"{'-' if v < 0 else ''}${a:.0f}"


def num(v, fmt="{:.2f}", dash="–") -> str:
    try:
        return dash if v is None or not np.isfinite(float(v)) else fmt.format(float(v))
    except (TypeError, ValueError):
        return dash


def chart_data(f: pd.DataFrame) -> dict:
    keys = gp.greek_keys(f)
    clean = lambda s: [None if not np.isfinite(x) else round(float(x), 4) for x in s.astype(float)]   # noqa: E731
    return dict(
        t=f.t_ny.dt.strftime("%H:%M").tolist(), day=f.day.tolist(), src=[x == "1min archive" for x in f.get("es_src", pd.Series([""] * len(f)))], es=clean(f.es), hi=clean(f.es_hi), lo=clean(f.es_lo),
        gflip=clean(f.gamma_flip.fillna(f.gamma_flip_0dte)), vflip=clean(f.vanna_flip), iv=clean(f.atm_iv),
        lines=[dict(key=k, label=lab, vals=clean(f[k])) for k, lab in (("vwap", "VWAP 09:30"), ("vwap_eth", "VWAP Globex"))
               if k in f and f[k].notna().any()]
              + [dict(key=c, label=f"WMA {c[4:]}", vals=clean(f[c])) for c in f.columns if c.startswith("wma_") and c != "wma_src"],
        cell=[c if isinstance(c, str) else None for c in f.get("cell", pd.Series([None] * len(f)))],
        kind=[k if isinstance(k, str) else None for k in f.get("cell_kind", pd.Series([None] * len(f)))],
        weak=[bool(w) if isinstance(w, (bool, np.bool_)) else False for w in f.get("cell_weak", pd.Series([False] * len(f)))],
        greeks=[dict(key=k, label=gp.GREEKS[k][0], unit=gp.GREEKS[k][1], level=clean(f[k]), change=clean(f[f"d_{k}"]))
                for k in keys])


def bg(r: float, strong: bool) -> str:
    """Diverging fill for a correlation cell: blue for positive, red for negative, alpha by size; none if weak."""
    if not np.isfinite(r) or not strong:
        return ""
    a = min(abs(r) / 0.5, 1.0) * 0.55 + 0.1
    return f"background:rgba({'37,125,224' if r > 0 else '236,70,71'},{a:.2f})"


def lead_lag_table(ll: pd.DataFrame) -> str:
    if ll.empty:
        return "<p class='muted'>No data.</p>"
    hs = sorted(ll.horizon.unique())
    head = "".join(f"<th>Next {h} min</th>" for h in hs)
    rows = []
    for (k, feat), x in ll.groupby(["greek", "feature"], sort=False):
        cells = []
        for h in hs:
            r = x[x.horizon == h].iloc[0]
            strong = np.isfinite(r.r) and abs(r.r) > r.band
            cells.append(f"<td style='{bg(r.r, strong)}' class='{'' if strong else 'weak'}' "
                         f"title='n={r.n:,}, effective n={r.n_eff:,.0f}, noise band ±{r.band:.3f}: {html.escape(r.verdict)}'>"
                         f"<b>{num(r.r, '{:+.2f}')}</b><span class='sub'>n<sub>eff</sub> {r.n_eff:,.0f} · ±{num(r.band, '{:.2f}')}</span></td>")
        rows.append(f"<tr><th scope='row'>{html.escape(gp.GREEKS[k][0])}<span class='sub'>{html.escape(feat)}</span></th>{''.join(cells)}</tr>")
    return f"<table class='ll'><thead><tr><th>Greek at t</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def regime_table(rs: pd.DataFrame, h: int) -> str:
    if rs.empty:
        return "<p class='muted'>No data.</p>"
    rows = []
    for k, x in rs.groupby("greek", sort=False):
        for i, (_, r) in enumerate(x.iterrows()):
            dot = "pos" if r.side == "+" else "neg"
            name = f"<th scope='row' rowspan='2'>{html.escape(gp.GREEKS[k][0])}</th>" if i == 0 else ""
            rows.append(
                f"<tr class='{'first' if i == 0 else ''}'>{name}<td><span class='sw {dot}'></span>{r.side}</td>"
                f"<td>{r.share:.0%}</td><td>{r.minutes:,}</td><td>{r.episodes:,}</td><td>{r.days}</td>"
                f"<td>{num(r.vol_ann_pct, '{:.1f}%')}</td><td>{num(r.abs_1m_pts)}</td><td>{num(r.range_pts)}</td>"
                f"<td>{num(r.fwd_ret_bp, '{:+.1f}')}</td><td>{num(r.up_share, '{:.0%}')}</td><td>{r.fwd_ret_n:,}</td>"
                f"<td class='verdict'>{html.escape(r.verdict)}</td></tr>")
    return ("<table class='reg'><thead><tr><th>Greek</th><th>Sign</th><th>Time</th><th>Minutes</th><th>Stretches</th><th>Days</th>"
            "<th>ES realised vol<span class='sub'>annualised</span></th><th>Avg 1-min move<span class='sub'>points</span></th>"
            f"<th>Range next {h} min<span class='sub'>points</span></th><th>Return next {h} min<span class='sub'>bp, mean</span></th>"
            f"<th>Up next {h} min</th><th>n</th><th>Read</th></tr></thead><tbody>{''.join(rows)}</tbody></table>")


def cell_table(cs: pd.DataFrame, h: int) -> str:
    if cs.empty:
        return "<p class='muted'>No grid cell was recorded in this range.</p>"
    rows = "".join(
        f"<tr><th scope='row'><span class='sw k-{r.kind}'></span>{html.escape(r.cell)}</th><td>{r.share:.0%}</td><td>{r.minutes:,}</td>"
        f"<td>{r.episodes:,}</td><td>{r.days}</td><td>{num(r.vol_ann_pct, '{:.1f}%')}</td><td>{num(r.abs_1m_pts)}</td>"
        f"<td>{num(r.range_pts)}</td><td>{num(r.fwd_ret_bp, '{:+.1f}')}</td><td>{num(r.up_share, '{:.0%}')}</td><td>{r.fwd_ret_n:,}</td></tr>"
        for _, r in cs.iterrows())
    return ("<table class='reg'><thead><tr><th>Grid cell</th><th>Time</th><th>Minutes</th><th>Stretches</th><th>Days</th>"
            "<th>ES realised vol</th><th>Avg 1-min move</th>"
            f"<th>Range next {h} min</th><th>Return next {h} min (bp)</th><th>Up next {h} min</th><th>n</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>")


def correlogram(cc: pd.DataFrame, label: str) -> str:
    """A small bar chart of r by lag, with the ±1.96/sqrt(n) noise band; each bar has its own hover title."""
    W, H, ml, mt, mb = 300, 130, 30, 22, 22
    lags = cc.lag.tolist()
    lim = max(0.3, float(np.nanmax(np.abs(cc.r))) if cc.r.notna().any() else 0.3)
    xw = (W - ml - 8) / len(lags)
    y = lambda v: mt + (H - mt - mb) / 2 * (1 - v / lim)   # noqa: E731
    band = float(np.nanmean(cc.band)) if cc.band.notna().any() else 0
    out = [f"<svg viewBox='0 0 {W} {H}' class='cc' role='img' aria-label='{html.escape(label)} cross-correlogram'>",
           f"<text x='{ml}' y='13' class='ct'>{html.escape(label)}</text>",
           f"<rect x='{ml}' y='{y(band):.1f}' width='{W - ml - 8}' height='{y(-band) - y(band):.1f}' class='band'/>",
           f"<line x1='{ml}' x2='{W - 8}' y1='{y(0):.1f}' y2='{y(0):.1f}' class='zero'/>",
           f"<text x='{ml - 4}' y='{y(lim) + 4:.1f}' class='tick' text-anchor='end'>{lim:+.1f}</text>",
           f"<text x='{ml - 4}' y='{y(-lim) + 4:.1f}' class='tick' text-anchor='end'>{-lim:+.1f}</text>"]
    for i, r in enumerate(cc.itertuples()):
        if not np.isfinite(r.r):
            continue
        x0 = ml + i * xw + 1
        top, bot = (y(r.r), y(0)) if r.r >= 0 else (y(0), y(r.r))
        cls = ("pos" if r.r >= 0 else "neg") + ("" if abs(r.r) > r.band else " faint")
        out.append(f"<rect x='{x0:.1f}' y='{top:.1f}' width='{max(xw - 2, 1):.1f}' height='{max(bot - top, 0.5):.1f}' class='{cls}'>"
                   f"<title>lag {r.lag:+d} min: r = {r.r:+.3f} (n = {r.n:,})</title></rect>")
    for lag in (lags[0], 0, lags[-1]):
        i = lags.index(lag)
        out.append(f"<text x='{ml + (i + 0.5) * xw:.1f}' y='{H - 6}' class='tick' text-anchor='middle'>{lag:+d}</text>")
    out.append("</svg>")
    return "".join(out)


def render(f: pd.DataFrame, meta: dict, h: int = 15) -> str:
    ll, rs, cs = gp.lead_lag(f), gp.regime_stats(f, h), gp.cell_stats(f, h)
    ccs = "".join(f"<figure>{correlogram(gp.cross_corr(f, k), gp.GREEKS[k][0])}</figure>" for k in gp.greek_keys(f))
    data = json.dumps(chart_data(f), separators=(",", ":"))
    days = f.day.nunique()
    banner = ("<div class='banner synth'><b>SYNTHETIC DATA.</b> Every number on this page comes from made-up prices and greeks "
              "(quant.live.greek_price.synthetic_recording), generated to check the layout and the arithmetic. Nothing here describes the market.</div>"
              if meta.get("synthetic") else "")
    small = f"<div class='banner'>{html.escape(gp.sample_note(f))}</div>"
    title = f"ES price vs dealer greeks · {meta['range']}"
    return TEMPLATE.replace("%%TITLE%%", html.escape(title)).replace("%%BANNER%%", banner + small).replace(
        "%%META%%", html.escape(f"{meta['symbol']} options, greeks from {f.greeks_src.iloc[0]}, {len(f):,} minutes, {days} day(s), "
                                f"VWAP {'from the 1-minute archive' if (f.vwap_src != 'none').any() else 'not available (no 1-minute ES archive with volume for these days)'}, "
                                f"WMAs of {f.wma_src.iloc[0]}, "
                                + (f"ES price only (no greeks) from the 1-minute archive for {(f.es_src == '1min archive').sum():,} minutes the recorder missed, "
                                   if (f.es_src == "1min archive").any() else "")
                                + f"made {meta['made']}")).replace(
        "%%DATA%%", data.replace("</", "<\\/")).replace("%%REGIME%%", regime_table(rs, h)).replace("%%CELLS%%", cell_table(cs, h)).replace(
        "%%LEADLAG%%", lead_lag_table(ll)).replace("%%CC%%", ccs).replace("%%H%%", str(h)).replace(
        "%%CHG%%", str(gp.CHANGE)).replace("%%MINDAYS%%", str(gp.MIN_DAYS))


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>%%TITLE%%</title>
<style>
.viz-root{color-scheme:light;--surface-1:#fff;--surface-2:#f6f6f6;--text-primary:#191919;--text-secondary:#666;--grid:#e6e6e6;
 --pos:#257de0;--neg:#ec4647;--pos-tint:rgba(37,125,224,.10);--neg-tint:rgba(236,70,71,.10);--price:#191919;
 --k-amplify:#3d3d3d;--k-damp:#c4c4c4;--k-fight:#878787;--k-other:#e6e6e6;--g-gamma:#f47230;--g-vanna:#00b894;--g-charm:#f2a600;--g-vega:#ee7fac;--g-delta:#008a17;--g-theta:#6a4ce2;--g-gamma_0dte:#7a7a7a;--l-vwap:#191919;--l-vwap2:#b8860b;--l-ema1:#a6a6a6;--l-ema2:#707070;--l-ema3:#3d3d3d;--vflip:#6a4ce2;--gflip:#191919;--banner:#fff6e0;--synth:#fde3e3}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#222;
 --text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333;--pos:#338ced;--neg:#eb6263;--pos-tint:rgba(51,140,237,.16);--neg-tint:rgba(235,98,99,.16);
 --price:#efefef;--k-amplify:#e0e0e0;--k-damp:#5a5a5a;--k-fight:#9a9a9a;--k-other:#333;--g-gamma:#e76624;--g-vanna:#00a888;--g-charm:#d28e05;--g-vega:#e24d8b;--g-delta:#0aac23;--g-theta:#9887ef;--g-gamma_0dte:#9c9c9c;--l-vwap:#efefef;--l-vwap2:#e3b341;--l-ema1:#6a6a6a;--l-ema2:#9a9a9a;--l-ema3:#d0d0d0;--vflip:#9887ef;--gflip:#efefef;--banner:#3a3220;--synth:#4a2424}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#222;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333;
 --pos:#338ced;--neg:#eb6263;--pos-tint:rgba(51,140,237,.16);--neg-tint:rgba(235,98,99,.16);--price:#efefef;--k-amplify:#e0e0e0;--k-damp:#5a5a5a;
 --k-fight:#9a9a9a;--k-other:#333;--g-gamma:#e76624;--g-vanna:#00a888;--g-charm:#d28e05;--g-vega:#e24d8b;--g-delta:#0aac23;--g-theta:#9887ef;--g-gamma_0dte:#9c9c9c;--l-vwap:#efefef;--l-vwap2:#e3b341;--l-ema1:#6a6a6a;--l-ema2:#9a9a9a;--l-ema3:#d0d0d0;--vflip:#9887ef;--gflip:#efefef;--banner:#3a3220;--synth:#4a2424}
body{margin:0}
.viz-root{background:var(--surface-1);color:var(--text-primary);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;padding:20px 24px 48px;min-height:100vh;box-sizing:border-box}
h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:32px 0 6px}p{max-width:900px}
.muted,.meta{color:var(--text-secondary)}.meta{font-size:12px;margin-bottom:12px}
.banner{background:var(--banner);padding:8px 12px;border-radius:6px;margin:6px 0;max-width:1100px}.banner.synth{background:var(--synth)}
.controls{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin:14px 0 6px}
.seg{display:inline-flex;border:1px solid var(--grid);border-radius:6px;overflow:hidden}
.seg button{background:none;border:0;padding:5px 12px;color:var(--text-secondary);font:inherit;cursor:pointer}
.seg button[aria-pressed=true]{background:var(--surface-2);color:var(--text-primary);font-weight:600}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--text-secondary)}
.legend span{display:inline-flex;align-items:center;gap:5px}
.lab{font-size:12px;color:var(--text-secondary)}.chips{display:flex;gap:6px;flex-wrap:wrap}
.chips button{font:inherit;font-size:12px;padding:4px 10px;border:1px solid var(--grid);border-radius:14px;background:none;color:var(--text-secondary);cursor:pointer;display:inline-flex;align-items:center;gap:6px}
.chips button[aria-pressed=true]{background:var(--surface-2);color:var(--text-primary);border-color:var(--text-secondary)}
.chips i{display:inline-block;width:14px;border-top:3px solid}
select{font:inherit;font-size:12px;padding:3px 6px;border:1px solid var(--grid);border-radius:6px;background:var(--surface-1);color:var(--text-primary)}
.note{font-size:12px;color:var(--text-secondary);margin:2px 0 8px}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.sw.pos{background:var(--pos)}.sw.neg{background:var(--neg)}.sw.k-amplify{background:var(--k-amplify)}.sw.k-damp{background:var(--k-damp)}
.sw.k-fight{background:var(--k-fight)}.sw.k-one,.sw.k-none,.sw.k-other{background:var(--k-other)}
.ln{display:inline-block;width:16px;border-top:2px solid var(--gflip)}.ln.dash{border-top-style:dashed}.ln.vf{border-top:2px dotted var(--vflip)}.ln.px{border-top-color:var(--price)}
#chart{position:relative;width:100%}#chart svg{display:block;width:100%}
#chart text{fill:var(--text-secondary);font-size:11px}#chart .pl{fill:var(--text-primary);font-size:12px;font-weight:600}
.tip{position:absolute;pointer-events:none;background:var(--surface-1);border:1px solid var(--grid);border-radius:6px;padding:8px 10px;font-size:12px;
 box-shadow:0 2px 10px rgba(0,0,0,.12);min-width:210px;display:none;z-index:2}
.tip .r{display:flex;justify-content:space-between;gap:12px}.tip .r b{font-variant-numeric:tabular-nums}.tip .k{color:var(--text-secondary)}
.tip .key{display:inline-block;width:10px;border-top:2px solid;margin-right:5px;vertical-align:3px}
table{border-collapse:collapse;font-size:12.5px;font-variant-numeric:tabular-nums;margin:8px 0}
th,td{padding:5px 9px;text-align:right;border-bottom:1px solid var(--grid);vertical-align:top}
th{font-weight:600;color:var(--text-secondary)}th[scope=row]{text-align:left;color:var(--text-primary)}
tr.first td,tr.first th{border-top:1px solid var(--text-secondary)}
.sub{display:block;font-weight:400;font-size:11px;color:var(--text-secondary)}
td.weak b{color:var(--text-secondary);font-weight:400}td.verdict{text-align:left;color:var(--text-secondary)}
.ccs{display:flex;flex-wrap:wrap;gap:10px}.ccs figure{margin:0;border:1px solid var(--grid);border-radius:6px;padding:4px}
.cc{width:300px}.cc .ct{fill:var(--text-primary);font-size:12px;font-weight:600}.cc .tick{fill:var(--text-secondary);font-size:10px}
.cc .zero{stroke:var(--text-secondary);stroke-width:1}.cc .band{fill:var(--surface-2)}.cc .pos{fill:var(--pos)}.cc .neg{fill:var(--neg)}.cc .faint{opacity:.35}
ul{max-width:900px;padding-left:20px}li{margin:3px 0}
button.dl{font:inherit;font-size:12px;padding:4px 10px;border:1px solid var(--grid);border-radius:6px;background:var(--surface-2);color:var(--text-primary);cursor:pointer}
</style></head>
<body><div class="viz-root">
<h1>%%TITLE%%</h1><div class="meta">%%META%%</div>
%%BANNER%%
<div class="controls">
 <div class="seg" role="group" aria-label="Greek panels show"><button data-mode="level" aria-pressed="true">Level</button><button data-mode="change" aria-pressed="false">Change over %%CHG%% min</button></div>
 <div class="legend">
  <span><i class="ln px"></i>ES</span><span><i class="sw pos"></i><span id="shpos">net gamma +</span></span><span><i class="sw neg"></i><span id="shneg">net gamma −</span></span>
  <span><i class="ln dash"></i>Gamma flip</span><span><i class="ln vf"></i>Vanna flip</span>
  <span><i class="sw k-damp"></i>Grid: both lean (damp)</span><span><i class="sw k-amplify"></i>both push (amplify)</span><span><i class="sw k-fight"></i>fight (chop)</span>
 </div>
 <button class="dl" id="dl">Download minute data (CSV)</button>
</div>
<div class="controls">
 <span class="lab">On the price chart:</span><div class="chips" id="lchips" role="group" aria-label="Price lines"></div><div class="chips" id="chips" role="group" aria-label="Greeks drawn on the price chart"></div>
 <label class="lab">Shade by <select id="shade"></select></label>
</div>
<p class="note">Each greek line on the price chart is stretched to the chart's height so its shape and timing can be compared with ES. Its own scale is not shown: read values in the tooltip or the panels below. A thin tick on the right edge marks where each line's zero sits.</p>
<div id="chart"><div class="tip" id="tip"></div></div>

<h2>What ES did in each regime</h2>
<p class="muted">Each greek's sign splits the minutes in two. Realised vol is from 1-minute ES returns. "Stretches" counts separate runs of one sign: minutes inside a run are not independent, so the stretches and the days are the real sample. With fewer than %%MINDAYS%% days the read is descriptive only.</p>
%%REGIME%%
<h2>Gamma × vanna grid cell</h2>
<p class="muted">The map's fast grid (version A): the cell from the last 15 minutes of ES and ATM implied vol, given the gamma and vanna signs.</p>
%%CELLS%%
<h2>Lead-lag: does the greek tell you where ES goes next?</h2>
<p class="muted">Spearman correlation of the greek at minute t (its level, and its change over the last %%CHG%% minutes) with the ES return over the next 1, 5 and 15 minutes. Coloured only when |r| is outside the noise band ±1.96/√n<sub>eff</sub>, where n<sub>eff</sub> divides the minutes by the window length because overlapping windows repeat the same move. Levels barely change from minute to minute, so their real sample is closer to the number of stretches than to n<sub>eff</sub>: treat level rows with extra caution. Hover a cell for n.</p>
%%LEADLAG%%
<h2>Who moves first, the greek or price?</h2>
<p class="muted">Correlation of each greek's 1-minute change with the ES 1-minute return, lag minutes later. Bars right of 0: the greek changed first. Left of 0: price moved first and the greek followed. The bar at 0 is mostly mechanical, because every greek total is recomputed at the current price. The grey band is the ±1.96/√n noise band; faded bars sit inside it. The all-expiries totals are fetched about once a minute, so they can trail price by a minute.</p>
<div class="ccs">%%CC%%</div>
<h2>How to read this, and its limits</h2>
<ul>
<li>Signs follow the map: dealers long calls, short puts. Positive gamma: dealers sell rallies and buy dips. Units: gamma $ per 1% move, vanna and vega $ per vol point, charm and theta per hour, delta $ notional.</li>
<li>Each minute holds the last values known by the end of that minute; forward returns never cross into the next day. Times are New York, 09:31–16:00 unless run with --all-hours.</li>
<li>Correlation is not cause. Greek totals are computed at the current price, so part of any link with price is arithmetic, not dealer behaviour.</li>
<li>Many tests are shown at once (7 greeks × 2 features × 3 horizons): about 2 in 40 will sit outside the band by chance alone.</li>
<li>Judge anything on days that were not used to find it.</li>
</ul>
<script id="d" type="application/json">%%DATA%%</script>
<script>
(()=>{
const D=JSON.parse(document.getElementById('d').textContent);
const N=D.t.length, el=document.getElementById('chart'), tip=document.getElementById('tip');
let mode='level',shadeKey=(D.greeks.find(g=>g.key==='gamma')||D.greeks[0]||{}).key;
const on=new Set(D.greeks.map(g=>g.key).filter(k=>k==='gamma'||k==='vanna'));
const chips=document.getElementById('chips'),sel=document.getElementById('shade');
for(const G of D.greeks){const b=document.createElement('button');b.setAttribute('aria-pressed',on.has(G.key));const k=document.createElement('i');
 k.style.borderTopColor=`var(--g-${G.key})`;b.append(k,document.createTextNode(G.label.replace('Net ','')));
 b.addEventListener('click',()=>{on.has(G.key)?on.delete(G.key):on.add(G.key);b.setAttribute('aria-pressed',on.has(G.key));draw()});chips.appendChild(b);
 const o=document.createElement('option');o.value=G.key;o.textContent=G.label;if(G.key===shadeKey)o.selected=true;sel.appendChild(o)}
sel.addEventListener('change',()=>{shadeKey=sel.value;draw()});
const LS={vwap:{c:'--l-vwap',w:2.2,d:'2 2'},vwap_eth:{c:'--l-vwap2',w:2.2,d:'7 3'}};const ES_=[{c:'--l-ema1',w:1.4,d:''},{c:'--l-ema2',w:1.4,d:'9 3'},{c:'--l-ema3',w:1.8,d:''}];D.lines.filter(l=>!l.key.startsWith('vwap')).forEach((l,i)=>LS[l.key]=ES_[Math.min(i,2)]);
const lon=new Set(D.lines.map(l=>l.key));
for(const L of D.lines){const b=document.createElement('button');b.setAttribute('aria-pressed','true');const k=document.createElement('i');
 k.style.borderTopColor=`var(${LS[L.key].c})`;if(LS[L.key].d)k.style.borderTopStyle='dashed';b.append(k,document.createTextNode(L.label));
 b.addEventListener('click',()=>{lon.has(L.key)?lon.delete(L.key):lon.add(L.key);b.setAttribute('aria-pressed',lon.has(L.key));draw()});document.getElementById('lchips').appendChild(b)}
const css=n=>getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(n).trim();
const money=v=>{if(v==null)return'–';const a=Math.abs(v),s=v<0?'-':'';for(const[d,u]of[[1e12,'T'],[1e9,'B'],[1e6,'M'],[1e3,'K']])if(a>=d)return s+'$'+(a/d).toFixed(2)+u;return s+'$'+a.toFixed(0)};
const NS='http://www.w3.org/2000/svg';
const mk=(tag,at,parent)=>{const e=document.createElementNS(NS,tag);for(const k in at)e.setAttribute(k,at[k]);if(parent)parent.appendChild(e);return e};
const txt=(s,at,parent)=>{const e=mk('text',at,parent);e.textContent=s;return e};
const lastOf=a=>{for(let i=N-1;i>=0;i--)if(a[i]!=null)return[i,a[i]];return null};
function path(vals,x,y){let d='',on=false;for(let i=0;i<N;i++){const v=vals[i];const brk=i>0&&D.day[i]!==D.day[i-1];
 if(v==null||brk){on=false;if(v==null)continue}d+=(on?'L':'M')+x(i).toFixed(1)+' '+y(v).toFixed(1);on=true}return d}
function area(vals,x,y,y0,sign){let d='',run=[];const flush=()=>{if(run.length){d+='M'+x(run[0][0]).toFixed(1)+' '+y0;
 for(const[i,v]of run)d+='L'+x(i).toFixed(1)+' '+y(v).toFixed(1);d+='L'+x(run[run.length-1][0]).toFixed(1)+' '+y0+'Z';run=[]}};
 for(let i=0;i<N;i++){const v=vals[i];if(v==null||(i>0&&D.day[i]!==D.day[i-1]))flush();if(v==null)continue;run.push([i,sign>0?Math.max(v,0):Math.min(v,0)])}flush();return d}
let geo=null;
function draw(){
 el.querySelectorAll('svg').forEach(s=>s.remove());
 const W=Math.max(el.clientWidth,600),ml=64,mr=150,PH=250,BH=18,GH=78,gap=10;
 const panels=D.greeks.length,H=24+PH+gap+BH+gap+panels*(GH+gap)+22;
 const svg=mk('svg',{viewBox:`0 0 ${W} ${H}`,height:H,role:'img','aria-label':'ES price with dealer greek panels'});el.prepend(svg);
 const x=i=>ml+(N<2?0:i*(W-ml-mr)/(N-1)),half=N<2?4:(W-ml-mr)/(N-1)/2;
 // price panel
 let top=24;const pv=[...D.hi,...D.lo,...D.lines.filter(l=>lon.has(l.key)).flatMap(l=>l.vals)].filter(v=>v!=null);let lo=Math.min(...pv),hi=Math.max(...pv);const pad=(hi-lo)*.08||2;lo-=pad;hi+=pad;
 const yp=v=>top+PH*(1-(v-lo)/(hi-lo));
 const gk=D.greeks.find(g=>g.key===shadeKey);
 if(gk){const nm=gk.label.replace('Net ','net ')+(mode==='change'?' rising':'');document.getElementById('shpos').textContent=nm+(mode==='change'?'':' +');
  document.getElementById('shneg').textContent=(mode==='change'?gk.label.replace('Net ','net ')+' falling':nm+' −')}
 if(gk){const sv=gk[mode];let s=0;for(let i=1;i<=N;i++){const sg=v=>v==null?0:Math.sign(v);if(i===N||sg(sv[i])!==sg(sv[s])||D.day[i]!==D.day[s]){const v=sv[s];
  if(v!=null&&v!==0)mk('rect',{x:x(s)-half,y:top,width:x(i-1)-x(s)+2*half,height:PH,fill:v>0?css('--pos-tint'):css('--neg-tint')},svg);s=i}}}
 for(const f of [0,.25,.5,.75,1]){const v=lo+(hi-lo)*f;mk('line',{x1:ml,x2:W-mr,y1:yp(v),y2:yp(v),stroke:css('--grid')},svg);txt(v.toFixed(0),{x:ml-6,y:yp(v)+4,'text-anchor':'end'},svg)}
 const cid='c'+Math.random().toString(36).slice(2);const cp=mk('clipPath',{id:cid},mk('defs',{},svg));mk('rect',{x:ml-half,y:top,width:W-ml-mr+2*half,height:PH},cp);
 const g=mk('g',{'clip-path':`url(#${cid})`},svg);
 mk('path',{d:path(D.gflip,x,yp),fill:'none',stroke:css('--gflip'),'stroke-width':1.5,'stroke-dasharray':'6 4',opacity:.8},g);
 mk('path',{d:path(D.vflip,x,yp),fill:'none',stroke:css('--vflip'),'stroke-width':2,'stroke-dasharray':'1.5 3.5','stroke-linecap':'round'},g);
 const ov=[];
 for(const G of D.greeks){if(!on.has(G.key))continue;const vals=G[mode],fv=vals.filter(v=>v!=null);if(!fv.length)continue;
  const a=Math.min(...fv),b=Math.max(...fv),sp=(b-a)||1,yo=v=>top+PH*(0.06+0.88*(1-(v-a)/sp));const col=css('--g-'+G.key);
  mk('path',{d:path(vals,x,yo),fill:'none',stroke:col,'stroke-width':1.6,'stroke-linejoin':'round',opacity:.95},g);
  if(a<0&&b>0)mk('line',{x1:W-mr,x2:W-mr+5,y1:yo(0),y2:yo(0),stroke:col,'stroke-width':2},svg);
  const l=lastOf(vals);if(l)ov.push({n:G.label.replace('Net ',''),y:yo(l[1]),v:l[1],c:col})}
 for(const L of D.lines){if(!lon.has(L.key))continue;const st=LS[L.key];const at={d:path(L.vals,x,yp),fill:'none',stroke:css(st.c),'stroke-width':st.w,'stroke-linejoin':'round'};
  if(st.d)at['stroke-dasharray']=st.d;mk('path',at,g);const l=lastOf(L.vals);if(l&&l[1]>=lo&&l[1]<=hi)ov.push({n:L.label,y:yp(l[1]),v:l[1],c:css(st.c),px:1})}
 mk('path',{d:path(D.es,x,yp),fill:'none',stroke:css('--surface-1'),'stroke-width':4,'stroke-linejoin':'round'},g);
 mk('path',{d:path(D.es,x,yp),fill:'none',stroke:css('--price'),'stroke-width':2,'stroke-linejoin':'round'},g);
 const ends=[['ES',D.es,'--price'],['Gamma flip',D.gflip,'--gflip'],['Vanna flip',D.vflip,'--vflip']].map(([n,a])=>{const l=lastOf(a);return l&&l[1]>=lo&&l[1]<=hi?{n,y:yp(l[1]),v:l[1]}:null}).filter(Boolean).concat(ov.map(o=>({n:o.n,y:o.y,v:o.v,c:o.c,g:1,px:o.px}))).sort((a,b)=>a.y-b.y);
 for(let i=1;i<ends.length;i++)if(ends[i].y-ends[i-1].y<13)ends[i].y=ends[i-1].y+13;
 for(let i=ends.length-1;i>0;i--)if(ends[i].y>top+PH+6){ends[i].y=top+PH+6;for(let j=i;j>0;j--)if(ends[j].y-ends[j-1].y<13)ends[j-1].y=ends[j].y-13}
 for(const e of ends){if(e.g){mk('line',{x1:W-mr+8,x2:W-mr+18,y1:e.y,y2:e.y,stroke:e.c,'stroke-width':3},svg);txt(`${e.n} ${e.px?e.v.toFixed(2):money(e.v)}`,{x:W-mr+22,y:e.y+4},svg)}
  else txt(`${e.n} ${e.n==='ES'?e.v.toFixed(2):e.v.toFixed(0)}`,{x:W-mr+8,y:e.y+4,class:e.n==='ES'?'pl':''},svg)}
 txt('ES (future), per minute',{x:ml,y:16,class:'pl'},svg);
 // day separators
 for(let i=1;i<N;i++)if(D.day[i]!==D.day[i-1]){mk('line',{x1:x(i)-half,x2:x(i)-half,y1:top,y2:H-22,stroke:css('--text-secondary'),'stroke-dasharray':'2 3'},svg)}
 const days=[...new Set(D.day)];if(days.length>1)days.forEach(d=>{const i=D.day.indexOf(d);txt(d.slice(5),{x:x(i)+2,y:top+12},svg)});
 top+=PH+gap;
 // cell band
 txt('Grid',{x:ml-6,y:top+13,'text-anchor':'end'},svg);
 for(let i=0;i<N;i++){const k=D.kind[i];if(!k)continue;mk('rect',{x:x(i)-half,y:top,width:2*half+.3,height:BH,fill:css('--k-'+(['amplify','damp','fight'].includes(k)?k:'other')),opacity:D.weak[i]?.4:1},svg)}
 top+=BH+gap;
 // greek panels
 const gp=[];
 for(const G of D.greeks){const vals=G[mode];const fv=vals.filter(v=>v!=null);let a=Math.min(0,...fv),b=Math.max(0,...fv);if(a===b){a-=1;b+=1}
  const y=v=>top+GH*(1-(v-a)/(b-a)),y0=y(0).toFixed(1);
  mk('path',{d:area(vals,x,y,y0,1),fill:css('--pos'),opacity:.75},svg);mk('path',{d:area(vals,x,y,y0,-1),fill:css('--neg'),opacity:.75},svg);
  mk('line',{x1:ml,x2:W-mr,y1:y0,y2:y0,stroke:css('--text-secondary'),'stroke-width':1},svg);
  txt(money(b),{x:ml-6,y:top+9,'text-anchor':'end'},svg);txt(money(a),{x:ml-6,y:top+GH,'text-anchor':'end'},svg);
  mk('line',{x1:ml+4,x2:ml+16,y1:top+7,y2:top+7,stroke:css('--g-'+G.key),'stroke-width':3},svg);txt(G.label+(mode==='change'?` · change over %%CHG%% min`:''),{x:ml+20,y:top+11,class:'pl'},svg);txt(G.unit,{x:W-mr+6,y:top+24},svg);
  const l=lastOf(vals);if(l)txt(money(l[1]),{x:W-mr+6,y:top+11,class:'pl'},svg);
  gp.push(top);top+=GH+gap}
 // time axis
 let lastX=-1e9;for(let i=0;i<N;i++){const first=i===0||D.day[i]!==D.day[i-1];if(!(first||D.t[i].endsWith(':00'))||(D.t[i]==='16:00'&&i<N-1))continue;
  if(x(i)-lastX<44){if(!first)continue;}txt(D.t[i],{x:x(i),y:H-6,'text-anchor':first?'start':'middle'},svg);lastX=x(i)+(first?30:0)}
 const cross=mk('line',{y1:24,y2:H-22,stroke:css('--text-secondary'),'stroke-width':1,visibility:'hidden'},svg);
 const hit=mk('rect',{x:ml-half,y:0,width:W-ml-mr+2*half,height:H,fill:'transparent'},svg);
 geo={x,ml,mr,W,cross};
 hit.addEventListener('pointermove',ev=>{const r=svg.getBoundingClientRect(),px=(ev.clientX-r.left)*W/r.width;
  const i=Math.max(0,Math.min(N-1,Math.round((px-ml)/((W-ml-mr)/Math.max(N-1,1)))));show(i,ev.clientX-el.getBoundingClientRect().left,ev.clientY-el.getBoundingClientRect().top)});
 hit.addEventListener('pointerleave',()=>{tip.style.display='none';cross.setAttribute('visibility','hidden')});
}
function show(i,px,py){
 geo.cross.setAttribute('x1',geo.x(i));geo.cross.setAttribute('x2',geo.x(i));geo.cross.setAttribute('visibility','visible');
 tip.replaceChildren();
 const row=(k,v,color,dash)=>{const r=document.createElement('div');r.className='r';const a=document.createElement('span');a.className='k';
  if(color){const s=document.createElement('i');s.className='key';s.style.borderTopColor=color;if(dash)s.style.borderTopStyle=dash;a.appendChild(s)}
  a.appendChild(document.createTextNode(k));const b=document.createElement('b');b.textContent=v;r.append(a,b);tip.appendChild(r)};
 const h=document.createElement('div');h.style.fontWeight='600';h.style.marginBottom='4px';h.textContent=`${D.day[i]} ${D.t[i]} ET`;tip.appendChild(h);
 row('ES'+(D.src&&D.src[i]?' (1-min bar, no greeks recorded)':''),D.es[i]==null?'–':D.es[i].toFixed(2),css('--price'));
 for(const L of D.lines)row(L.label,L.vals[i]==null?'–':L.vals[i].toFixed(2),css(LS[L.key].c),LS[L.key].d?'dashed':null);
 row('Gamma flip',D.gflip[i]==null?'–':D.gflip[i].toFixed(2),css('--gflip'),'dashed');
 row('Vanna flip',D.vflip[i]==null?'–':D.vflip[i].toFixed(2),css('--vflip'),'dotted');
 if(D.iv[i]!=null)row('ATM IV',D.iv[i].toFixed(2)+'%');
 row('Grid cell',D.cell[i]?(D.cell[i]+(D.weak[i]?' (lean)':'')):'–');
 for(const G of D.greeks){const v=G[mode][i];row(G.label+(mode==='change'?' Δ':''),(v!=null&&v>0?'+':'')+money(v),css('--g-'+G.key))}
 tip.style.display='block';const w=tip.offsetWidth;tip.style.left=Math.min(px+14,el.clientWidth-w-4)+'px';tip.style.top=Math.max(py-40,0)+'px';
}
document.querySelectorAll('.seg button').forEach(b=>b.addEventListener('click',()=>{mode=b.dataset.mode;
 document.querySelectorAll('.seg button').forEach(o=>o.setAttribute('aria-pressed',o===b));draw()}));
document.getElementById('dl').addEventListener('click',()=>{const cols=['day','t','es','hi','lo','gflip','vflip','iv','cell'];D.lines.forEach(l=>{D[l.key]=l.vals;cols.push(l.key)});
 const head=cols.concat(D.greeks.flatMap(g=>[g.key,'d_'+g.key]));const lines=[head.join(',')];
 for(let i=0;i<N;i++)lines.push(cols.map(c=>{const v=D[c][i];return v==null?'':(typeof v==='string'?'"'+v.replace(/"/g,'""')+'"':v)}).concat(D.greeks.flatMap(g=>[g.level[i]??'',g.change[i]??''])).join(','));
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([lines.join('\n')],{type:'text/csv'}));a.download='greek_price_minutes.csv';a.click()});
let rt;window.addEventListener('resize',()=>{clearTimeout(rt);rt=setTimeout(draw,120)});
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change',draw);
draw();
})();
</script>
</div></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", help="first New York date (YYYY-MM-DD); default: the last recorded day")
    ap.add_argument("--to", help="last date (default: --day)")
    ap.add_argument("--symbol", default="SPX", help="SPX (default, ES) or NDX (NQ)")
    ap.add_argument("--scope", default="auto", choices=["auto", "all", "0dte"], help="greek totals over all expiries or today's only")
    ap.add_argument("--root", default=str(ld.REC), help="recorder folder (default data/schwab/gex/rec; the VM copy: data/schwab/gex_cloud/rec)")
    ap.add_argument("--archive", default=str(ld.ARCHIVE), help="folder with ES_1min.parquet (volume for VWAP; bots/schwab_archiver.py)")
    ap.add_argument("--wma", default="9,21,50", help="weighted moving average lengths in 1-minute bars (default 9,21,50)")
    ap.add_argument("--horizon", type=int, default=15, help="minutes ahead for the regime tables (default 15)")
    ap.add_argument("--all-hours", action="store_true", help="keep minutes outside 09:30-16:00 New York")
    ap.add_argument("--out", help="HTML file (default data/schwab/gex/reports/greek_price_<symbol>_<day>[_<to>].html)")
    ap.add_argument("--demo", action="store_true", help="build the report from SYNTHETIC data (3 made-up days)")
    ap.add_argument("--list", action="store_true", help="list the recorded days and stop")
    ap.add_argument("--open", action="store_true", help="open the report in the browser")
    a = ap.parse_args()
    root = Path(a.root)
    if a.demo:
        root = gp.synthetic_recording(Path(tempfile.mkdtemp(prefix="greek_demo_")), symbol=a.symbol.replace("$", ""))
        a.day, a.to = "2026-12-15", "2026-12-17"
        a.archive = str(root)
    sym = a.symbol.replace("$", "")
    recorded = sorted(p.name for p in (root / "snap" / sym).glob("*") if p.is_dir()) if (root / "snap" / sym).exists() else []
    if a.list or not (a.day or recorded):
        print("\n".join(recorded) if recorded else f"nothing recorded under {root / 'snap' / sym}")
        return
    day = a.day or recorded[-1]
    f = gp.frame(sym, day, a.to, root=root, scope=a.scope, rth=not a.all_hours, archive=Path(a.archive),
                 wmas=tuple(int(n) for n in a.wma.split(",") if n))
    if f.empty or f.es.notna().sum() < 2:
        sys.exit(f"no {sym} minutes with an ES price for {day}{' to ' + a.to if a.to else ''} under {root}")
    rng = day + (f" to {a.to}" if a.to else "")
    out = Path(a.out) if a.out else ROOT / "data" / "schwab" / "gex" / "reports" / (
        f"greek_price_{sym}_{day}{'_' + a.to if a.to else ''}{'_SYNTHETIC' if a.demo else ''}.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(f, dict(range=rng + (" (SYNTHETIC)" if a.demo else ""), symbol=sym, synthetic=a.demo,
                                  made=datetime.now().strftime("%Y-%m-%d %H:%M")), a.horizon), encoding="utf-8")
    print(f"{len(f):,} minutes, {f.day.nunique()} day(s), greeks from {f.greeks_src.iloc[0]} -> {out}")
    if (f.vwap_src == "none").all():
        print("no VWAP: the 1-minute ES archive (with volume) does not cover these days; run python bots/schwab_archiver.py first")
    if a.open:
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
