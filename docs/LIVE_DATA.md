# Live map data for research

`bots/gex_live.py` now saves **every snapshot** in full (about one a second for the 0DTE chain, one a minute for the
all-expiries fetch), with exact timestamps, so the dealer positioning can be lined up with ES price action. Nothing
changes in how you run the map, and the page shows the same numbers. Recording is on by default:

    python bots/gex_live.py --open                    # records under data/schwab/gex/rec/
    python bots/gex_live.py --open --stream           # also every /ES quote (last, bid, ask) as it arrives
    python bots/gex_live.py --open --no-record        # the map without the recorder
    python bots/gex_live.py --open --record-band 3    # per-strike rows within 3% of the price (default 5; 0 = all strikes)

The recorder runs in its own thread. The loop only hands it references, and it writes one small part file per minute.
When an hour is over it merges that hour's parts into one file, so the map is never held up and no big file is
rewritten. Ctrl-C writes what is left and prints the MB written.

## Where it goes

`data/schwab/gex/rec/<stream>/<SYMBOL>/<YYYY-MM-DD>/<HH>.parquet` (New York date and hour, zstd parquet). SYMBOL is
SPX, NDX, SPY or QQQ (ES or NQ for `fut_quotes`).

| stream | rows | what |
|---|---|---|
| `snap` | one per 0DTE snapshot | timestamps, ES price and its source, index quote (last/bid/ask/quote time), basis, and every number on the page: the top tiles, both grid versions (A: 15-min, B: open-anchored), the grid's four cells, the combos, the flip levels on ES, the "what changed" notes, and the latest all-expiries tiles |
| `strikes0` | per strike of today's expiry, per snapshot | OI and volume per side, IV / bid / ask / mark per side, the price used. On load: dealer gamma (calls, puts), delta, vanna, charm, vega and theta per strike, recomputed exactly as the map does |
| `term_exp` | per expiry, per all-expiries fetch | gamma, delta, vanna, charm, vega, theta, OI, ATM IV, DTE. Row `ALL`: the totals, the gamma flip and vanna flip (index), and the check against Schwab's greeks |
| `term_strike` | per strike, per fetch | all expiries added up: the six greeks, plus call and put OI |
| `term_chain` | per contract, per fetch | the raw all-expiries chain (IV, bid, ask, Schwab's delta/gamma/vega/theta, OI, volume). `quant.live.gex.exposures()` recomputes any greek from it |
| `fut_quotes` | per quote message (`--stream` only) | /ES last, bid and ask, stamped on arrival |
| `page` | one a minute | the whole page data as JSON, to replay any view exactly (the "what changed" table, the ladders, the text) |

The files written before this change are unchanged: `gex_live.csv`, `gex_greeks.csv`, `gex_grid.csv`, the per-minute
0DTE chain and the 5-minute all-expiries chain.

On the Mac, `scripts/pull_from_vm.sh` copies the cloud server's recordings to `data/schwab/gex_cloud/rec/`. The loader
reads that folder when there is no local `data/schwab/gex/rec/`, and `--root` picks either one. A merge into
`<HH>.parquet` happens on the server when its hour is over, and the next pull brings the merged file.

## Timestamps

Every row has the same clock columns, so the streams join on time:

- `t_snap_ny`: the snapshot's own clock. This is the `asof` of `gex_live.csv` and `gex_grid.csv`, which cut it to the second.
- `t_sent_utc` / `t_sent_ny`: when the snapshot's requests went out.
- `t_recv_utc` / `t_recv_ny`: when the last answer was in, which is when the numbers were known. **Join prices on this one.**
- `snap_id` joins `snap` and `strikes0`, and `fetch_id` joins the three term streams.
- `idx_quoteTime_utc` / `idx_tradeTime_utc`: Schwab's own time for the index quote in the chain answer.

## ES price: how fine it is

- With `--stream`, `fut_quotes` has every /ES quote. This is the finest series, with bid and ask. It does not work
  with `--underlying BOTH`, or while another program streams on the same Schwab login.
- Without `--stream`, the price comes from `snap.futLast`. `fut_src` says where each one came from:
  - `request`: the newest 1-minute candle's close, with its time in `fut_px_t`.
  - `index+basis`: in cash hours, between two requests (every 10 s), the map uses the chain's live index price plus
    the basis. It is as fine as the snapshots (about 1 s) but off by the basis noise (up to about a point).
- `data/schwab/ES_1min.parquet` (`bots/schwab_archiver.py`): the 1-minute bars. A bar's index is its START, and its
  close is known only at start + 1 minute. `livedata.es_1min()` re-indexes it to the bar's end in UTC so that a
  backward as-of join never looks ahead. To join yourself:

```python
bars = ld.es_1min("ES")                                     # index t_utc = bar end
snap = ld.read("snap", "SPX", "2026-12-15")
x = pd.merge_asof(snap.sort_values("t_recv_utc"), bars[["close"]].rename(columns={"close": "es_1m"}),
                  left_on="t_recv_utc", right_index=True, direction="backward")
```

## Loading it

```python
from quant.live import livedata as ld
snap = ld.read("snap", "SPX", "2026-12-15")                    # add an end date for several days
k = ld.read("strikes0", "SPX", "2026-12-15")                   # with the per-strike greeks
p = ld.panel("SPX", "2026-12-15", every="1s", horizons=(60, 300, 900))
v = ld.strike_panel("SPX", "2026-12-15", "vanna", every="1min")   # time x strike matrix
c = ld.correlations(p)                                          # Spearman, a first look
```

`panel()` gives one row per `every`, built as follows:

- Snapshot features: the values known at that moment, with `snap_age_s` saying how old they are.
- All-expiries totals: `all_gex`, `all_vanna` and so on.
- ES price: `es`, `es_src` and `es_age_s`.
- Returns: `ret_<h>s` looks back and `fwd_ret_<h>s` looks forward. The forward ones are the targets.

Every join is backward as-of, so no row sees a later value. Its `csv=` argument also joins any CSV that has an
`asof` column, such as `gex_grid.csv` (grid versions A and B per snapshot).

From the terminal:

    python scripts/load_live_data.py --list                                    # rows and MB per stream and day
    python scripts/load_live_data.py --day 2026-12-15 --every 1s               # panel -> rec/panel_SPX_2026-12-15_1s.parquet
    python scripts/load_live_data.py --day 2026-12-15 --every 1min --corr --csv data/schwab/gex/gex_grid.csv

Correlations of overlapping windows overstate how significant they are. Treat the `--corr` table as a first look and
check any finding on separate days (walk-forward).

## ES price against the greeks (report)

`scripts/greek_price_report.py` turns a recorded day (or range) into one self-contained HTML page:

- ES per minute, shaded by the sign of net dealer gamma, with the gamma flip and vanna flip on the future.
- Session VWAP (from 09:30, volume from the 1-minute archive `data/schwab/ES_1min.parquet`: run
  `python bots/schwab_archiver.py` first; the recorder has no futures volume) and weighted moving averages (WMA 9 / 21 / 50) of 1-minute closes.
- A band with the gamma x vanna grid cell (version A).
- One panel per greek total (gamma, gamma 0DTE only, vanna, charm, vega, delta, theta), blue above zero and red
  below, switchable between level and change over 5 minutes.
- ES realised vol, 1-minute move, range and return over the next 15 minutes in each sign regime and grid cell.
- Lead-lag (greek level and 5-minute change against the ES return over the next 1, 5 and 15 minutes) and
  cross-correlograms of 1-minute changes.

Every number carries its sample size, and below 10 separate days the page says it is descriptive only.

    python scripts/greek_price_report.py --day 2026-12-15 --open
    python scripts/greek_price_report.py --day 2026-12-15 --to 2026-12-19 --root data/schwab/gex_cloud/rec
    python scripts/greek_price_report.py --demo        # SYNTHETIC data, to see the layout

No Schwab archive for a day? `python scripts/fetch_es_volume.py --day 2026-12-14` takes 1-minute ES bars with volume
from Yahoo (last ~30 days), keeps the contract whose prices match the recording, and writes `data/yahoo/ES_1min.parquet`;
then add `--archive data/yahoo` to the report.

The numbers live in `quant.live.greek_price` (`frame`, `lead_lag`, `regime_stats`, `cell_stats`, `cross_corr`).
Reports go to `data/schwab/gex/reports/`.

## Disk use

These numbers come from a synthetic 0DTE chain (600 listed strikes, 5% band, one snapshot every 0.6 s, all-expiries
fetch every 60 s). They have not been measured on Schwab data yet. `--list` shows the real figures after the first day.

| stream | per hour of cash session |
|---|---|
| strikes0 | ~10 MB |
| snap | ~1.5 MB |
| term_chain + term_strike + term_exp | ~2.5 MB |
| page | ~0.3 MB |
| **total** | **~14 MB/hour** |

That comes to about 90 MB for the cash session. Before 09:30 snapshots are about half as frequent, so a 06:30 to 16:15
run is about **110 MB a day**, roughly 2.3 GB a month for ES. ES and NQ together (`--underlying BOTH`) split the request
budget, so each takes half as many snapshots and the total stays in the same range. `--record-band 3` cuts `strikes0`
by about 40%.

To keep files small, `strikes0` stores the inputs and not the greeks. The greeks follow exactly from IV, OI, price and
time, and the loader recomputes them (a test checks the match with the map's `strike_table`). Storing them as well
made the file four times larger.

## Not stored at every snapshot

- The "what changed" table: per-strike volume changes over 1 snapshot, 5 minutes and since the start. These follow
  from `strikes0`'s volume, and the table as drawn is in `page` once a minute.
- The combos' numbers: the combos are stored as the text the page shows (`gv_gamma_time_charm_value` and so on). The
  numbers behind them are stored as numbers: charm, vanna, ATM IV and the IV change.
- /ES bid and ask without `--stream`: that would cost an extra request per snapshot.
