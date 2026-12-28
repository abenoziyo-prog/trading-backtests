"""Paper trading engine: every kept model, live, with simulated fills. It never sends an order and never logs in anywhere.

    caffeinate -i python scripts/algo_paper.py --pull a_benoziyo@gex-map       # runs until stopped, session after session
    python scripts/algo_paper.py --once --root data/schwab/gex/rec --page data/schwab/gex/live   # on the server (deploy/gcp/install_paper.sh)
    python scripts/algo_paper.py --status                                      # today's summary
    python scripts/algo_paper.py --demo                                        # SYNTHETIC data, a few steps
    python scripts/algo_paper.py --replay 2026-12-23 --out /tmp/paper          # a recorded day in 15-minute steps

Every minute of the cash session it copies the recorder's new files from the server (scripts/pull_from_vm.sh), reruns
all models on the session so far (quant.live.paper) and logs what changed. Models: the ES library (with its sizing,
greek and level filters), the tracker candidates, the NQ VWAP library and algo-soft-lock.
One set of files per session in reports/paper/:
  <day>_trades.csv    one row per trade: entry, exit, size, net $, when the engine first saw it
  <day>_events.csv    every open and close in the order it was logged, only ever appended to
  <day>_summary.txt   totals: libraries, soft locks, combinations
and ledger.csv, one row per model and session, written after the close. --page also writes the totals as paper.html, with
a copy of the trades, to a folder that bots/map_server.py serves.
When the prices stop before the close (recorder down, Schwab login expired) the session stays unfinished: no closing
prices, no ledger rows. The recorder fetches the missing bars at its next start, and --once then finishes the session
(from 07:00 New York): positions taken live get their real exits, trades of the missing hours are logged as not live.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from quant.live import algo_models as am  # noqa: E402
from quant.live import algo_track as at  # noqa: E402
from quant.live import algo_twoday as tw  # noqa: E402
from quant.live import levels as lv  # noqa: E402
from quant.live import livedata as ld  # noqa: E402
from quant.live import model_library as ml  # noqa: E402
from quant.live import paper as pp  # noqa: E402
from quant.live import soft_lock as sl  # noqa: E402
from quant.live import vwap_library as vl  # noqa: E402

COMBOS = {"Top 10 row 1": ("V-b25220e4", "V-6efa1f32"), "Top 10 row 2 (locked)": ("V-01d8cea1", "V-a0f2d0f9", "V-a5236707"),
          "Top 10 row 3": ("V-d4d7c84b", "M-1e75ff8f"), "Top 10 row 4": ("V-768f5e7f", "V-e82fba1d"), "Top 10 row 5 (locked)": ("V-89475c29", "B03202"),
          "Top 10 row 6": ("V-6e572022", "M-4d8d08c0"), "Top 10 row 7": ("V-8cc941ca", "M-1a85434e"), "Top 10 row 8": ("B01942|E07", "M-0b0b26d6"),
          "Top 10 row 9": ("V-35f2e975", "M-8874a50b"), "Top 10 row 10": ("V-22660b66", "M-7029842a")}
M: dict = {}


def load_models(library: str) -> tuple[dict, dict, dict, dict]:
    """(ES models, NQ models, sets for the summary, words)."""
    lib, es = ml.load_library(Path(library)) if Path(library).exists() else (pd.DataFrame(), {})
    cand = {k: x[2] for k, x in at.candidates().items()}
    soft = sl.load()
    nlib = vl.load()
    sets = {"ES library": list(es), "ES candidates": list(cand), "NQ VWAP library": list(nlib.library_id), "Soft locks": list(soft)}
    es = {**es, **cand, **{k: e["model"] for k, e in soft.items() if e["engine"] == "algo"}}
    nq = {x.library_id: vl.from_spec(x.spec) for x in nlib.itertuples()} | {k: e["model"] for k, e in soft.items() if e["engine"] == "vwap"}
    return es, nq, sets, {k: am.describe(m) for k, m in es.items()} | dict(zip(nlib.library_id, nlib.rules))


def _init(library: str) -> None:
    M["es"], M["nq"] = load_models(library)[:2]


def _es(a) -> pd.DataFrame:
    bars, day, g, levels, i, n = a
    return pp.es_trades(bars, day, g, levels, dict(list(M["es"].items())[i::n])).assign(market="ES")


def _nq(a) -> pd.DataFrame:
    bars, day, i, n = a
    x = sorted(M["nq"].items(), key=lambda q: (q[1][0], str(q[1][1])))            # the two sides of a rule stay together
    size = -(-len(x) // n)
    return pp.nq_trades(bars, day, dict(x[i * size:(i + 1) * size])).assign(market="NQ")


def cycle(ex, n: int, day: str, es: pd.DataFrame, nq: pd.DataFrame, g, levels) -> tuple[pd.DataFrame, dict]:
    jobs = [ex.submit(_es, (es, day, g, levels, i, 2 * n)) for i in range(2 * n)] if len(es) else []
    jobs += [ex.submit(_nq, (nq, day, i, n)) for i in range(n)] if len(nq) else []
    parts = [x for j in jobs for x in [j.result()] if len(x)]
    known = {"ES": pp.fill_day(es, day)[1] if len(es) else 0, "NQ": pp.fill_day(nq, day)[1] if len(nq) else 0}
    return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[*pp.COLS, "market"])), known


def read_bars(day: str, archive: Path, root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ES (four days) and NQ (45 days) bars by END, up to 16:00 of the day."""
    end = pd.Timestamp(day, tz=am.NY) + pd.Timedelta(hours=16)
    out = []
    for f, back in (("ES", 4), ("NQ", 45)):
        b = ld.bars_1min(f, archive, root)
        if len(b):
            b = b[["open", "high", "low", "close", "volume"]].astype(float)
            b.index = b.index + pd.Timedelta(minutes=1)
            b = b[(b.index <= end) & (b.index > end - pd.Timedelta(days=back))]
        out.append(b)
    return out[0], out[1]


class Session:
    """The files of one day; a restart picks up where the last run stopped."""

    def __init__(self, day: str, out: Path):
        self.day, self.f = day, {k: out / f"{day}_{k}" for k in ("trades.csv", "events.csv", "summary.txt")}
        out.mkdir(parents=True, exist_ok=True)
        t = self.f["trades.csv"]
        self.book = pd.read_csv(t, keep_default_na=False, na_values={"entry": [""], "exit": [""], "usd": [""], "exit_bar": [""]}) if t.exists() else None

    def step(self, now: pd.DataFrame, known: dict, seen: pd.Timestamp) -> int:
        self.book, ev = pp.update(self.book, now, known, seen, self.day)
        if len(ev):
            f = self.f["events.csv"]
            ev.to_csv(f, mode="a", header=not f.exists(), index=False)
        return len(ev)

    def write(self, head: str, sets: dict, words: dict, page: Path | None = None) -> str:
        b = self.book
        x = b.assign(entry_time=[pp.clock(i - 1) for i in b.entry_bar], exit_time=[pp.clock(i) if s != "open" else "" for i, s in zip(b.exit_bar, b.status)])
        files = [(self.f["trades.csv"], x.to_csv(index=False)), (self.f["summary.txt"], pp.summary(b, sets, COMBOS, head, words))]
        if page is not None:
            page.mkdir(parents=True, exist_ok=True)
            files = [(page / "paper_trades.csv", files[0][1]), (page / "paper.html", pp.page(b, sets, COMBOS, head, words)), *files]
        for f, text in files:
            tmp = f.with_name(f.name + ".tmp")
            tmp.write_text(text)
            tmp.replace(f)
        return text

    def ledger(self, out: Path) -> None:
        k, late = pp.by_model(self.book), pp.by_model(self.book, live_only=False)
        x = k.assign(day=self.day, net_with_late=late.net.reindex(k.index)).reset_index()[["day", "model", "trades", "wins", "longs", "net", "dd", "net_with_late"]]
        f = out / "ledger.csv"
        if f.exists():
            old = pd.read_csv(f)
            x = pd.concat([old[old.day != self.day], x], ignore_index=True)
        x.to_csv(f, index=False)


def pull(host: str) -> str:
    """'' or what went wrong."""
    try:
        r = subprocess.run([str(ROOT / "scripts" / "pull_from_vm.sh"), host], capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL,
                           env={**os.environ, "RSYNC_RSH": "ssh -o BatchMode=yes -o ConnectTimeout=20"})        # never waits for a password
        return "" if r.returncode == 0 else (r.stderr.strip().splitlines() or ["pull failed"])[-1][:200]
    except subprocess.TimeoutExpired:
        return "the copy from the server took more than five minutes"


def read_all(day: str, archive: Path, root: Path, tries: int = 3):
    """Bars, greeks and levels. The recorder merges and removes its part files while we read: then try again."""
    for i in range(tries):
        try:
            es, nq = read_bars(day, archive, root)
            return es, nq, am.load_greeks(day, root), lv.frame(es, day, root)
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(2)


def unfinished(out: Path, today: str) -> list[str]:
    """Earlier sessions with a log but no ledger rows."""
    f = out / "ledger.csv"
    done = set(pd.read_csv(f, usecols=["day"]).day) if f.exists() else set()
    return [d for d in sorted(x.name[:10] for x in out.glob("????-??-??_trades.csv")) if d < today and d not in done]


def finish(a, ex, sets, words, p, day: str) -> bool:
    """Complete an interrupted session from bars that arrived later. False while they are still missing."""
    es, nq, g, levels = read_all(day, p(a.archive), p(a.root))
    need = pp.session_minutes(day)
    if not len(es) or not len(nq) or min(pp.fill_day(es, day)[1], pp.fill_day(nq, day)[1]) < need:
        print(f"{day} is unfinished and its bars are still missing", flush=True)
        return False
    out, d0 = p(a.out), pd.Timestamp(day, tz=am.NY) + pd.Timedelta(minutes=570)
    S = Session(day, out)
    ev = pd.read_csv(S.f["events.csv"])
    S.book = pp.reopen(S.book, ev)
    shut = S.book[S.book.status == "closed"]
    start = int(max(shut.exit_bar.max(), S.book.entry_bar.max())) + 1 if len(shut) else 0
    print(f"finishing {day} from {pp.clock(start - 1)}: {int((S.book.status == 'open').sum())} open positions", flush=True)
    for m in [*range(start + a.step, need, a.step), 390]:
        end = d0 + pd.Timedelta(minutes=m)
        cut = lambda x: x[x.index <= end] if len(x) else x
        q = cut(g)
        x, known = cycle(ex, a.workers, day, cut(es), cut(nq), q if len(q) else None, levels.where(levels.index.to_series() <= end))
        S.step(x, known, pd.Timestamp.now(tz=am.NY))
    S.book = pp.close_all(S.book, known, pd.Timestamp.now(tz=am.NY))
    S.write(f"Paper session {day}, final. The live prices stopped at about {pp.clock(start - 1)} New York; the rest was completed from bars that arrived later.", sets, words)
    S.ledger(out)
    print(f"finished {day}", flush=True)
    return True


def nothing_today(out: Path, now: pd.Timestamp) -> bool:
    """For --once, which cron starts every five minutes: weekends, before 09:20, after 17:00, or the day is already closed."""
    f, mins = out / "ledger.csv", now.hour * 60 + now.minute
    return now.dayofweek > 4 or not 560 <= mins < 1020 or (f.exists() and f"{now:%Y-%m-%d}" in set(pd.read_csv(f, usecols=["day"]).day))


def live(a, ex, sets, words, p) -> int:
    out, done = p(a.out), None
    print(f"paper engine started {pd.Timestamp.now(tz=am.NY):%Y-%m-%d %H:%M} New York; files in {out}", flush=True)
    while True:
        t0 = time.time()
        now = pd.Timestamp.now(tz=am.NY)
        day, mins = f"{now:%Y-%m-%d}", now.hour * 60 + now.minute
        if now.dayofweek > 4 or mins < 572 or day == done:
            time.sleep(30)
            continue
        final = mins >= 965
        try:
            err = pull(a.pull) if a.pull else ""
            es, nq, g, levels = read_all(day, p(a.archive), p(a.root))
            x, known = cycle(ex, a.workers, day, es, nq, g if len(g) else None, levels)
            seen = pd.Timestamp.now(tz=am.NY)
            S = Session(day, out)
            n = S.step(x, known, seen) if max(known.values()) else 0
            whole = min(known.values()) >= pp.session_minutes(day)
            final = final and (min(known.values()) == 390 or mins >= 980 or not max(known.values()))
            if max(known.values()):
                if final and whole:
                    S.book = pp.close_all(S.book, known, seen)
                gap = {k: mins - 570 - v for k, v in known.items()}
                last = pp.clock(min(known.values()) - 1)
                note = "" if whole or not final and max(gap.values()) <= 6 else (f"  WARNING: no new prices since {last} New York. Check the recorder and the Schwab login on the server."
                                                                                + (" The session is unfinished." if final else ""))
                greeks = f"greeks to {g.index[-1]:%H:%M}" if len(g) else "no greeks today, so greek sizing and filters are off"
                head = f"Paper session {day}, {'final' if final and whole else f'at {seen:%H:%M}'} New York. ES bars to {pp.clock(known['ES'] - 1)}, NQ to {pp.clock(known['NQ'] - 1)}, {greeks}.{note}{'  Last copy failed: ' + err if err else ''}"
                S.write(head, sets, words, p(a.page) if a.page else None)
                if final and whole:
                    S.ledger(out)
                print(f"{seen:%H:%M:%S} {n} events, {int((S.book.status == 'open').sum())} open, {len(S.book)} trades, cycle {time.time() - t0:.0f}s {greeks}{note} {err}", flush=True)
            else:
                print(f"{seen:%H:%M:%S} no bars for {day} yet {err}", flush=True)
            if final:
                done = day
            if done == day and a.once or a.once and mins >= 1020:
                return 0
        except Exception:                                          # keep the engine alive; the next minute tries again
            print(f"{now:%H:%M:%S} cycle failed\n{traceback.format_exc()}", flush=True)
        time.sleep(max(2.0, 60 - (time.time() - t0)))


def replay(a, ex, sets, words, p) -> int:
    """A past day (or synthetic data) minute by minute in steps, as if live: the final book must equal one run on the whole day."""
    if a.demo:
        day = "2026-12-16"
        b, gg = tw.synthetic_runs(("2026-12-15", day))
        es, nq, g, root = b[day], b[day].iloc[:0], gg[day], None
    else:
        day, root = a.replay, p(a.root)
        es, nq = read_bars(day, p(a.archive), root)
        g = am.load_greeks(day, root)
    d0 = pd.Timestamp(day, tz=am.NY) + pd.Timedelta(minutes=570)
    levels = lv.frame(es, day, root)
    out = p(a.out)
    for f in out.glob(f"{day}_*"):
        f.unlink()
    for m in [*range(a.step, 390, a.step), 390]:
        t0, end = time.time(), d0 + pd.Timedelta(minutes=m)
        cut = lambda x: x[x.index <= end] if x is not None and len(x) else x
        x, known = cycle(ex, a.workers, day, cut(es), cut(nq), cut(g), levels.where(levels.index.to_series() <= end))
        S = Session(day, out)
        n = S.step(x, known, end + pd.Timedelta(minutes=1))
        S.write(f"REPLAY of {day} at {end:%H:%M}", sets, words)
        print(f"{end:%H:%M} {n} events, {int((S.book.status == 'open').sum())} open, {len(S.book)} trades, {time.time() - t0:.1f}s", flush=True)
    one, _ = pp.update(None, x, known, end, day)
    j = S.book.merge(one, on=pp.KEY, how="outer", suffixes=("", "_one"), indicator=True)
    odd = j[(j._merge != "both") | ((j.usd - j.usd_one).abs() > .01) | (j.status == "withdrawn")]
    ev = pd.read_csv(S.f["events.csv"])
    print(S.f["summary.txt"].read_text())
    print(f"check: {len(j):,} trades, {len(odd)} differ from one run on the whole day; events {ev.event.value_counts().to_dict()}")
    if len(odd):
        print(odd.head(12).to_string())
    return int(len(odd) > 0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pull", help="server to copy new recorder files from every minute, user@host (none: use the local files)")
    ap.add_argument("--archive", default="data/schwab")
    ap.add_argument("--root", default="data/schwab/gex_cloud/rec")
    ap.add_argument("--library", default="reports/algo/library/library.csv")
    ap.add_argument("--out", default="reports/paper")
    ap.add_argument("--workers", type=int, default=min(3, os.cpu_count() or 1))
    ap.add_argument("--finish", metavar="DAY", help="complete an interrupted session now, once its bars are there")
    ap.add_argument("--once", action="store_true", help="stop after today's session; do nothing when there is none to follow")
    ap.add_argument("--page", help="folder for paper.html and paper_trades.csv")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--replay", help="recorded day")
    ap.add_argument("--step", type=int, default=15)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args(argv)
    p = lambda x: Path(x) if Path(x).is_absolute() else ROOT / x
    if a.demo and a.out == "reports/paper":
        a.out = "reports/paper-DEMO"
    if a.replay and a.out == "reports/paper":
        a.out = "reports/paper-replay"
    if a.status:
        f = sorted(p(a.out).glob("*_summary.txt"))
        print(f[-1].read_text() if f else "no session yet")
        return 0
    now = pd.Timestamp.now(tz=am.NY)
    todo = unfinished(p(a.out), f"{now:%Y-%m-%d}") if a.once and now.dayofweek < 5 and 420 <= now.hour * 60 + now.minute < 560 else []
    if a.finish:
        todo = [a.finish]
    if a.once and not todo and nothing_today(p(a.out), now):
        return 0
    library = str(p(a.library))
    es, nq, sets, words = load_models(library)
    print(f"{len(es):,} ES models, {len(nq):,} NQ models" + ("" if Path(library).exists() else f"; no ES library at {library}"), flush=True)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(library,)) as ex:
        if todo:
            return 0 if all([finish(a, ex, sets, words, p, d) for d in todo]) else (0 if a.once else 1)
        return (replay if a.demo or a.replay else live)(a, ex, sets, words, p)


if __name__ == "__main__":
    sys.exit(main())
