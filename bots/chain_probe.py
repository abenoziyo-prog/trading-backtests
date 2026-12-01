"""Compare what Schwab's option chain answers for SPX and NDX today, field by field, before any of our filtering.

    python bots/chain_probe.py                 # $SPX and $NDX, the nearest expiry from today
    python bots/chain_probe.py '$NDX' --day 2026-12-01
    python bots/chain_probe.py --deep          # + the quotes endpoint for single contracts, other chain requests
    python bots/chain_probe.py --deep --stream # + 20 seconds of the option quote stream (not while another program
                                               #   streams with the same Schwab login, e.g. the cloud /NQ bot)

One request per symbol (calls and puts together), read-only like bots/gex_snapshot.py. Prints, per option root
(SPXW / SPX, NDXP / NDX) and settlement type: contracts, total volume, open interest, contracts with a bid, the
newest trade and quote times (New York), and the five most traded contracts. This shows whether a 0 volume on the
map comes from Schwab's answer itself or from our code (AM-settled filter, field names), and whether any NDX
contract has traded today.

--deep checks whether the chain answer is stale while the contracts trade: it asks the quotes endpoint for the
contracts nearest the money (the same symbols as in the chain) and for the underlyings, and asks for the NDX chain in
other ways (NDX without $, no expiry filter, a strike range). --stream also subscribes to the level-one option stream
for those contracts and prints what arrives. All read-only market data.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bots"))

import gex_snapshot as snap  # noqa: E402
from quant.live.gex import contracts, drop_am_settled  # noqa: E402
from quant.live.schwab_feed import ReadOnlyClient, make_client  # noqa: E402

NY = snap.NY
ATM_ROWS = 40   # contracts printed around the money: the 20 nearest strikes, calls and puts


def at(ms) -> str:
    return "-" if not ms else datetime.fromtimestamp(int(ms) / 1000, NY).strftime("%m-%d %H:%M:%S")


def report(chain: dict, symbol: str) -> str:
    groups = defaultdict(list)
    for key in ("callExpDateMap", "putExpDateMap"):
        for exp, strikes in (chain.get(key) or {}).items():
            for items in strikes.values():
                for o in items:
                    root = str(o.get("symbol") or "").split()[0] or "?"
                    groups[(exp.split(":")[0], root, str(o.get("settlementType") or "?"))].append(o)
    lines = [f"== {symbol}  status {chain.get('status')}  underlying {chain.get('underlyingPrice')}  "
             f"(index quote time {at((chain.get('underlying') or {}).get('quoteTime'))})"]
    if not groups:
        lines.append("   no contracts in the answer")
    for (exp, root, st), os_ in sorted(groups.items()):
        vol = sum(float(o.get("totalVolume") or 0) for o in os_)
        oi = sum(float(o.get("openInterest") or 0) for o in os_)
        bids = sum(1 for o in os_ if float(o.get("bid") or 0) > 0)
        traded = [o for o in os_ if float(o.get("totalVolume") or 0) > 0]
        lines.append(f"   expiry {exp}  root {root:<5} settlement {st}: {len(os_)} contracts, volume {vol:,.0f}, "
                     f"open interest {oi:,.0f}, {bids} with a bid, {len(traded)} traded today")
        lines.append(f"      newest trade {at(max((o.get('tradeTimeInLong') or 0) for o in os_))}, "
                     f"newest quote {at(max((o.get('quoteTimeInLong') or 0) for o in os_))}")
        ks = sorted({float(o.get("strikePrice") or 0) for o in os_})
        lines.append(f"      strikes {ks[0]:,.0f} to {ks[-1]:,.0f}, {len(ks)} of them" if ks else "      no strikes")
        spot = float(chain.get("underlyingPrice") or 0)
        near = sorted(os_, key=lambda o: (abs(float(o.get("strikePrice") or 0) - spot), str(o.get("symbol"))))[:ATM_ROWS]
        lines.append(f"      the {len(near)} contracts nearest {spot:,.2f} (calls and puts):")
        for o in sorted(near, key=lambda o: (float(o.get("strikePrice") or 0), str(o.get("symbol")))):
            lines.append(f"        {o.get('symbol')}: totalVolume {o.get('totalVolume')}  bid {o.get('bid')} ask {o.get('ask')}  "
                         f"last {o.get('last')}  trade {at(o.get('tradeTimeInLong'))}  quote {at(o.get('quoteTimeInLong'))}")
        lines.append("      the five most traded:")
        for o in sorted(os_, key=lambda o: -float(o.get("totalVolume") or 0))[:5]:
            lines.append(f"      {o.get('symbol')}: totalVolume {o.get('totalVolume')}  openInterest {o.get('openInterest')}  "
                         f"bid {o.get('bid')} ask {o.get('ask')} last {o.get('last')}  trade {at(o.get('tradeTimeInLong'))}  "
                         f"quote {at(o.get('quoteTimeInLong'))}")
    kept = contracts(drop_am_settled(chain))
    lines.append(f"   after our filter (AM-settled removed) and field mapping: {len(kept)} contracts, "
                 f"volume {kept.volume.sum():,.0f}, open interest {kept.open_interest.sum():,.0f}")
    return "\n".join(lines)


def near_money(chain: dict, n: int = 3) -> list[str]:
    """The option symbols of the n strikes nearest the underlying price, calls and puts."""
    spot, out = float(chain.get("underlyingPrice") or 0), []
    for key in ("callExpDateMap", "putExpDateMap"):
        for strikes in (chain.get(key) or {}).values():
            ks = sorted(strikes, key=lambda k: abs(float(k) - spot))[:n]
            out += [o["symbol"] for k in ks for o in strikes[k] if o.get("symbol")]
    return out


def show_quotes(client, symbols: list[str]) -> None:
    r = client.get_quotes(symbols)
    print(f"   quotes endpoint: HTTP {r.status_code}")
    if r.status_code != 200:
        print("   " + r.text[:300])
        return
    for sym, q in (r.json() or {}).items():
        x = q.get("quote") or {}
        ref = q.get("reference") or {}
        print(f"      {sym}: totalVolume {x.get('totalVolume')}  last {x.get('lastPrice')}  bid {x.get('bidPrice')} ask "
              f"{x.get('askPrice')}  openInterest {x.get('openInterest')}  trade {at(x.get('tradeTime'))}  "
              f"quote {at(x.get('quoteTime'))}  {('realtime' if q.get('realtime') else 'NOT realtime') if 'realtime' in q else ''}"
              f"  {ref.get('exchangeName') or ''}")


def deep(client, symbol: str, day: date, near: list[str]) -> None:
    from schwab.client import Client
    print(f"-- {symbol} deep checks")
    print("   underlyings (quotes endpoint):")
    show_quotes(client, ["$SPX", "$NDX", "/ES", "/NQ", "SPY", "QQQ"])
    if near:
        print(f"   the {len(near)} contracts nearest the money, from the quotes endpoint (compare with the chain above):")
        show_quotes(client, near)
    if symbol.upper() in ("$NDX", "NDX"):
        tries = [("NDX (no $)", dict(symbol="NDX", from_date=day, to_date=day)),
                 ("$NDX, no expiry filter, 10 strikes", dict(symbol="$NDX", strike_count=10)),
                 ("$NDX, today, strike range near the money", dict(symbol="$NDX", from_date=day, to_date=day,
                                                                   strike_range=Client.Options.StrikeRange.NEAR_THE_MONEY))]
        for name, kw in tries:
            sym = kw.pop("symbol")
            try:
                r = client.get_option_chain(sym, contract_type=Client.Options.ContractType.ALL, include_underlying_quote=True, **kw)
                print(f"   chain asked as {name}: HTTP {r.status_code}")
                if r.status_code == 200:
                    print("   " + report(r.json(), sym).replace("\n", "\n   "))
                else:
                    print("   " + r.text[:300])
            except Exception as exc:
                print(f"   chain asked as {name}: failed {repr(exc)[:200]}")
    print()


def stream(client, symbols: list[str], seconds: float = 20.0) -> None:
    import asyncio
    import time

    from schwab.streaming import StreamClient

    async def go():
        sc = StreamClient(client)
        await sc.login()
        got = []

        def handle(msg):
            for c in msg.get("content", []):
                got.append(c)
                keep = {k: v for k, v in c.items() if any(w in str(k).upper() for w in ("KEY", "VOLUME", "LAST", "TIME", "BID", "ASK"))}
                print(f"      {datetime.now(NY):%H:%M:%S} {keep}", flush=True)

        sc.add_level_one_option_handler(handle)
        await sc.level_one_option_subs(symbols)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                await asyncio.wait_for(sc.handle_message(), timeout=max(0.5, end - time.monotonic()))
            except asyncio.TimeoutError:
                break
        await sc.logout()
        return len(got)

    print(f"-- level-one option stream, {seconds:.0f} seconds, {len(symbols)} contracts")
    try:
        n = asyncio.run(go())
        print(f"   {n} updates\n")
    except Exception as exc:
        print(f"   stream failed: {repr(exc)[:300]}\n")


def main() -> None:
    snap.load_env()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("symbols", nargs="*", default=["$SPX", "$NDX"])
    ap.add_argument("--day", type=date.fromisoformat, default=None, help="expiry day (default: today, New York)")
    ap.add_argument("--deep", action="store_true", help="also the quotes endpoint and other chain requests")
    ap.add_argument("--stream", action="store_true", help="also 20 seconds of the level-one option stream")
    a = ap.parse_args()
    from schwab.client import Client
    client = make_client(os.environ["SCHWAB_API_KEY"], os.environ["SCHWAB_APP_SECRET"], os.environ["SCHWAB_TOKEN_PATH"],
                         extra=ReadOnlyClient.PROBE)
    now = datetime.now(NY)
    day = a.day or now.date()
    print(f"{now:%Y-%m-%d %H:%M:%S} New York, expiry {day}\n")
    for s in a.symbols:
        r = client.get_option_chain(s, contract_type=Client.Options.ContractType.ALL, include_underlying_quote=True,
                                    from_date=day, to_date=day)
        r.raise_for_status()
        chain = r.json()
        print(report(chain, s) + "\n", flush=True)
        if a.deep or a.stream:
            near = near_money(chain)
            if a.deep:
                deep(client, s, day, near)
            if a.stream and near:
                stream(client, near)


if __name__ == "__main__":
    main()
