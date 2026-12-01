"""Compare what Schwab's option chain answers for SPX and NDX today, field by field, before any of our filtering.

    python bots/chain_probe.py                 # $SPX and $NDX, the nearest expiry from today
    python bots/chain_probe.py '$NDX' --day 2026-12-01

One request per symbol (calls and puts together), read-only like bots/gex_snapshot.py. Prints, per option root
(SPXW / SPX, NDXP / NDX) and settlement type: contracts, total volume, open interest, contracts with a bid, the
newest trade and quote times (New York), and the five most traded contracts. This shows whether a 0 volume on the
map comes from Schwab's answer itself or from our code (AM-settled filter, field names), and whether any NDX
contract has traded today.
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
        for o in sorted(os_, key=lambda o: -float(o.get("totalVolume") or 0))[:5]:
            lines.append(f"      {o.get('symbol')}: totalVolume {o.get('totalVolume')}  openInterest {o.get('openInterest')}  "
                         f"bid {o.get('bid')} ask {o.get('ask')} last {o.get('last')}  trade {at(o.get('tradeTimeInLong'))}  "
                         f"quote {at(o.get('quoteTimeInLong'))}")
    kept = contracts(drop_am_settled(chain))
    lines.append(f"   after our filter (AM-settled removed) and field mapping: {len(kept)} contracts, "
                 f"volume {kept.volume.sum():,.0f}, open interest {kept.open_interest.sum():,.0f}")
    return "\n".join(lines)


def main() -> None:
    snap.load_env()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("symbols", nargs="*", default=["$SPX", "$NDX"])
    ap.add_argument("--day", type=date.fromisoformat, default=None, help="expiry day (default: today, New York)")
    a = ap.parse_args()
    from schwab.client import Client
    client = make_client(os.environ["SCHWAB_API_KEY"], os.environ["SCHWAB_APP_SECRET"], os.environ["SCHWAB_TOKEN_PATH"],
                         extra=ReadOnlyClient.MARKET_DATA)
    now = datetime.now(NY)
    day = a.day or now.date()
    print(f"{now:%Y-%m-%d %H:%M:%S} New York, expiry {day}\n")
    for s in a.symbols:
        r = client.get_option_chain(s, contract_type=Client.Options.ContractType.ALL, include_underlying_quote=True,
                                    from_date=day, to_date=day)
        r.raise_for_status()
        print(report(r.json(), s) + "\n", flush=True)


if __name__ == "__main__":
    main()
