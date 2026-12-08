"""Fetch unadjusted daily and recent intraday bars into an offline install seed."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
import time

from src.market_data.catalog import STOCK_NAMES
from src.market_data.history import CHINA_TIME, SOURCE, HistoryStore, fetch_sina


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    today = datetime.now(CHINA_TIME).date()
    parser.add_argument("--end", type=date.fromisoformat, default=today)
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--period", choices=("1d", "5m", "15m", "30m", "60m"), default="1d")
    parser.add_argument("--output", type=Path, default=Path("data/bundled/market_history.sqlite3"))
    args = parser.parse_args()
    start = args.start or (args.end.replace(day=1, year=args.end.year - 3) + timedelta(days=args.end.day - 1))
    if start > args.end:
        parser.error("--start must be on or before --end")
    store = HistoryStore(args.output)
    failed = []
    minimum = 650 if args.period == "1d" else 1750

    def fetch(symbol: str) -> tuple[str, list]:
        for attempt in range(3):
            try:
                _, bars = fetch_sina(symbol, args.period, start, args.end,
                                     limit=1023 if args.period == "1d" else 1970)
                if len(bars) < minimum:
                    raise ValueError(f"{symbol} only returned {len(bars)} bars")
                return symbol, bars
            except (ValueError, RuntimeError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
        raise RuntimeError("Unreachable")

    with closing(store.connect()) as db, ThreadPoolExecutor(max_workers=4) as pool:
        db.execute("CREATE TABLE IF NOT EXISTS seed_info (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        first = int(datetime.combine(start, datetime.min.time(), CHINA_TIME).timestamp())
        end = int(datetime.combine(args.end + timedelta(days=1), datetime.min.time(), CHINA_TIME).timestamp())
        completed = {row[0] for row in db.execute("""
            SELECT symbol FROM bars WHERE period=? AND ts>=? AND ts<?
            GROUP BY symbol HAVING COUNT(*)>=? AND MAX(ts)>=?
        """, (args.period, first, end, minimum, end - 14 * 86400))}
        tasks = {pool.submit(fetch, symbol): symbol for symbol in STOCK_NAMES if symbol not in completed}
        for future in as_completed(tasks):
            try:
                symbol, bars = future.result()
            except (ValueError, RuntimeError, TimeoutError) as error:
                failed.append(tasks[future])
                print(error, flush=True)
                continue
            with db:
                db.execute("INSERT OR REPLACE INTO instruments VALUES (?,?)", (symbol, STOCK_NAMES[symbol]))
                db.executemany(
                    "INSERT OR REPLACE INTO bars VALUES (?,?,?,?,?,?,?,?)",
                    ((args.period, b.symbol, b.ts, b.open, b.high, b.low, b.close, b.volume) for b in bars),
                )
            print(symbol, len(bars), flush=True)
        if failed:
            raise SystemExit(f"Incomplete offline snapshot: {', '.join(sorted(failed))}")
        with db:
            db.executemany("INSERT OR REPLACE INTO seed_info VALUES (?,?)",
                           (("source", SOURCE), (f"{args.period}_start", start.isoformat()),
                            (f"{args.period}_end", args.end.isoformat())))
        print(tuple(db.execute("SELECT COUNT(DISTINCT symbol), COUNT(*) FROM bars").fetchone()), flush=True)
        db.execute("VACUUM")


if __name__ == "__main__":
    main()
