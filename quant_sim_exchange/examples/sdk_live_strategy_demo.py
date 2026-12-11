"""Standalone Python Strategy SDK Demo: Run an external strategy & E2E WS benchmark against live terminal."""

from __future__ import annotations

import asyncio
import argparse
from getpass import getpass
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sdk import AsyncSimExchangeClient, SimExchangeClient
from src.strategies.builtin_strategies import PassiveSpreadMakerStrategy


async def main(base_url: str, username: str, password: str) -> None:
    with SimExchangeClient(base_url=base_url) as sync_client:
        sync_client.login(username, password)
        syms = sync_client.get_symbols()["symbols"]
        print(f"[SDK] Connected to Exchange ({len(syms)} symbols registered).")

        # 1. Run an unmodified IsomorphicStrategy externally via SDK!
        strat = PassiveSpreadMakerStrategy(symbol="000001.SZ", quote_qty=100, requote_interval_ticks=3)
        summary = sync_client.run_strategy_polling(strat, symbol="000001.SZ", steps=12, interval_sec=0.05)
        sync_client.cancel_all_orders(account_id=1, symbol="000001.SZ")
        print(f"[SDK] External Strategy Run Complete -> {summary}")

    # 2. Measure End-to-End HTTP -> Matching -> WebSocket Push Latency!
    async with AsyncSimExchangeClient(base_url=base_url) as async_client:
        await async_client.login(username, password)
        bench = await async_client.benchmark_e2e_ws_latency(symbol="000001.SZ", n_orders=30)
        print(
            f"[SDK] E2E Order->WS Latency ({bench['samples']} orders): "
            f"P50={bench['p50_us']} µs | P95={bench['p95_us']} µs | P99={bench['p99_us']} µs"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a strategy against your SIMEX profile")
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--username", required=True)
    args = parser.parse_args()
    asyncio.run(main(args.base_url, args.username, getpass("SIMEX password: ")))
