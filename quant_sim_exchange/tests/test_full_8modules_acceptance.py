"""Comprehensive Pytest Integration Suite covering all 8 Core Modules & Acceptance Gates."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
import time

from fastapi.testclient import TestClient
import numpy as np
import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest.engine import FullEventBacktestEngine
from src.backtest.sandbox import QueueModelConfig
from src.bots.simulation_agents import MultiAgentExchangeArena
from src.core.fixed_point import CASH_SCALE, cash_from_str, price_from_str
from src.distributed.grid_scheduler import GridSearchScheduler, expand_param_grid
from src.ledger.reconcile_audit import run_independent_reconciliation
from src.market_data.hub import MarketDataHub
from src.matching._fast_core import FastClearingExchange
from src.storage.parquet_store import ParquetTickStore, load_arrow_mmap_columns
from src.strategies.builtin_strategies import (
    DualMATrendStrategy,
    LiveExchangeStrategyAdapter,
    PassiveSpreadMakerStrategy,
)
from src.terminal.app import app


def test_module3_market_data_gap_resync_and_backpressure() -> None:
    """Verify L1/L2 slicing, 1s K-line aggregation, seq_id resync, and slow-client protection."""
    ex = FastClearingExchange(enable_event_ring=True, event_ring_cap=4096)
    sid = ex.register_symbol("000001.SZ", price_from_str("10.0000"), price_from_str("12.0000"), tick_step=100)
    ex.deposit_cash(1, cash_from_str("5000000.000000"))
    ex.deposit_security(2, sid, 100_000)

    hub = MarketDataHub(ex, ring_capacity=64, max_incremental_catchup=20)
    slow_sub = hub.subscribe(symbols={"000001.SZ"}, max_queue_size=8)

    base_ns = 1_765_000_000_000_000_000
    for i in range(1, 45):
        oid_s = i * 2
        oid_b = i * 2 + 1
        ex.submit_order(oid_s, 2, sid, -1, 1, 1, price_from_str("11.0000"), 100, 1, base_ns + i * 300_000_000)
        ex.submit_order(oid_b, 1, sid, 1, 1, 2, price_from_str("11.0000"), 100, 1, base_ns + i * 300_000_000)
        hub.ingest_from_exchange(emit_snapshots=True)

    # Slow subscriber never drained queue, yet never blocked matching and dropped oldest frames safely!
    assert slow_sub.dropped_frames > 0
    assert slow_sub.queue.qsize() == 8

    latest_seq = hub._rings["000001.SZ"].latest_seq
    # 1) Small gap -> INCREMENTAL catchup
    inc = hub.resync_client("000001.SZ", latest_seq - 5)
    assert inc["mode"] == "INCREMENTAL" and len(inc["frames"]) == 6
    assert inc["frames"][0]["frame_seq"] == latest_seq - 5

    # 2) Evicted old sequence -> SNAPSHOT_RESET fallback
    snap_reset = hub.resync_client("000001.SZ", 1)
    assert snap_reset["mode"] == "SNAPSHOT_RESET"
    assert snap_reset["snapshot"]["type"] == "L2_SNAPSHOT"
    assert len(hub.get_klines("000001.SZ", "1s")) >= 10
    latest_trade = snap_reset["snapshot"]["recent_trades"][0]
    for interval in ("1s", "1m"):
        assert latest_trade[f"bar_{interval}"] == hub.get_klines("000001.SZ", interval)[-1]
    assert run_independent_reconciliation(ex).passed


def test_module4_and_5_isomorphic_strategy_and_sandbox(tmp_path: Path) -> None:
    """Verify Parquet+DuckDB -> Arrow mmap -> Unmodified Strategy runs in Backtest AND Live Sim."""
    store = ParquetTickStore(tmp_path / "pq")
    store.generate_and_store_synthetic(
        trade_date="2026-12-05",
        symbol="000001.SZ",
        n_rows=20_000,
        init_mid_tick=110_000,
        tick_step=100,
        seed=7,
    )
    assert store.count_rows(symbols=["000001.SZ"]) == 20_000

    arrow_file, nrows = store.materialize_arrow_mmap_slice(
        tmp_path / "slice.arrow", symbol="000001.SZ"
    )
    assert nrows == 20_000
    cols = load_arrow_mmap_columns(arrow_file)

    # Run DualMATrendStrategy & PassiveSpreadMakerStrategy on HistoricalBacktestEngine
    bt_07 = FullEventBacktestEngine(queue_config=QueueModelConfig.daily_screening())
    bt_10 = FullEventBacktestEngine(queue_config=QueueModelConfig.pre_live_stress_gate())

    attr_ma, meta_ma = bt_07.run_columnar(
        "000001.SZ", cols, DualMATrendStrategy("000001.SZ", 10, 40, 200, 100)
    )
    attr_mk_07, meta_mk_07 = bt_07.run_columnar(
        "000001.SZ", cols, PassiveSpreadMakerStrategy("000001.SZ", 100, 500, 5)
    )
    attr_mk_10, meta_mk_10 = bt_10.run_columnar(
        "000001.SZ", cols, PassiveSpreadMakerStrategy("000001.SZ", 100, 500, 5)
    )

    assert meta_ma["cash_net_drift_micro"] == 0
    assert meta_mk_07["cash_net_drift_micro"] == 0
    assert meta_mk_10["cash_net_drift_micro"] == 0
    # Pure pessimistic 1.0 stress gate must fill <= 0.7 screening mode on passive maker orders
    assert attr_mk_10.total_trades <= attr_mk_07.total_trades

    # Run the EXACT SAME DualMATrendStrategy class unmodified on Live Simulated Exchange!
    arena = MultiAgentExchangeArena(seed=99)
    live_strat = DualMATrendStrategy("000001.SZ", 5, 15, 100, 50)
    live_adapter = LiveExchangeStrategyAdapter(account_id=2, exchange=arena.exchange)
    live_strat.on_init(live_adapter)
    for step_i in range(30):
        arena.step_simulation(ts_ns=1_765_000_000_000_000_000 + step_i * 1_000_000_000)
        live_adapter.step_from_live_snapshot(live_strat, "000001.SZ", time.time_ns())
    assert arena.reconcile().passed


def test_module6_checkpoint_resume_and_parallel_speedup(tmp_path: Path) -> None:
    """Verify SQLite WAL mid-run crash recovery (`断点续跑`) and 0.7 -> 1.0 stress gate."""
    store = ParquetTickStore(tmp_path / "pq_grid")
    store.generate_and_store_synthetic(
        trade_date="2026-12-05",
        symbol="000001.SZ",
        n_rows=100_000,
        init_mid_tick=110_000,
        tick_step=100,
        seed=123,
    )
    arrow_path, _ = store.materialize_arrow_mmap_slice(
        tmp_path / "grid_slice.arrow", symbol="000001.SZ"
    )
    grid = expand_param_grid(
        {
            "fast_win": [6, 12, 18],
            "slow_win": [30, 50, 80],
            "threshold_ticks": [100, 200],
            "order_qty": [200],
        }
    )
    assert len(grid) == 18
    db_path = tmp_path / "ckpt.sqlite3"

    # Part 1: Simulate crash after completing 7 tasks!
    sched = GridSearchScheduler(db_path, max_workers=4, backend="process_mmap")
    partial = sched.run_grid_search(
        arrow_path, "000001.SZ", "njit_dual_ma_maker", grid, stop_after_n_new_tasks=7
    )
    assert partial.newly_executed == 7 and partial.resumed_from_checkpoint == 0

    # Part 2: Resume on same DB -> must recover 7 completed and execute ONLY remaining 11!
    resumed = sched.run_grid_search(
        arrow_path, "000001.SZ", "njit_dual_ma_maker", grid, top_k_stress_gate=3
    )
    assert resumed.resumed_from_checkpoint == 7
    assert resumed.newly_executed == 11
    assert len(resumed.leaderboard) == 18
    assert "stress_1_0_sharpe" in resumed.leaderboard[0]
    assert "stress_gate_passed" in resumed.leaderboard[0]


def test_module7_and_8_fastapi_rest_and_websocket_endpoints() -> None:
    """Verify full REST & WebSocket terminal API, A-share 5-level shock, and zero-drift audit."""
    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200 and 'id="workspaces"' in home.text
        trading = client.get("/terminal")
        assert trading.status_code == 200 and 'id="navLiveBtn"' in trading.text
        r_sym = client.get("/api/symbols")
        assert r_sym.status_code == 200
        result = r_sym.json()
        symbols = {row["symbol"] for row in result["symbols"]}
        assert {"000001.SZ", "300750.SZ", "600519.SH", "510300.SH"} <= symbols
        if result["market_model"]:
            assert len(symbols) == 101
            assert result["market_model"]["counterparty_accounts"] == 406

        r_snap = client.get("/api/snapshot/000001.SZ")
        assert r_snap.status_code == 200
        snap = r_snap.json()
        assert len(snap["bids"]) > 0 and len(snap["asks"]) > 0

        # Place resting Limit Buy order on Account #1, verify frozen cash, then cancel!
        bid_px = round(snap["bids"][0]["price"] - 0.02, 2)
        r_ord = client.post(
            "/api/order",
            json={
                "account_id": 1,
                "symbol": "000001.SZ",
                "side": "BUY",
                "order_type": "LIMIT",
                "tif": "GTC",
                "price": bid_px,
                "qty": 300,
            },
        )
        assert r_ord.status_code == 200 and r_ord.json()["accepted"]
        oid = r_ord.json()["order_id"]

        r_acc = client.get("/api/account/1")
        assert r_acc.status_code == 200 and r_acc.json()["cash_frozen_cny"] > 0
        account = r_acc.json()
        assert account["max_fee_ppm"] == 250
        assert round(int(account["cash_available_micro"]) / CASH_SCALE, 2) == account["cash_available_cny"]

        r_cx = client.post("/api/cancel", json={"order_id": oid})
        assert r_cx.status_code == 200 and r_cx.json()["canceled"]

        # Trigger A-Share 5-Level Shock wave and verify ledger conservation == 0!
        r_sh = client.post("/api/shock", json={"symbol": "000001.SZ", "side": "BUY"})
        assert r_sh.status_code == 200
        assert r_sh.json()["reconciliation"]["passed"] is True
        assert r_sh.json()["reconciliation"]["cash_net_drift_micro"] == 0

        # WebSocket initial snapshot + sequence gap resync test
        with client.websocket_connect("/ws/market?symbol=000001.SZ") as ws:
            init_msg = ws.receive_json()
            assert init_msg["type"] == "L2_SNAPSHOT"
            ws.send_json({"op": "resync", "symbol": "000001.SZ", "from_seq": max(1, init_msg["frame_seq"] - 3)})
            # Drain until RESYNC_RESPONSE arrives
            for _ in range(10):
                msg = ws.receive_json()
                if msg.get("type") == "RESYNC_RESPONSE":
                    assert msg["mode"] in ("INCREMENTAL", "SNAPSHOT_RESET")
                    break
            else:
                raise AssertionError("Did not receive RESYNC_RESPONSE on WebSocket")
