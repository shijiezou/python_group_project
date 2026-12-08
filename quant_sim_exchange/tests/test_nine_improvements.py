"""Automated Acceptance Tests for All 9 Platform Improvements."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient

from src.backtest.corporate_actions import CorporateActionEvent
from src.backtest.engine import FullEventBacktestEngine
from src.bots.simulation_agents import NHPPFlowScheduler
from src.core.fixed_point import cash_from_str, price_from_str
from src.distributed.grid_scheduler import GridSearchScheduler, expand_param_grid
from src.sdk import SimExchangeClient
from src.storage.parquet_store import ParquetTickStore, close_all_arrow_mmaps
from src.strategies.builtin_strategies import DualMATrendStrategy, PassiveSpreadMakerStrategy
from src.terminal import app as terminal


def test_imp1_api_and_ws_e2e_latency_benchmark() -> None:
    """Verify nanosecond telemetry (`engine_core`, `gateway_to_hub`, `e2e_ws_Loop`) P50/P95/P99."""
    with TestClient(terminal.app) as client:
        res = client.post("/api/latency/benchmark", json={"symbol": "000001.SZ", "n_orders": 25})
        assert res.status_code == 200
        summary = res.json()["summary"]

        for stage in ("engine_core", "gateway_to_hub", "e2e_ws_Loop"):
            st = summary[stage]
            assert st["count"] >= 25
            assert 0.0 <= st["min_us"] <= st["p50_us"] <= st["p95_us"] <= st["p99_us"] <= st["max_us"]

        # Verify manual client-side report endpoint also records cleanly
        rep = client.post("/api/latency/report", json={"e2e_duration_ns": 185_000})
        assert rep.status_code == 200
        assert rep.json()["e2e_ws_Loop"]["count"] >= 26
        assert client.get("/api/reconcile").json()["cash_net_drift_micro"] == 0


def test_imp2_generalized_l2_dataset_custom_grid_and_2d_heatmap(tmp_path: Path, monkeypatch) -> None:
    """Verify arbitrary L2 dataset generation, custom grid bounds/steps, and 2D Parameter Heatmap."""
    monkeypatch.setattr(terminal, "DATA_DIR", tmp_path)
    try:
        with TestClient(terminal.app) as client:
            gen = client.post(
                "/api/datasets/l2/generate",
                json={"symbol": "300750.SZ", "n_rows": 20_000, "trade_date": "2026-12-06", "seed": 77},
            )
            assert gen.status_code == 200
            ds_id = gen.json()["created"]["dataset_id"]
            assert ds_id == "l2_300750_SZ_20000.arrow"

            ds_list = client.get("/api/datasets/l2").json()["datasets"]
            assert any(d["dataset_id"] == ds_id and d["symbol"] == "300750.SZ" for d in ds_list)

            grid_res = client.post(
                "/api/backtest/run_grid",
                json={
                    "dataset_id": ds_id,
                    "symbol": "300750.SZ",
                    "strategy_family": "njit_dual_ma_maker",
                    "backend": "serial",
                    "max_workers": 1,
                    "fast_min": 5,
                    "fast_max": 15,
                    "fast_step": 5,
                    "slow_min": 25,
                    "slow_max": 45,
                    "slow_step": 10,
                    "thresholds": [100, 200],
                    "order_qtys": [200],
                },
            )
            assert grid_res.status_code == 200, grid_res.text
            body = grid_res.json()
            assert body["dataset_id"] == ds_id
            assert body["dataset_rows"] == 20_000
            assert body["symbol"] == "300750.SZ"
            assert body["total_tasks"] == 18  # 3 fast * 3 slow * 2 thresholds

            hm = body["heatmap_2d"]
            assert hm["fast_axis"] == [5, 10, 15]
            assert hm["slow_axis"] == [25, 35, 45]
            assert len(hm["sharpe_matrix"]) == 3 and len(hm["sharpe_matrix"][0]) == 3
            assert 0.0 <= hm["plateau_score_pct"] <= 100.0
    finally:
        close_all_arrow_mmaps()


def test_imp3_lossless_snapshot_save_load_delete(tmp_path: Path, monkeypatch) -> None:
    """Verify exact FIFO resting orders, account balances & frozen cash survive Save -> Shock -> Load."""
    monkeypatch.setattr(terminal, "DATA_DIR", tmp_path)
    with TestClient(terminal.app) as client:
        # Pause background simulation so resting book state is 100% deterministic
        status0 = client.get("/api/bots/settings").json()
        if status0["sim_running"]:
            client.post("/api/sim/toggle")

        try:
            snap0 = client.get("/api/snapshot/000001.SZ").json()
            passive_bid = round(max(snap0["lower_limit"] + 0.02, snap0["bids"][0]["price"] - 0.04), 2)
            ord_res = client.post(
                "/api/order",
                json={
                    "account_id": 1,
                    "symbol": "000001.SZ",
                    "side": "BUY",
                    "order_type": "POST_ONLY",
                    "tif": "GTC",
                    "price": passive_bid,
                    "qty": 700,
                },
            ).json()
            assert ord_res["accepted"] and ord_res["status_code"] == 1
            saved_oid = ord_res["order_id"]

            acc_before = client.get("/api/account/1").json()
            assert any(o["order_id"] == saved_oid and o["open_qty"] == 700 for o in acc_before["open_orders"])

            # Save snapshot
            save_resp = client.post("/api/snapshots/save", json={"label": "单元测试快照"})
            assert save_resp.status_code == 200
            snap_id = save_resp.json()["saved"]["snapshot_id"]

            # Mutate state heavily: cancel our order and inject a liquidity shock!
            assert client.post("/api/cancel", json={"order_id": saved_oid}).json()["canceled"]
            assert client.post("/api/shock", json={"symbol": "000001.SZ", "side": "BUY"}).status_code == 200
            acc_mutated = client.get("/api/account/1").json()
            assert not any(o["order_id"] == saved_oid for o in acc_mutated["open_orders"])

            # Restore snapshot and verify exact recovery + zero conservation drift!
            load_resp = client.post("/api/snapshots/load", json={"snapshot_id": snap_id})
            assert load_resp.status_code == 200
            assert load_resp.json()["restored"]["audit"]["cash_net_drift"] == 0

            acc_restored = client.get("/api/account/1").json()
            assert acc_restored["cash_available_micro"] == acc_before["cash_available_micro"]
            assert acc_restored["cash_frozen_cny"] == acc_before["cash_frozen_cny"]
            assert any(o["order_id"] == saved_oid and o["open_qty"] == 700 for o in acc_restored["open_orders"])

            # Clean up our order and delete snapshot
            client.post("/api/cancel", json={"order_id": saved_oid})
            del_resp = client.delete(f"/api/snapshots/{snap_id}")
            assert del_resp.status_code == 200
            assert client.get("/api/snapshots").json()["snapshots"] == []
        finally:
            if not client.get("/api/bots/settings").json()["sim_running"]:
                client.post("/api/sim/toggle")


def test_imp4_dual_track_adjustment_factor_prevents_ex_dividend_false_sell() -> None:
    """Prove Dual-Track (backward-adjusted signal + unadjusted clearing) eliminates false ex-right sells."""
    n = 90
    ex_idx = 50
    ts_ns = 1_765_000_000_000_000_000 + np.arange(n, dtype=np.int64) * 60_000_000_000
    last_px = np.empty(n, dtype=np.int64)

    # Step up on even bars (staying flat on odd bars so gateway-delayed IOC orders cross deterministically)
    cur_px = price_from_str("100.0000")
    for i in range(n):
        if i == ex_idx:
            # 2-for-1 split + 1.00 CNY dividend -> ~50% raw price drop on ex-dividend bar!
            cur_px = (cur_px - price_from_str("1.0000")) // 2
        elif i % 2 == 0:
            cur_px += price_from_str("0.4000") if i < ex_idx else price_from_str("0.2000")
        last_px[i] = cur_px

    cols = {
        "ts_ns": ts_ns,
        "seq_id": np.arange(1, n + 1, dtype=np.int64),
        "bid_px_1": last_px - 100,
        "bid_qty_1": np.full(n, 10_000, dtype=np.int64),
        "ask_px_1": last_px + 100,
        "ask_qty_1": np.full(n, 10_000, dtype=np.int64),
        "last_px_tick": last_px,
        "interval_volume": np.full(n, 5_000, dtype=np.int64),
    }
    action = CorporateActionEvent(
        symbol="300750.SZ",
        ex_ts_ns=int(ts_ns[ex_idx]),
        cash_div_micro_per_share=1_000_000,  # 1.00 CNY/sh
        split_num=20,
        split_den=10,
    )

    # 1) WITHOUT adjustment factor: raw ~50% ex-right cliff triggers false death-cross SELL orders!
    bt_raw = FullEventBacktestEngine(initial_cash_micro=cash_from_str("500000"))
    strat_raw = DualMATrendStrategy("300750.SZ", fast_window=5, slow_window=20, order_qty=200, threshold_ticks=50)
    attr_raw, meta_raw = bt_raw.run_columnar("300750.SZ", cols, strat_raw, corporate_actions=None)
    assert meta_raw["cash_net_drift_micro"] == 0
    assert attr_raw.total_trades >= 4  # 3 buy tranches (600 sh) + false sell liquidations on ex-right cliff!
    assert attr_raw.final_equity_cny < 480_000.0  # Unadjusted false liquidation suffers artificial crash

    # 2) WITH Dual-Track adjustment factor: signal stays continuous, zero false sell, bonus shares + dividend settled!
    bt_adj = FullEventBacktestEngine(initial_cash_micro=cash_from_str("500000"))
    strat_adj = DualMATrendStrategy("300750.SZ", fast_window=5, slow_window=20, order_qty=200, threshold_ticks=50)
    attr_adj, meta_adj = bt_adj.run_columnar("300750.SZ", cols, strat_adj, corporate_actions=[action])
    assert meta_adj["cash_net_drift_micro"] == 0
    assert attr_adj.total_trades == 3  # Bought 3 tranches (600 sh -> 1200 sh post-split) and NEVER falsely sold!
    assert attr_adj.final_equity_cny > 505_000.0  # True positive MTM gain across split + cash dividend!


def test_imp5_shared_capital_multisymbol_portfolio_rotation() -> None:
    """Verify multi-symbol dynamic momentum rotation on a single shared cash ledger (`drift == 0`)."""
    with TestClient(terminal.app) as client:
        res = client.post(
            "/api/backtest/portfolio/run",
            json={
                "source_mode": "demo_ex_dividend",
                "n_steps": 180,
                "initial_cash_cny": 1_000_000.0,
                "lookback_bars": 15,
                "rebalance_every_bars": 5,
                "top_k": 2,
                "use_adj_factor": True,
                "compare_unadjusted": True,
            },
        )
        assert res.status_code == 200, res.text
        rep = res.json()
        assert rep["cash_drift_micro"] == 0
        assert rep["dual_track_comparison"]["counterpart_cash_drift_micro"] == 0
        assert rep["rebalance_count"] > 10
        assert len(rep["per_symbol_breakdown"]) == 4
        catl = next(x for x in rep["per_symbol_breakdown"] if x["symbol"] == "300750.SZ")
        assert catl["final_adj_factor"] > 1.45


def test_imp6_python_strategy_client_sdk_sync_execution() -> None:
    """Verify standalone Python `SimExchangeClient` SDK runs an unmodified `IsomorphicStrategy`."""
    with TestClient(terminal.app) as raw_client:
        with SimExchangeClient(http_client=raw_client) as sdk:
            syms = sdk.get_symbols()["symbols"]
            assert {row["symbol"] for row in syms} >= {"000001.SZ", "300750.SZ", "600519.SH", "510300.SH"}

            strat = PassiveSpreadMakerStrategy(symbol="000001.SZ", quote_qty=100, requote_interval_ticks=1)
            run_info = sdk.run_strategy_polling(strat, symbol="000001.SZ", account_id=1, steps=4, interval_sec=0.0)
            assert run_info["ticks_processed"] == 4
            sdk.cancel_all_orders(account_id=1, symbol="000001.SZ")

            audit = sdk.get_audit_dashboard()
            assert audit["passed"] is True
            assert audit["cash_drift_micro"] == 0


def test_imp7_nhpp_poisson_flow_and_multispeed_switching() -> None:
    """Verify NHPP Poisson order-flow regimes and `1x / 5x / 10x` speed modulation."""
    sched_1x = NHPPFlowScheduler(seed=42)
    sched_10x = NHPPFlowScheduler(seed=42)

    seen_regimes: set[str] = set()
    delays_1x = []
    delays_10x = []
    for _ in range(120):
        delays_1x.append(sched_1x.advance_and_sample_delay(speed_multiplier=1.0, poisson_enabled=True))
        seen_regimes.add(sched_1x.current_regime.code)
        delays_10x.append(sched_10x.advance_and_sample_delay(speed_multiplier=10.0, poisson_enabled=True))

    # Must cycle across multiple distinct Poisson regimes including drought & cluster
    assert len(seen_regimes) >= 3
    assert "LIQUIDITY_DROUGHT" in seen_regimes
    assert np.mean(delays_10x) < np.mean(delays_1x) * 0.30

    with TestClient(terminal.app) as client:
        r5 = client.post("/api/sim/speed", json={"speed_multiplier": 5.0, "poisson_mode": True})
        assert r5.status_code == 200 and r5.json()["speed_multiplier"] == 5.0
        r1 = client.post("/api/sim/speed", json={"speed_multiplier": 1.0, "poisson_mode": True})
        assert r1.status_code == 200 and r1.json()["speed_multiplier"] == 1.0


def test_imp8_risk_control_and_conservation_audit_dashboard() -> None:
    """Verify `/api/audit/dashboard` tracks STP intercepts, FOK+STP rollbacks, and zero-drift lamps."""
    with TestClient(terminal.app) as client:
        if client.get("/api/bots/settings").json()["sim_running"]:
            client.post("/api/sim/toggle")
        try:
            before = client.get("/api/audit/dashboard").json()
            stp0 = before["risk_counters"]["stp_intercepts"]
            fok_stp0 = before["risk_counters"]["fok_stp_rollbacks"]

            # Clear Ask-1 (using Bot Account #90) to open an empty tick inside spread!
            snap = client.get("/api/snapshot/000001.SZ").json()
            ask0_px = snap["asks"][0]["price"]
            ask0_qty = snap["asks"][0]["qty"]
            client.post(
                "/api/order",
                json={
                    "account_id": 90,
                    "symbol": "000001.SZ",
                    "side": "BUY",
                    "order_type": "LIMIT",
                    "tif": "IOC",
                    "price": ask0_px,
                    "qty": ask0_qty,
                },
            )

            # 1) Now `ask0_px` has zero bot asks and is strictly > `best_bid`: rest Account #1 SELL there, then self-cross!
            sell_res = client.post(
                "/api/order",
                json={
                    "account_id": 1,
                    "symbol": "000001.SZ",
                    "side": "SELL",
                    "order_type": "POST_ONLY",
                    "tif": "GTC",
                    "price": ask0_px,
                    "qty": 100,
                },
            ).json()
            assert sell_res["status_code"] == 1
            buy_stp = client.post(
                "/api/order",
                json={
                    "account_id": 1,
                    "symbol": "000001.SZ",
                    "side": "BUY",
                    "order_type": "LIMIT",
                    "tif": "IOC",
                    "price": ask0_px,
                    "qty": 100,
                    "stp_mode": "CANCEL_OLDEST",
                },
            ).json()
            assert buy_stp["accepted"]

            # 2) Trigger FOK + STP atomic rollback: rest Account #1 SELL behind current Ask-1, then FOK sweep across Ask-1 into own order!
            snap2 = client.get("/api/snapshot/000001.SZ").json()
            bot_ask1_px = snap2["asks"][0]["price"]
            bot_ask1_qty = snap2["asks"][0]["qty"]
            # Clear Ask-2 if needed, or append at tail of `bot_ask1_px`! Appending at tail of `bot_ask1_px` guarantees FOK eats bot first, then hits Account #1!
            own_tail = client.post(
                "/api/order",
                json={
                    "account_id": 1,
                    "symbol": "000001.SZ",
                    "side": "SELL",
                    "order_type": "POST_ONLY",
                    "tif": "GTC",
                    "price": bot_ask1_px,
                    "qty": 200,
                },
            ).json()
            assert own_tail["status_code"] == 1
            fok_res = client.post(
                "/api/order",
                json={
                    "account_id": 1,
                    "symbol": "000001.SZ",
                    "side": "BUY",
                    "order_type": "LIMIT",
                    "tif": "FOK",
                    "price": bot_ask1_px,
                    "qty": bot_ask1_qty + 100,
                    "stp_mode": "CANCEL_OLDEST",
                },
            ).json()
            assert fok_res["status"] == "CANCELED"
            client.post("/api/cancel", json={"order_id": own_tail["order_id"]})

            after = client.get("/api/audit/dashboard").json()
            assert after["passed"] is True
            assert after["cash_drift_micro"] == 0
            assert after["all_securities_conserved"] is True
            assert after["risk_counters"]["stp_intercepts"] >= stp0 + 1
            assert after["risk_counters"]["fok_stp_rollbacks"] >= fok_stp0 + 1
        finally:
            if not client.get("/api/bots/settings").json()["sim_running"]:
                client.post("/api/sim/toggle")


def test_imp9_ray_distributed_scheduler_parity(tmp_path: Path) -> None:
    """Verify `GridSearchScheduler(backend='ray')` produces exact parity with serial baseline."""
    store = ParquetTickStore(tmp_path / "pq_ray")
    store.generate_and_store_synthetic(
        trade_date="2026-12-06",
        symbol="000001.SZ",
        n_rows=30_000,
        init_mid_tick=115_000,
        tick_step=100,
        seed=99,
    )
    arrow_path, _ = store.materialize_arrow_mmap_slice(tmp_path / "ray_slice.arrow", symbol="000001.SZ")
    grid = expand_param_grid(
        {
            "fast_win": [6, 12],
            "slow_win": [30, 50],
            "threshold_ticks": [100],
            "order_qty": [200],
        }
    )
    try:
        s_serial = GridSearchScheduler(tmp_path / "serial.db", max_workers=1, backend="serial").run_grid_search(
            arrow_path, "000001.SZ", "njit_dual_ma_maker", grid, top_k_stress_gate=2
        )
        s_ray = GridSearchScheduler(tmp_path / "ray.db", max_workers=2, backend="ray").run_grid_search(
            arrow_path, "000001.SZ", "njit_dual_ma_maker", grid, top_k_stress_gate=2, microbatch_size=2
        )
        assert s_ray.total_tasks == s_serial.total_tasks == 4
        assert [r["sharpe_ratio"] for r in s_ray.leaderboard] == [r["sharpe_ratio"] for r in s_serial.leaderboard]
        assert all(r["cash_drift_micro"] == 0 for r in s_ray.leaderboard)
    finally:
        close_all_arrow_mmaps()
