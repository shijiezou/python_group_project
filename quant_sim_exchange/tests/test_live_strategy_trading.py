"""Acceptance Tests for Live Strategy Trading, Blotter Attribution & TP/SL Market Watch."""

from __future__ import annotations

import time
from fastapi.testclient import TestClient

from src.terminal import app as terminal


def test_grid_maker_and_twap_live_strategy_lifecycle_and_blotter() -> None:
    """Verify creating Grid & TWAP bots in the live terminal places real LOB orders, attributes fills & K-line B/S marks, and cleans up with 0 drift."""
    with TestClient(terminal.app) as client:
        if client.get("/api/bots/settings").json()["sim_running"]:
            client.post("/api/sim/toggle")

        try:
            # 1. Create a Passive Grid Market-Making Bot on Account #1
            r_grid = client.post(
                "/api/live_strategies/create",
                json={
                    "template": "grid_maker",
                    "symbol": "000001.SZ",
                    "account_id": 1,
                    "name": "测试网格机器人",
                    "params": {
                        "grid_step_ticks": 200,
                        "levels_per_side": 2,
                        "order_qty": 200,
                        "max_inventory": 1000,
                    },
                },
            )
            assert r_grid.status_code == 200, r_grid.text
            grid_id = r_grid.json()["created"]

            acc1 = client.get("/api/account/1?symbol=000001.SZ").json()
            bot_open = [o for o in acc1["open_orders"] if o.get("strategy_id") == grid_id]
            assert len(bot_open) >= 2
            assert all(o["source_type"] == "STRATEGY" and o["source_label"] == "测试网格机器人" for o in bot_open)

            # 2. Create a TWAP Execution Bot (2 slices of 200 sh = 400 sh total)
            r_twap = client.post(
                "/api/live_strategies/create",
                json={
                    "template": "twap_exec",
                    "symbol": "000001.SZ",
                    "account_id": 1,
                    "name": "测试TWAP拆单",
                    "params": {
                        "side": "BUY",
                        "total_qty": 400,
                        "slice_qty": 200,
                        "interval_steps": 1,
                    },
                },
            )
            assert r_twap.status_code == 200
            twap_id = r_twap.json()["created"]

            # Advance one more simulation step so 2nd TWAP slice completes 400/400 shares!
            terminal.state.demo_arena.step_simulation(ts_ns=time.time_ns(), emit_snapshots=True)

            dash = client.get("/api/live_strategies?symbol=000001.SZ").json()
            twap_state = next(s for s in dash["strategies"] if s["strategy_id"] == twap_id)
            assert twap_state["cum_buy_qty"] == 400

            # Step once more to transition TWAP to COMPLETED
            terminal.state.demo_arena.step_simulation(ts_ns=time.time_ns(), emit_snapshots=True)
            dash2 = client.get("/api/live_strategies?symbol=000001.SZ").json()
            twap_state2 = next(s for s in dash2["strategies"] if s["strategy_id"] == twap_id)
            assert twap_state2["status"] == "COMPLETED"

            # Verify K-line B/S execution markers & fill blotter recorded the strategy fills
            acc_after = client.get("/api/account/1?symbol=000001.SZ").json()
            assert any(f["strategy_id"] == twap_id for f in acc_after["recent_fills"])
            assert any(mk["strategy_id"] == twap_id and mk["tag"] == "B" for mk in acc_after["kline_marks"])

            # 3. Pause, flatten/stop, and delete bots cleanly
            r_pause = client.post(f"/api/live_strategies/{grid_id}/action", json={"action": "pause"})
            assert r_pause.status_code == 200
            acc_paused = client.get("/api/account/1").json()
            assert not any(o.get("strategy_id") == grid_id for o in acc_paused["open_orders"])

            assert client.post(f"/api/live_strategies/{twap_id}/action", json={"action": "close_and_stop"}).status_code == 200
            assert client.post(f"/api/live_strategies/{grid_id}/action", json={"action": "delete"}).status_code == 200
            assert client.post(f"/api/live_strategies/{twap_id}/action", json={"action": "delete"}).status_code == 200

            assert client.get("/api/reconcile").json()["cash_net_drift_micro"] == 0
        finally:
            if not client.get("/api/bots/settings").json()["sim_running"]:
                client.post("/api/sim/toggle")


def test_manual_order_with_attached_tp_sl_guard_auto_triggers() -> None:
    """Verify submitting a manual order with TP/SL attaches a live watch guard that triggers automatically."""
    with TestClient(terminal.app) as client:
        if client.get("/api/bots/settings").json()["sim_running"]:
            client.post("/api/sim/toggle")

        try:
            snap = client.get("/api/snapshot/000001.SZ").json()
            ask_px = snap["asks"][0]["price"]
            last_px = snap["last_price"]

            # Place manual BUY order with TP set at or below current last_price so next tick immediately triggers TP!
            ord_res = client.post(
                "/api/order",
                json={
                    "account_id": 1,
                    "symbol": "000001.SZ",
                    "side": "BUY",
                    "order_type": "MARKET_5LVL_IOC",
                    "tif": "IOC",
                    "price": ask_px,
                    "qty": 200,
                    "take_profit_price": round(last_px - 0.05, 2),
                    "stop_loss_price": round(last_px - 0.50, 2),
                },
            )
            assert ord_res.status_code == 200
            guard_id = ord_res.json()["tp_sl_strategy_id"]
            assert guard_id is not None

            # Step live strategies -> guard sees current price >= take_profit_price and fires MARKET_5LVL_IOC SELL!
            terminal.state.demo_arena.live_manager.step_all(terminal.state.demo_arena, time.time_ns())

            dash = client.get("/api/live_strategies?symbol=000001.SZ").json()
            guard_info = next(s for s in dash["strategies"] if s["strategy_id"] == guard_id)
            assert guard_info["status"] == "TRIGGERED"
            assert guard_info["cum_sell_qty"] == guard_info["params"]["qty"] > 0

            client.post(f"/api/live_strategies/{guard_id}/action", json={"action": "delete"})
            assert client.get("/api/reconcile").json()["cash_net_drift_micro"] == 0
        finally:
            if not client.get("/api/bots/settings").json()["sim_running"]:
                client.post("/api/sim/toggle")
