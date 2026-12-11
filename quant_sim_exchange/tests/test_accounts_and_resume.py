"""Real session authentication, isolated profiles and exact trading-state recovery."""

import sqlite3
import time

from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from src.sdk.client import SimExchangeClient
from src.storage.users import COOKIE_NAME
from src.terminal import app as terminal


@pytest.fixture
def real_auth(tmp_path, monkeypatch):
    monkeypatch.setattr(terminal, "AUTH_ROOT", tmp_path)
    monkeypatch.setattr(terminal, "DATA_DIR", tmp_path)
    monkeypatch.setattr(terminal, "state", terminal.ExchangeAppState())
    terminal.state.sim_running = False
    assert terminal.require_user not in terminal.app.dependency_overrides
    return tmp_path


def register(client, name):
    response = client.post("/api/auth/register", json={"username": name, "password": "local-test-password"})
    assert response.status_code == 200, response.text
    return response.json()["user"]


def login(client, name, password="local-test-password"):
    response = client.post("/api/auth/login", json={"username": name, "password": password})
    assert response.status_code == 200, response.text
    return response.json()["user"]


def passive_order(client, qty=100):
    symbol = "000001.SZ"
    snap = client.get(f"/api/snapshot/{symbol}").json()
    price = max(snap["lower_limit"], snap["bids"][0]["price"] - .10)
    response = client.post("/api/order", json={"symbol": symbol, "side": "BUY", "price": price,
        "qty": qty, "order_type": "POST_ONLY"})
    assert response.status_code == 200 and response.json()["accepted"], response.text
    return response.json()["order_id"]


def test_registration_login_logout_and_access_control(real_auth):
    with TestClient(terminal.app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/login").status_code == 200
        assert client.get("/terminal", follow_redirects=False).status_code == 303
        assert client.get("/api/account/1").status_code == 401
        assert client.post("/api/auth/register", json={"username": "aa", "password": "short"}).status_code == 422
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/market"):
                pass
        user = register(client, "alice")
        assert user["username"] == "alice"
        assert client.cookies.get(COOKIE_NAME)
        assert client.get("/api/auth/me").json()["user"] == user
        assert client.post("/api/auth/register", json={"username": "ALICE", "password": "another-password"}).status_code == 409
        assert client.post("/api/auth/login", json={"username": "alice", "password": "wrong-password"}).status_code == 401
        with client.websocket_connect("/ws/market?symbol=000001.SZ") as ws:
            assert ws.receive_json()["type"] == "L2_SNAPSHOT"
        token = client.cookies.get(COOKIE_NAME)
        assert client.post("/api/auth/logout").status_code == 204
        assert client.get("/api/account/1").status_code == 401
        assert client.get("/api/account/1", cookies={COOKIE_NAME: token}).status_code == 401
        login(client, "alice")
        assert client.get("/api/account/1").status_code == 200
    with sqlite3.connect(real_auth / "accounts.sqlite3") as con:
        row = con.execute("SELECT salt,password_hash FROM users").fetchone()
        assert len(row[0]) == 16 and len(row[1]) == 32
        assert b"local-test-password" not in row[1]


def test_profiles_isolate_accounts_strategies_journal_and_snapshots(real_auth):
    with TestClient(terminal.app) as client:
        alice = register(client, "alice")
        oid = passive_order(client, 200)
        before = client.get("/api/account/1").json()
        strategy = client.post("/api/live_strategies/create", json={"template": "grid_maker", "symbol": "000001.SZ", "name": "Alice strategy"}).json()["created"]
        client.post(f"/api/live_strategies/{strategy}/action", json={"action": "pause"})
        manual_snapshot = client.post("/api/snapshots/save", json={"label": "Alice save"}).json()["saved"]["snapshot_id"]
        journal_id = client.get("/api/journal/sessions").json()["current_session_id"]
        old_token = client.cookies.get(COOKIE_NAME)
        bob = register(client, "bob")
        assert bob["user_id"] != alice["user_id"]
        assert client.get("/api/auth/me", cookies={COOKIE_NAME: old_token}).status_code == 401
        after = client.get("/api/account/1").json()
        assert not any(order["order_id"] == oid for order in after["open_orders"])
        assert not any(item["name"] == "Alice strategy" for item in client.get("/api/live_strategies").json()["strategies"])
        assert client.get(f"/api/journal/sessions/{journal_id}").status_code == 404
        assert client.post("/api/snapshots/load", json={"snapshot_id": manual_snapshot}).status_code == 404
        login(client, "alice")
        restored = client.get("/api/account/1").json()
        assert restored["cash_available_micro"] == before["cash_available_micro"]
        assert restored["cash_frozen_cny"] == before["cash_frozen_cny"]
        assert any(order["order_id"] == oid for order in restored["open_orders"])
        assert any(item["name"] == "Alice strategy" and item["status"] == "PAUSED"
                   for item in client.get("/api/live_strategies").json()["strategies"])
        assert client.get(f"/api/journal/sessions/{journal_id}").status_code == 200


def test_restart_restores_cash_positions_orders_costs_and_strategy_progress(real_auth):
    with TestClient(terminal.app) as client:
        register(client, "alice")
        oid = passive_order(client)
        snap = client.get("/api/snapshot/000001.SZ").json()
        bought = client.post("/api/order", json={"symbol": "000001.SZ", "side": "BUY", "price": snap["asks"][0]["price"], "qty": 100}).json()
        assert bought["accepted"]
        response = client.post("/api/live_strategies/create", json={"template": "twap_exec", "symbol": "000001.SZ",
            "params": {"side": "BUY", "total_qty": 500, "slice_qty": 100, "interval_steps": 5}})
        assert response.status_code == 200
        strategy_id = response.json()["created"]
        before = client.get("/api/account/1").json()
        strategy_before = next(s for s in client.get("/api/live_strategies").json()["strategies"] if s["strategy_id"] == strategy_id)
        token = client.cookies.get(COOKIE_NAME)
        assert terminal.state.autosaved_at
    terminal.state = terminal.ExchangeAppState(warmup_steps=0)
    with TestClient(terminal.app) as restarted:
        restarted.cookies.set(COOKIE_NAME, token)
        assert restarted.get("/api/auth/me").status_code == 200
        after = restarted.get("/api/account/1").json()
        assert after["cash_available_micro"] == before["cash_available_micro"]
        assert after["cash_frozen_cny"] == before["cash_frozen_cny"]
        assert after["positions"] == before["positions"]
        assert any(o["order_id"] == oid for o in after["open_orders"])
        strategy_after = next(s for s in restarted.get("/api/live_strategies").json()["strategies"] if s["strategy_id"] == strategy_id)
        for key in ("params", "step_count", "cum_buy_qty", "total_fills", "total_fees_cny"):
            assert strategy_after[key] == strategy_before[key]
        assert not restarted.get("/api/bots/settings").json()["sim_running"]
        assert restarted.post("/api/cancel", json={"order_id": oid}).json()["canceled"]
        assert restarted.get("/api/reconcile").json()["passed"]


def test_sdk_login_and_saved_checkpoint_can_recover_without_shutdown(real_auth):
    with TestClient(terminal.app) as client:
        user = register(client, "alice")
        client.post("/api/auth/logout")
        with SimExchangeClient(http_client=client) as sdk:
            sdk.login("alice", "local-test-password")
            oid = passive_order(client)
            saved_cash = sdk.get_account()["cash_available_micro"]
            # The checkpoint already exists before the process's shutdown handler runs.
            root = real_auth / "profiles" / user["user_id"]
            from src.storage.snapshot_store import ExchangeSnapshotStore
            checkpoint = ExchangeSnapshotStore(root / "snapshots" / "arena_snapshots.sqlite3")
            restored_arena, metadata = checkpoint.restore_terminal(terminal.ExchangeAppState(warmup_steps=0).demo_arena, "__autosave__")
            assert str(restored_arena.exchange.get_cash_available(1)) == saved_cash
            assert any(order["order_id"] == oid for order in restored_arena.exchange.list_open_orders(account_id=1))
            assert metadata["runtime_state"]["manager"]["orders"]
            assert "__autosave__" not in {item["snapshot_id"] for item in sdk.list_snapshots()["snapshots"]}


def test_periodic_checkpoint_runs_without_an_http_write(real_auth, monkeypatch):
    monkeypatch.setattr(terminal, "AUTOSAVE_INTERVAL_SECONDS", .03)
    with TestClient(terminal.app) as client:
        register(client, "alice")
        terminal.state.sim_speed = 3
        for _ in range(40):
            _, _, envelope = terminal.snapshot_store()._read("__autosave__")
            if envelope["runtime_state"]["sim_speed"] == 3:
                break
            time.sleep(.02)
        assert envelope["runtime_state"]["sim_speed"] == 3
