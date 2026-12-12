"""Compare ticket previews to fills and resting orders on the same paused exchange."""

import pytest
from fastapi.testclient import TestClient

from src.terminal import app as terminal


SYMBOL = "000001.SZ"


@pytest.fixture
def market(tmp_path, monkeypatch):
    monkeypatch.setattr(terminal, "DATA_DIR", tmp_path)
    monkeypatch.setattr(terminal, "AUTH_ROOT", tmp_path)
    state = terminal.ExchangeAppState(warmup_steps=0)
    state.sim_running = False
    monkeypatch.setattr(terminal, "state", state)
    with TestClient(terminal.app) as client:
        yield client


def post(client, path, payload):
    response = client.post(path, json=payload)
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize(("side", "order_type", "tif", "price", "qty", "expected"), [
    ("BUY", "LIMIT", "GTC", 11.55, 500, (500, 11.52, 0, 0)),
    ("BUY", "LIMIT", "GTC", 11.50, 500, (300, 11.50, 200, 0)),
    ("BUY", "LIMIT", "IOC", 11.50, 500, (300, 11.50, 0, 200)),
    ("BUY", "LIMIT", "FOK", 11.50, 500, (0, None, 0, 500)),
    ("BUY", "POST_ONLY", "GTC", 11.50, 500, (0, None, 0, 500)),
    ("BUY", "MARKET_5LVL_IOC", "GTC", 0, 800, (650, 11.53153846, 0, 150)),
    ("SELL", "LIMIT", "GTC", 11.45, 500, (500, 11.48, 0, 0)),
])
def test_preview_matches_fills_and_open_orders(market, side, order_type, tif, price, qty, expected):
    opposite = "SELL" if side == "BUY" else "BUY"
    levels = [(11.50, 300), (11.55, 200), (11.56, 50), (11.57, 50), (11.58, 50), (11.59, 250)]
    if opposite == "BUY":
        levels = [(11.50, 300), (11.45, 200)]
    for maker_price, size in levels:
        post(market, "/api/order", {"symbol": SYMBOL, "account_id": 2, "side": opposite,
                                    "price": maker_price, "qty": size})
    ticket = {"symbol": SYMBOL, "side": side, "order_type": order_type, "tif": tif, "price": price, "qty": qty}
    preview = post(market, "/api/order/preview", ticket)
    order = post(market, "/api/order", ticket)
    account = market.get("/api/account/1").json()
    fills = [f for f in account["recent_fills"] if f["order_id"] == order["order_id"]]
    filled = sum(f["qty"] for f in fills)
    resting = sum(o["open_qty"] for o in account["open_orders"] if o["order_id"] == order["order_id"])
    assert preview["status_code"] == order["status_code"]
    assert preview["filled_qty"] == filled == expected[0]
    assert preview["resting_qty"] == resting == expected[2]
    assert preview["canceled_qty"] == qty - filled - resting == expected[3]
    if fills:
        actual_avg = sum(f["price"] * f["qty"] for f in fills) / filled
        assert preview["avg_price"] == pytest.approx(actual_avg, abs=.00005)
        assert preview["avg_price"] == pytest.approx(expected[1], abs=.00005)
    else:
        assert preview["avg_price"] is None


@pytest.mark.parametrize(("mode", "tif", "filled", "own_order_survives"), [
    ("CANCEL_OLDEST", "GTC", 100, False),
    ("CANCEL_NEWEST", "GTC", 40, True),
    ("CANCEL_BOTH", "GTC", 40, False),
    ("CANCEL_OLDEST", "FOK", 0, True),
])
def test_preview_respects_fifo_when_own_order_is_between_two_other_orders(
    market, mode, tif, filled, own_order_survives
):
    sell = {"symbol": SYMBOL, "side": "SELL", "price": 11.50}
    post(market, "/api/order", {**sell, "account_id": 2, "qty": 40})
    own = post(market, "/api/order", {**sell, "account_id": 1, "qty": 50})["order_id"]
    post(market, "/api/order", {**sell, "account_id": 2, "qty": 80})
    buy = {"symbol": SYMBOL, "side": "BUY", "price": 11.50, "qty": 100, "stp_mode": mode, "tif": tif}
    preview = post(market, "/api/order/preview", buy)
    before = market.get("/api/account/1").json()
    assert any(o["order_id"] == own and o["open_qty"] == 50 for o in before["open_orders"])
    order = post(market, "/api/order", buy)
    after = market.get("/api/account/1").json()
    trades = [f for f in after["recent_fills"] if f["order_id"] == order["order_id"]]
    assert preview["status_code"] == order["status_code"]
    assert preview["filled_qty"] == sum(f["qty"] for f in trades) == filled
    assert preview["canceled_qty"] == 100 - filled
    assert preview["resting_qty"] == 0
    assert any(o["order_id"] == own for o in after["open_orders"]) == own_order_survives


@pytest.mark.parametrize(("side", "price", "qty", "code"), [
    ("BUY", 99.00, 100, 10),
    ("BUY", 11.50, 2_000_000, 11),
    ("SELL", 11.50, 50_001, 12),
])
def test_preview_and_submission_reject_same_unavailable_order(market, side, price, qty, code):
    ticket = {"symbol": SYMBOL, "side": side, "price": price, "qty": qty}
    preview = post(market, "/api/order/preview", ticket)
    assert preview["status_code"] == post(market, "/api/order", ticket)["status_code"] == code
    assert preview["filled_qty"] == preview["resting_qty"] == preview["canceled_qty"] == 0
    assert preview["avg_price"] is None
    assert preview["reason"]


def test_repeated_preview_preserves_account_journal_and_last_checkpoint(market):
    state = terminal.state
    state.user = terminal.user_store().register("previewer", "test-password")
    arena = state.arena
    post(market, "/api/order", {"symbol": SYMBOL, "side": "SELL", "account_id": 2, "price": 11.50, "qty": 100})
    ticket = {"symbol": SYMBOL, "side": "BUY", "price": 11.50, "qty": 100, "take_profit_price": 12.50}
    ledger = arena.exchange.export_state()
    account = market.get("/api/account/1").json()
    session_url = f"/api/journal/sessions/{state.journal.session_id}"
    journal = market.get(session_url).json()
    saved_at = state.autosaved_at
    last_oid = arena._oid_counter
    strategies = set(arena.live_manager.strategies)
    assert saved_at is not None
    for _ in range(2):
        assert post(market, "/api/order/preview", ticket)["filled_qty"] > 0
    assert state.autosaved_at == saved_at
    assert arena._oid_counter == last_oid
    assert set(arena.live_manager.strategies) == strategies
    assert arena.exchange.export_state() == ledger
    assert market.get("/api/account/1").json() == account
    assert market.get(session_url).json() == journal
