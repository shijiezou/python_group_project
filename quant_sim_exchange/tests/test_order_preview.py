"""Exercise manual tickets, amendments and attached guards on a paused exchange."""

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


def place(client, account, side, price, qty, **options):
    return post(client, "/api/order", {"account_id": account, "symbol": SYMBOL, "side": side,
                                      "price": price, "qty": qty, **options})


def amendment(order, expected, price, qty):
    return {"market_id": terminal.state.market_id, "order_id": order["order_id"],
            "expected_open_qty": expected, "price": price, "qty": qty}


def pending(client):
    return {o["order_id"]: o for o in client.get("/api/account/1").json()["open_orders"]}


def test_partial_fill_then_cancel_protects_only_new_shares(market):
    place(market, 2, "SELL", 11.50, 200)
    buy = place(market, 1, "BUY", 11.50, 500, stop_loss_price=11.40)
    assert pending(market)[buy["order_id"]]["open_qty"] == 300
    post(market, "/api/cancel", {"order_id": buy["order_id"]})
    place(market, 2, "BUY", 11.39, 1000)
    place(market, 90, "SELL", 11.39, 100)
    arena = terminal.state.arena
    arena.live_manager.step_all(arena, 100_000_000_000)
    guard = arena.live_manager.strategies[buy["tp_sl_strategy_id"]]
    assert guard.status == "TRIGGERED"
    assert guard.cum_sell_qty == 200
    assert arena.exchange.get_sec_available(1, arena.exchange.sym_to_id[SYMBOL]) == 50_000
    action = f"/api/live_strategies/{guard.strategy_id}/action"
    assert market.post(action, json={"action": "resume"}).status_code == 409


def test_unfilled_guard_waits_then_stops_on_cancel(market):
    buy = place(market, 1, "BUY", 11.43, 500, take_profit_price=11.00)
    arena = terminal.state.arena
    guard = arena.live_manager.strategies[buy["tp_sl_strategy_id"]]
    arena.live_manager.step_all(arena, 100_000_000_000)
    assert guard.status == "RUNNING" and guard.params["qty"] == 0 and guard.total_orders == 0
    post(market, "/api/cancel", {"order_id": buy["order_id"]})
    assert guard.status == "STOPPED" and guard.total_orders == 0


def test_guard_follows_replacements_and_snapshot_and_cancels_remainder(market):
    buy = place(market, 1, "BUY", 11.50, 500, take_profit_price=11.54)
    place(market, 2, "SELL", 11.50, 200)
    second = post(market, "/api/order/amend", amendment(buy, 300, 11.49, 400))
    place(market, 2, "SELL", 11.49, 50)
    third = post(market, "/api/order/amend", amendment(second, 350, 11.48, 150))
    assert buy["tp_sl_strategy_id"] == second["tp_sl_strategy_id"] == third["tp_sl_strategy_id"]
    saved = post(market, "/api/snapshots/save", {"label": "guard"})["saved"]
    post(market, "/api/snapshots/load", {"snapshot_id": saved["snapshot_id"]})
    place(market, 2, "SELL", 11.48, 100)
    assert pending(market)[third["order_id"]]["open_qty"] == 50
    place(market, 2, "BUY", 11.55, 1000)
    place(market, 90, "SELL", 11.55, 100)
    arena = terminal.state.arena
    arena.live_manager.step_all(arena, 100_000_000_000)
    guard = arena.live_manager.strategies[buy["tp_sl_strategy_id"]]
    assert guard.entry_order_id == third["order_id"]
    assert guard.cum_sell_qty == guard.params["qty"] == 350
    assert not pending(market)


def test_queue_counts_only_same_price_and_amendment_joins_tail(market):
    place(market, 2, "BUY", 11.50, 200)
    place(market, 2, "BUY", 11.51, 100)
    first = place(market, 1, "BUY", 11.50, 150)
    last = place(market, 1, "BUY", 11.50, 300)
    orders = pending(market)
    assert orders[first["order_id"]]["ahead_qty"] == 200
    assert orders[last["order_id"]]["ahead_qty"] == 350
    place(market, 2, "SELL", 11.50, 180, stp_mode="NONE")
    new = post(market, "/api/order/amend", amendment(first, 150, 11.50, 100))
    orders = pending(market)
    assert first["order_id"] not in orders
    assert orders[last["order_id"]]["ahead_qty"] == 120
    assert orders[new["order_id"]]["ahead_qty"] == 420
    assert orders[new["order_id"]]["can_amend"]


def test_amend_rejections_preserve_order_priority_and_funds(market):
    place(market, 2, "SELL", 11.51, 400)
    order = place(market, 1, "BUY", 11.50, 200, order_type="POST_ONLY")
    place(market, 1, "BUY", 11.50, 100)
    place(market, 2, "SELL", 11.50, 50)
    before = market.get("/api/account/1").json()
    for change in ({"expected_open_qty": 200}, {"qty": 2_000_000}, {"price": 11.51},
                   {"price": 99}, {"price": 11.499}, {"account_id": 2}, {"market_id": 9999}):
        payload = amendment(order, 150, 11.49, 100) | change
        assert market.post("/api/order/amend", json=payload).status_code in (409, 422)
        assert market.get("/api/account/1").json() == before


def test_reprice_uses_original_frozen_shares(market):
    sell = place(market, 1, "SELL", 11.50, 50_000)
    new = post(market, "/api/order/amend", amendment(sell, 50_000, 11.51, 50_000))
    assert pending(market)[new["order_id"]]["open_qty"] == 50_000
    assert market.get("/api/reconcile").json()["cash_net_drift_micro"] == 0


def test_amend_crosses_ask_using_frozen_cash_and_arms_guard(market):
    buy = place(market, 1, "BUY", 11.49, 850_000, stop_loss_price=11.40)
    place(market, 2, "SELL", 11.50, 150)
    new = post(market, "/api/order/amend", amendment(buy, 850_000, 11.50, 850_000))
    assert new["status"] == "PARTIALLY_FILLED"
    assert pending(market)[new["order_id"]]["open_qty"] == 849_850
    guard = terminal.state.arena.live_manager.strategies[buy["tp_sl_strategy_id"]]
    assert guard.params["qty"] == 150 and guard.status == "RUNNING"
    assert "等待原单成交" not in guard.latest_signal
    assert market.get("/api/reconcile").json()["cash_net_drift_micro"] == 0


def test_amend_preserves_self_trade_policy(market):
    buy = place(market, 1, "BUY", 11.49, 100, stp_mode="CANCEL_NEWEST")
    place(market, 1, "SELL", 11.50, 100)
    before = pending(market)
    response = market.post("/api/order/amend", json=amendment(buy, 100, 11.50, 100))
    assert response.status_code == 409 and "自成交" in response.json()["detail"]
    assert pending(market) == before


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
