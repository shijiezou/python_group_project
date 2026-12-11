"""Exercise the real exchange, HTTP routes and SQLite reopen without replacing trading logic."""

import csv
from datetime import datetime
from decimal import Decimal
import io
import time

from fastapi.testclient import TestClient
import pytest

from src.bots.simulation_agents import DEFAULT_SYMBOLS, MultiAgentExchangeArena
from src.bots.historical_replay import HistoricalReplayArena
from src.market_data.history import CHINA_TIME, HistoricalBar
from src.core.fixed_point import CASH_SCALE, calc_fee_micro, calc_notional_micro, price_from_str
from src.core.models import OrderType, Side, TimeInForce
from src.storage.trade_journal import TradeJournalStore
from src.terminal import app as terminal


SYMBOL = "000001.SZ"
PRICE = price_from_str("11.50")


@pytest.fixture
def isolated_terminal(tmp_path, monkeypatch):
    state = terminal.ExchangeAppState()
    state.demo_arena = MultiAgentExchangeArena(symbols=DEFAULT_SYMBOLS[:1], warmup_steps=0)
    state.sim_running = False
    for strategy in state.demo_arena.live_manager.strategies.values():
        strategy.status = "PAUSED"
    monkeypatch.setattr(terminal, "state", state)
    monkeypatch.setattr(terminal, "DATA_DIR", tmp_path)
    return state, tmp_path


def _liquidity(state, qty, *, side=Side.SELL):
    arena = state.demo_arena
    oid = arena.next_order_id()
    assert arena.exchange.submit_order(oid, 10, 0, int(side), 1, 1, PRICE, qty, 1, time.time_ns()) == 1
    return oid


def _buy(client, qty, **extra):
    response = client.post("/api/order", json={"symbol": SYMBOL, "side": "BUY", "price": 11.5, "qty": qty, **extra})
    assert response.status_code == 200, response.text
    return response.json()


def _review(client, sid, **filters):
    response = client.get(f"/api/journal/sessions/{sid}", params=filters)
    assert response.status_code == 200, response.text
    return response.json()


def test_partial_fills_cancel_exact_fees_exports_and_reopen(isolated_terminal):
    state, path = isolated_terminal
    with TestClient(terminal.app) as client:
        sid = client.get("/api/journal/sessions").json()["current_session_id"]
        _liquidity(state, 50)
        _liquidity(state, 100)
        order = _buy(client, 300)
        assert order["status"] == "PARTIALLY_FILLED"
        assert client.post("/api/cancel", json={"order_id": order["order_id"]}).json()["canceled"]
        report = _review(client, sid)
        assert [(o["qty"], o["filled_qty"], o["canceled_qty"], o["status"]) for o in report["orders"]] == [(300, 150, 150, "CANCELED")]
        fills = [e for e in report["events"] if e["event_type"] == "FILL"]
        assert sorted(e["qty"] for e in fills) == [50, 100]
        assert all(e["role"] == "Taker" for e in fills)
        assert report["summary"]["fee_micro"] == state.demo_arena.exchange.exchange_fee_revenue - sum(
            calc_fee_micro(calc_notional_micro(PRICE, qty), state.demo_arena.exchange.maker_fee_ppm) for qty in (50, 100))
        assert state.demo_arena.reconcile().passed
        filtered = _review(client, sid, event_type="FILL", source_type="MANUAL", symbol=SYMBOL, account_id=1, limit=1)
        assert filtered["summary"]["fills"] == 2 and len(filtered["events"]) == 1
        csv_response = client.get(f"/api/journal/sessions/{sid}/events.csv", params={"event_type": "FILL"})
        rows = list(csv.reader(io.StringIO(csv_response.text.lstrip("\ufeff"))))
        assert len(rows) == 3 and rows[0][12] == "手续费(元)"
        assert all(row[-2:] == ["LIMIT", "GTC"] for row in rows[1:])
        assert sum(round(float(row[12]) * CASH_SCALE) for row in rows[1:]) == report["summary"]["fee_micro"]
        html = client.get(f"/api/journal/sessions/{sid}/report.html").text
        assert "交易复盘报告" in html and "CANCELED" in html and sid in html
        assert client.get("/journal").status_code == 200
        assert client.get("/api/journal/sessions/missing").status_code == 404
        assert client.get(f"/api/journal/sessions/{sid}", params={"start_ns": 5, "end_ns": 1}).status_code == 422
        assert client.get(f"/api/journal/sessions/{sid}", params={"limit": 0}).status_code == 422
    store = TradeJournalStore(path / "journal" / "trade_journal.sqlite3")
    assert store.review(sid, {})["summary"] == report["summary"]
    assert store.session(sid)["ended_ns"] is not None
    with TestClient(terminal.app) as client:
        restarted = client.get("/api/journal/sessions").json()
        assert restarted["current_session_id"] != sid
        assert _review(client, sid)["summary"] == report["summary"]


def test_full_history_survives_blotter_retention_and_filter_pagination(isolated_terminal):
    state, _ = isolated_terminal
    with TestClient(terminal.app) as client:
        sid = client.get("/api/journal/sessions").json()["current_session_id"]
        _liquidity(state, 305)
        for _ in range(305):
            assert _buy(client, 1)["status"] == "FILLED"
        assert len(state.demo_arena.live_manager.trade_blotter) == 300
        first = _review(client, sid, event_type="FILL", limit=100)
        last = _review(client, sid, event_type="FILL", offset=300)
        assert first["summary"]["fills"] == 305
        assert first["analytics"] == last["analytics"]
        assert first["analytics"]["totals"]["fills"] == 305
        assert len(first["events"]) == 100 and len(last["events"]) == 5
        assert not ({e["event_id"] for e in first["events"]} & {e["event_id"] for e in last["events"]})
        stamp = first["events"][0]["ts_ns"]
        assert _review(client, sid, event_type="FILL", start_ns=stamp, end_ns=stamp)["summary"]["fills"] == 1
        assert _review(client, sid, symbol="UNKNOWN")["summary"]["events"] == 0
        data = client.get(f"/api/journal/sessions/{sid}/events.csv", params={"event_type": "FILL"})
        assert len(list(csv.reader(io.StringIO(data.text.lstrip("\ufeff"))))) == 306


def test_session_boundary_carries_only_open_remainder_and_records_rejections(isolated_terminal):
    state, _ = isolated_terminal
    with TestClient(terminal.app) as client:
        original = client.get("/api/journal/sessions").json()["current_session_id"]
        _liquidity(state, 40)
        oid = _buy(client, 100)["order_id"]
        response = client.post("/api/journal/sessions", json={"label": "第二次实验"})
        assert response.status_code == 200, response.text
        sid = response.json()["session_id"]
        carried = _review(client, sid)
        assert carried["orders"][0]["qty"] == 60 and carried["orders"][0]["carried"] == 1
        assert carried["summary"]["fills"] == 0 and carried["summary"]["carried_orders"] == 1
        client.post("/api/cancel", json={"order_id": oid})
        final = _review(client, sid)
        assert final["orders"][0]["canceled_qty"] == 60
        assert _review(client, original)["summary"]["filled_qty"] == 40
        assert _review(client, original)["session"]["ended_ns"]
        rejected = _buy(client, 1_000_000_000)
        assert not rejected["accepted"]
        assert any(o["status"].startswith("REJECTED_") for o in _review(client, sid)["orders"])
        assert client.post("/api/journal/sessions", json={"label": "  "}).status_code == 422


def test_strategy_attribution_ioc_stp_and_exported_names(isolated_terminal):
    state, _ = isolated_terminal
    with TestClient(terminal.app) as client:
        sid = client.get("/api/journal/sessions").json()["current_session_id"]
        _liquidity(state, 20)
        name = '=<script>alert(1)</script>'
        created = client.post("/api/live_strategies/create", json={"template": "twap_exec", "symbol": SYMBOL,
            "name": name, "params": {"side": "BUY", "total_qty": 20, "slice_qty": 20, "interval_steps": 1}})
        assert created.status_code == 200, created.text
        strategy_id = created.json()["created"]
        report = _review(client, sid, strategy_id=strategy_id, source_type="STRATEGY", event_type="FILL")
        assert report["summary"]["filled_qty"] == 20
        assert report["events"][0]["source_label"] == name
        csv_data = client.get(f"/api/journal/sessions/{sid}/events.csv").text
        rows = list(csv.reader(io.StringIO(csv_data.lstrip("\ufeff"))))
        assert any(row[14] == "'" + name for row in rows[1:])
        html = client.get(f"/api/journal/sessions/{sid}/report.html").text
        assert "<script>" not in html and "&lt;script&gt;" in html
        bill_html = client.get(f"/api/journal/sessions/{sid}/bill.html").text
        assert "<script>" not in bill_html and "&lt;script&gt;" in bill_html
        bill_csv = client.get(f"/api/journal/sessions/{sid}/bill.csv").text
        bill_rows = list(csv.reader(io.StringIO(bill_csv.lstrip("\ufeff"))))
        assert any(row[15] == "'" + name for row in bill_rows[1:])
        client.post("/api/live_strategies/" + strategy_id + "/action", json={"action": "pause"})
        notes = _review(client, sid, event_type="STRATEGY", source_type="STRATEGY", account_id=1)["events"]
        assert any(note["detail"]["action"] == "pause" for note in notes)
        # A partially filled IOC must retain both the fill and the automatic cancellation.
        _liquidity(state, 10)
        ioc = _buy(client, 30, tif="IOC")
        order = next(o for o in _review(client, sid)["orders"] if o["order_id"] == ioc["order_id"])
        assert (order["filled_qty"], order["canceled_qty"], order["status"]) == (10, 20, "CANCELED")
        # STP cancels the earlier resting order and must not manufacture a fill.
        sell = client.post("/api/order", json={"symbol": SYMBOL, "side": "SELL", "price": 11.5, "qty": 10}).json()
        _buy(client, 10)
        order = next(o for o in _review(client, sid)["orders"] if o["order_id"] == sell["order_id"])
        assert order["filled_qty"] == 0 and order["canceled_qty"] == 10


def test_internal_strategy_orders_maker_fills_and_snapshot_isolation(isolated_terminal):
    state, _ = isolated_terminal
    with TestClient(terminal.app) as client:
        sid = client.get("/api/journal/sessions").json()["current_session_id"]
        adapter = state.demo_arena.live_iso_adapter
        adapter.set_clock(time.time_ns())
        oid = adapter.submit_order(SYMBOL, Side.BUY, OrderType.LIMIT, PRICE, 10, TimeInForce.GTC)
        state.demo_arena.hub.ingest_from_exchange()
        ex = state.demo_arena.exchange
        ex.submit_order(state.demo_arena.next_order_id(), 10, 0, -1, 1, 2, PRICE, 10, 1, time.time_ns())
        state.demo_arena.hub.ingest_from_exchange()
        record = _review(client, sid, strategy_id="system_dual_ma", event_type="FILL")
        assert record["summary"]["filled_qty"] == 10 and record["events"][0]["role"] == "Maker"
        assert record["events"][0]["fee_micro"] == calc_fee_micro(calc_notional_micro(PRICE, 10), ex.maker_fee_ppm)
        snapshot = client.post("/api/snapshots/save", json={"label": "复盘测试"}).json()["saved"]["snapshot_id"]
        assert client.post("/api/snapshots/load", json={"snapshot_id": "missing"}).status_code == 404
        assert client.get("/api/journal/sessions").json()["current_session_id"] == sid
        restored = client.post("/api/snapshots/load", json={"snapshot_id": snapshot})
        assert restored.status_code == 200, restored.text
        new_id = client.get("/api/journal/sessions").json()["current_session_id"]
        assert new_id != sid and _review(client, sid)["session"]["end_reason"] == "恢复盘口快照"
        assert _review(client, sid)["orders"][0]["order_id"] == oid
        assert _review(client, new_id)["summary"]["fills"] == 0


def test_engine_event_delivery_is_idempotent(isolated_terminal):
    state, _ = isolated_terminal
    with TestClient(terminal.app) as client:
        sid = client.get("/api/journal/sessions").json()["current_session_id"]
        oid = _buy(client, 10)["order_id"]
        state.demo_arena.exchange.submit_order(state.demo_arena.next_order_id(), 10, 0, -1, 1, 2, PRICE, 10, 1, time.time_ns())
        raw = state.demo_arena.exchange.drain_events(16384)
        state.journal.record_events(raw)
        state.journal.record_events(raw)
        report = _review(client, sid)
        assert report["summary"]["fills"] == 1
        assert report["orders"][0]["order_id"] == oid and report["orders"][0]["filled_qty"] == 10


def test_two_tracked_accounts_keep_separate_fees_and_fok_cancellation(isolated_terminal):
    state, _ = isolated_terminal
    with TestClient(terminal.app) as client:
        sid = client.get("/api/journal/sessions").json()["current_session_id"]
        client.post("/api/order", json={"symbol": SYMBOL, "side": "SELL", "price": 11.5, "qty": 100})
        _buy(client, 100, account_id=2)
        fills = _review(client, sid, event_type="FILL")
        assert fills["summary"]["fills"] == 2 and fills["summary"]["filled_qty"] == 200
        assert {e["role"] for e in fills["events"]} == {"Maker", "Taker"}
        assert fills["summary"]["fee_micro"] == state.demo_arena.exchange.exchange_fee_revenue
        assert _review(client, sid, account_id=1, event_type="FILL")["summary"]["filled_qty"] == 100
        fok = _buy(client, 100, tif="FOK")
        order = next(o for o in _review(client, sid)["orders"] if o["order_id"] == fok["order_id"])
        assert (order["filled_qty"], order["canceled_qty"], order["status"]) == (0, 100, "CANCELED")


def test_replay_trades_are_excluded_and_configuration_changes_are_recorded(isolated_terminal):
    state, _ = isolated_terminal
    with TestClient(terminal.app) as client:
        sid = client.get("/api/journal/sessions").json()["current_session_id"]
        assert client.post("/api/sim/speed", json={"speed_multiplier": 2, "poisson_mode": False}).status_code == 200
        assert _review(client, sid, event_type="CONFIG")["events"][0]["detail"]["speed_multiplier"] == 2
        before = _review(client, sid)["summary"]
        stamp = int(datetime(2026, 11, 30, 9, 35, tzinfo=CHINA_TIME).timestamp())
        replay = HistoricalReplayArena({SYMBOL: "平安银行"}, [HistoricalBar(SYMBOL, stamp, PRICE, PRICE, PRICE, PRICE, 10000)], "5m")
        state.switch_replay(replay)
        assert not client.get("/api/journal/sessions").json()["recording"]
        assert client.post("/api/journal/sessions", json={"label": "回放中"}).status_code == 409
        ask = client.get(f"/api/snapshot/{SYMBOL}").json()["asks"][0]["price"]
        assert client.post("/api/order", json={"symbol": SYMBOL, "side": "BUY", "price": ask, "qty": 100}).json()["accepted"]
        assert _review(client, sid)["summary"] == before
        state.switch_replay(None)
        assert client.get("/api/journal/sessions").json()["recording"]


def test_visualizations_and_statement_reconcile_partial_trades_to_cash(isolated_terminal):
    state, _ = isolated_terminal
    with TestClient(terminal.app) as client:
        sid = client.get("/api/journal/sessions").json()["current_session_id"]
        ex = state.demo_arena.exchange
        initial_cash = ex.get_cash_available(1) + ex.get_cash_frozen(1)
        _liquidity(state, 50)
        _liquidity(state, 100)
        order = _buy(client, 300)
        client.post("/api/cancel", json={"order_id": order["order_id"]})
        _liquidity(state, 60, side=Side.BUY)
        sold = client.post("/api/order", json={"symbol": SYMBOL, "side": "SELL", "price": 11.5, "qty": 60})
        assert sold.json()["status"] == "FILLED"
        assert not _buy(client, 1_000_000_000)["accepted"]
        review = _review(client, sid, event_type="CANCEL", limit=1)
        analytics = review["analytics"]
        totals = analytics["totals"]
        assert review["summary"]["fills"] == 0 and totals["fills"] == 3
        assert totals["buy_outflow_micro"] == 1_725_431_250
        assert totals["sell_inflow_micro"] == 689_827_500
        assert totals["fee_micro"] == 603_750
        assert totals["net_cash_flow_micro"] == -1_035_603_750
        assert totals["net_cash_flow_micro"] == ex.get_cash_available(1) + ex.get_cash_frozen(1) - initial_cash
        assert analytics["series"][-1]["cumulative_net_cash_flow_micro"] == totals["net_cash_flow_micro"]
        assert sum(row["turnover_micro"] for row in analytics["by_symbol"]) == totals["turnover_micro"]
        assert sum(row["fee_micro"] for row in analytics["by_account"]) == totals["fee_micro"]
        response = client.get(f"/api/journal/sessions/{sid}/bill.csv", params={"event_type": "CANCEL", "account_id": 1})
        assert response.status_code == 200 and "attachment" in response.headers["content-disposition"]
        rows = list(csv.reader(io.StringIO(response.text.lstrip("\ufeff"))))
        assert len(rows) == 4
        assert Decimal(rows[-1][14]) == Decimal("-1035.603750")
        assert sum(Decimal(row[11]) - Decimal(row[12]) for row in rows[1:]) == Decimal("-1035.603750")
        assert sum(Decimal(row[10]) for row in rows[1:]) == Decimal("0.603750")
        html = client.get(f"/api/journal/sessions/{sid}/bill.html", params={"event_type": "CANCEL"})
        assert html.status_code == 200 and "content-disposition" not in html.headers
        assert "模拟交易账单" in html.text and "净收支（元，非盈亏）" in html.text and "window.print()" in html.text
        assert "-1,035.603750" in html.text
        downloaded = client.get(f"/api/journal/sessions/{sid}/bill.html", params={"download": True})
        assert 'attachment; filename="simex-statement.html"' == downloaded.headers["content-disposition"]
        assert client.get("/api/journal/sessions/missing/bill.html").status_code == 404
        assert client.get(f"/api/journal/sessions/{sid}/bill.csv", params={"start_ns": 5, "end_ns": 1}).status_code == 422


def test_statement_account_filters_and_empty_selection(isolated_terminal):
    state, _ = isolated_terminal
    with TestClient(terminal.app) as client:
        sid = client.get("/api/journal/sessions").json()["current_session_id"]
        client.post("/api/order", json={"symbol": SYMBOL, "side": "SELL", "price": 11.5, "qty": 100})
        _buy(client, 100, account_id=2)
        combined = _review(client, sid)["analytics"]["totals"]
        assert combined["net_cash_flow_micro"] == -state.demo_arena.exchange.exchange_fee_revenue
        seller = _review(client, sid, account_id=1)["analytics"]["totals"]
        buyer = _review(client, sid, account_id=2)["analytics"]["totals"]
        assert seller["fills"] == buyer["fills"] == 1
        assert seller["net_cash_flow_micro"] > 0 > buyer["net_cash_flow_micro"]
        assert seller["net_cash_flow_micro"] + buyer["net_cash_flow_micro"] == combined["net_cash_flow_micro"]
        empty = _review(client, sid, symbol="UNKNOWN")["analytics"]
        assert empty["totals"]["fills"] == 0 and empty["totals"]["net_cash_flow_micro"] == 0
        assert empty["series"] == empty["by_symbol"] == empty["by_account"] == []
        html = client.get(f"/api/journal/sessions/{sid}/bill.html", params={"symbol": "UNKNOWN"})
        assert "暂无成交" in html.text
        csv_response = client.get(f"/api/journal/sessions/{sid}/bill.csv", params={"symbol": "UNKNOWN"})
        assert len(list(csv.reader(io.StringIO(csv_response.text.lstrip("\ufeff"))))) == 1


def test_visualization_time_and_strategy_filters_use_all_matching_fills(isolated_terminal):
    state, _ = isolated_terminal
    with TestClient(terminal.app) as client:
        sid = client.get("/api/journal/sessions").json()["current_session_id"]
        adapter = state.demo_arena.live_iso_adapter
        first_ns = time.time_ns()
        for shift in (0, 2 * 86400 * 1_000_000_000):
            _liquidity(state, 10)
            adapter.set_clock(first_ns + shift)
            adapter.submit_order(SYMBOL, Side.BUY, OrderType.LIMIT, PRICE, 10, TimeInForce.IOC)
            state.demo_arena.hub.ingest_from_exchange()
        all_fills = _review(client, sid, limit=1)["analytics"]
        assert all_fills["totals"]["fills"] == 2
        assert len(all_fills["series"]) == 2 and all_fills["bucket_seconds"] > 60
        selected = _review(client, sid, start_ns=first_ns + 1, source_type="STRATEGY", strategy_id="system_dual_ma")["analytics"]
        assert selected["totals"]["fills"] == 1
        assert selected["totals"]["turnover_micro"] * 2 == all_fills["totals"]["turnover_micro"]
        unknown = _review(client, sid, strategy_id="missing")["analytics"]
        assert unknown["totals"]["fills"] == 0
