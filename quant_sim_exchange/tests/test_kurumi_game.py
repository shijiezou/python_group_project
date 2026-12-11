"""Module 5: End-to-End Acceptance & Conservation Test Suite for Kurumi Trading Simulator."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import random
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from src.bots.simulation_agents import SimulationAgent
from src.core.fixed_point import CASH_SCALE, PRICE_SCALE, cash_from_str, price_from_str
from src.core.models import OrderType, Side, STPMode, TimeInForce
from src.game.event_trade import EVENT_ACCOUNT
from src.game.fictional_market import FICTIONAL_SYMBOLS, SECOND_NS
from src.game.institution import FOLLOW_ACCOUNT, INSTITUTION_ACCOUNT, INTEL_PRICE
from src.game.resting_liquidity import RESTING_ACCOUNTS
from src.game.margin_engine import (
    FORCED_LIQUIDATION_PPM,
    MARGIN_CALL_PPM,
    MARGIN_POOL_ACCOUNT_ID,
    PLAYER_ACCOUNT_ID,
    MarginAccountEngine,
    MarginRiskState,
)
from src.game.scenario_director import (
    STOP_HUNTER_ACCOUNT_ID,
    KurumiScenarioDirector,
    PsychologicalEngine,
    StopHunterAgent,
)
from src.game import router as game_routes
from src.game import scenario_director as game_director
from src.game.router import KurumiGameRuntime, game_runtime
from src.ledger.reconcile_audit import run_independent_reconciliation
from src.matching._fast_core import FastClearingExchange
from src.terminal import app as terminal
from src.terminal.app import app


def _assert_zero_drift(exchange: FastClearingExchange) -> None:
    report = run_independent_reconciliation(exchange)
    assert report.passed, f"Ledger conservation violated: {report.to_dict()}"
    assert report.cash_net_drift_micro == 0
    assert all(v == 0 for v in report.security_net_drift_shares.values())


def _build_isolated_margin_book() -> tuple[FastClearingExchange, MarginAccountEngine, list[int]]:
    ex = FastClearingExchange(
        maker_fee_ppm=100,
        taker_fee_ppm=250,
        max_accounts=128,
        max_symbols=4,
        initial_arena_cap=16384,
        enable_event_ring=True,
        event_ring_cap=16384,
    )
    # Use wider cage [9.20, 13.80] (20% ChiNext-style cage) to test deep multi-level sweeps cleanly
    ex.register_symbol("000001.SZ", price_from_str("9.2000"), price_from_str("13.8000"), tick_step=100)

    # Market Maker Counterparty Account (#10)
    ex.deposit_cash(10, cash_from_str("200000000.000000"))
    ex.deposit_security(10, 0, 2_000_000)

    margin = MarginAccountEngine(initial_cash_micro=cash_from_str("300000.000000"))
    margin.setup_accounts(ex)
    _assert_zero_drift(ex)

    oid_box = [1000]
    return ex, margin, oid_box


def test_margin_leveraged_open_profit_repay_and_forced_liquidation_zero_drift() -> None:
    """Verify:
    1. Leveraged opening (10x/20x) + unsafe leverage reduction guard,
    2. Profitable close & full principal + interest repayment,
    3. Loss triggering `<130%` MARGIN_CALL and `<110%` FORCED_LIQUIDATION sweeping real 10-level LOB,
    4. `reconcile_audit` `net_drift == 0` at every single step.
    """
    ex, margin, oid_box = _build_isolated_margin_book()

    def next_oid() -> int:
        oid_box[0] += 1
        return oid_box[0]

    def drain() -> list[tuple]:
        return ex.drain_events(4096)

    # Seed MM asks at 11.50 and bids around 11.49
    ex.submit_order(next_oid(), 10, 0, int(Side.SELL), int(OrderType.LIMIT), int(TimeInForce.GTC), price_from_str("11.5000"), 300_000, int(STPMode.CANCEL_OLDEST), 10)
    ex.submit_order(next_oid(), 10, 0, int(Side.BUY), int(OrderType.LIMIT), int(TimeInForce.GTC), price_from_str("11.4900"), 300_000, int(STPMode.CANCEL_OLDEST), 11)
    drain()
    _assert_zero_drift(ex)

    # 1. Switch to 10x leverage and buy 150,000 shares @ 11.50 (= 1,725,000 CNY > 300,000 own cash)
    margin.set_leverage(ex, 10)
    open_out = margin.submit_leveraged_order(
        ex,
        next_oid,
        symbol="000001.SZ",
        side=Side.BUY,
        order_type=OrderType.LIMIT,
        tif=TimeInForce.IOC,
        price_tick=price_from_str("11.5000"),
        qty=150_000,
        ts_ns=100,
        drain_events_cb=drain,
    )
    assert open_out.accepted
    assert open_out.filled_qty == 150_000
    assert open_out.borrowed_cash_micro > cash_from_str("1400000.000000")
    assert margin.cash_debt_micro > 0
    _assert_zero_drift(ex)

    # Guard: lowering leverage to 1x or 5x while holding 1.725M exposure on 300k equity must fail
    with pytest.raises(ValueError, match="负债|保证金不足"):
        margin.set_leverage(ex, 1)
    with pytest.raises(ValueError, match="保证金不足"):
        margin.set_leverage(ex, 5)

    # Accrue financing interest step & verify zero drift
    accrued = margin.accrue_step_interest(ex)
    assert accrued > 0
    _assert_zero_drift(ex)

    # 2. Price rises to 12.10 -> Player closes entire position profitably & repays all debt + interest
    ex.submit_order(next_oid(), 10, 0, int(Side.BUY), int(OrderType.LIMIT), int(TimeInForce.GTC), price_from_str("12.1000"), 200_000, int(STPMode.CANCEL_OLDEST), 200)
    drain()
    close_out = margin.submit_leveraged_order(
        ex,
        next_oid,
        symbol="000001.SZ",
        side=Side.SELL,
        order_type=OrderType.LIMIT,
        tif=TimeInForce.IOC,
        price_tick=price_from_str("12.1000"),
        qty=150_000,
        ts_ns=210,
        drain_events_cb=drain,
    )
    assert close_out.accepted
    assert close_out.filled_qty == 150_000
    assert margin.cash_debt_micro == 0
    assert margin.accrued_interest_micro == 0
    snap_after_win = margin.snapshot(ex)
    assert snap_after_win.maint_ratio_ppm is None  # Debt == 0 -> Infinity
    assert snap_after_win.net_equity_micro > cash_from_str("380000.000000")
    _assert_zero_drift(ex)

    # Now flat -> can lower leverage back to 1x freely, then arm 20x for forced liquidation test
    assert margin.set_leverage(ex, 1) == 1
    assert margin.set_leverage(ex, 20) == 20

    # 3. Open heavy 20x Long @ 12.00 (e.g. 580,000 shares = 6,960,000 CNY) + place 1 resting limit BUY
    for o in ex.list_open_orders(account_id=10, limit=100):
        ex.cancel_order(int(o["order_id"]), 300)
    ex.submit_order(next_oid(), 10, 0, int(Side.SELL), int(OrderType.LIMIT), int(TimeInForce.GTC), price_from_str("12.0000"), 700_000, int(STPMode.CANCEL_OLDEST), 305)
    ex.submit_order(next_oid(), 10, 0, int(Side.BUY), int(OrderType.LIMIT), int(TimeInForce.GTC), price_from_str("11.9900"), 50_000, int(STPMode.CANCEL_OLDEST), 306)
    drain()

    heavy_open = margin.submit_leveraged_order(
        ex,
        next_oid,
        symbol="000001.SZ",
        side=Side.BUY,
        order_type=OrderType.LIMIT,
        tif=TimeInForce.IOC,
        price_tick=price_from_str("12.0000"),
        qty=580_000,
        ts_ns=310,
        drain_events_cb=drain,
    )
    assert heavy_open.accepted and heavy_open.filled_qty == 580_000
    _assert_zero_drift(ex)

    # Place a resting GTC limit BUY order for Player (#1) far below at 10.50 to verify auto-cancellation on liquidation
    rest_out = margin.submit_leveraged_order(
        ex,
        next_oid,
        symbol="000001.SZ",
        side=Side.BUY,
        order_type=OrderType.LIMIT,
        tif=TimeInForce.GTC,
        price_tick=price_from_str("10.5000"),
        qty=2_000,
        ts_ns=315,
        drain_events_cb=drain,
    )
    assert rest_out.accepted
    assert len(ex.list_open_orders(account_id=PLAYER_ACCOUNT_ID)) == 1
    _assert_zero_drift(ex)

    # Move book to ~11.48 (-4.3% drop -> triggers `< 130%` MARGIN_CALL but still `>= 110%`)
    for o in ex.list_open_orders(account_id=10, limit=100):
        ex.cancel_order(int(o["order_id"]), 400)
    ex.submit_order(next_oid(), 10, 0, int(Side.BUY), int(OrderType.LIMIT), int(TimeInForce.GTC), price_from_str("11.4700"), 100_000, int(STPMode.CANCEL_OLDEST), 401)
    ex.submit_order(next_oid(), 10, 0, int(Side.SELL), int(OrderType.LIMIT), int(TimeInForce.GTC), price_from_str("11.4900"), 100_000, int(STPMode.CANCEL_OLDEST), 402)
    drain()

    mc_snap, mc_liq = margin.check_and_enforce_risk(ex, next_oid, 410, drain_events_cb=drain)
    assert mc_liq is None
    assert mc_snap.maint_ratio_ppm is not None
    assert FORCED_LIQUIDATION_PPM <= mc_snap.maint_ratio_ppm < MARGIN_CALL_PPM
    assert mc_snap.risk_state == MarginRiskState.MARGIN_CALL
    _assert_zero_drift(ex)

    # Now drop book to 11.36 with a 10-level bid ladder (11.35 down to 11.26) -> `< 110%` FORCED_LIQUIDATION!
    for o in ex.list_open_orders(account_id=10, limit=100):
        ex.cancel_order(int(o["order_id"]), 500)
    ex.submit_order(next_oid(), 10, 0, int(Side.SELL), int(OrderType.LIMIT), int(TimeInForce.GTC), price_from_str("11.3700"), 100_000, int(STPMode.CANCEL_OLDEST), 501)
    for lvl in range(10):
        bid_px = price_from_str("11.3500") - lvl * 100  # 11.35, 11.34, ..., 11.26
        ex.submit_order(next_oid(), 10, 0, int(Side.BUY), int(OrderType.LIMIT), int(TimeInForce.GTC), bid_px, 70_000, int(STPMode.CANCEL_OLDEST), 502 + lvl)
    drain()

    liq_snap, liq_ev = margin.check_and_enforce_risk(ex, next_oid, 550, drain_events_cb=drain)
    assert liq_ev is not None
    assert liq_ev.trigger_maint_ratio_ppm < FORCED_LIQUIDATION_PPM
    assert liq_ev.cancelled_orders == 1
    assert len(ex.list_open_orders(account_id=PLAYER_ACCOUNT_ID)) == 0
    assert liq_ev.liquidated_qty == 580_000
    assert len(liq_ev.liquidation_order_ids) >= 2  # Swept through >5 levels across the 10-level book!
    assert liq_ev.slippage_loss_micro > 0
    assert ex.get_sec_available(PLAYER_ACCOUNT_ID, 0) == 0
    _assert_zero_drift(ex)


def test_stop_hunter_agent_trigger_boundaries_and_ambush() -> None:
    """Verify `StopHunterAgent` inherits `SimulationAgent` and triggers iff:
    `leverage >= 10`, `safe_distance < 3%`, and vulnerable top-5 book depth is thin.
    """
    assert issubclass(StopHunterAgent, SimulationAgent)
    ex, margin, oid_box = _build_isolated_margin_book()
    ex.deposit_cash(STOP_HUNTER_ACCOUNT_ID, cash_from_str("50000000.000000"))
    ex.deposit_security(STOP_HUNTER_ACCOUNT_ID, 0, 500_000)
    _assert_zero_drift(ex)

    def next_oid() -> int:
        oid_box[0] += 1
        return oid_box[0]

    hunter = StopHunterAgent(
        account_id=STOP_HUNTER_ACCOUNT_ID,
        margin_engine=margin,
        thin_depth_threshold_shares=3_000,
        ambush_order_qty=1_500,
        ambush_burst_count=2,
    )
    hunter.enabled = True
    rng = random.Random(42)

    # Seed asks @ 11.50, bids @ 11.49
    ex.submit_order(next_oid(), 10, 0, int(Side.SELL), int(OrderType.LIMIT), int(TimeInForce.GTC), price_from_str("11.5000"), 600_000, int(STPMode.CANCEL_OLDEST), 10)
    ex.submit_order(next_oid(), 10, 0, int(Side.BUY), int(OrderType.LIMIT), int(TimeInForce.GTC), price_from_str("11.4900"), 10_000, int(STPMode.CANCEL_OLDEST), 11)
    ex.drain_events(1024)

    # Case A: Leverage == 5x (< 10x) -> StopHunter MUST stay dormant
    margin.set_leverage(ex, 5)
    margin.submit_leveraged_order(
        ex, next_oid, symbol="000001.SZ", side=Side.BUY, order_type=OrderType.LIMIT,
        tif=TimeInForce.IOC, price_tick=price_from_str("11.5000"), qty=100_000, ts_ns=20,
        drain_events_cb=lambda: ex.drain_events(1024),
    )
    assert hunter.step(ex, next_oid, rng, 5_000_000_000) is None

    # Switch up to 20x and add to full position so liq price is ~4.4% away initially (> 3% -> still dormant!)
    margin.set_leverage(ex, 20)
    margin.submit_leveraged_order(
        ex, next_oid, symbol="000001.SZ", side=Side.BUY, order_type=OrderType.LIMIT,
        tif=TimeInForce.IOC, price_tick=price_from_str("11.5000"), qty=400_000, ts_ns=30,
        drain_events_cb=lambda: ex.drain_events(1024),
    )
    snap_far = margin.snapshot(ex)
    assert snap_far.safe_distance_bps is not None and snap_far.safe_distance_bps >= 300
    assert hunter.step(ex, next_oid, rng, 10_000_000_000) is None

    # Now drift mid down to 11.24 (`safe_distance < 3%`), BUT keep thick bid depth (20,000 > 3,000) -> still dormant!
    for o in ex.list_open_orders(account_id=10, limit=100):
        ex.cancel_order(int(o["order_id"]), 40)
    ex.submit_order(next_oid(), 10, 0, int(Side.SELL), int(OrderType.LIMIT), int(TimeInForce.GTC), price_from_str("11.2500"), 20_000, int(STPMode.CANCEL_OLDEST), 41)
    ex.submit_order(next_oid(), 10, 0, int(Side.BUY), int(OrderType.LIMIT), int(TimeInForce.GTC), price_from_str("11.2300"), 20_000, int(STPMode.CANCEL_OLDEST), 42)
    ex.drain_events(1024)
    assert hunter.step(ex, next_oid, rng, 15_000_000_000) is None

    # Thin out top-5 bid depth to 2,000 shares (<= 3,000) while `leverage == 20 >= 10` and `safe_distance < 3%` -> AMBUSH FIRES!
    for o in ex.list_open_orders(account_id=10, limit=100):
        ex.cancel_order(int(o["order_id"]), 50)
    ex.submit_order(next_oid(), 10, 0, int(Side.SELL), int(OrderType.LIMIT), int(TimeInForce.GTC), price_from_str("11.2500"), 20_000, int(STPMode.CANCEL_OLDEST), 51)
    for lvl in range(5):
        ex.submit_order(next_oid(), 10, 0, int(Side.BUY), int(OrderType.LIMIT), int(TimeInForce.GTC), price_from_str("11.2300") - lvl * 100, 400, int(STPMode.CANCEL_OLDEST), 52 + lvl)
    ex.drain_events(1024)

    ambush = hunter.step(ex, next_oid, rng, 25_000_000_000)
    assert ambush is not None
    assert ambush["attack_side"] == "SELL"
    assert ambush["swept_qty"] == 2_000
    assert hunter.ambush_count == 1
    _assert_zero_drift(ex)


def test_san_debuff_boundaries_and_coffee_cooldown() -> None:
    """Verify SAN < 50 hand-tremor (`±1~3 Tick`), SAN < 25 tilt hesitation, and 30s coffee cooldown."""
    psych = PsychologicalEngine(seed=12345)
    lo = price_from_str("10.3500")
    hi = price_from_str("12.6500")
    base = price_from_str("11.5000")

    # Boundary 50: NO hand tremor
    psych.san = 50
    assert not psych.hand_tremor_active
    px_50, off_50 = psych.maybe_apply_hand_tremor(base, lo, hi, 100, force_deterministic=True)
    assert px_50 == base and off_50 == 0

    # Boundary 49: Hand tremor active (`±1 ~ 3 Tick`)
    psych.san = 49
    assert psych.hand_tremor_active
    assert not psych.tilt_active
    px_49, off_49 = psych.maybe_apply_hand_tremor(base, lo, hi, 100, force_deterministic=True)
    assert off_49 in (-3, -2, -1, 1, 2, 3)
    assert px_49 == base + off_49 * 100
    assert lo <= px_49 <= hi

    # Boundary 25 vs 24: Tilt state (`1.5s` hesitation + double-down inducement)
    psych.san = 25
    assert not psych.tilt_active
    psych.san = 24
    assert psych.tilt_active

    # Coffee skill: +20 SAN & 30s cooldown
    res = psych.drink_coffee(now_mono=100.0)
    assert res["new_san"] == 44
    with pytest.raises(ValueError, match="冷却中"):
        psych.drink_coffee(now_mono=115.0)
    res2 = psych.drink_coffee(now_mono=130.5)
    assert res2["new_san"] == 64


def test_bankruptcy_sl_snapshot_restore_consistency(tmp_path: Path) -> None:
    """Verify full SL Fate Checkpoint Save -> Liquidation Bankruptcy -> Lossless Rollback via `snapshot_store`."""
    db_file = tmp_path / "kurumi_sl_test.sqlite3"
    director = KurumiScenarioDirector(snapshot_db_path=db_file, seed=20261207)
    st0 = director.start_chapter(3, symbol="000001.SZ")
    assert st0["reconciliation"]["passed"]

    # Save explicit pre-crisis Fate Checkpoint and capture baseline book + equity
    director.save_fate_checkpoint("暴风雨前夕存档")
    sid = director.arena.exchange.sym_to_id["000001.SZ"]
    pre_l2 = director.arena.exchange.snapshot_l2(sid, 10)
    pre_cash = director.arena.exchange.get_cash_available(PLAYER_ACCOUNT_ID)
    pre_debt = director.margin.cash_debt_micro

    # Arm 20x leverage, open heavy position, and crash the book to trigger forced liquidation!
    director.margin.set_leverage(director.arena.exchange, 20)
    director.place_player_order(
        symbol="000001.SZ",
        side="BUY",
        order_type="MARKET_5LVL_IOC",
        tif="IOC",
        qty=20_000,
    )
    # Increase leverage exposure via STOP_HUNTER_ACCOUNT_ID (#95, holds 800,000 shares) then slam price down
    ex = director.arena.exchange
    ex.submit_order(director.arena.next_order_id(), STOP_HUNTER_ACCOUNT_ID, sid, int(Side.SELL), int(OrderType.LIMIT), int(TimeInForce.GTC), price_from_str("11.5500"), 500_000, int(STPMode.CANCEL_OLDEST), 1_000_000)
    director._drain_and_ingest_trades()
    heavy = director.place_player_order(
        symbol="000001.SZ",
        side="BUY",
        order_type="LIMIT",
        tif="IOC",
        price=11.55,
        qty=450_000,
    )
    assert heavy["accepted"] and heavy["filled_qty"] == 450_000

    # Wipe high bids and slam price down to 10.45 (< 110% forced liquidation!)
    for mm in director.arena.mm_bots:
        if mm.sym_id == sid:
            mm.cancel_quotes(ex, 2_000_000)
    for o in ex.list_open_orders(sym_id=sid, limit=500):
        if int(o["account_id"]) != PLAYER_ACCOUNT_ID:
            ex.cancel_order(int(o["order_id"]), 2_000_001)
    for lvl in range(6):
        ex.submit_order(director.arena.next_order_id(), 10, sid, int(Side.BUY), int(OrderType.LIMIT), int(TimeInForce.GTC), price_from_str("10.5500") - lvl * 100, 100_000, int(STPMode.CANCEL_OLDEST), 2_000_010 + lvl)
    ex.submit_order(director.arena.next_order_id(), 10, sid, int(Side.SELL), int(OrderType.LIMIT), int(TimeInForce.GTC), price_from_str("10.5700"), 100_000, int(STPMode.CANCEL_OLDEST), 2_000_020)
    director._drain_and_ingest_trades()

    snap_liq, liq_ev = director.margin.check_and_enforce_risk(
        ex, director.arena.next_order_id, 2_000_100, active_symbol="000001.SZ", drain_events_cb=director._drain_and_ingest_trades
    )
    director._handle_post_risk_transitions(snap_liq, liq_ev)
    assert liq_ev is not None
    assert director.game_status in ("LIQUIDATED", "BANKRUPT")
    assert director.psych.expression_state(snap_liq, director.game_status) == "BANKRUPT_YANYI"
    _assert_zero_drift(ex)

    # Consume SL "后悔药" -> verify full rollback to exact pre-crisis book, cash, debt & zero drift!
    restored = director.use_sl_restore()
    assert restored["game_status"] == "PLAYING"
    assert restored["sl_checkpoint"]["charges_remaining"] == 0
    post_l2 = director.arena.exchange.snapshot_l2(sid, 10)
    assert post_l2["bids"] == pre_l2["bids"]
    assert post_l2["asks"] == pre_l2["asks"]
    assert director.arena.exchange.get_cash_available(PLAYER_ACCOUNT_ID) == pre_cash
    assert director.margin.cash_debt_micro == pre_debt
    _assert_zero_drift(director.arena.exchange)


def test_fastapi_kurumi_routes_report_and_ws_game_stream(tmp_path: Path) -> None:
    """Verify `/game`, `/api/game/start`, `/api/game/state`, `/api/game/action`, `/api/game/report`, and `/ws/market?mode=game`."""
    prev_director = game_runtime._director
    prev_sim_running = terminal.state.sim_running
    terminal.state.sim_running = False
    game_runtime._director = KurumiScenarioDirector(snapshot_db_path=tmp_path / "api_kurumi.sqlite3", seed=20261209)
    try:
        with TestClient(app) as client:
            page = client.get("/game")
            assert page.status_code == 200
            assert "久留美模拟器" in page.text
            assert 'src="/terminal?view=kurumi-chart"' in page.text
            portrait = client.get("/game/portrait.png")
            assert portrait.status_code == 200
            assert portrait.content.startswith(b"\x89PNG\r\n\x1a\n")
            chart = client.get("/terminal?view=kurumi-chart")
            assert chart.status_code == 200
            assert all(f'data-interval="{period}"' in chart.text for period in ("1s", "1m", "5m", "15m", "30m", "1h", "1d"))

            # Start Chapter 4 (5x speed + macro event choice auto-pause/resume)
            r_start = client.post("/api/game/start", json={"chapter_id": 4, "symbol": "000001.SZ"})
            assert r_start.status_code == 200
            st = r_start.json()
            assert st["chapter"]["chapter_id"] == 4
            assert st["sim_speed"] == 5.0
            assert st["reconciliation"]["passed"] is True
            assert {spec["symbol"] for spec in st["symbols"] if spec["fictional"]} == {spec.symbol for spec in FICTIONAL_SYMBOLS}
            changed = client.post("/api/game/action", json={"action": "set_speed", "speed": 2.75})
            assert changed.json()["state"]["sim_speed"] == 2.75
            assert client.post("/api/game/action", json={"action": "set_speed", "speed": 21}).status_code == 422
            assert client.get("/api/game/state?symbol=SIM01").json()["margin"]["active_symbol"] == "SIM01"
            assert client.get("/api/game/state").json()["margin"]["active_symbol"] == "000001.SZ"
            for spec in st["symbols"]:
                for interval, minimum in (("1s", 360), ("1m", 235), ("1h", 100), ("1d", 10)):
                    path = f"/api/game/klines/{spec['symbol']}?interval={interval}&limit=600"
                    bars = client.get(path).json()["bars"]
                    assert len(bars) >= minimum, (spec["symbol"], interval, len(bars))
                    times = [bar["time"] for bar in bars]
                    assert times == sorted(set(times))

            # Trigger macro event card -> verify auto-pause -> submit choice -> verify auto-resume
            r_ev = client.post("/api/game/action", json={"action": "trigger_event_card"})
            assert r_ev.status_code == 200
            ev_state = r_ev.json()["state"]
            assert ev_state["paused_for_event"] is True
            assert ev_state["pending_event_card"] is not None
            first_choice = ev_state["pending_event_card"]["choices"][0]["choice_id"]

            r_choice = client.post("/api/game/action", json={"action": "event_choice", "choice_id": first_choice})
            assert r_choice.status_code == 200
            assert r_choice.json()["state"]["paused_for_event"] is False

            # Place leveraged order via `/api/game/action`
            assert client.post("/api/game/action", json={"action": "set_leverage", "leverage": 5}).status_code == 200
            r_ord = client.post(
                "/api/game/action",
                json={
                    "action": "place_order",
                    "symbol": "000001.SZ",
                    "side": "BUY",
                    "order_type": "MARKET_5LVL_IOC",
                    "tif": "IOC",
                    "qty": 500,
                },
            )
            assert r_ord.status_code == 200
            assert r_ord.json()["state"]["reconciliation"]["passed"] is True

            # Settlement report attribution identity check
            r_rep = client.get("/api/game/report")
            assert r_rep.status_code == 200
            rep = r_rep.json()
            assert rep["attribution"]["residual_unexplained_cny"] == 0.0
            assert "rank_title" in rep

            # WebSocket `/ws/market?mode=game` real-time snapshot check
            with client.websocket_connect("/ws/market?symbol=000001.SZ&mode=game") as ws:
                first_msg = ws.receive_json()
                assert first_msg["type"] == "L2_SNAPSHOT"
                assert first_msg["symbol"] == "000001.SZ"
    finally:
        game_runtime._director = prev_director
        terminal.state.sim_running = prev_sim_running


def test_game_depth_uses_independent_orders_and_contracts_in_a_drought(tmp_path: Path) -> None:
    director = KurumiScenarioDirector(snapshot_db_path=tmp_path / "depth.sqlite3")
    arena = director.arena
    exchange = arena.exchange
    sid = exchange.sym_to_id["SIM01"]
    book = exchange.snapshot_l2(sid, 100)
    assert len(book["bids"]) > 35 and len(book["asks"]) > 35
    assert any(count > 1 for _, _, count in book["asks"])

    def resting_orders() -> list:
        return [order for order in exchange.list_open_orders(sym_id=sid, limit=1000)
                if order["account_id"] in RESTING_ACCOUNTS]

    initial = resting_orders()
    assert {order["account_id"] for order in initial} == set(RESTING_ACCOUNTS)
    assert len({order["open_qty"] for order in initial}) > 3
    assert any(order["frozen_cash_micro"] > 0 for order in initial if order["side"] == "BUY")
    assert all(exchange.get_sec_frozen(account, sid) > 0 for account in RESTING_ACCOUNTS)
    director.resting_liquidity.refresh(arena, {}, director.market_time_ns, depth_scale=0.25, force=True)
    drought = resting_orders()
    assert 0 < len(drought) < len(initial) / 2
    _assert_zero_drift(exchange)
    director.use_sl_restore()
    assert {order["order_id"] for order in resting_orders()} == {order["order_id"] for order in initial}
    _assert_zero_drift(exchange)


def test_seeded_market_fills_both_directions_and_verifies_news_after_release(tmp_path: Path) -> None:
    director = KurumiScenarioDirector(snapshot_db_path=tmp_path / "market.sqlite3", seed=20261207)
    market = director.fictional_market
    symbol = FICTIONAL_SYMBOLS[0].symbol
    recent = director.arena.hub.build_l2_snapshot(symbol)["recent_trades"]
    assert {trade["taker_side"] for trade in recent if trade["taker_account_id"] == market.accounts[symbol]} == {"BUY", "SELL"}
    days = director.arena.hub.get_klines(symbol, interval="1d")
    assert len({bar["close"] for bar in days}) > 2

    initial = director.market_time_ns
    tick = director.chapter_started_mono
    published = market.upcoming.release_at
    director.step(ts_ns=initial + round(published * SECOND_NS), now_mono=tick + published)
    assert any("待核实" in item["tag"] for item in director.news_feed)
    assert not any(item["tag"] in ("传闻遭辟谣", "消息已证实") for item in director.news_feed)
    first = market.pending[0]
    assert 12 <= first.reaction_at - first.release_at <= 22
    assert market.upcoming.release_at - published >= 75
    assert "仿真秒" not in next(item["text"] for item in director.news_feed if "待核实" in item["tag"])
    verified = first.verify_at + 0.01
    director.step(ts_ns=initial + round(verified * SECOND_NS), now_mono=tick + verified)
    assert any(item["tag"] == ("消息已证实" if first.genuine else "传闻遭辟谣") for item in director.news_feed)
    for elapsed in range(105, 1100, 15):
        market.advance_news(elapsed, director.push_news)
    assert {item["tag"] for item in director.news_feed} >= {"消息已证实", "传闻遭辟谣"}
    _assert_zero_drift(director.arena.exchange)


def test_game_timer_keeps_cadence_after_late_wakeups(monkeypatch) -> None:
    wall_clock = [100.00]
    monkeypatch.setattr(game_routes, "time", SimpleNamespace(monotonic=lambda: wall_clock[0]))
    runtime = KurumiGameRuntime()
    ticks = []
    scheduler = SimpleNamespace(advance_and_sample_delay=lambda **_: 0.05)
    runtime._director = SimpleNamespace(
        active=True, sim_running=True, paused_for_event=False, game_status="PLAYING",
        sim_speed=6, poisson_mode=False, market_time_ns=0, market_mono=0.0,
        arena=SimpleNamespace(flow_scheduler=scheduler),
        step=lambda **clock: ticks.append(clock),
    )
    assert runtime.step_if_due() == pytest.approx(0.05)
    wall_clock[0] = 100.065
    assert runtime.step_if_due() == pytest.approx(0.035)
    assert runtime.next_step_mono == pytest.approx(100.10)
    assert ticks[-1]["ts_ns"] == 300_000_000
    wall_clock[0] = 102.0
    assert runtime.step_if_due() == pytest.approx(0.05)
    assert runtime.next_step_mono == pytest.approx(102.05)


@pytest.mark.parametrize("genuine", [True, False])
def test_bought_research_precedes_public_news_and_price_response(tmp_path: Path, genuine: bool) -> None:
    director = KurumiScenarioDirector(snapshot_db_path=tmp_path / "research.sqlite3")
    market = director.fictional_market
    upcoming = market.upcoming
    spec = director.arena.specs[upcoming.symbol]
    target_tick = round(spec.ref_px_tick * 1.04 / spec.tick_step) * spec.tick_step
    story = market.upcoming = replace(upcoming, direction=1, genuine=genuine, target_tick=target_tick)
    ex = director.arena.exchange
    player_cash = ex.get_cash_available(PLAYER_ACCOUNT_ID)
    institution_cash = ex.get_cash_available(INSTITUTION_ACCOUNT)

    director.buy_intel("announcement" if genuine else "maker_prices")
    desk = director.get_state()["institution"]
    assert desk["research"][0]["status"] == "待核实"
    assert desk["research"][0]["seconds_until_public"] > 0
    assert "genuine" not in desk["research"][0]
    assert ex.get_cash_available(PLAYER_ACCOUNT_ID) == player_cash - INTEL_PRICE * CASH_SCALE
    assert ex.get_cash_available(INSTITUTION_ACCOUNT) == institution_cash + INTEL_PRICE * CASH_SCALE
    with pytest.raises(ValueError, match="已购买"):
        director.buy_intel("announcement")

    quote = market.quotes[story.symbol]
    market.advance_news(story.release_at, director.push_news)
    market.advance_news(story.reaction_at - 0.01, director.push_news)
    assert quote.sentiment == quote.fundamental == 0
    rng_state = market.rng.getstate()
    log_price = quote.log_price
    unchanged = market.prepare_quotes(story.reaction_at - 0.01)[market.sids[story.symbol]]
    quote.log_price = log_price
    market.rng.setstate(rng_state)
    market.advance_news(story.reaction_at + 14, director.push_news)
    assert quote.sentiment > 0
    assert (quote.fundamental > 0) == genuine
    affected = market.prepare_quotes(story.reaction_at + 14)[market.sids[story.symbol]]
    assert affected > unchanged
    market.advance_news(story.verify_at + 8, director.push_news)
    assert market.verified[story.release_at] is genuine
    if not genuine:
        assert quote.sentiment > 0
        market.advance_news(story.verify_at + 22, director.push_news)
        assert quote.sentiment <= 0
    _assert_zero_drift(ex)


@pytest.mark.parametrize("profit", [True, False])
def test_follow_shares_only_positive_net_profit_after_partial_exit(tmp_path: Path, profit: bool) -> None:
    director = KurumiScenarioDirector(snapshot_db_path=tmp_path / "follow.sqlite3")
    arena = director.arena
    ex = arena.exchange
    symbol = "SIM01"
    sid = ex.sym_to_id[symbol]
    stamp = director.market_time_ns
    player_before = ex.get_cash_available(PLAYER_ACCOUNT_ID)

    director.start_follow(symbol, 20_000)
    assert director.institution.follow is not None
    entry_cash = ex.get_cash_available(FOLLOW_ACCOUNT)
    shares = ex.get_sec_available(FOLLOW_ACCOUNT, sid)
    assert shares >= 200
    with pytest.raises(ValueError, match="先结清"):
        director.start_chapter(2)
    for order in ex.list_open_orders(sym_id=sid, limit=500):
        ex.cancel_order(order["order_id"], stamp)
    average = (20_000 * CASH_SCALE - entry_cash) // (shares * 100)
    exit_price = average // 100 * 100 + (20_000 if profit else -20_000)
    ex.submit_order(arena.next_order_id(), 90, sid, int(Side.BUY), int(OrderType.LIMIT),
                    int(TimeInForce.GTC), exit_price, 100, int(STPMode.CANCEL_OLDEST), stamp)
    assert director.close_follow() is None
    assert ex.get_sec_available(FOLLOW_ACCOUNT, sid) == shares - 100
    assert director.institution.follow_fees_micro == 0

    ex.submit_order(arena.next_order_id(), 90, sid, int(Side.BUY), int(OrderType.LIMIT),
                    int(TimeInForce.GTC), exit_price, shares + 100, int(STPMode.CANCEL_OLDEST), stamp)
    receipt = director.close_follow()
    assert receipt is not None
    assert (receipt["pnl_cny"] > 0) == profit
    assert receipt["share_cny"] == pytest.approx(max(receipt["pnl_cny"], 0) * 0.2, abs=1e-6)
    assert (ex.get_cash_available(PLAYER_ACCOUNT_ID) - player_before) / CASH_SCALE == receipt["player_pnl_cny"]
    assert ex.get_cash_available(FOLLOW_ACCOUNT) == 0
    assert director.institution.follow is None
    _assert_zero_drift(ex)


@pytest.mark.parametrize(("seed", "profit"), [(1, False), (4, True)])
def test_event_market_trade_settles_actual_cash_gain_or_loss(tmp_path: Path, seed: int, profit: bool) -> None:
    director = KurumiScenarioDirector(snapshot_db_path=tmp_path / "event.sqlite3", seed=seed)
    director.start_chapter(4, symbol="SIM01")
    exchange = director.arena.exchange
    sid = exchange.sym_to_id["SIM01"]
    before = exchange.get_cash_available(PLAYER_ACCOUNT_ID)
    start, stamp = director.market_mono, director.market_time_ns

    director.trigger_macro_event_card(template_idx=0)
    with pytest.raises(ValueError, match="有效选项"):
        director.resolve_event_choice("unavailable")
    assert exchange.get_cash_available(PLAYER_ACCOUNT_ID) == before
    assert director.paused_for_event
    result = director.resolve_event_choice("ride_bull_pulse")["event_result"]["trade"]
    assert result["entry_qty"] > 0
    assert result["pnl_cny"] is None
    assert exchange.get_cash_available(PLAYER_ACCOUNT_ID) == before - 15_000 * CASH_SCALE
    assert exchange.get_sec_available(PLAYER_ACCOUNT_ID, sid) == 0
    pulse = director.event_pulse
    assert 12 <= pulse.starts_at - start <= 18
    assert pulse.price_factor(pulse.starts_at - 0.01) == 1
    assert pulse.price_factor(pulse.starts_at + 6) > 1
    assert all("仿真秒" not in item["text"] for item in director.news_feed)

    for tick in range(1, 177):
        director.step(ts_ns=stamp + tick * (SECOND_NS // 4), now_mono=start + tick / 4)
    result = director.get_state()["event_result"]["trade"]
    assert result["status"] == "已结算"
    assert (result["pnl_cny"] > 0) == profit
    assert result["pnl_cny"] == (exchange.get_cash_available(PLAYER_ACCOUNT_ID) - before) / CASH_SCALE
    assert exchange.get_cash_available(EVENT_ACCOUNT) == exchange.get_sec_available(EVENT_ACCOUNT, sid) == 0
    _assert_zero_drift(exchange)


def test_event_unfilled_maker_order_returns_budget_and_defense_reduces_position(tmp_path: Path) -> None:
    director = KurumiScenarioDirector(snapshot_db_path=tmp_path / "event.sqlite3")
    exchange = director.arena.exchange
    symbol = "SIM01"
    sid = exchange.sym_to_id[symbol]
    before = exchange.get_cash_available(PLAYER_ACCOUNT_ID)

    director.trigger_macro_event_card(template_idx=0)
    result = director.resolve_event_choice("calm_maker_spread")["event_result"]["trade"]
    assert result["status"] == "挂单等待成交"
    assert len(exchange.list_open_orders(account_id=EVENT_ACCOUNT)) == 1
    director.market_mono = director.event_trade.entry_until
    director._advance_event_trade()
    result = director.get_state()["event_result"]["trade"]
    assert result["entry_qty"] == result["pnl_cny"] == 0
    assert not exchange.list_open_orders(account_id=EVENT_ACCOUNT)
    assert exchange.get_cash_available(PLAYER_ACCOUNT_ID) == before

    bought = director.place_player_order(symbol=symbol, side="BUY", order_type="MARKET_5LVL_IOC", tif="IOC", qty=200)
    assert bought["filled_qty"] == 200
    best_bid = exchange.snapshot_l2(sid, 1)["bids"][0][0] / PRICE_SCALE
    order = director.place_player_order(symbol=symbol, side="BUY", order_type="POST_ONLY", tif="GTC", qty=100, price=best_bid)
    assert order["accepted"] and not order["filled_qty"]
    director.trigger_macro_event_card(template_idx=1)
    result = director.resolve_event_choice("cancel_and_hedge")["event_result"]
    assert result["cancelled"] == 1
    assert result["reduced_qty"] == 100
    assert result["reduce_fee_cny"] > 0
    assert not exchange.list_open_orders(account_id=PLAYER_ACCOUNT_ID, sym_id=sid)
    assert exchange.get_sec_available(PLAYER_ACCOUNT_ID, sid) == 100
    _assert_zero_drift(exchange)


def test_macro_modal_cooldown_uses_market_time_and_wall_time(tmp_path: Path, monkeypatch) -> None:
    director = KurumiScenarioDirector(snapshot_db_path=tmp_path / "cooldown.sqlite3")
    director.start_chapter(4, symbol="SIM01")
    wall = [director.next_macro_event_wall - 1]
    clock = game_director.time
    monkeypatch.setattr(game_director, "time", SimpleNamespace(
        monotonic=lambda: wall[0], time=clock.time, time_ns=clock.time_ns,
        localtime=clock.localtime, strftime=clock.strftime,
    ))
    monkeypatch.setattr(director.rng, "choice", lambda templates: templates[1])
    first_due = director.next_macro_event_mono
    assert not director.step(now_mono=first_due)["paused_for_event"]
    wall[0] += 2
    assert director.step(now_mono=first_due)["paused_for_event"]

    director.resolve_event_choice("cancel_and_hedge")
    next_due = director.next_macro_event_mono
    assert next_due >= first_due + 240
    wall[0] = director.next_macro_event_wall + 1
    assert not director.step(now_mono=next_due - 1)["paused_for_event"]
    assert director.step(now_mono=next_due)["paused_for_event"]


def test_chapter1_maker_unlock_and_chapter2_dual_whipsaw_drought(tmp_path: Path) -> None:
    """Verify Chapter 1 Post-Only Maker fill unlocks 10x/20x and Chapter 2 forces 20% drought + dual whipsaw."""
    director = KurumiScenarioDirector(snapshot_db_path=tmp_path / "ch12.sqlite3", seed=20261208)

    # Chapter 1 starts with only 1x and 5x unlocked
    st1 = director.start_chapter(1, symbol="000001.SZ")
    assert st1["margin"]["unlocked_leverages"] == [1, 5]
    with pytest.raises(ValueError, match="尚未解锁"):
        director.margin.set_leverage(director.arena.exchange, 10)

    # Rest a Post-Only BUY order at best bid and cross it from counterparty #90 -> unlocks 10x & 20x!
    sid = director.arena.exchange.sym_to_id["000001.SZ"]
    snap = director.arena.exchange.snapshot_l2(sid, 1)
    bid_px = int(snap["bids"][0][0]) / PRICE_SCALE
    po_res = director.place_player_order(
        symbol="000001.SZ",
        side="BUY",
        order_type="POST_ONLY",
        tif="GTC",
        price=bid_px,
        qty=200,
    )
    assert po_res["accepted"]
    # Counterparty hits player's resting Post-Only bid
    director.arena.exchange.submit_order(
        director.arena.next_order_id(),
        90,
        sid,
        int(Side.SELL),
        int(OrderType.LIMIT),
        int(TimeInForce.IOC),
        int(snap["bids"][0][0]),
        5_000,
        int(STPMode.CANCEL_OLDEST),
        999_999_999,
    )
    st_after = director.step()
    assert st_after["margin"]["unlocked_leverages"] == [1, 5, 10, 20]
    _assert_zero_drift(director.arena.exchange)

    # Chapter 2: verify drought (20% depth) + leg1 BUY sweep + leg2 SELL sweep within 10s
    director.start_chapter(2, symbol="000001.SZ")
    t0 = director._ch2_whipsaw_start_mono
    st_drought = director.step(now_mono=t0 + 1.5)
    assert director._ch2_drought_triggered is True
    assert st_drought["poisson_telemetry"]["regime_code"] == "LIQUIDITY_DROUGHT"
    assert st_drought["poisson_telemetry"]["depth_scale"] == pytest.approx(0.20)

    director.step(now_mono=t0 + 3.5)
    assert director._ch2_leg1_fired is True
    director.step(now_mono=t0 + 8.0)
    assert director._ch2_leg2_fired is True
    _assert_zero_drift(director.arena.exchange)
