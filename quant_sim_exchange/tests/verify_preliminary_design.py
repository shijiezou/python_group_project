"""End-to-end verification & benchmark suite for Preliminary Design v0.2."""

from __future__ import annotations

import os
import random
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.backtest.sandbox import (
    BacktestRunner,
    BaseStrategy,
    HistoricalTick,
    PassiveQueueSimulator,
    QueueModelConfig,
    StrategyContext,
)
from src.core.fixed_point import (
    calc_fee_micro,
    calc_notional_micro,
    cash_from_str,
    format_cash,
    price_from_str,
)
from src.core.models import (
    CancelReason,
    L2Snapshot,
    OrderCommand,
    OrderStatus,
    OrderType,
    Side,
    STPMode,
    TimeInForce,
    TradeExecution,
)
from src.ledger.clearing_house import ClearingExchangeEngine
from src.matching.order_book import ArrayOrderBook


def test_fixed_point_and_pure_proportional_fee() -> None:
    print("[1/6] Verifying Fixed-Point Overflow Safety, Pure Proportional Fee & 1,000x 1-Share Split...")
    huge_notional = calc_notional_micro(price_from_str("1000.0000"), 10_000_000)
    huge_fee = calc_fee_micro(huge_notional, 1000)
    assert huge_fee == 10_000_000 * 1_000_000

    # Verify minimum commission is strictly prohibited
    try:
        ClearingExchangeEngine(enable_min_commission=True)
        raise AssertionError("Expected ValueError when enable_min_commission=True")
    except ValueError:
        pass

    eng = ClearingExchangeEngine(maker_fee_ppm=137, taker_fee_ppm=273)
    eng.register_symbol("000001.SZ", lower_limit_tick=price_from_str("9.0000"), upper_limit_tick=price_from_str("11.0000"))
    px_lim = price_from_str("10.0003")
    eng.deposit_cash(1, cash_from_str("20000.000000"))
    eng.deposit_security(2, "000001.SZ", 1_000)

    r_buy = eng.submit_order(
        OrderCommand(1, 1, "000001.SZ", Side.BUY, OrderType.LIMIT, TimeInForce.GTC, px_lim, 1_000, 1)
    )
    assert r_buy.accepted and r_buy.status == OrderStatus.ACCEPTED

    for i in range(1_000):
        r_sell = eng.submit_order(
            OrderCommand(2 + i, 2, "000001.SZ", Side.SELL, OrderType.LIMIT, TimeInForce.IOC, px_lim, 1, 2 + i)
        )
        assert r_sell.accepted and len(r_sell.trades) == 1

    audit = eng.verify_global_invariants()
    assert eng.cash_frozen[1] == 0 and audit["active_resting_orders"] == 0
    print(f"      PASS -> 1,000 single-share splits settled; frozen=0, drift={audit['cash_net_drift']}")


def test_ashare_5level_ioc_and_fok_stp_rollback() -> None:
    print("[2/6] Verifying A-Share 5-Level IOC (Upper-Limit Freeze) & FOK+STP Full Atomic Rollback...")
    eng = ClearingExchangeEngine(maker_fee_ppm=100, taker_fee_ppm=250)
    eng.register_symbol(
        "600519.SH",
        lower_limit_tick=price_from_str("90.0000"),
        upper_limit_tick=price_from_str("110.0000"),
    )

    eng.deposit_cash(10, cash_from_str("500000.000000"))
    eng.deposit_security(10, "600519.SH", 5_000)
    eng.deposit_cash(20, cash_from_str("500000.000000"))
    eng.deposit_security(20, "600519.SH", 5_000)
    # Account 30 has 105,000 CNY: enough for 1,000 sh @ 100.50, NOT enough for 1,000 sh @ 110.00 upper limit!
    eng.deposit_cash(30, cash_from_str("105000.000000"))

    # Post 7 ask levels from Account 20 (100.10 .. 100.70, 100 sh each), EXCEPT level 3 (100.30) is Account 10's own order!
    eng.submit_order(OrderCommand(101, 20, "600519.SH", Side.SELL, OrderType.LIMIT, TimeInForce.GTC, price_from_str("100.1000"), 100, 1))
    eng.submit_order(OrderCommand(102, 20, "600519.SH", Side.SELL, OrderType.LIMIT, TimeInForce.GTC, price_from_str("100.2000"), 100, 2))
    eng.submit_order(OrderCommand(103, 10, "600519.SH", Side.SELL, OrderType.LIMIT, TimeInForce.GTC, price_from_str("100.3000"), 50, 3))
    eng.submit_order(OrderCommand(104, 20, "600519.SH", Side.SELL, OrderType.LIMIT, TimeInForce.GTC, price_from_str("100.4000"), 100, 4))
    eng.submit_order(OrderCommand(105, 20, "600519.SH", Side.SELL, OrderType.LIMIT, TimeInForce.GTC, price_from_str("100.5000"), 100, 5))
    eng.submit_order(OrderCommand(106, 20, "600519.SH", Side.SELL, OrderType.LIMIT, TimeInForce.GTC, price_from_str("100.6000"), 100, 6))
    eng.submit_order(OrderCommand(107, 20, "600519.SH", Side.SELL, OrderType.LIMIT, TimeInForce.GTC, price_from_str("100.7000"), 100, 7))

    # A) Test FOK + STP Atomic Rollback:
    # Account 10 sends FOK Buy for 250 sh @ 100.50 (STP=CANCEL_OLDEST).
    # Levels 100.10 & 100.20 (200 sh of Acc 20) would fill cleanly, then 100.30 hits Acc 10's own order #103!
    # Rule: ENTIRE FOK order rolls back — 0 fills on 100.10/100.20, and #103 is NOT canceled!
    res_fok_stp = eng.submit_order(
        OrderCommand(200, 10, "600519.SH", Side.BUY, OrderType.LIMIT, TimeInForce.FOK, price_from_str("100.5000"), 250, 10, stp_mode=STPMode.CANCEL_OLDEST)
    )
    assert len(res_fok_stp.trades) == 0, "FOK+STP should have rolled back all earlier fills!"
    assert len(res_fok_stp.cancels) == 1 and res_fok_stp.cancels[0].reason == CancelReason.FOK_STP_ROLLBACK
    assert 101 in eng._escrows and 102 in eng._escrows and 103 in eng._escrows

    # Cancel #103 and replace with Acc 20's 100 sh @ 100.30 so we have 7 clean ask levels (700 sh total)
    eng.cancel_order("600519.SH", 103, 11)
    eng.submit_order(OrderCommand(108, 20, "600519.SH", Side.SELL, OrderType.LIMIT, TimeInForce.GTC, price_from_str("100.3000"), 100, 12))

    # B) Test A-Share Upper-Limit Pre-Freeze Check:
    # Account 30 (105,000 CNY) tries to Market Buy 1,000 sh -> needs 1,000 * 110.00 = 110,000 CNY + fee -> REJECTED!
    res_underfunded = eng.submit_order(
        OrderCommand(201, 30, "600519.SH", Side.BUY, OrderType.MARKET_5LVL_IOC, TimeInForce.IOC, 0, 1_000, 13)
    )
    assert not res_underfunded.accepted and res_underfunded.reject_reason == "INSUFFICIENT_CASH_FOR_MAX_FREEZE"

    # C) Account 10 (500,000 CNY) sends MARKET_5LVL_IOC Buy for 1,000 sh:
    # Sweeps EXACTLY 5 levels (100.10..100.50 = 500 sh), leaves 100.60 & 100.70 untouched, auto-cancels remaining 500 sh!
    res_5lvl = eng.submit_order(
        OrderCommand(202, 10, "600519.SH", Side.BUY, OrderType.MARKET_5LVL_IOC, TimeInForce.IOC, 0, 1_000, 14)
    )
    assert res_5lvl.accepted
    assert len(res_5lvl.trades) == 5 and sum(t.qty for t in res_5lvl.trades) == 500
    assert res_5lvl.trades[-1].price_tick == price_from_str("100.5000")
    assert len(res_5lvl.cancels) == 1
    assert res_5lvl.cancels[0].canceled_qty == 500
    assert res_5lvl.cancels[0].reason == CancelReason.FIVE_LEVEL_IOC_REMAINDER
    assert eng.books["600519.SH"].best_ask_tick() == price_from_str("100.6000")
    assert eng.cash_frozen[10] == 0

    eng.verify_global_invariants()
    print("      PASS -> FOK+STP rolled back 100%; A-Share 5-Level IOC froze @ upper limit, swept 5 levels & refunded excess.")


def test_passive_queue_and_price_through_override() -> None:
    print("[3/6] Verifying 口径 A Queue Pessimism (0.7 Daily / 1.0 Stress Gate) & Price-Through Override...")
    px_10 = price_from_str("10.0000")
    px_1001 = price_from_str("10.0100")
    px_999 = price_from_str("9.9900")

    t0 = HistoricalTick(1, "000001.SZ", px_10, 1_000, px_1001, 1_000, px_10, 0)

    # Case A: Pre-Live Stress Gate (tail_cancel_pessimism = 1.0 -> 0% cancel ahead):
    # Bid depth drops from 1,000 -> 200 via cancellations (interval_volume = 0), then 800 sh trade @ 10.00.
    # Under 1.0 stress gate, queue_ahead goes 1,000 -> 1,000 -> 200 (0 fill!).
    sim_stress = PassiveQueueSimulator(QueueModelConfig.pre_live_stress_gate())
    sim_stress.register_resting(1, 1, "000001.SZ", Side.BUY, px_10, 200, t0)
    assert sim_stress.on_market_tick(HistoricalTick(2, "000001.SZ", px_10, 200, px_1001, 1_000, px_1001, 0)) == []
    assert sim_stress.on_market_tick(HistoricalTick(3, "000001.SZ", px_10, 200, px_1001, 1_000, px_10, 800)) == []
    assert sim_stress.resting_orders[1].queue_ahead == 200

    # Case B: Daily Screening Default (tail_cancel_pessimism = 0.7 -> 1 - 0.7 = 30% cancel ahead):
    # 800 net cancel * 0.30 = 240 drained ahead -> queue_ahead becomes 760;
    # On tick 2 (0 trade volume), fills == [] (cancellations alone NEVER fabricate fills!).
    # On tick 3 (800 sh traded @ 10.00), 800 - 760 = 40 sh filled!
    sim_daily = PassiveQueueSimulator(QueueModelConfig.daily_screening())
    sim_daily.register_resting(2, 1, "000001.SZ", Side.BUY, px_10, 200, t0)
    assert sim_daily.on_market_tick(HistoricalTick(2, "000001.SZ", px_10, 200, px_1001, 1_000, px_1001, 0)) == []
    fills_b = sim_daily.on_market_tick(HistoricalTick(3, "000001.SZ", px_10, 200, px_1001, 1_000, px_10, 800))
    assert len(fills_b) == 1 and fills_b[0][1] == 40

    # Case C: Price-Through Override (价格穿越兜底规则):
    # Remaining 200 queue_ahead in sim_stress sees a single trade @ 9.99 (< 10.00) -> 100% (all 200 sh) filled!
    fills_pt = sim_stress.on_market_tick(HistoricalTick(4, "000001.SZ", px_999, 500, px_10, 500, px_999, 10))
    assert len(fills_pt) == 1 and fills_pt[0][1] == 200 and 1 not in sim_stress.resting_orders
    print("      PASS -> 口径 A (1.0 stress=0 sh, 0.7 daily=40 sh) & 9.99 Price-Through (100% fill) verified.")


class _ProbeSandboxStrategy(BaseStrategy):
    def __init__(self) -> None:
        self.sent = False
        self.fills: list[tuple[int, int]] = []
        self.sandbox_ok = False

    def on_tick(self, ctx: StrategyContext, tick: HistoricalTick, snap: L2Snapshot) -> None:
        hist = ctx.history_last_prices(tick.symbol, lookback=10)
        assert hist.base is None
        try:
            hist[0] = 1
            raise AssertionError("Mutable history buffer!")
        except ValueError:
            pass
        self.sandbox_ok = True
        if not self.sent:
            self.sent = True
            # Place passive Buy @ 10.00; arrives @ 12ms, then filled 100% when tick @ 15ms prints 9.99!
            ctx.submit_limit_order(tick.symbol, Side.BUY, price_from_str("10.0000"), 300, TimeInForce.GTC)

    def on_trade_fill(self, ctx: StrategyContext, fill: TradeExecution) -> None:
        self.fills.append((fill.qty, fill.price_tick))


def test_backtest_sandbox_end_to_end() -> None:
    print("[4/6] Verifying End-to-End Backtest Sandbox + Maker Price-Through Clearing...")
    eng = ClearingExchangeEngine(maker_fee_ppm=100, taker_fee_ppm=250)
    eng.register_symbol("300750.SZ", lower_limit_tick=price_from_str("9.0000"), upper_limit_tick=price_from_str("11.0000"))
    eng.deposit_cash(1, cash_from_str("100000.000000"))
    eng.deposit_cash(999_999, cash_from_str("10000000.000000"))
    eng.deposit_security(999_999, "300750.SZ", 1_000_000)

    ticks = [
        HistoricalTick(10_000_000, "300750.SZ", price_from_str("10.0000"), 50_000, price_from_str("10.0100"), 50_000, price_from_str("10.0100"), 100),
        HistoricalTick(13_000_000, "300750.SZ", price_from_str("10.0000"), 50_000, price_from_str("10.0100"), 50_000, price_from_str("10.0000"), 100),
        HistoricalTick(15_000_000, "300750.SZ", price_from_str("9.9800"), 10_000, price_from_str("9.9900"), 10_000, price_from_str("9.9900"), 50),
    ]
    ctx = StrategyContext(account_id=1, engine=eng, gateway_latency_ns=2_000_000)
    strat = _ProbeSandboxStrategy()
    runner = BacktestRunner(eng, queue_config=QueueModelConfig.pre_live_stress_gate())
    runner.run("300750.SZ", ticks, strat, ctx)

    assert strat.sandbox_ok
    assert strat.fills == [(300, price_from_str("10.0000"))]
    assert eng.cash_frozen[1] == 0 and eng.sec_available["300750.SZ"][1] == 300
    eng.verify_global_invariants()
    print("      PASS -> End-to-end backtest Price-Through Maker fill settled cleanly with 0 ledger drift.")


def test_adversarial_stress_and_throughput() -> None:
    print("[5/6] Running 100,000-Instruction Adversarial Stress (with 5-Level Market & FOK+STP)...")
    rng = random.Random(20261206)
    eng = ClearingExchangeEngine(maker_fee_ppm=100, taker_fee_ppm=250)
    symbols = ["000001.SZ", "600036.SH", "300750.SZ", "510300.SH"]
    for sym in symbols:
        eng.register_symbol(sym, lower_limit_tick=price_from_str("9.0000"), upper_limit_tick=price_from_str("11.0000"))

    num_accounts = 50
    for uid in range(1, num_accounts + 1):
        eng.deposit_cash(uid, cash_from_str("5000000.000000"))
        for sym in symbols:
            eng.deposit_security(uid, sym, 200_000)

    resting_pool: list[tuple[str, int]] = []
    n_ops = 100_000
    total_trades = 0
    total_cancels = 0

    t0 = time.perf_counter()
    for op_idx in range(1, n_ops + 1):
        if resting_pool and rng.random() < 0.22:
            idx = rng.randrange(len(resting_pool))
            sym, oid_to_cancel = resting_pool[idx]
            resting_pool[idx] = resting_pool[-1]
            resting_pool.pop()
            ev = eng.cancel_order(sym, oid_to_cancel, op_idx)
            if ev is not None:
                total_cancels += 1
            continue

        uid = rng.randint(1, num_accounts)
        sym = symbols[op_idx & 3]
        side = Side.BUY if (rng.random() < 0.5) else Side.SELL
        px_tick = 100_000 + rng.randint(-150, 150) * 10
        qty = rng.randint(1, 50) * 10

        r = rng.random()
        if r < 0.70:
            otype, tif = OrderType.LIMIT, TimeInForce.GTC
        elif r < 0.82:
            otype, tif = OrderType.LIMIT, TimeInForce.IOC
        elif r < 0.92:
            otype, tif = OrderType.MARKET_5LVL_IOC, TimeInForce.IOC
        elif r < 0.96:
            otype, tif = OrderType.POST_ONLY, TimeInForce.GTC
        else:
            otype, tif = OrderType.LIMIT, TimeInForce.FOK

        res = eng.submit_order(
            OrderCommand(
                order_id=op_idx,
                account_id=uid,
                symbol=sym,
                side=side,
                order_type=otype,
                tif=tif,
                price_tick=px_tick,
                qty=qty,
                ts_ns=op_idx * 1_000,
                stp_mode=STPMode.CANCEL_OLDEST,
            )
        )
        total_trades += len(res.trades)
        total_cancels += len(res.cancels)
        if res.accepted and res.status in (OrderStatus.ACCEPTED, OrderStatus.PARTIALLY_FILLED):
            resting_pool.append((sym, op_idx))

    elapsed = time.perf_counter() - t0
    audit = eng.verify_global_invariants()
    print(
        f"      PASS -> {n_ops:,} ops | {total_trades:,} fills | {total_cancels:,} cancels\n"
        f"              Closed-Loop Throughput: {n_ops / elapsed:,.0f} ops/sec | Cash Drift: {audit['cash_net_drift']} | Fees: {format_cash(audit['exchange_fee_micro'])} CNY"
    )

    print("[6/6] Benchmarking Raw ArrayOrderBook Matching Kernel (100,000 Orders)...")
    raw_book = ArrayOrderBook("BENCH.SZ", initial_capacity=131_072)
    raw_cmds = [
        OrderCommand(
            order_id=i,
            account_id=(i % 64) + 1,
            symbol="BENCH.SZ",
            side=Side.BUY if (i & 1) == 0 else Side.SELL,
            order_type=OrderType.LIMIT,
            tif=TimeInForce.GTC,
            price_tick=100_000 + ((i * 37) % 61 - 30) * 10,
            qty=((i * 13) % 20 + 1) * 10,
            ts_ns=i,
            stp_mode=STPMode.CANCEL_OLDEST,
        )
        for i in range(1, n_ops + 1)
    ]
    t1 = time.perf_counter()
    raw_trades = sum(len(raw_book.process_order(c)[0]) for c in raw_cmds)
    elapsed_raw = time.perf_counter() - t1
    print(f"      BENCH -> Raw Pure-Python ArrayOrderBook: {n_ops / elapsed_raw:,.0f} orders/sec ({raw_trades:,} fills)")


if __name__ == "__main__":
    test_fixed_point_and_pure_proportional_fee()
    test_ashare_5level_ioc_and_fok_stp_rollback()
    test_passive_queue_and_price_through_override()
    test_backtest_sandbox_end_to_end()
    test_adversarial_stress_and_throughput()
    print("\nALL v0.2 PRELIMINARY DESIGN INVARIANTS & BENCHMARKS PASSED.")
