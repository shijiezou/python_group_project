"""Module 7: Multi-Agent Adversarial Market Simulation Ecosystem.

Agents:
1. `InventorySkewMarketMakerBot`: Avellaneda-Stoikov-inspired multi-level quote provider
   that skews reservation price away from inventory buildup and cancels/refreshes quotes.
2. `MomentumTrendAgent`: Order-book imbalance + short-term momentum follower submitting
   aggressive IOC and A-Share 5-Level Market orders.
3. `MeanReversionAgent`: Contrarian VWAP/anchor arbitrageur providing restoring force
   via Limit & FOK orders.
4. `LiquidityShockAgent`: Poisson fat-tail stress injector capable of triggering sudden
   single-sided liquidity sweeps (`MARKET_5LVL_IOC` bursts) to test price cages & ledger conservation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
import time
from typing import Any

from src.core.fixed_point import cash_from_str, price_from_str
from src.core.models import OrderType, Side, STPMode, TimeInForce
from src.ledger.reconcile_audit import ReconciliationReport, run_independent_reconciliation
from src.market_data.hub import MarketDataHub
from src.matching._fast_core import FastClearingExchange
from src.strategies.builtin_strategies import DualMATrendStrategy, LiveExchangeStrategyAdapter


@dataclass(slots=True)
class SymbolSpec:
    symbol: str
    name: str
    ref_px_tick: int
    lower_px_tick: int
    upper_px_tick: int
    tick_step: int


MAX_QUOTE_LEVELS = 10
MAX_BOT_ORDER_QTY = 100_000
SHOCK_ORDERS = 8


@dataclass(frozen=True, slots=True)
class BotSettings:
    quote_levels: int = 5
    quote_qty: int = 300
    shock_qty: int = 1_500
    fixed_quote_qty: bool = False

    def __post_init__(self) -> None:
        if not 1 <= self.quote_levels <= MAX_QUOTE_LEVELS:
            raise ValueError("报价档数须为 1 至 10")
        if not 1 <= self.quote_qty <= MAX_BOT_ORDER_QTY or not 0 <= self.shock_qty <= MAX_BOT_ORDER_QTY:
            raise ValueError("做市挂单量或扫盘强度超出范围")

    @property
    def quote_profile(self) -> tuple[int, int, bool]:
        return self.quote_levels, self.quote_qty, self.fixed_quote_qty


DEFAULT_SYMBOLS: tuple[SymbolSpec, ...] = (
    SymbolSpec("000001.SZ", "平安银行", price_from_str("11.5000"), price_from_str("10.3500"), price_from_str("12.6500"), 100),
    SymbolSpec("300750.SZ", "宁德时代", price_from_str("210.0000"), price_from_str("168.0000"), price_from_str("252.0000"), 100),
    SymbolSpec("600519.SH", "贵州茅台", price_from_str("1550.0000"), price_from_str("1395.0000"), price_from_str("1705.0000"), 100),
    SymbolSpec("510300.SH", "沪深300ETF", price_from_str("3.9500"), price_from_str("3.5550"), price_from_str("4.3450"), 10),
)


class InventorySkewMarketMakerBot:
    """Two-sided multi-level liquidity provider with inventory-driven price skew."""

    def __init__(
        self,
        account_id: int,
        sym_id: int,
        spec: SymbolSpec,
        target_inventory: int = 40_000,
        levels: int = 5,
        base_qty: int = 300,
    ) -> None:
        self.account_id = account_id
        self.sym_id = sym_id
        self.spec = spec
        self.target_inventory = target_inventory
        self.levels = levels
        self.base_qty = base_qty
        self.fixed_quote_qty = False
        self.active_oids: list[int] = []

    def configure(self, settings: BotSettings) -> None:
        self.levels = settings.quote_levels
        self.base_qty = settings.quote_qty
        self.fixed_quote_qty = settings.fixed_quote_qty

    def cancel_quotes(self, exchange: FastClearingExchange, ts_ns: int) -> None:
        for old_oid in self.active_oids:
            exchange.cancel_order(old_oid, ts_ns)
        self.active_oids.clear()

    def step(
        self,
        exchange: FastClearingExchange,
        oid_gen: Any,
        rng: random.Random,
        ts_ns: int,
        *,
        reference_px_tick: int | None = None,
        allow_cross: bool = False,
    ) -> None:
        self.cancel_quotes(exchange, ts_ns)
        if reference_px_tick is None:
            snap = exchange.snapshot_l2(self.sym_id, 1)
            reference_px_tick = int(snap["last_price_tick"]) or self.spec.ref_px_tick
        mid = reference_px_tick
        step = self.spec.tick_step

        inv = exchange.get_sec_available(self.account_id, self.sym_id)
        inv_lots_delta = (inv - self.target_inventory) // 500
        # Inventory skew: positive inventory shifts reservation price down to encourage sells
        skew = max(-6, min(6, inv_lots_delta)) * step
        noise = rng.randint(-1, 1) * step
        reservation_px = ((mid - skew + noise) // step) * step
        reservation_px = max(
            self.spec.lower_px_tick + (self.levels + 2) * step,
            min(self.spec.upper_px_tick - (self.levels + 2) * step, reservation_px),
        )

        order_type = OrderType.LIMIT if allow_cross else OrderType.POST_ONLY
        for lvl in range(1, self.levels + 1):
            bid_px = reservation_px - lvl * step
            ask_px = reservation_px + lvl * step
            qty_b = qty_a = self.base_qty
            if not self.fixed_quote_qty:
                qty_b += (lvl - 1) * 100 + rng.randint(0, 2) * 100
                qty_a += (lvl - 1) * 100 + rng.randint(0, 2) * 100

            b_oid = oid_gen()
            rc_b = exchange.submit_order(
                b_oid,
                self.account_id,
                self.sym_id,
                int(Side.BUY),
                int(order_type),
                int(TimeInForce.GTC),
                bid_px,
                qty_b,
                int(STPMode.CANCEL_OLDEST),
                ts_ns,
            )
            if rc_b in (1, 2):
                self.active_oids.append(b_oid)

            a_oid = oid_gen()
            rc_a = exchange.submit_order(
                a_oid,
                self.account_id,
                self.sym_id,
                int(Side.SELL),
                int(order_type),
                int(TimeInForce.GTC),
                ask_px,
                qty_a,
                int(STPMode.CANCEL_OLDEST),
                ts_ns,
            )
            if rc_a in (1, 2):
                self.active_oids.append(a_oid)


class MomentumTrendAgent:
    """Short-window momentum & book-imbalance taker bot."""

    def __init__(self, account_id: int, sym_id: int, spec: SymbolSpec) -> None:
        self.account_id = account_id
        self.sym_id = sym_id
        self.spec = spec
        self.px_window: deque[int] = deque(maxlen=12)

    def step(
        self,
        exchange: FastClearingExchange,
        oid_gen: Any,
        rng: random.Random,
        ts_ns: int,
    ) -> None:
        snap = exchange.snapshot_l2(self.sym_id, 3)
        lpx = int(snap["last_price_tick"])
        self.px_window.append(lpx)
        if len(self.px_window) < 6:
            return

        bid_vol = sum(x[1] for x in snap["bids"])
        ask_vol = sum(x[1] for x in snap["asks"])
        tot = bid_vol + ask_vol
        imbalance = (bid_vol - ask_vol) / tot if tot > 0 else 0.0
        mom = lpx - self.px_window[0]

        qty = rng.randint(1, 5) * 100
        if mom >= self.spec.tick_step and imbalance > 0.08:
            exchange.submit_order(
                oid_gen(),
                self.account_id,
                self.sym_id,
                int(Side.BUY),
                int(OrderType.MARKET_5LVL_IOC),
                int(TimeInForce.IOC),
                0,
                qty,
                int(STPMode.CANCEL_OLDEST),
                ts_ns,
            )
        elif mom <= -self.spec.tick_step and imbalance < -0.08:
            exchange.submit_order(
                oid_gen(),
                self.account_id,
                self.sym_id,
                int(Side.SELL),
                int(OrderType.MARKET_5LVL_IOC),
                int(TimeInForce.IOC),
                0,
                qty,
                int(STPMode.CANCEL_OLDEST),
                ts_ns,
            )
        elif rng.random() < 0.45 and snap["asks"] and snap["bids"]:
            # Noise / crossing flow to keep tape lively
            side = Side.BUY if rng.random() < 0.5 else Side.SELL
            px = snap["asks"][0][0] if side == Side.BUY else snap["bids"][0][0]
            exchange.submit_order(
                oid_gen(),
                self.account_id,
                self.sym_id,
                int(side),
                int(OrderType.LIMIT),
                int(TimeInForce.IOC),
                int(px),
                rng.randint(1, 3) * 100,
                int(STPMode.CANCEL_OLDEST),
                ts_ns,
            )


class MeanReversionAgent:
    """Contrarian agent pulling extreme deviations back toward rolling anchor."""

    def __init__(self, account_id: int, sym_id: int, spec: SymbolSpec) -> None:
        self.account_id = account_id
        self.sym_id = sym_id
        self.spec = spec
        self.anchor_px = spec.ref_px_tick

    def step(
        self,
        exchange: FastClearingExchange,
        oid_gen: Any,
        rng: random.Random,
        ts_ns: int,
    ) -> None:
        snap = exchange.snapshot_l2(self.sym_id, 2)
        lpx = int(snap["last_price_tick"])
        step = self.spec.tick_step
        # Slowly adapt anchor (95% old + 5% new)
        self.anchor_px = ((self.anchor_px * 19 + lpx) // (20 * step)) * step
        diff = lpx - self.anchor_px

        if diff >= 4 * step and snap["bids"]:
            tif = TimeInForce.FOK if rng.random() < 0.25 else TimeInForce.IOC
            exchange.submit_order(
                oid_gen(),
                self.account_id,
                self.sym_id,
                int(Side.SELL),
                int(OrderType.LIMIT),
                int(tif),
                int(snap["bids"][0][0]),
                rng.randint(2, 6) * 100,
                int(STPMode.CANCEL_OLDEST),
                ts_ns,
            )
        elif diff <= -4 * step and snap["asks"]:
            tif = TimeInForce.FOK if rng.random() < 0.25 else TimeInForce.IOC
            exchange.submit_order(
                oid_gen(),
                self.account_id,
                self.sym_id,
                int(Side.BUY),
                int(OrderType.LIMIT),
                int(tif),
                int(snap["asks"][0][0]),
                rng.randint(2, 6) * 100,
                int(STPMode.CANCEL_OLDEST),
                ts_ns,
            )


class LiquidityShockAgent:
    """Poisson fat-tail stress agent & manual flash-shock injector."""

    def __init__(self, account_id: int) -> None:
        self.account_id = account_id

    def trigger_shock_wave(
        self,
        exchange: FastClearingExchange,
        sym_id: int,
        side: Side,
        oid_gen: Any,
        burst_orders: int = 8,
        order_qty: int = 1_200,
        ts_ns: int | None = None,
        *,
        same_timestamp: bool = False,
    ) -> int:
        """Fire a burst of A-Share 5-Level Market orders to sweep book liquidity & test cages."""
        now_ns = ts_ns or time.time_ns()
        accepted_cnt = 0
        for k in range(burst_orders):
            rc = exchange.submit_order(
                oid_gen(),
                self.account_id,
                sym_id,
                int(side),
                int(OrderType.MARKET_5LVL_IOC),
                int(TimeInForce.IOC),
                0,
                order_qty,
                int(STPMode.CANCEL_OLDEST),
                now_ns if same_timestamp else now_ns + k * 1000,
            )
            if rc in (1, 2, 3, 4):
                accepted_cnt += 1
        return accepted_cnt

    def sweep(
        self, exchange: FastClearingExchange, sym_id: int, side: Side,
        oid_gen: Any, qty_per_order: int, ts_ns: int,
    ) -> tuple[int, int]:
        """Return accepted child orders and shares filled by this sweep."""
        if qty_per_order == 0:
            return 0, 0
        before = exchange.snapshot_l2(sym_id, 1)["cum_volume"]
        count = self.trigger_shock_wave(
            exchange, sym_id, side, oid_gen, burst_orders=SHOCK_ORDERS,
            order_qty=qty_per_order, ts_ns=ts_ns, same_timestamp=True,
        )
        after = exchange.snapshot_l2(sym_id, 1)["cum_volume"]
        return count, after - before


class MultiAgentExchangeArena:
    """Self-contained Live Simulated Exchange coupling Cython Core, MarketDataHub, Bots & Live Strategy."""

    USER_ACCOUNT_ID = 1  # Interactive trading terminal user account

    def __init__(self, seed: int = 20261206) -> None:
        self.rng = random.Random(seed)
        self.bot_settings = BotSettings()
        self.exchange = FastClearingExchange(
            maker_fee_ppm=100,
            taker_fee_ppm=250,
            max_accounts=128,
            max_symbols=16,
            initial_arena_cap=131072,
            enable_event_ring=True,
            event_ring_cap=131072,
        )
        self.specs: dict[str, SymbolSpec] = {}
        for sp in DEFAULT_SYMBOLS:
            self.exchange.register_symbol(
                sp.symbol, sp.lower_px_tick, sp.upper_px_tick, tick_step=sp.tick_step
            )
            self.specs[sp.symbol] = sp

        self.hub = MarketDataHub(self.exchange)
        self._oid_counter: int = 1_000

        # Fund Interactive User Account (#1) + Isomorphic Live Strategy Account (#2) + Bot Accounts (#10..#40)
        self.exchange.deposit_cash(self.USER_ACCOUNT_ID, cash_from_str("10000000.000000"))
        self.exchange.deposit_cash(2, cash_from_str("5000000.000000"))
        for sid in range(len(DEFAULT_SYMBOLS)):
            self.exchange.deposit_security(self.USER_ACCOUNT_ID, sid, 50_000)
            self.exchange.deposit_security(2, sid, 20_000)

        self.mm_bots: list[InventorySkewMarketMakerBot] = []
        self.trend_bots: list[MomentumTrendAgent] = []
        self.rev_bots: list[MeanReversionAgent] = []

        acc_cursor = 10
        for sid, sp in enumerate(DEFAULT_SYMBOLS):
            # Two competing Market Makers per symbol
            for _ in range(2):
                self.exchange.deposit_cash(acc_cursor, cash_from_str("100000000.000000"))
                self.exchange.deposit_security(acc_cursor, sid, 200_000)
                self.mm_bots.append(
                    InventorySkewMarketMakerBot(acc_cursor, sid, sp, target_inventory=200_000)
                )
                acc_cursor += 1

            # Trend & Mean-Reversion bots per symbol
            self.exchange.deposit_cash(acc_cursor, cash_from_str("50000000.000000"))
            self.exchange.deposit_security(acc_cursor, sid, 150_000)
            self.trend_bots.append(MomentumTrendAgent(acc_cursor, sid, sp))
            acc_cursor += 1

            self.exchange.deposit_cash(acc_cursor, cash_from_str("50000000.000000"))
            self.exchange.deposit_security(acc_cursor, sid, 150_000)
            self.rev_bots.append(MeanReversionAgent(acc_cursor, sid, sp))
            acc_cursor += 1

        # Shock injector account (#90)
        self.shock_bot = LiquidityShockAgent(account_id=90)
        self.exchange.deposit_cash(90, cash_from_str("200000000.000000"))
        for sid in range(len(DEFAULT_SYMBOLS)):
            self.exchange.deposit_security(90, sid, 500_000)

        # Live Isomorphic Strategy instance running on Account #2!
        self.live_iso_adapter = LiveExchangeStrategyAdapter(account_id=2, exchange=self.exchange)
        self.live_iso_strategy = DualMATrendStrategy(
            symbol="000001.SZ", fast_window=6, slow_window=20, order_qty=200, threshold_ticks=50
        )
        self.live_iso_strategy.on_init(self.live_iso_adapter)

        # Seed initial L2 order books & K-line history
        base_ns = time.time_ns() - 60_000_000_000
        for step_i in range(60):
            self.step_simulation(ts_ns=base_ns + step_i * 1_000_000_000, emit_snapshots=False)
        self.hub.ingest_from_exchange(emit_snapshots=True)

    def next_order_id(self) -> int:
        self._oid_counter += 1
        return self._oid_counter

    def configure_bots(self, settings: BotSettings) -> None:
        if settings == self.bot_settings:
            return
        old_settings = self.bot_settings
        self.bot_settings = settings
        if old_settings.quote_profile == settings.quote_profile:
            return
        now_ns = time.time_ns()
        for maker in self.mm_bots:
            maker.configure(settings)
            maker.cancel_quotes(self.exchange, now_ns)
        for maker in self.mm_bots:
            maker.step(self.exchange, self.next_order_id, self.rng, now_ns)
        self.hub.ingest_from_exchange()

    def step_simulation(self, ts_ns: int | None = None, emit_snapshots: bool = True) -> int:
        """Advance one round of multi-agent trading + live isomorphic strategy + market data slicing."""
        now_ns = ts_ns or time.time_ns()
        for mm in self.mm_bots:
            mm.step(self.exchange, self.next_order_id, self.rng, now_ns)
        for tb in self.trend_bots:
            tb.step(self.exchange, self.next_order_id, self.rng, now_ns)
        for rb in self.rev_bots:
            rb.step(self.exchange, self.next_order_id, self.rng, now_ns)

        # Occasional spontaneous Poisson shock (~3% probability per step)
        if self.rng.random() < 0.03:
            sid = self.rng.randrange(len(DEFAULT_SYMBOLS))
            s_dir = Side.BUY if self.rng.random() < 0.5 else Side.SELL
            if self.bot_settings.shock_qty:
                auto_qty = max(1, self.bot_settings.shock_qty * 2 // 5)
                self.shock_bot.trigger_shock_wave(
                    self.exchange, sid, s_dir, self.next_order_id, burst_orders=3, order_qty=auto_qty, ts_ns=now_ns
                )

        # Step unmodified Isomorphic Strategy on Account #2!
        self.live_iso_adapter.step_from_live_snapshot(
            self.live_iso_strategy, "000001.SZ", now_ns
        )

        return self.hub.ingest_from_exchange(emit_snapshots=emit_snapshots)

    def inject_manual_shock(self, symbol: str, side_str: str) -> dict[str, Any]:
        sid = self.exchange.sym_to_id[symbol]
        side = Side.BUY if side_str.upper() == "BUY" else Side.SELL
        now_ns = time.time_ns()
        cnt, filled_qty = self.shock_bot.sweep(
            self.exchange, sid, side, self.next_order_id, self.bot_settings.shock_qty, now_ns,
        )
        # Market makers immediately replenish book around new shocked price
        for mm in self.mm_bots:
            if mm.sym_id == sid:
                mm.step(self.exchange, self.next_order_id, self.rng, now_ns + 50_000)
        self.hub.ingest_from_exchange(emit_snapshots=True)
        audit = self.reconcile()
        return {
            "symbol": symbol,
            "side": side_str.upper(),
            "burst_orders_executed": cnt,
            "filled_qty": filled_qty,
            "post_shock_snapshot": self.hub.build_l2_snapshot(symbol),
            "reconciliation": audit.to_dict(),
        }

    def reconcile(self) -> ReconciliationReport:
        return run_independent_reconciliation(self.exchange)
