"""Module 5 Prototype (v0.3 Finalized): Anti-Lookahead Sandbox, 口径 A Queue Pessimism & Price-Through.

Locked Specification (v0.3 — 口径 A):
- Global tunable parameter: `tail_cancel_pessimism` (队尾撤单归因悲观系数, range `[0.0, 1.0]`):
    cancel_ahead_drain = floor(net_cancel_qty * (1.0 - tail_cancel_pessimism))
    queue_after_cancel = max(0, queue_ahead - cancel_ahead_drain)
    fillable_qty       = min(open_qty, max(0, traded_qty_at_price - queue_after_cancel))
- Admission defaults:
  - Daily strategy screening (`QueueModelConfig.daily_screening()`): `tail_cancel_pessimism = 0.7`
    (70% of net cancellations assumed behind us, only 30% attributed ahead).
  - Pre-live stress gate (`QueueModelConfig.pre_live_stress_gate()`): `tail_cancel_pessimism = 1.0`
    (100% of cancellations assumed behind us; queue must be cleared strictly by real trade volume
    or Price-Through Override).
- Price-Through Override (价格穿越兜底规则):
  Whenever `tick.last_px_tick` strictly trades through our passive limit price
  (`last_px_tick < order_px` for Buy, `last_px_tick > order_px` for Sell), 100% of remaining
  open quantity fills immediately at `order_px`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal
import heapq
import numpy as np

from src.core.fixed_point import FEE_PPM_SCALE
from src.core.models import (
    L2Snapshot,
    OrderCommand,
    OrderType,
    Side,
    TimeInForce,
    TradeExecution,
)
from src.ledger.clearing_house import ClearingExchangeEngine, OrderSubmitResult


@dataclass(slots=True, frozen=True)
class HistoricalTick:
    ts_ns: int
    symbol: str
    bid_px_tick: int
    bid_qty: int
    ask_px_tick: int
    ask_qty: int
    last_px_tick: int
    interval_volume: int


@dataclass(slots=True, frozen=True)
class QueueModelConfig:
    """Authoritative 口径 A Passive Queue Configuration (`tail_cancel_pessimism` in [0.0, 1.0])."""

    tail_cancel_pessimism_ppm: int  # Scaled by 1_000_000 (700_000 = 0.7 default, 1_000_000 = 1.0 stress gate)

    @property
    def cancel_ahead_ppm(self) -> int:
        """Effective `(1.0 - tail_cancel_pessimism)` in integer ppm."""
        return FEE_PPM_SCALE - self.tail_cancel_pessimism_ppm

    @classmethod
    def create(cls, tail_cancel_pessimism: str | float | Decimal = "0.7") -> QueueModelConfig:
        d = Decimal(str(tail_cancel_pessimism))
        if not (Decimal("0") <= d <= Decimal("1")):
            raise ValueError(
                f"tail_cancel_pessimism must be in [0.0, 1.0], got {tail_cancel_pessimism}"
            )
        return cls(tail_cancel_pessimism_ppm=int(d * FEE_PPM_SCALE))

    @classmethod
    def daily_screening(cls) -> QueueModelConfig:
        """Default daily screening preset: `tail_cancel_pessimism = 0.7` (30% front cancel drain)."""
        return cls.create("0.7")

    @classmethod
    def pre_live_stress_gate(cls) -> QueueModelConfig:
        """Mandatory pre-live stress preset: `tail_cancel_pessimism = 1.0` (0% front cancel drain)."""
        return cls.create("1.0")


@dataclass(slots=True)
class _VirtualPassiveOrder:
    order_id: int
    account_id: int
    symbol: str
    side: Side
    price_tick: int
    open_qty: int
    queue_ahead: int
    last_seen_mkt_depth: int


class PassiveQueueSimulator:
    """Evaluates resting strategy Limit orders against L1/L2 historical ticks under 口径 A."""

    def __init__(self, config: QueueModelConfig | None = None) -> None:
        self.config: QueueModelConfig = config or QueueModelConfig.daily_screening()
        self.resting_orders: dict[int, _VirtualPassiveOrder] = {}

    def register_resting(
        self,
        order_id: int,
        account_id: int,
        symbol: str,
        side: Side,
        price_tick: int,
        open_qty: int,
        current_tick: HistoricalTick,
    ) -> None:
        if side == Side.BUY:
            mkt_depth = current_tick.bid_qty if current_tick.bid_px_tick == price_tick else 0
        else:
            mkt_depth = current_tick.ask_qty if current_tick.ask_px_tick == price_tick else 0

        self.resting_orders[order_id] = _VirtualPassiveOrder(
            order_id=order_id,
            account_id=account_id,
            symbol=symbol,
            side=side,
            price_tick=price_tick,
            open_qty=open_qty,
            queue_ahead=mkt_depth,
            last_seen_mkt_depth=mkt_depth,
        )

    def cancel(self, order_id: int) -> _VirtualPassiveOrder | None:
        return self.resting_orders.pop(order_id, None)

    def on_market_tick(self, tick: HistoricalTick) -> list[tuple[_VirtualPassiveOrder, int]]:
        """Advance queue positions and return `(passive_order, fill_qty)` pairs."""
        fills: list[tuple[_VirtualPassiveOrder, int]] = []
        ahead_ppm = self.config.cancel_ahead_ppm

        for oid in list(self.resting_orders.keys()):
            po = self.resting_orders[oid]
            if po.symbol != tick.symbol:
                continue

            # 1. Price-Through Override (价格穿越兜底规则)
            price_through = (
                tick.last_px_tick > 0
                and (
                    (po.side == Side.BUY and tick.last_px_tick < po.price_tick)
                    or (po.side == Side.SELL and tick.last_px_tick > po.price_tick)
                )
            )
            if price_through:
                fill_qty = po.open_qty
                po.open_qty = 0
                po.queue_ahead = 0
                del self.resting_orders[oid]
                fills.append((po, fill_qty))
                continue

            # 2. Opposite quote crossed our passive price
            quote_crossed = (
                (po.side == Side.BUY and 0 < tick.ask_px_tick <= po.price_tick)
                or (po.side == Side.SELL and tick.bid_px_tick >= po.price_tick > 0)
            )
            if quote_crossed:
                fill_qty = po.open_qty
                po.open_qty = 0
                po.queue_ahead = 0
                del self.resting_orders[oid]
                fills.append((po, fill_qty))
                continue

            # 3. 口径 A Queue Drain: ΔQ_cancel_ahead = floor(V_net_cancel * (1 - tail_cancel_pessimism))
            is_at_top = (
                (po.side == Side.BUY and tick.bid_px_tick == po.price_tick)
                or (po.side == Side.SELL and tick.ask_px_tick == po.price_tick)
            )
            curr_depth = (
                tick.bid_qty
                if (po.side == Side.BUY and tick.bid_px_tick == po.price_tick)
                else (
                    tick.ask_qty
                    if (po.side == Side.SELL and tick.ask_px_tick == po.price_tick)
                    else 0
                )
            )
            traded_at_px = tick.interval_volume if tick.last_px_tick == po.price_tick else 0

            if is_at_top or po.last_seen_mkt_depth > 0:
                raw_depth_drop = max(0, po.last_seen_mkt_depth - curr_depth)
                net_cancel_qty = max(0, raw_depth_drop - traded_at_px)
                cancel_ahead_drain = (net_cancel_qty * ahead_ppm) // FEE_PPM_SCALE

                queue_after_cancel = max(0, po.queue_ahead - cancel_ahead_drain)
                if traded_at_px > queue_after_cancel:
                    fillable = traded_at_px - queue_after_cancel
                    fill_qty = min(po.open_qty, fillable)
                    po.queue_ahead = 0
                    po.open_qty -= fill_qty
                    if po.open_qty == 0:
                        del self.resting_orders[oid]
                    fills.append((po, fill_qty))
                else:
                    po.queue_ahead = queue_after_cancel - traded_at_px

            po.last_seen_mkt_depth = curr_depth

        return fills


class StrategyContext:
    """Isomorphic façade injected identically into strategies in Backtest and Live Sim."""

    def __init__(
        self,
        account_id: int,
        engine: ClearingExchangeEngine,
        gateway_latency_ns: int = 1_000_000,
    ) -> None:
        self.account_id: int = account_id
        self._engine = engine
        self._gateway_latency_ns: int = gateway_latency_ns
        self._current_ts_ns: int = 0
        self._next_oid: int = account_id * 10_000_000
        self._pending_in_flight: list[tuple[int, int, OrderCommand]] = []
        self._arrival_seq: int = 0

        self._hist_ts: dict[str, np.ndarray] = {}
        self._hist_last_px: dict[str, np.ndarray] = {}
        self._cursor: dict[str, int] = {}

    def _bind_private_series(
        self, symbol: str, ts_arr: np.ndarray, last_px_arr: np.ndarray
    ) -> None:
        self._hist_ts[symbol] = ts_arr
        self._hist_last_px[symbol] = last_px_arr
        self._cursor[symbol] = -1

    def _advance_clock(self, ts_ns: int, symbol: str | None = None, idx: int | None = None) -> None:
        if ts_ns < self._current_ts_ns:
            raise RuntimeError(f"Non-monotonic event timestamp: {ts_ns} < {self._current_ts_ns}")
        self._current_ts_ns = ts_ns
        if symbol is not None and idx is not None:
            self._cursor[symbol] = idx

    def now_ns(self) -> int:
        return self._current_ts_ns

    def cash_available_micro(self) -> int:
        return self._engine.cash_available.get(self.account_id, 0)

    def position_available(self, symbol: str) -> int:
        return self._engine.sec_available.get(symbol, {}).get(self.account_id, 0)

    def history_last_prices(self, symbol: str, lookback: int) -> np.ndarray:
        if lookback <= 0:
            raise ValueError("lookback must be positive")
        cur = self._cursor.get(symbol, -1)
        if cur < 0:
            out = np.empty(0, dtype=np.int64)
            out.flags.writeable = False
            return out
        start = max(0, cur - lookback + 1)
        isolated = self._hist_last_px[symbol][start : cur + 1].copy()
        isolated.flags.writeable = False
        return isolated

    def submit_limit_order(
        self,
        symbol: str,
        side: Side,
        price_tick: int,
        qty: int,
        tif: TimeInForce = TimeInForce.GTC,
    ) -> int:
        self._next_oid += 1
        oid = self._next_oid
        arrival_ts = self._current_ts_ns + self._gateway_latency_ns
        cmd = OrderCommand(
            order_id=oid,
            account_id=self.account_id,
            symbol=symbol,
            side=side,
            order_type=OrderType.LIMIT,
            tif=tif,
            price_tick=price_tick,
            qty=qty,
            ts_ns=arrival_ts,
        )
        self._arrival_seq += 1
        heapq.heappush(self._pending_in_flight, (arrival_ts, self._arrival_seq, cmd))
        return oid


class BaseStrategy(ABC):
    """Unified strategy contract: identical code runs in Historical Backtest and Live Sim."""

    def on_init(self, ctx: StrategyContext) -> None:
        pass

    @abstractmethod
    def on_tick(self, ctx: StrategyContext, tick: HistoricalTick, snap: L2Snapshot) -> None:
        pass

    def on_order_result(self, ctx: StrategyContext, result: OrderSubmitResult) -> None:
        pass

    def on_trade_fill(self, ctx: StrategyContext, fill: TradeExecution) -> None:
        pass


class BacktestRunner:
    """Monotonic event-driven replay loop using 口径 A default (`tail_cancel_pessimism = 0.7`)."""

    def __init__(
        self,
        engine: ClearingExchangeEngine,
        queue_config: QueueModelConfig | None = None,
        liquidity_account_id: int = 999_999,
    ) -> None:
        self.engine = engine
        self.queue_sim = PassiveQueueSimulator(
            queue_config or QueueModelConfig.daily_screening()
        )
        self.liquidity_account_id = liquidity_account_id
        self._mm_oid_seq = 900_000_000

    def _deliver_passive_fills(
        self,
        tick: HistoricalTick,
        idx: int,
        strategy: BaseStrategy,
        ctx: StrategyContext,
    ) -> None:
        triggered = self.queue_sim.on_market_tick(tick)
        for po, fill_qty in triggered:
            self._mm_oid_seq += 1
            opp_side = Side.SELL if po.side == Side.BUY else Side.BUY
            res = self.engine.submit_order(
                OrderCommand(
                    order_id=self._mm_oid_seq,
                    account_id=self.liquidity_account_id,
                    symbol=po.symbol,
                    side=opp_side,
                    order_type=OrderType.LIMIT,
                    tif=TimeInForce.IOC,
                    price_tick=po.price_tick,
                    qty=fill_qty,
                    ts_ns=tick.ts_ns,
                )
            )
            ctx._advance_clock(tick.ts_ns, tick.symbol, idx)
            for tr in res.trades:
                if ctx.account_id in (tr.maker_account_id, tr.taker_account_id):
                    strategy.on_trade_fill(ctx, tr)

    def run(
        self,
        symbol: str,
        ticks: list[HistoricalTick],
        strategy: BaseStrategy,
        ctx: StrategyContext,
    ) -> None:
        ts_arr = np.array([t.ts_ns for t in ticks], dtype=np.int64)
        px_arr = np.array([t.last_px_tick for t in ticks], dtype=np.int64)
        if np.any(np.diff(ts_arr) < 0):
            raise ValueError("Historical ticks must be sorted in non-decreasing timestamp order")

        ctx._bind_private_series(symbol, ts_arr, px_arr)
        active_mm_orders: list[int] = []
        last_tick = ticks[0] if ticks else None

        if ticks:
            ctx._advance_clock(ticks[0].ts_ns)
        strategy.on_init(ctx)

        for idx, tick in enumerate(ticks):
            while ctx._pending_in_flight and ctx._pending_in_flight[0][0] <= tick.ts_ns:
                arrival_ts, _, cmd = heapq.heappop(ctx._pending_in_flight)
                ctx._advance_clock(arrival_ts)
                res = self.engine.submit_order(cmd)
                strategy.on_order_result(ctx, res)
                for tr in res.trades:
                    if ctx.account_id in (tr.maker_account_id, tr.taker_account_id):
                        strategy.on_trade_fill(ctx, tr)
                esc = self.engine._escrows.get(cmd.order_id)
                if esc is not None and last_tick is not None:
                    self.queue_sim.register_resting(
                        order_id=cmd.order_id,
                        account_id=cmd.account_id,
                        symbol=symbol,
                        side=cmd.side,
                        price_tick=cmd.price_tick,
                        open_qty=esc.open_qty,
                        current_tick=last_tick,
                    )

            for old_oid in active_mm_orders:
                self.engine.cancel_order(symbol, old_oid, tick.ts_ns)
            active_mm_orders.clear()

            self._deliver_passive_fills(tick, idx, strategy, ctx)

            for side, px, q in (
                (Side.BUY, tick.bid_px_tick, tick.bid_qty),
                (Side.SELL, tick.ask_px_tick, tick.ask_qty),
            ):
                if q > 0:
                    if side == Side.BUY and self.engine.books[symbol].best_ask_tick() is not None:
                        if px >= self.engine.books[symbol].best_ask_tick():
                            continue
                    if side == Side.SELL and self.engine.books[symbol].best_bid_tick() is not None:
                        if px <= self.engine.books[symbol].best_bid_tick():
                            continue
                    self._mm_oid_seq += 1
                    mm_oid = self._mm_oid_seq
                    mm_res = self.engine.submit_order(
                        OrderCommand(
                            order_id=mm_oid,
                            account_id=self.liquidity_account_id,
                            symbol=symbol,
                            side=side,
                            order_type=OrderType.LIMIT,
                            tif=TimeInForce.GTC,
                            price_tick=px,
                            qty=q,
                            ts_ns=tick.ts_ns,
                        )
                    )
                    if mm_oid in self.engine._escrows:
                        active_mm_orders.append(mm_oid)

            last_tick = tick
            ctx._advance_clock(tick.ts_ns, symbol, idx)
            snap = self.engine.books[symbol].snapshot_l2(depth=5, ts_ns=tick.ts_ns)
            strategy.on_tick(ctx, tick, snap)
