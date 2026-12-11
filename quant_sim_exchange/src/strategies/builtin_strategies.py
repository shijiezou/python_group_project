"""Isomorphic Strategy Interface & Built-in Quantitative Strategies (Module 5).

Guarantee:
Every strategy inheriting from `IsomorphicStrategy` interacts EXCLUSIVELY with
`IsomorphicContext` and `TickView`. The exact same unmodified Python class executes in:
1. `FullEventBacktestEngine` (Historical replay with anti-lookahead sandbox, 口径A queue & slippage)
2. `LiveExchangeStrategyAdapter` (Real-time execution against Cython `FastClearingExchange`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol
import numpy as np

from src.core.models import OrderType, Side, TimeInForce


@dataclass(slots=True, frozen=True)
class TickView:
    ts_ns: int
    symbol: str
    bid_px_tick: int
    bid_qty: int
    ask_px_tick: int
    ask_qty: int
    last_px_tick: int
    interval_volume: int


class IsomorphicContext(Protocol):
    """Identical execution & sandboxed market-data API across Backtest and Live Sim."""

    @property
    def account_id(self) -> int: ...

    def now_ns(self) -> int: ...

    def cash_available_micro(self) -> int: ...

    def position_available(self, symbol: str) -> int: ...

    def history_last_prices(
        self, symbol: str, lookback: int, adjusted: bool = True
    ) -> np.ndarray: ...

    def submit_order(
        self,
        symbol: str,
        side: Side,
        order_type: OrderType,
        price_tick: int,
        qty: int,
        tif: TimeInForce = TimeInForce.GTC,
    ) -> int: ...

    def cancel_order(self, symbol: str, order_id: int) -> bool: ...


class IsomorphicStrategy(ABC):
    """Zero-modification base class shared between Live Simulation and Historical Backtest."""

    name: str = "BaseIsomorphicStrategy"

    def on_init(self, ctx: IsomorphicContext) -> None:
        pass

    @abstractmethod
    def on_tick(self, ctx: IsomorphicContext, tick: TickView) -> None:
        pass

    def on_fill(
        self,
        ctx: IsomorphicContext,
        symbol: str,
        side: Side,
        price_tick: int,
        qty: int,
        fee_micro: int,
        ts_ns: int,
    ) -> None:
        pass


class DualMATrendStrategy(IsomorphicStrategy):
    """Momentum crossover strategy using sandboxed historical price window."""

    def __init__(
        self,
        symbol: str,
        fast_window: int = 15,
        slow_window: int = 60,
        order_qty: int = 200,
        threshold_ticks: int = 10,
    ) -> None:
        if fast_window <= 0 or slow_window <= fast_window:
            raise ValueError("Require 0 < fast_window < slow_window")
        self.symbol = symbol
        self.fast_window = fast_window
        self.slow_window = slow_window
        self.order_qty = order_qty
        self.threshold_ticks = threshold_ticks
        self.name = f"DualMA({fast_window},{slow_window})"

    def on_tick(self, ctx: IsomorphicContext, tick: TickView) -> None:
        if tick.symbol != self.symbol:
            return
        prices = ctx.history_last_prices(self.symbol, self.slow_window)
        if prices.size < self.slow_window:
            return

        # Integer-scaled moving average comparison (no float drift needed for signal!)
        fast_sum = int(np.sum(prices[-self.fast_window :]))
        slow_sum = int(np.sum(prices))
        # Compare fast_ma - slow_ma > threshold_ticks:
        # fast_sum / fast_w - slow_sum / slow_w > threshold <=> fast_sum * slow_w - slow_sum * fast_w > threshold * fast_w * slow_w
        lhs = fast_sum * self.slow_window - slow_sum * self.fast_window
        rhs = self.threshold_ticks * self.fast_window * self.slow_window
        pos = ctx.position_available(self.symbol)

        if lhs > rhs and pos < self.order_qty * 3:
            ctx.submit_order(
                self.symbol,
                Side.BUY,
                OrderType.LIMIT,
                tick.ask_px_tick,
                self.order_qty,
                TimeInForce.IOC,
            )
        elif lhs < -rhs and pos >= self.order_qty:
            ctx.submit_order(
                self.symbol,
                Side.SELL,
                OrderType.LIMIT,
                tick.bid_px_tick,
                self.order_qty,
                TimeInForce.IOC,
            )


class PassiveSpreadMakerStrategy(IsomorphicStrategy):
    """Passive Maker strategy quoting at bid_1 / ask_1 to test 口径A queue & Price-Through rules."""

    def __init__(
        self,
        symbol: str,
        quote_qty: int = 100,
        max_inventory: int = 600,
        requote_interval_ticks: int = 8,
    ) -> None:
        self.symbol = symbol
        self.quote_qty = quote_qty
        self.max_inventory = max_inventory
        self.requote_interval_ticks = requote_interval_ticks
        self._tick_counter = 0
        self._active_oids: list[int] = []
        self.name = f"PassiveMaker(q={quote_qty})"

    def on_tick(self, ctx: IsomorphicContext, tick: TickView) -> None:
        if tick.symbol != self.symbol:
            return
        self._tick_counter += 1
        if self._tick_counter % self.requote_interval_ticks != 0:
            return

        for oid in self._active_oids:
            ctx.cancel_order(self.symbol, oid)
        self._active_oids.clear()

        pos = ctx.position_available(self.symbol)
        if pos < self.max_inventory and tick.bid_px_tick > 0:
            oid_b = ctx.submit_order(
                self.symbol,
                Side.BUY,
                OrderType.LIMIT,
                tick.bid_px_tick,
                self.quote_qty,
                TimeInForce.GTC,
            )
            if oid_b > 0:
                self._active_oids.append(oid_b)

        if pos >= self.quote_qty and tick.ask_px_tick > 0:
            oid_s = ctx.submit_order(
                self.symbol,
                Side.SELL,
                OrderType.LIMIT,
                tick.ask_px_tick,
                self.quote_qty,
                TimeInForce.GTC,
            )
            if oid_s > 0:
                self._active_oids.append(oid_s)


class LiveExchangeStrategyAdapter(IsomorphicContext):
    """Adapts Cython `FastClearingExchange` so ANY `IsomorphicStrategy` runs live unmodified."""

    def __init__(
        self,
        account_id: int,
        exchange: Any,
        history_capacity: int = 4096,
        oid_base: int = 700_000_000,
        on_order_accepted: Callable[[int, str], None] | None = None,
    ) -> None:
        self._account_id = account_id
        self._exchange = exchange
        self._now_ns: int = 0
        self._oid_seq: int = oid_base + account_id * 100_000
        self._on_order_accepted = on_order_accepted
        self.journal = None
        self._history: dict[str, deque[int]] = {
            s: deque(maxlen=history_capacity) for s in exchange.id_to_sym
        }
        self._adj_history: dict[str, deque[int]] = {
            s: deque(maxlen=history_capacity) for s in exchange.id_to_sym
        }

    @property
    def account_id(self) -> int:
        return self._account_id

    def now_ns(self) -> int:
        return self._now_ns

    def cash_available_micro(self) -> int:
        return int(self._exchange.get_cash_available(self._account_id))

    def position_available(self, symbol: str) -> int:
        sid = self._exchange.sym_to_id[symbol]
        return int(self._exchange.get_sec_available(self._account_id, sid))

    def history_last_prices(
        self, symbol: str, lookback: int, adjusted: bool = True
    ) -> np.ndarray:
        source = self._adj_history if adjusted else self._history
        buf = source.get(symbol)
        if not buf:
            arr = np.empty(0, dtype=np.int64)
            arr.flags.writeable = False
            return arr
        items = list(buf)[-lookback:]
        arr = np.array(items, dtype=np.int64)
        arr.flags.writeable = False
        return arr

    def submit_order(
        self,
        symbol: str,
        side: Side,
        order_type: OrderType,
        price_tick: int,
        qty: int,
        tif: TimeInForce = TimeInForce.GTC,
    ) -> int:
        self._oid_seq += 1
        oid = self._oid_seq
        sid = self._exchange.sym_to_id[symbol]
        rc = self._exchange.submit_order(
            oid,
            self._account_id,
            sid,
            int(side),
            int(order_type),
            int(tif),
            price_tick,
            qty,
            1,
            self._now_ns,
        )
        if self.journal is not None:
            self.journal.record_order({
                "order_id": oid, "account_id": self._account_id, "symbol": symbol,
                "side": side.name, "order_type": order_type.name, "tif": tif.name,
                "price_tick": price_tick, "qty": qty, "source_type": "STRATEGY",
                "source_label": "内置同构双均线策略", "strategy_id": "system_dual_ma",
            }, rc, self._now_ns)
        if rc not in (1, 2, 3, 4):
            return -rc
        if self._on_order_accepted is not None:
            self._on_order_accepted(oid, symbol)
        return oid

    def cancel_order(self, symbol: str, order_id: int) -> bool:
        return bool(self._exchange.cancel_order(order_id, self._now_ns))

    def set_clock(self, ts_ns: int) -> None:
        self._now_ns = max(self._now_ns, ts_ns)

    def step_from_live_snapshot(
        self, strategy: IsomorphicStrategy, symbol: str, ts_ns: int,
        *, reference_px_tick: int | None = None, interval_volume: int = 0,
        adj_factor_ppm: int = 1_000_000,
    ) -> None:
        self.set_clock(ts_ns)
        sid = self._exchange.sym_to_id[symbol]
        snap = self._exchange.snapshot_l2(sid, 2)
        lpx = int(snap["last_price_tick"]) if reference_px_tick is None else reference_px_tick
        adj_px = (lpx * adj_factor_ppm + 500_000) // 1_000_000
        self._history.setdefault(symbol, deque(maxlen=4096)).append(lpx)
        self._adj_history.setdefault(symbol, deque(maxlen=4096)).append(adj_px)
        bid_px, bid_q = (snap["bids"][0][0], snap["bids"][0][1]) if snap["bids"] else (lpx - 10, 0)
        ask_px, ask_q = (snap["asks"][0][0], snap["asks"][0][1]) if snap["asks"] else (lpx + 10, 0)
        tv = TickView(
            ts_ns=self._now_ns,
            symbol=symbol,
            bid_px_tick=int(bid_px),
            bid_qty=int(bid_q),
            ask_px_tick=int(ask_px),
            ask_qty=int(ask_q),
            last_px_tick=lpx,
            interval_volume=interval_volume,
        )
        strategy.on_tick(self, tv)
