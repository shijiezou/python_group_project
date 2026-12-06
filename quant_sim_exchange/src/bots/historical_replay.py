"""Replay completed historical bars against an independent simulated limit order book."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
from itertools import groupby
import json
import os
import random
from typing import Any

from src.bots.simulation_agents import BotSettings, InventorySkewMarketMakerBot, LiquidityShockAgent, SymbolSpec
from src.core.fixed_point import PRICE_SCALE, calc_fee_micro, calc_notional_micro, cash_from_str
from src.core.models import Side
from src.ledger.reconcile_audit import run_independent_reconciliation
from src.market_data.history import HistoricalBar
from src.market_data.hub import CHINA_UTC_OFFSET, KLINE_SECONDS, MarketDataHub
from src.matching._fast_core import FastClearingExchange
from src.strategies.builtin_strategies import IsomorphicStrategy, LiveExchangeStrategyAdapter
from src.strategies.live_manager import LiveStrategyManager


def local_strategy_factory(path: str, params_json: str) -> Callable[[], IsomorphicStrategy]:
    if not path:
        raise ValueError("启动终端时请设置 SIMEX_REPLAY_STRATEGY")
    module, separator, name = path.partition(":")
    if not separator or not module or not name:
        raise ValueError("SIMEX_REPLAY_STRATEGY 格式应为 module:Class")
    try:
        cls = getattr(import_module(module), name)
        parameters = json.loads(params_json)
        if not isinstance(cls, type) or not issubclass(cls, IsomorphicStrategy) or not isinstance(parameters, dict):
            raise TypeError("策略须继承 IsomorphicStrategy，参数须为 JSON 对象")
    except Exception as error:
        raise ValueError(f"无法加载本地策略 {path}：{error}") from error

    def create() -> IsomorphicStrategy:
        try:
            return cls(**deepcopy(parameters))
        except Exception as error:
            raise ValueError(f"无法创建本地策略 {path}：{error}") from error

    return create


def load_local_strategy() -> IsomorphicStrategy | None:
    path = os.environ.get("SIMEX_REPLAY_STRATEGY", "")
    return local_strategy_factory(path, os.environ.get("SIMEX_REPLAY_STRATEGY_PARAMS", "{}"))() if path else None


@dataclass(frozen=True, slots=True)
class StrategyFill:
    order_id: int
    side: Side
    price_tick: int
    qty: int
    fee_micro: int


class ReplayHub(MarketDataHub):
    def __init__(self, arena: HistoricalReplayArena) -> None:
        self.arena = arena
        super().__init__(arena.exchange)

    def get_klines(self, symbol: str, interval: str = "1s", limit: int = 200) -> list[dict]:
        if limit <= 0:
            return []
        interval = self.kline_interval(interval)
        if interval != self.arena.period:
            return self.long_klines[symbol][interval].export_bars(limit)
        return [bar.to_dict() for bar in list(self.arena.visible[symbol])[-limit:]]

    def kline_interval(self, interval: str) -> str:
        requested = super().kline_interval(interval)
        base = super().kline_interval(self.arena.period)
        if KLINE_SECONDS[requested] > KLINE_SECONDS[base]:
            return requested
        return self.arena.period

    def update_long_klines(self, symbol: str, ts_ns: int, price_tick: int, qty: int, notional_micro: int) -> None:
        # Quotes and fills in the simulated book only affect the simulated tape.
        pass

    def on_historical_bar(self, bar: HistoricalBar) -> None:
        base = KLINE_SECONDS[super().kline_interval(self.arena.period)]
        local_sec = (bar.ts + CHINA_UTC_OFFSET) % KLINE_SECONDS["1d"]
        for interval, series in self.long_klines[bar.symbol].items():
            if series.interval_sec <= base:
                continue
            if interval == "1d":
                end = bar.ts - local_sec + 15 * 3600
            else:
                # Source timestamps mark the end of each bar. Morning hourly bars
                # end at 10:30 and 11:30; afternoon bars at 14:00 and 15:00.
                offset = 1800 if interval == "1h" and local_sec <= 11 * 3600 + 1800 else 0
                end = (bar.ts - offset - 1) // series.interval_sec * series.interval_sec + series.interval_sec + offset
            series.merge_bar(end, bar.open, bar.high, bar.low, bar.close, bar.volume)

    def build_l2_snapshot(self, symbol: str, depth: int | None = None) -> dict:
        snapshot = super().build_l2_snapshot(symbol, depth)
        bar = self.arena.visible[symbol][-1]
        snapshot.update(
            historical_bar=bar.to_dict(),
            sim_last_price=snapshot["last_price"] if snapshot["cum_volume"] else None,
            replay_tradable=symbol in self.arena.tradable,
            replay_state=self.arena.status(),
        )
        return snapshot

    def on_trade(self, frame: dict[str, Any]) -> None:
        self.arena.notify_strategy_fill(frame)


class HistoricalReplayArena:
    """The public tape supplies reference marks. All order flow and fills are local."""

    def __init__(
        self, names: dict[str, str], bars: list[HistoricalBar], period: str,
        strategy: IsomorphicStrategy | None = None, *, seed: int = 20261206,
        strategy_cash_micro: int = cash_from_str("5000000"), strategy_initial_shares: int = 20_000,
        on_strategy_order: Callable[[int, int], None] | None = None,
        on_strategy_fill: Callable[[StrategyFill], None] | None = None,
        bot_settings: BotSettings = BotSettings(),
        shock_every: int = 0,
    ) -> None:
        groups = [list(group) for _, group in groupby(bars, key=lambda bar: bar.ts)]
        start = next((i for i, group in enumerate(groups) if {bar.symbol for bar in group} == set(names)), None)
        if start is None:
            raise ValueError("所选标的在此区间没有共同的 K 线时间点")
        self._groups = groups[start:]
        self._index = 0
        self.period = period
        self.rng = random.Random(seed)
        self.bot_settings = bot_settings
        self.shock_every = shock_every
        self.scheduled_sweeps = 0
        self.scheduled_shock_fills = 0
        self._oid = 1_000
        self.ts_ns = self._groups[0][0].ts * 1_000_000_000
        self.error: str | None = None
        self.visible: dict[str, deque[HistoricalBar]] = {symbol: deque(maxlen=600) for symbol in names}
        self.tradable: set[str] = set()
        self.exchange = FastClearingExchange(
            maker_fee_ppm=100, taker_fee_ppm=250, max_accounts=128, max_symbols=len(names),
            enable_event_ring=True, event_ring_cap=65_536,
        )
        reference = {bar.symbol: bar.close for bar in self._groups[0]}
        self.specs: dict[str, SymbolSpec] = {}
        self.makers: dict[str, InventorySkewMarketMakerBot] = {}
        for account, (symbol, name) in enumerate(names.items(), start=10):
            price = reference[symbol]
            step = PRICE_SCALE // 100
            # Size the dense price table from the first visible mark only.
            upper = max(20 * PRICE_SCALE, (price * 3 // step + 1) * step)
            spec = SymbolSpec(symbol, name, price, step, upper, step)
            self.specs[symbol] = spec
            sid = self.exchange.register_symbol(symbol, spec.lower_px_tick, spec.upper_px_tick, tick_step=step)
            self.exchange.deposit_cash(account, cash_from_str("100000000"))
            self.exchange.deposit_security(account, sid, 200_000)
            self.exchange.deposit_security(1, sid, 50_000)
            if strategy_initial_shares:
                self.exchange.deposit_security(2, sid, strategy_initial_shares)
            self.exchange.deposit_security(90, sid, 500_000)
            self.makers[symbol] = InventorySkewMarketMakerBot(account, sid, spec, target_inventory=200_000)
            self.makers[symbol].configure(bot_settings)
        self.exchange.deposit_cash(1, cash_from_str("10000000"))
        self.exchange.deposit_cash(2, strategy_cash_micro)
        self.exchange.deposit_cash(90, cash_from_str("200000000"))
        self.shock_bot = LiquidityShockAgent(90)
        self.hub = ReplayHub(self)
        self.live_manager = LiveStrategyManager()
        for symbol, spec in self.specs.items():
            self.live_manager.seed_account_position_cost(1, symbol, 50_000, spec.ref_px_tick)
            if strategy_initial_shares:
                self.live_manager.seed_account_position_cost(2, symbol, strategy_initial_shares, spec.ref_px_tick)
        self.strategy = strategy
        self._on_strategy_order = on_strategy_order
        self._on_strategy_fill = on_strategy_fill
        self.adapter = LiveExchangeStrategyAdapter(
            account_id=2, exchange=self.exchange,
            on_order_accepted=self.notify_strategy_order if on_strategy_order else None,
        )
        if strategy is not None:
            self.adapter.set_clock(self.ts_ns)
            try:
                strategy.on_init(self.adapter)
            except Exception as error:
                raise ValueError(f"本地策略初始化失败：{error}") from error
        self.advance()

    @property
    def finished(self) -> bool:
        return self.error is not None or self._index == len(self._groups)

    def status(self) -> dict:
        return {
            "period": self.period, "time": self.ts_ns // 1_000_000_000,
            "position": self._index, "total": len(self._groups),
            "finished": self.finished, "error": self.error,
            "strategy": type(self.strategy).__name__ if self.strategy else None,
        }

    def next_order_id(self) -> int:
        self._oid += 1
        return self._oid

    def mark_price_tick(self, symbol: str) -> int:
        return self.visible[symbol][-1].close

    def configure_bots(self, settings: BotSettings) -> None:
        previous = self.bot_settings
        self.bot_settings = settings
        if previous.quote_profile == settings.quote_profile:
            return
        for maker in self.makers.values():
            maker.configure(settings)
            maker.cancel_quotes(self.exchange, self.ts_ns)
        for symbol in self.makers:
            if symbol in self.tradable:
                self._quote_at_mark(symbol)
        self.hub.ingest_from_exchange(emit_snapshots=False)
        if self.live_manager.strategies:
            self.live_manager.step_all(self, self.ts_ns)
        else:
            self.live_manager.ingest_hub_trades(self)
        self.hub.publish_snapshots(self.specs)

    def _quote_at_mark(self, symbol: str) -> None:
        self.makers[symbol].step(
            self.exchange, self.next_order_id, self.rng, self.ts_ns,
            reference_px_tick=self.mark_price_tick(symbol), allow_cross=True,
        )

    def notify_strategy_order(self, order_id: int, symbol: str) -> None:
        if self._on_strategy_order is not None:
            bars = self.visible[symbol]
            reference = bars[-1].close if bars else self.specs[symbol].ref_px_tick
            self._on_strategy_order(order_id, reference)

    def advance(self) -> None:
        if self.finished:
            return
        updated = self._groups[self._index]
        for bar in updated:
            spec = self.specs[bar.symbol]
            if not spec.lower_px_tick <= bar.close <= spec.upper_px_tick:
                self.error = f"{bar.symbol} 超出回放撮合价域，请从更靠近该时间的区间重新开始"
                return
        self.ts_ns = updated[0].ts * 1_000_000_000
        self.tradable = {bar.symbol for bar in updated}
        self._index += 1
        self.adapter.set_clock(self.ts_ns)
        for maker in self.makers.values():
            maker.cancel_quotes(self.exchange, self.ts_ns)
        for bar in updated:
            self.visible[bar.symbol].append(bar)
            self.hub.on_historical_bar(bar)
            self._quote_at_mark(bar.symbol)
        if self.shock_every and self.bot_settings.shock_qty and self._index % self.shock_every == 0:
            side = Side.BUY if (self._index // self.shock_every) % 2 else Side.SELL
            for bar in updated:
                _, filled = self.shock_bot.sweep(
                    self.exchange, self.exchange.sym_to_id[bar.symbol], side,
                    self.next_order_id, self.bot_settings.shock_qty, self.ts_ns,
                )
                self.scheduled_sweeps += 1
                self.scheduled_shock_fills += filled
        self.hub.ingest_from_exchange(emit_snapshots=False)
        if self.strategy is not None:
            for bar in updated:
                if self.error is not None:
                    break
                try:
                    self.adapter.step_from_live_snapshot(
                        self.strategy, bar.symbol, self.ts_ns,
                        reference_px_tick=bar.close, interval_volume=bar.volume,
                    )
                except Exception as error:
                    self.error = f"本地策略 on_tick 失败：{error}"
            self.hub.ingest_from_exchange(emit_snapshots=False)
        if self.live_manager.strategies:
            self.live_manager.step_all(self, self.ts_ns)
        else:
            self.live_manager.ingest_hub_trades(self)
        self.hub.publish_snapshots(self.specs)

    def notify_strategy_fill(self, frame: dict[str, Any]) -> None:
        if self.strategy is None or self.error is not None:
            return
        account = self.adapter.account_id
        if account not in (frame["taker_account_id"], frame["maker_account_id"]):
            return
        taker = frame["taker_account_id"] == account
        side = Side.BUY if frame["taker_side"] == "BUY" else Side.SELL
        if not taker:
            side = Side.SELL if side == Side.BUY else Side.BUY
        price, qty = frame["price_tick"], frame["qty"]
        ppm = self.exchange.taker_fee_ppm if taker else self.exchange.maker_fee_ppm
        fee = calc_fee_micro(calc_notional_micro(price, qty), ppm)
        if self._on_strategy_fill is not None:
            order_id = frame["taker_order_id"] if taker else frame["maker_order_id"]
            self._on_strategy_fill(StrategyFill(order_id, side, price, qty, fee))
        try:
            self.strategy.on_fill(self.adapter, frame["symbol"], side, price, qty, fee, frame["ts_ns"])
        except Exception as error:
            self.error = f"本地策略 on_fill 失败：{error}"

    def settle_strategy_events(self) -> None:
        # Follow-up orders sent inside on_fill enter the engine ring for the next drain.
        for _ in range(32):
            if self.error is not None or not self.hub.ingest_from_exchange(emit_snapshots=False):
                return
        raise ValueError("单个行情时点的策略成交回调链过长")

    def inject_manual_shock(self, symbol: str, side_str: str) -> dict:
        count, filled_qty = self.shock_bot.sweep(
            self.exchange, self.exchange.sym_to_id[symbol], Side[side_str], self.next_order_id,
            self.bot_settings.shock_qty, self.ts_ns,
        )
        self.hub.ingest_from_exchange()
        return {
            "symbol": symbol, "side": side_str, "burst_orders_executed": count,
            "filled_qty": filled_qty,
            "post_shock_snapshot": self.hub.build_l2_snapshot(symbol),
            "reconciliation": self.reconcile().to_dict(),
        }

    def reconcile(self):
        return run_independent_reconciliation(self.exchange)
