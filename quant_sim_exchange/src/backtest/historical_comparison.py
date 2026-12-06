"""Compare a single strategy on independent windows of cached public OHLCV."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime
import os

import numpy as np

from src.analytics.attribution import compute_attribution_from_equity
from src.bots.historical_replay import HistoricalReplayArena, StrategyFill, local_strategy_factory
from src.bots.simulation_agents import BotSettings, SHOCK_ORDERS
from src.core.fixed_point import CASH_PER_PRICE_TICK, CASH_SCALE, cash_from_str
from src.core.models import Side
from src.market_data.history import CHINA_TIME, PERIOD_CODES, SOURCE, HistoricalBar, HistoryStore, validate_selection
from src.strategies.builtin_strategies import DualMATrendStrategy, IsomorphicStrategy

INITIAL_CASH_MICRO = cash_from_str("1000000")
DUAL_MA_PARAMS = {"fast_window": 6, "slow_window": 20, "order_qty": 200, "threshold_ticks": 100}
STRATEGY_LABEL = "双均线（快 6 / 慢 20）"


class MultiSymbolDualMA(IsomorphicStrategy):
    def __init__(self, symbols: list[str]) -> None:
        self.strategies = {symbol: DualMATrendStrategy(symbol, **DUAL_MA_PARAMS) for symbol in symbols}

    def on_tick(self, ctx, tick) -> None:
        self.strategies[tick.symbol].on_tick(ctx, tick)


def available_strategies() -> list[dict]:
    strategies = [{"id": "dual_ma", "label": STRATEGY_LABEL}]
    if path := os.environ.get("SIMEX_REPLAY_STRATEGY"):
        strategies.append({"id": "local", "label": f"本地 Python · {path.rsplit(':', 1)[-1]}"})
    return strategies


class ExecutionFriction:
    def __init__(self) -> None:
        self.reference: dict[int, int] = {}
        self.fills = 0
        self.reference_notional_micro = 0
        self.turnover_micro = 0
        self.commission_micro = 0
        self.slippage_micro = 0

    def record_order(self, order_id: int, reference: int) -> None:
        self.reference[order_id] = reference

    def record_fill(self, fill: StrategyFill) -> None:
        reference = self.reference[fill.order_id]
        micro_per_tick = fill.qty * CASH_PER_PRICE_TICK
        side = 1 if fill.side == Side.BUY else -1
        self.fills += 1
        self.reference_notional_micro += reference * micro_per_tick
        self.turnover_micro += fill.price_tick * micro_per_tick
        self.commission_micro += fill.fee_micro
        self.slippage_micro += side * (fill.price_tick - reference) * micro_per_tick


def _equity_micro(arena: HistoricalReplayArena) -> int:
    ex = arena.exchange
    account = arena.adapter.account_id
    equity = ex.get_cash_available(account) + ex.get_cash_frozen(account)
    for sid, symbol in enumerate(ex.id_to_sym):
        shares = ex.get_sec_available(account, sid) + ex.get_sec_frozen(account, sid)
        equity += shares * arena.mark_price_tick(symbol) * CASH_PER_PRICE_TICK
    return equity


def _run_period(
    names: dict[str, str], bars: list[HistoricalBar], period: str, start: date, end: date,
    create_strategy: Callable[[], IsomorphicStrategy], *,
    bot_settings: BotSettings = BotSettings(), shock_every: int = 0,
) -> dict:
    strategy = create_strategy()
    friction = ExecutionFriction()
    arena = HistoricalReplayArena(
        names, bars, period, strategy, strategy_cash_micro=INITIAL_CASH_MICRO, strategy_initial_shares=0,
        on_strategy_order=friction.record_order, on_strategy_fill=friction.record_fill,
        bot_settings=bot_settings, shock_every=shock_every,
    )
    first_ts = arena.ts_ns // 1_000_000_000
    equities = [INITIAL_CASH_MICRO]
    while True:
        arena.settle_strategy_events()
        if arena.error:
            raise ValueError(arena.error)
        equities.append(_equity_micro(arena))
        if arena.finished:
            break
        arena.advance()

    reconciliation = arena.reconcile()
    if not reconciliation.passed:
        raise ValueError("模拟账本核验失败")
    stats = compute_attribution_from_equity(
        strategy_name=type(strategy).__name__, params={},
        equity_micro_arr=np.array(equities, dtype=np.int64), trade_pnls_micro=np.empty(0, dtype=np.int64),
        total_trades=friction.fills, turnover_micro=friction.turnover_micro,
        commission_micro=friction.commission_micro, slippage_micro=friction.slippage_micro,
        periods_per_year=252 * (1 if period == "1d" else 240 / PERIOD_CODES[period]),
    )
    used_by_symbol = dict.fromkeys(names, 0)
    for bar in bars:
        if bar.ts >= first_ts:
            used_by_symbol[bar.symbol] += 1
    result = {
        "requested_start": start.isoformat(),
        "requested_end": end.isoformat(),
        "actual_start": datetime.fromtimestamp(first_ts, CHINA_TIME).isoformat(),
        "actual_end": datetime.fromtimestamp(arena.ts_ns // 1_000_000_000, CHINA_TIME).isoformat(),
        "bars_by_symbol": used_by_symbol,
        "steps": len(equities) - 1,
        "final_equity_cny": round(stats.final_equity_cny, 2),
        "net_pnl_cny": round(stats.net_pnl_cny, 2),
        "total_return_pct": round(stats.total_return_pct, 6),
        "max_drawdown_pct": round(stats.max_drawdown_pct, 6),
        "fills": friction.fills,
        "commission_cny": round(stats.commission_cost_cny, 4),
        "slippage_cny": round(stats.slippage_cost_cny, 4) if friction.fills else None,
        "slippage_bps": round(10_000 * friction.slippage_micro / friction.reference_notional_micro, 6)
        if friction.reference_notional_micro else None,
        "return_curve_pct": [round(100 * (value / stats.initial_equity_cny - 1), 7) for value in stats.equity_curve],
        "drawdown_curve_pct": [round(value, 7) for value in stats.drawdown_curve_pct],
        "cash_drift_micro": reconciliation.cash_net_drift_micro,
    }
    if shock_every:
        result["shock_qty"] = bot_settings.shock_qty
        result["shock_sweeps"] = arena.scheduled_sweeps
        result["shock_filled_qty"] = arena.scheduled_shock_fills
    return result


def _strategy_config(strategy_id: str, symbols: list[str]) -> tuple[str, Callable[[], IsomorphicStrategy]]:
    if strategy_id == "local":
        path = os.environ.get("SIMEX_REPLAY_STRATEGY", "")
        return path, local_strategy_factory(path, os.environ.get("SIMEX_REPLAY_STRATEGY_PARAMS", "{}"))
    return STRATEGY_LABEL, lambda: MultiSymbolDualMA(symbols)


def _comparison_report(
    symbols: list[str], period: str, strategy_id: str, strategy_label: str, results: list[dict],
) -> dict:
    return {
        "source": SOURCE,
        "symbols": symbols,
        "period": period,
        "strategy_id": strategy_id,
        "strategy": strategy_label,
        "initial_cash_cny": INITIAL_CASH_MICRO / CASH_SCALE,
        "windows": results,
    }


def compare_history(
    store: HistoryStore, symbols: list[str], period: str, strategy_id: str, windows: list[tuple[date, date]],
) -> dict:
    if len(set(windows)) != len(windows):
        raise ValueError("请选择不同的日期区间")
    validated_symbols = validate_selection(symbols, period, *windows[0])
    strategy_label, create_strategy = _strategy_config(strategy_id, validated_symbols)

    results = []
    for index, (start, end) in enumerate(windows, start=1):
        try:
            names, bars = store.load(validated_symbols, period, start, end)
            results.append(_run_period(names, bars, period, start, end, create_strategy))
        except ValueError as error:
            raise ValueError(f"区间 {index}（{start} 至 {end}）：{error}") from error
    return _comparison_report(validated_symbols, period, strategy_id, strategy_label, results)


def compare_shock_history(
    store: HistoryStore, symbols: list[str], period: str, strategy_id: str, start: date, end: date, *,
    quote_levels: int, quote_qty: int, shock_every: int, strengths: list[int],
) -> dict:
    if len(set(strengths)) != len(strengths):
        raise ValueError("请选择不同的扫盘强度")
    validated_symbols = validate_selection(symbols, period, start, end)
    strategy_label, create_strategy = _strategy_config(strategy_id, validated_symbols)
    names, bars = store.load(validated_symbols, period, start, end)
    results = []
    for strength in strengths:
        settings = BotSettings(quote_levels, quote_qty, strength, fixed_quote_qty=True)
        try:
            result = _run_period(
                names, bars, period, start, end, create_strategy, bot_settings=settings, shock_every=shock_every,
            )
        except ValueError as error:
            raise ValueError(f"冲击强度 {strength} 股/笔：{error}") from error
        if strength and not result["shock_sweeps"]:
            raise ValueError("所选区间不足以触发扫盘，请缩短冲击间隔或扩大日期范围")
        results.append(result)
    return {
        **_comparison_report(validated_symbols, period, strategy_id, strategy_label, results),
        "shock_experiment": {
            "quote_levels": quote_levels, "quote_qty": quote_qty,
            "shock_every": shock_every, "orders_per_sweep": SHOCK_ORDERS,
        },
    }
