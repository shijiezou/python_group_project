"""Pytest wrapper for core fixed-point, A-Share 5-Level IOC, FOK+STP, 口径A & Anti-Lookahead rules."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest.engine import FullEventBacktestEngine
from src.strategies.builtin_strategies import IsomorphicContext, IsomorphicStrategy, TickView
from tests.verify_preliminary_design import (
    test_ashare_5level_ioc_and_fok_stp_rollback as _run_ashare_fok,
    test_backtest_sandbox_end_to_end as _run_sandbox_e2e,
    test_fixed_point_and_pure_proportional_fee as _run_fp,
    test_passive_queue_and_price_through_override as _run_queue,
)


def test_rule_fixed_point_subadditivity_and_no_min_fee() -> None:
    _run_fp()


def test_rule_ashare_5lvl_ioc_and_fok_stp_rollback() -> None:
    _run_ashare_fok()


def test_rule_passive_queue_pessimism_and_price_through() -> None:
    _run_queue()


def test_rule_sandbox_end_to_end_maker_clearing() -> None:
    _run_sandbox_e2e()


class _MaliciousFuturePeekStrategy(IsomorphicStrategy):
    """Attempts every known Python/NumPy look-ahead escape vector on every tick."""

    def __init__(self, full_future_prices: np.ndarray) -> None:
        self._truth = full_future_prices
        self.checked_ticks = 0

    def on_tick(self, ctx: IsomorphicContext, tick: TickView) -> None:
        i = self.checked_ticks
        hist = ctx.history_last_prices(tick.symbol, lookback=500)

        # 1. Must never contain more elements than `i + 1` (0..i inclusive)
        assert hist.size == i + 1, f"Future leak: got {hist.size} elements at tick {i}!"
        assert int(hist[-1]) == int(self._truth[i])

        # 2. `.base` must be None so `hist.base` cannot reach `_priv_px`
        assert hist.base is None, "Future leak via NumPy .base pointer!"

        # 3. Buffer must be strictly read-only
        assert not hist.flags.writeable
        try:
            hist[-1] = -999
            raise AssertionError("Historical slice was mutable!")
        except ValueError:
            pass

        # 4. Logical clock must match exact event timestamp
        assert ctx.now_ns() == tick.ts_ns
        self.checked_ticks += 1


def test_strict_anti_lookahead_torture() -> None:
    n = 200
    cols = {
        "ts_ns": np.arange(1, n + 1, dtype=np.int64) * 1_000_000,
        "bid_px_1": np.full(n, 100_000, dtype=np.int64),
        "bid_qty_1": np.full(n, 1_000, dtype=np.int64),
        "ask_px_1": np.full(n, 100_100, dtype=np.int64),
        "ask_qty_1": np.full(n, 1_000, dtype=np.int64),
        "last_px_tick": (100_000 + np.arange(n, dtype=np.int64) * 10),
        "interval_volume": np.full(n, 500, dtype=np.int64),
    }
    probe = _MaliciousFuturePeekStrategy(cols["last_px_tick"])
    bt = FullEventBacktestEngine()
    _, meta = bt.run_columnar("000001.SZ", cols, probe)
    assert probe.checked_ticks == n
    assert meta["cash_net_drift_micro"] == 0
