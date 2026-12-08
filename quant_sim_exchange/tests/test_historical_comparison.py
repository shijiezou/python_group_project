"""Acceptance coverage for historical strategy comparisons."""

from datetime import date, datetime
import sys
from types import ModuleType

from fastapi.testclient import TestClient
import pytest

from src.core.fixed_point import CASH_PER_PRICE_TICK, CASH_SCALE, calc_notional_micro
from src.core.models import OrderType, Side, TimeInForce
from src.market_data import history
from src.strategies.builtin_strategies import IsomorphicStrategy
from src.terminal import app as terminal


SYMBOLS = ["000001.SZ", "600519.SH"]
DAYS = [date(2026, 11, 9), date(2026, 11, 30)]


class TwoBarRoundTrip(IsomorphicStrategy):
    runs = []

    def __init__(self, qty):
        self.qty = qty
        self.references = {}
        self.fills = []
        self.runs.append(self)

    def on_tick(self, ctx, tick):
        count = len(ctx.history_last_prices(tick.symbol, 10))
        side = Side.BUY if count == 1 else Side.SELL
        price = tick.ask_px_tick if side == Side.BUY else tick.bid_px_tick
        self.references[tick.symbol, side] = tick.last_px_tick
        ctx.submit_order(tick.symbol, side, OrderType.LIMIT, price, self.qty, TimeInForce.IOC)

    def on_fill(self, ctx, symbol, side, price_tick, qty, fee_micro, ts_ns):
        self.fills.append((symbol, side, price_tick, qty, fee_micro))


class CashOnly(IsomorphicStrategy):
    def on_tick(self, ctx, tick):
        pass


def test_compare_same_local_strategy_with_fresh_accounts_and_exact_slippage(tmp_path, monkeypatch):
    def fixture_bars(symbol, period, start, end):
        bars = []
        base = 120_000 if symbol == SYMBOLS[0] else 14_000_000
        for day in DAYS:
            for minute, delta in [(35, 0), (40, 300)]:
                price = base + delta + (400 if day == DAYS[1] else 0)
                stamp = datetime(day.year, day.month, day.day, 9, minute, tzinfo=history.CHINA_TIME)
                bars.append(history.HistoricalBar(symbol, int(stamp.timestamp()), price, price, price, price, 50_000))
        return symbol, bars

    module = ModuleType("test_comparison_strategy")
    module.TwoBarRoundTrip = TwoBarRoundTrip
    module.CashOnly = CashOnly
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(TwoBarRoundTrip, "runs", [])
    monkeypatch.setenv("SIMEX_REPLAY_STRATEGY", f"{module.__name__}:TwoBarRoundTrip")
    monkeypatch.setenv("SIMEX_REPLAY_STRATEGY_PARAMS", '{"qty": 100}')
    monkeypatch.setattr(history, "fetch_sina", fixture_bars)
    monkeypatch.setattr(terminal, "DATA_DIR", tmp_path)
    monkeypatch.setattr(terminal, "bundled_history_path", lambda: None)
    terminal.history_store().download(SYMBOLS, "5m", DAYS[0], DAYS[1])
    payload = {
        "symbols": SYMBOLS, "period": "5m", "strategy": "local",
        "windows": [{"start": day.isoformat(), "end": day.isoformat()} for day in DAYS],
    }
    with TestClient(terminal.app) as client:
        options = client.get("/api/backtest/history/options").json()
        assert options["strategies"][1]["id"] == "local"
        response = client.post("/api/backtest/history/compare", json=payload)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["initial_cash_cny"] == 1_000_000
        assert report["symbols"] == SYMBOLS
        assert len(TwoBarRoundTrip.runs) == 2
        assert len(report["windows"]) == 2
        for result, run, day in zip(report["windows"], TwoBarRoundTrip.runs, DAYS, strict=True):
            assert result["actual_start"].startswith(day.isoformat())
            assert result["steps"] == 2 and result["fills"] == 4
            assert result["bars_by_symbol"] == dict.fromkeys(SYMBOLS, 2)
            assert result["cash_drift_micro"] == 0
            assert result["return_curve_pct"][0] == 0
            assert result["drawdown_curve_pct"][0] == 0
            expected_slippage = expected_reference = expected_cash_change = 0
            for symbol, side, price, qty, fee in run.fills:
                reference = run.references[symbol, side]
                expected_reference += calc_notional_micro(reference, qty)
                expected_slippage += int(side) * (price - reference) * qty * CASH_PER_PRICE_TICK
                expected_cash_change -= int(side) * calc_notional_micro(price, qty) + fee
            assert result["slippage_cny"] == pytest.approx(expected_slippage / CASH_SCALE, abs=0.0001)
            assert result["slippage_bps"] == pytest.approx(expected_slippage * 10_000 / expected_reference, abs=0.000001)
            assert result["net_pnl_cny"] == pytest.approx(expected_cash_change / CASH_SCALE, abs=0.005)
        monkeypatch.setenv("SIMEX_REPLAY_STRATEGY", f"{module.__name__}:CashOnly")
        monkeypatch.delenv("SIMEX_REPLAY_STRATEGY_PARAMS")
        no_trades = client.post("/api/backtest/history/compare", json=payload).json()
        assert all(row["fills"] == 0 and row["slippage_bps"] is None for row in no_trades["windows"])
        assert all(row["total_return_pct"] == 0 and row["max_drawdown_pct"] == 0 for row in no_trades["windows"])
        duplicates = client.post("/api/backtest/history/compare", json={**payload, "windows": payload["windows"][:1] * 2})
        assert duplicates.status_code == 422
        assert client.get("/api/replay/status").json()["replay"] is None
