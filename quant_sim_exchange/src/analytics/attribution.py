"""Module 8A: Vectorized Quantitative Performance Metrics & PnL Attribution Engine.

Computes:
- Total Return, Annualized Return (CAGR), Annualized Volatility
- Sharpe Ratio, Sortino Ratio, Calmar Ratio
- Maximum Drawdown (%), Peak/Trough indices, Underwater Drawdown curve
- Win Rate, Profit Factor, Trade Count, Total Turnover
- Cost & Friction Attribution: Gross Alpha PnL vs Commission Drag vs Slippage Impact Drag.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import numpy as np

from src.core.fixed_point import CASH_SCALE


@dataclass(slots=True, frozen=True)
class PerformanceAttribution:
    strategy_name: str
    params: dict[str, Any]
    initial_equity_cny: float
    final_equity_cny: float
    total_return_pct: float
    annualized_return_pct: float
    annualized_volatility_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown_pct: float
    win_rate_pct: float
    profit_factor: float
    total_trades: int
    turnover_cny: float
    gross_pnl_cny: float
    commission_cost_cny: float
    slippage_cost_cny: float
    net_pnl_cny: float
    equity_curve: list[float]
    drawdown_curve_pct: list[float]

    def to_dict(self, include_curves: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "strategy_name": self.strategy_name,
            "params": self.params,
            "initial_equity_cny": round(self.initial_equity_cny, 2),
            "final_equity_cny": round(self.final_equity_cny, 2),
            "total_return_pct": round(self.total_return_pct, 4),
            "annualized_return_pct": round(self.annualized_return_pct, 4),
            "annualized_volatility_pct": round(self.annualized_volatility_pct, 4),
            "sharpe_ratio": round(self.sharpe_ratio, 4),
            "sortino_ratio": round(self.sortino_ratio, 4),
            "calmar_ratio": round(self.calmar_ratio, 4),
            "max_drawdown_pct": round(self.max_drawdown_pct, 4),
            "win_rate_pct": round(self.win_rate_pct, 2),
            "profit_factor": round(self.profit_factor, 4),
            "total_trades": self.total_trades,
            "turnover_cny": round(self.turnover_cny, 2),
            "gross_pnl_cny": round(self.gross_pnl_cny, 2),
            "commission_cost_cny": round(self.commission_cost_cny, 2),
            "slippage_cost_cny": round(self.slippage_cost_cny, 2),
            "net_pnl_cny": round(self.net_pnl_cny, 2),
        }
        if include_curves:
            d["equity_curve"] = [round(x, 2) for x in self.equity_curve]
            d["drawdown_curve_pct"] = [round(x, 4) for x in self.drawdown_curve_pct]
        return d


def compute_attribution_from_equity(
    strategy_name: str,
    params: dict[str, Any],
    equity_micro_arr: np.ndarray,
    trade_pnls_micro: np.ndarray,
    total_trades: int,
    turnover_micro: int,
    commission_micro: int,
    slippage_micro: int,
    periods_per_year: float = 252.0 * 240.0,  # Default 1-minute equivalent bars in A-share year (4h * 252d)
    risk_free_rate_annual: float = 0.02,
    max_curve_points: int = 240,
) -> PerformanceAttribution:
    """Compute full performance & attribution metrics from integer `CashMicro` equity series."""
    if equity_micro_arr.size == 0:
        raise ValueError("equity_micro_arr must not be empty")

    eq = equity_micro_arr.astype(np.float64) / CASH_SCALE
    init_eq = float(eq[0])
    final_eq = float(eq[-1])
    net_pnl = final_eq - init_eq
    comm_cny = commission_micro / CASH_SCALE
    slip_cny = slippage_micro / CASH_SCALE
    gross_pnl = net_pnl + comm_cny + slip_cny

    total_ret = (final_eq / init_eq - 1.0) if init_eq > 0 else 0.0
    n_periods = max(1, eq.size - 1)
    years = max(1e-6, n_periods / periods_per_year)
    if init_eq > 0 and final_eq > 0:
        # Clamp exponent on ultra-short intraday runs so annualized figure stays meaningful
        eff_years = max(years, 1.0 / 252.0)
        ann_ret = (final_eq / init_eq) ** (1.0 / eff_years) - 1.0
    else:
        ann_ret = -1.0

    if eq.size >= 2:
        prev = np.maximum(eq[:-1], 1e-9)
        rets = np.diff(eq) / prev
        rf_per_period = risk_free_rate_annual / periods_per_year
        excess = rets - rf_per_period
        std_r = float(np.std(rets, ddof=1)) if rets.size > 1 else 0.0
        ann_vol = std_r * math.sqrt(periods_per_year)
        sharpe = (float(np.mean(excess)) / std_r * math.sqrt(periods_per_year)) if std_r > 1e-12 else 0.0

        downside = np.minimum(0.0, excess)
        down_dev = float(np.sqrt(np.mean(downside * downside)))
        sortino = (
            (float(np.mean(excess)) / down_dev * math.sqrt(periods_per_year))
            if down_dev > 1e-12
            else 0.0
        )
    else:
        ann_vol = 0.0
        sharpe = 0.0
        sortino = 0.0

    peaks = np.maximum.accumulate(eq)
    dd = np.where(peaks > 0, (eq - peaks) / peaks, 0.0)
    max_dd = abs(float(np.min(dd)))
    calmar = (ann_ret / max_dd) if max_dd > 1e-9 else 0.0

    if trade_pnls_micro.size > 0:
        wins = trade_pnls_micro[trade_pnls_micro > 0]
        losses = trade_pnls_micro[trade_pnls_micro < 0]
        win_rate = float(wins.size) / float(trade_pnls_micro.size) * 100.0
        gross_win = float(np.sum(wins))
        gross_loss = abs(float(np.sum(losses)))
        profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    else:
        win_rate = 0.0
        profit_factor = 0.0

    # Downsample curves cleanly for UI rendering
    if eq.size > max_curve_points:
        idx = np.linspace(0, eq.size - 1, max_curve_points, dtype=np.int64)
        eq_sampled = eq[idx].tolist()
        dd_sampled = (dd[idx] * 100.0).tolist()
    else:
        eq_sampled = eq.tolist()
        dd_sampled = (dd * 100.0).tolist()

    return PerformanceAttribution(
        strategy_name=strategy_name,
        params=params,
        initial_equity_cny=init_eq,
        final_equity_cny=final_eq,
        total_return_pct=total_ret * 100.0,
        annualized_return_pct=ann_ret * 100.0,
        annualized_volatility_pct=ann_vol * 100.0,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        max_drawdown_pct=max_dd * 100.0,
        win_rate_pct=win_rate,
        profit_factor=profit_factor,
        total_trades=total_trades,
        turnover_cny=turnover_micro / CASH_SCALE,
        gross_pnl_cny=gross_pnl,
        commission_cost_cny=comm_cny,
        slippage_cost_cny=slip_cny,
        net_pnl_cny=net_pnl,
        equity_curve=eq_sampled,
        drawdown_curve_pct=dd_sampled,
    )
