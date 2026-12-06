"""Shared-Capital Multi-Symbol Portfolio Rotation Backtester with Dual-Track Adjustment Factors.

Capabilities:
1. Unified Shared Cash Pool (`cash_avail_micro`, `cash_frozen_micro`) across M >= 2 symbols.
2. Cross-Sectional Dynamic Rebalancing (`CrossSectionalMomentumPortfolioEngine`):
   - Evaluates signals on **backward-adjusted (`后复权`) prices** (`use_adj_factor=True`)
     so ex-dividend / split gaps never trigger false momentum crashes or premature sells!
   - Executes two-phase rebalancing (Phase A: liquidate overweight/dropped symbols to replenish
     shared cash; Phase B: size 100-share lots and pre-freeze/settle at **real unadjusted (`不复权`)
     market prices**).
3. Strict Double-Entry Conservation (`cash_drift_micro == 0`) across multi-symbol trades,
   fees, stock splits, and cash dividends.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import numpy as np

from src.analytics.attribution import compute_attribution_from_equity
from src.backtest.corporate_actions import (
    CorporateActionEvent,
    apply_adj_factors_to_prices,
    build_backward_adj_factor_series,
)
from src.core.fixed_point import (
    CASH_PER_PRICE_TICK,
    CASH_SCALE,
    PRICE_SCALE,
    calc_fee_micro,
    calc_notional_micro,
    calc_worst_freeze_micro,
    cash_from_str,
    price_from_str,
)


@dataclass(slots=True)
class AlignedMultiSymbolSeries:
    symbols: list[str]
    names: dict[str, str]
    timestamps_ns: np.ndarray                 # shape (T,)
    raw_close_ticks: dict[str, np.ndarray]    # unadjusted real market prices, shape (T,)
    raw_bid_ticks: dict[str, np.ndarray]
    raw_ask_ticks: dict[str, np.ndarray]
    corporate_actions: dict[str, list[CorporateActionEvent]]


def generate_demo_multisymbol_series(
    n_steps: int = 240,
    include_ex_dividend_event: bool = True,
    seed: int = 20261206,
) -> AlignedMultiSymbolSeries:
    """Generate a 4-symbol aligned multi-day dataset with rotating sector leadership & an ex-right split."""
    rng = np.random.default_rng(seed)
    specs = [
        ("000001.SZ", "平安银行", price_from_str("11.5000"), 100),
        ("300750.SZ", "宁德时代", price_from_str("210.0000"), 100),
        ("600519.SH", "贵州茅台", price_from_str("1550.0000"), 100),
        ("510300.SH", "沪深300ETF", price_from_str("3.9500"), 10),
    ]
    symbols = [s[0] for s in specs]
    names = {s[0]: s[1] for s in specs}
    start_ns = 1_760_000_000_000_000_000
    ts_ns = start_ns + np.arange(n_steps, dtype=np.int64) * 86_400_000_000_000  # Daily steps

    raw_close: dict[str, np.ndarray] = {}
    raw_bid: dict[str, np.ndarray] = {}
    raw_ask: dict[str, np.ndarray] = {}
    actions: dict[str, list[CorporateActionEvent]] = {s: [] for s in symbols}

    # Ex-right event on 300750.SZ at step 110: "10转5派20元" (1.5x split + 2.00 CNY/share dividend!)
    ex_step = n_steps // 2

    for sym_idx, (sym, _, init_px, step) in enumerate(specs):
        px_arr = np.empty(n_steps, dtype=np.int64)
        b_arr = np.empty(n_steps, dtype=np.int64)
        a_arr = np.empty(n_steps, dtype=np.int64)
        cur = init_px

        for t in range(n_steps):
            # Rotating leadership wave across the 4 symbols every ~60 days
            leader = (t // 60) % 4
            drift_bps = 38.0 if sym_idx == leader else (-12.0 if sym_idx == ((leader + 2) % 4) else 4.0)
            noise_bps = float(rng.normal(0.0, 85.0))

            if include_ex_dividend_event and sym == "300750.SZ" and t == ex_step:
                # Apply realistic A-share ex-right price drop: (PrevClose - 2.00 CNY) / 1.5
                div_micro = 2_000_000  # 2.00 CNY per share
                act = CorporateActionEvent(
                    symbol=sym,
                    ex_ts_ns=int(ts_ns[t]),
                    cash_div_micro_per_share=div_micro,
                    split_num=15,
                    split_den=10,
                )
                actions[sym].append(act)
                cur = ((cur - price_from_str("2.0000")) * 10) // 15

            ret_factor = 1.0 + (drift_bps + noise_bps) / 10_000.0
            cur = max(step * 10, int(round((cur * ret_factor) / step)) * step)
            px_arr[t] = cur
            b_arr[t] = max(step, cur - step)
            a_arr[t] = cur + step

        raw_close[sym] = px_arr
        raw_bid[sym] = b_arr
        raw_ask[sym] = a_arr

    return AlignedMultiSymbolSeries(
        symbols=symbols,
        names=names,
        timestamps_ns=ts_ns,
        raw_close_ticks=raw_close,
        raw_bid_ticks=raw_bid,
        raw_ask_ticks=raw_ask,
        corporate_actions=actions,
    )


def run_shared_pool_portfolio_backtest(
    series: AlignedMultiSymbolSeries,
    initial_cash_cny: float = 1_000_000.0,
    lookback_bars: int = 20,
    rebalance_every_bars: int = 5,
    top_k: int = 2,
    use_adj_factor: bool = True,
    max_gross_exposure: float = 0.95,
    taker_fee_ppm: int = 250,
    lot_size: int = 100,
    periods_per_year: float = 252.0,
) -> dict[str, Any]:
    """Execute multi-symbol dynamic rotation on a single shared cash ledger (`cash_drift == 0`)."""
    symbols = series.symbols
    ts_arr = series.timestamps_ns
    n = int(ts_arr.shape[0])
    if n < lookback_bars + 2:
        raise ValueError(f"回测步数 ({n}) 少于动量回看窗口 ({lookback_bars + 2})")
    top_k = max(1, min(top_k, len(symbols)))

    # Build Dual-Track Signal Prices (backward-adjusted if `use_adj_factor=True`, else raw!)
    signal_prices: dict[str, np.ndarray] = {}
    adj_factors_map: dict[str, np.ndarray] = {}
    for sym in symbols:
        acts = series.corporate_actions.get(sym, [])
        af = build_backward_adj_factor_series(ts_arr, series.raw_close_ticks[sym], acts)
        adj_factors_map[sym] = af
        signal_prices[sym] = (
            apply_adj_factors_to_prices(series.raw_close_ticks[sym], af)
            if use_adj_factor
            else series.raw_close_ticks[sym]
        )

    init_cash_micro = cash_from_str(f"{initial_cash_cny:.2f}")
    cash_avail = init_cash_micro
    cash_frozen = 0  # All IOC rebalance orders release unused pre-freeze immediately within step
    equity_contra = -init_cash_micro
    dividend_contra = 0
    counterparty_cash = 0
    fee_revenue = 0
    cum_turnover_micro = 0
    slippage_cost_micro = 0
    total_trades = 0

    positions: dict[str, int] = dict.fromkeys(symbols, 0)
    sym_trades: dict[str, int] = dict.fromkeys(symbols, 0)
    sym_turnover_micro: dict[str, int] = dict.fromkeys(symbols, 0)
    sym_realized_cash_flow: dict[str, int] = dict.fromkeys(symbols, 0)
    sym_dividends_micro: dict[str, int] = dict.fromkeys(symbols, 0)
    act_cursors: dict[str, int] = dict.fromkeys(symbols, 0)
    sorted_acts: dict[str, list[CorporateActionEvent]] = {
        s: sorted(series.corporate_actions.get(s, []), key=lambda a: a.ex_ts_ns) for s in symbols
    }

    eq_curve_micro = np.empty(n, dtype=np.int64)
    weights_history: dict[str, list[float]] = {s: [] for s in symbols}
    cash_weight_history: list[float] = []
    rebalance_logs: list[dict[str, Any]] = []

    # Also track Equal-Weight Passive Buy & Hold Benchmark (with corporate action reinvestment/credits)
    bm_cash = init_cash_micro
    bm_pos: dict[str, int] = dict.fromkeys(symbols, 0)
    per_sym_bm_budget = (init_cash_micro * 98) // (100 * len(symbols))
    for sym in symbols:
        px0 = int(series.raw_ask_ticks[sym][0])
        unit_c = calc_worst_freeze_micro(px0, lot_size, taker_fee_ppm)
        lots = per_sym_bm_budget // max(1, unit_c)
        q0 = int(lots * lot_size)
        if q0 > 0:
            notional0 = calc_notional_micro(px0, q0)
            fee0 = calc_fee_micro(notional0, taker_fee_ppm)
            if bm_cash >= notional0 + fee0:
                bm_cash -= notional0 + fee0
                bm_pos[sym] = q0
    bm_curve_cny: list[float] = []

    for t in range(n):
        t_ns = int(ts_arr[t])

        # 1. Process Ex-Dividend & Bonus Share Corporate Actions at `ex_ts_ns <= t_ns`
        for sym in symbols:
            acts_s = sorted_acts[sym]
            while act_cursors[sym] < len(acts_s) and acts_s[act_cursors[sym]].ex_ts_ns <= t_ns:
                act = acts_s[act_cursors[sym]]
                act_cursors[sym] += 1
                held = positions[sym]
                if held > 0:
                    if act.cash_div_micro_per_share > 0:
                        div_m = held * act.cash_div_micro_per_share
                        cash_avail += div_m
                        dividend_contra -= div_m
                        sym_dividends_micro[sym] += div_m
                        sym_realized_cash_flow[sym] += div_m
                    if act.split_num != act.split_den:
                        positions[sym] = (held * act.split_num) // act.split_den

                # Apply same corporate action to passive Equal-Weight Benchmark
                if bm_pos[sym] > 0:
                    if act.cash_div_micro_per_share > 0:
                        bm_cash += bm_pos[sym] * act.cash_div_micro_per_share
                    if act.split_num != act.split_den:
                        bm_pos[sym] = (bm_pos[sym] * act.split_num) // act.split_den

        # 2. Dynamic Cross-Sectional Momentum Rebalance on Shared Cash Pool
        if t >= lookback_bars and ((t - lookback_bars) % rebalance_every_bars == 0):
            scores: list[tuple[float, str]] = []
            for sym in symbols:
                sig_arr = signal_prices[sym]
                p_now = float(sig_arr[t - 1])  # Strictly <= t-1 completed signal bar (zero lookahead!)
                p_old = float(sig_arr[t - 1 - lookback_bars])
                mom = (p_now / max(1.0, p_old)) - 1.0
                scores.append((mom, sym))

            scores.sort(reverse=True)
            winners = [sym for mom, sym in scores[:top_k] if mom > -0.02]
            target_weights: dict[str, float] = dict.fromkeys(symbols, 0.0)
            if winners:
                positive_moms = [max(0.005, m + 0.02) for m, s in scores[: len(winners)]]
                sum_m = sum(positive_moms)
                for (m_val, w_sym), pm in zip(scores[: len(winners)], positive_moms):
                    target_weights[w_sym] = max_gross_exposure * (pm / sum_m)

            # Current mark-to-market portfolio equity using REAL UNADJUSTED prices
            port_eq_micro = cash_avail + sum(
                positions[s] * int(series.raw_close_ticks[s][t]) * CASH_PER_PRICE_TICK
                for s in symbols
            )

            # Compute desired share deltas using REAL UNADJUSTED execution prices!
            sell_orders: list[tuple[str, int]] = []
            buy_orders: list[tuple[str, int]] = []
            for sym in symbols:
                ref_px = int(series.raw_close_ticks[sym][t])
                target_val_micro = int(port_eq_micro * target_weights[sym])
                target_raw_sh = target_val_micro // max(1, ref_px * CASH_PER_PRICE_TICK)
                target_lots_sh = (target_raw_sh // lot_size) * lot_size
                diff_sh = target_lots_sh - positions[sym]
                if diff_sh <= -lot_size:
                    sell_orders.append((sym, -diff_sh))
                elif diff_sh >= lot_size:
                    buy_orders.append((sym, diff_sh))

            # PHASE A: Execute Sells FIRST -> Replenishes Shared Cash Pool!
            for sym, sell_q in sell_orders:
                sell_q = min(sell_q, positions[sym])
                if sell_q <= 0:
                    continue
                exec_bid = int(series.raw_bid_ticks[sym][t])
                mid_ref = int(series.raw_close_ticks[sym][t])
                notional = calc_notional_micro(exec_bid, sell_q)
                fee = calc_fee_micro(notional, taker_fee_ppm)

                positions[sym] -= sell_q
                cash_avail += notional - fee
                counterparty_cash -= notional
                fee_revenue += fee
                cum_turnover_micro += notional
                slippage_cost_micro += max(0, mid_ref - exec_bid) * sell_q * CASH_PER_PRICE_TICK
                total_trades += 1
                sym_trades[sym] += 1
                sym_turnover_micro[sym] += notional
                sym_realized_cash_flow[sym] += notional - fee

            # PHASE B: Execute Buys from Shared Cash Pool with Worst-Case Pre-Freeze Guard!
            for sym, buy_q in buy_orders:
                exec_ask = int(series.raw_ask_ticks[sym][t])
                mid_ref = int(series.raw_close_ticks[sym][t])
                # Pre-freeze at worst-case (+10% upper limit cage) per A-share risk standard
                upper_cage_px = (exec_ask * 110) // 100
                unit_lot_freeze = calc_worst_freeze_micro(upper_cage_px, lot_size, taker_fee_ppm)
                affordable_lots = cash_avail // max(1, unit_lot_freeze)
                eff_buy_q = min(buy_q, int(affordable_lots * lot_size))
                if eff_buy_q < lot_size:
                    continue

                fz = calc_worst_freeze_micro(upper_cage_px, eff_buy_q, taker_fee_ppm)
                # Freeze -> Match -> Immediate Refund of Price-Improvement Excess
                cash_avail -= fz
                cash_frozen += fz

                notional = calc_notional_micro(exec_ask, eff_buy_q)
                fee = calc_fee_micro(notional, taker_fee_ppm)
                refund = fz - (notional + fee)
                assert refund >= 0, "Portfolio pre-freeze subadditivity invariant violated"

                cash_frozen -= fz
                cash_avail += refund
                counterparty_cash += notional
                fee_revenue += fee
                positions[sym] += eff_buy_q
                cum_turnover_micro += notional
                slippage_cost_micro += max(0, exec_ask - mid_ref) * eff_buy_q * CASH_PER_PRICE_TICK
                total_trades += 1
                sym_trades[sym] += 1
                sym_turnover_micro[sym] += notional
                sym_realized_cash_flow[sym] -= notional + fee

            rebalance_logs.append(
                {
                    "step": t,
                    "leaders": winners,
                    "target_weights": {k: round(v * 100.0, 1) for k, v in target_weights.items()},
                }
            )

        # 3. Record MTM Portfolio Equity & Symbol Weight Distribution
        sec_vals = {
            s: positions[s] * int(series.raw_close_ticks[s][t]) * CASH_PER_PRICE_TICK
            for s in symbols
        }
        tot_eq = cash_avail + cash_frozen + sum(sec_vals.values())
        eq_curve_micro[t] = tot_eq
        for s in symbols:
            weights_history[s].append(round(100.0 * sec_vals[s] / max(1, tot_eq), 2))
        cash_weight_history.append(round(100.0 * (cash_avail + cash_frozen) / max(1, tot_eq), 2))

        bm_eq = bm_cash + sum(
            bm_pos[s] * int(series.raw_close_ticks[s][t]) * CASH_PER_PRICE_TICK for s in symbols
        )
        bm_curve_cny.append(round(bm_eq / CASH_SCALE, 2))

    # 4. Global Double-Entry Cash Conservation Proof!
    cash_drift = cash_avail + cash_frozen + counterparty_cash + fee_revenue + equity_contra + dividend_contra
    assert cash_drift == 0, f"PORTFOLIO SHARED-POOL DRIFT DETECTED: {cash_drift}"

    attr = compute_attribution_from_equity(
        strategy_name=f"CrossSectionalMomentum(L={lookback_bars},R={rebalance_every_bars},Top{top_k})",
        params={
            "lookback_bars": lookback_bars,
            "rebalance_every_bars": rebalance_every_bars,
            "top_k": top_k,
            "use_adj_factor": use_adj_factor,
        },
        equity_micro_arr=eq_curve_micro,
        trade_pnls_micro=np.empty(0, dtype=np.int64),
        total_trades=total_trades,
        turnover_micro=cum_turnover_micro,
        commission_micro=fee_revenue,
        slippage_micro=slippage_cost_micro,
        periods_per_year=periods_per_year,
        max_curve_points=240,
    )

    # Downsample benchmark & weight curves to match `attr.equity_curve` length
    m_pts = len(attr.equity_curve)
    idx_sample = (
        np.linspace(0, n - 1, m_pts, dtype=np.int64) if n > m_pts else np.arange(n, dtype=np.int64)
    )
    sampled_bm = [bm_curve_cny[int(i)] for i in idx_sample]
    sampled_weights = {
        s: [weights_history[s][int(i)] for i in idx_sample] for s in symbols
    }

    per_symbol_summary = []
    for s in symbols:
        ending_mkt_micro = positions[s] * int(series.raw_close_ticks[s][-1]) * CASH_PER_PRICE_TICK
        net_contrib_micro = sym_realized_cash_flow[s] + ending_mkt_micro
        per_symbol_summary.append(
            {
                "symbol": s,
                "name": series.names.get(s, s),
                "ending_shares": positions[s],
                "ending_value_cny": round(ending_mkt_micro / CASH_SCALE, 2),
                "trades": sym_trades[s],
                "turnover_cny": round(sym_turnover_micro[s] / CASH_SCALE, 2),
                "dividends_cny": round(sym_dividends_micro[s] / CASH_SCALE, 2),
                "net_pnl_contrib_cny": round(net_contrib_micro / CASH_SCALE, 2),
                "final_adj_factor": round(int(adj_factors_map[s][-1]) / 1_000_000, 4),
            }
        )

    bm_ret_pct = (bm_curve_cny[-1] / initial_cash_cny - 1.0) * 100.0 if initial_cash_cny > 0 else 0.0

    return {
        "symbols": symbols,
        "names": series.names,
        "steps": n,
        "use_adj_factor": use_adj_factor,
        "attribution": attr.to_dict(include_curves=True),
        "benchmark_equal_weight_curve_cny": sampled_bm,
        "benchmark_total_return_pct": round(bm_ret_pct, 3),
        "excess_return_pct": round(attr.total_return_pct - bm_ret_pct, 3),
        "weights_timeline_pct": sampled_weights,
        "per_symbol_breakdown": per_symbol_summary,
        "rebalance_count": len(rebalance_logs),
        "recent_rebalances": rebalance_logs[-6:],
        "cash_drift_micro": int(cash_drift),
    }
