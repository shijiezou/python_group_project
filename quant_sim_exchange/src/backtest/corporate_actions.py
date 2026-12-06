"""Dual-Track Corporate Action & Backward Adjustment Factor Engine (`复权因子双轨机制`).

Design Principle:
1. **Signal Track (后复权连续价格 `adj_px_tick`)**:
   Technical indicators (MA, Momentum, Bollinger, Z-Score) read backward-adjusted prices
   `adj_px_tick = (raw_px_tick * adj_factor_ppm + 500_000) // 1_000_000`, eliminating false
   breakdowns/death-crosses across ex-dividend & stock-split price gaps (`除权除息跳空缺口`).
2. **Execution & Ledger Track (真实不复权价格 `raw_px_tick`)**:
   Order book quotes, limit prices, price cages, worst-case pre-freeze, and double-entry trade
   settlement strictly use real unadjusted market prices (`raw_px_tick`). When holding positions
   across an ex-dividend timestamp, bonus shares and cash dividends are posted via exact
   double-entry contra accounts so `cash_drift == 0` holds unconditionally.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from src.core.fixed_point import CASH_PER_PRICE_TICK, FEE_PPM_SCALE

ADJ_SCALE_PPM: int = 1_000_000  # 1.000000x baseline adjustment factor


@dataclass(slots=True, frozen=True)
class CorporateActionEvent:
    """Represents a cash dividend and/or bonus share / stock split ex-right event.

    Example — "10转5派2.5元" (5 bonus shares per 10 held + 0.25 CNY/share cash dividend):
      - `cash_div_micro_per_share = 250_000` (0.25 CNY in CashMicro)
      - `split_num = 15`, `split_den = 10` (10 shares become 15 shares)
    """

    symbol: str
    ex_ts_ns: int
    cash_div_micro_per_share: int = 0
    split_num: int = 10
    split_den: int = 10

    def __post_init__(self) -> None:
        if self.cash_div_micro_per_share < 0 or self.split_num <= 0 or self.split_den <= 0:
            raise ValueError("Invalid corporate action parameters")


def compute_ex_reference_price_tick(
    prev_close_tick: int,
    action: CorporateActionEvent,
) -> int:
    """Standard A-share ex-right reference price: `(PrevClose - CashDiv) / (split_num / split_den)`."""
    div_ticks = action.cash_div_micro_per_share // CASH_PER_PRICE_TICK
    ex_num = max(1, (prev_close_tick - div_ticks) * action.split_den)
    return max(1, (ex_num + action.split_num // 2) // action.split_num)


def build_backward_adj_factor_series(
    ts_ns_arr: np.ndarray,
    raw_px_arr: np.ndarray,
    actions: list[CorporateActionEvent] | tuple[CorporateActionEvent, ...],
) -> np.ndarray:
    """Compute exact `int64` backward-adjustment factors (`后复权因子`, scaled by `1_000_000`).

    Before the first corporate action, `adj_factor_ppm == 1_000_000`.
    At each `ex_ts_ns`, `cum_factor` multiplies by `prev_close / ex_ref_px`, so post-ex prices
    are scaled UP to match the pre-ex price continuity without touching future data!
    Wait — notice why **Backward Adjustment (`后复权`, anchored at `t = 0` = 1.0x)** is ALSO
    100% immune to look-ahead bias (unlike Forward Adjustment `前复权` which uses future splits!):
    `adj_factor(t)` depends ONLY on corporate actions with `ex_ts_ns <= t`!
    """
    n = int(ts_ns_arr.shape[0])
    factors = np.full(n, ADJ_SCALE_PPM, dtype=np.int64)
    if n == 0 or not actions:
        return factors

    sorted_acts = sorted(actions, key=lambda a: a.ex_ts_ns)
    cum_factor = ADJ_SCALE_PPM

    for act in sorted_acts:
        idx = int(np.searchsorted(ts_ns_arr, act.ex_ts_ns, side="left"))
        if idx <= 0 or idx >= n:
            continue
        prev_close = int(raw_px_arr[idx - 1])
        ex_ref = compute_ex_reference_price_tick(prev_close, act)
        # Update cumulative backward factor for all ticks >= idx
        cum_factor = max(1, (cum_factor * prev_close + ex_ref // 2) // ex_ref)
        factors[idx:] = cum_factor

    return factors


def apply_adj_factors_to_prices(raw_px_arr: np.ndarray, adj_factor_ppm_arr: np.ndarray) -> np.ndarray:
    """Convert unadjusted `raw_px_tick` array into backward-adjusted `adj_px_tick` (`int64`)."""
    return ((raw_px_arr * adj_factor_ppm_arr) + (FEE_PPM_SCALE // 2)) // FEE_PPM_SCALE
