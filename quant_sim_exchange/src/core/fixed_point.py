"""Fixed-point integer arithmetic specification (Zero-Float Mandate).

All internal prices, quantities, cash balances, and fees are strictly represented
as 64-bit signed integers (int64-compatible bounds) to eliminate IEEE-754 floating-point
drift while enabling direct Cython/Numba C-level compilation.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN

# Scale constants (aligned with docs/01_system_architecture_and_contracts.md)
PRICE_SCALE: int = 10_000          # 1 PriceTick = 0.0001 currency unit
QTY_SCALE: int = 1                 # 1 QtyUnit   = 1 share
CASH_SCALE: int = 1_000_000        # 1 CashMicro = 1e-6 currency unit (0.0001 cent)
FEE_PPM_SCALE: int = 1_000_000     # 1 FeePpm    = 1e-6 (e.g., 250 = 2.5 bps = 0.025%)
CASH_PER_PRICE_TICK: int = CASH_SCALE // (PRICE_SCALE * QTY_SCALE)  # Exact integer = 100

INT64_MAX: int = (1 << 63) - 1
INT64_MIN: int = -(1 << 63)


def check_i64(val: int, name: str = "value") -> int:
    """Assert that an integer fits strictly within signed 64-bit C integer bounds."""
    if not (INT64_MIN <= val <= INT64_MAX):
        raise OverflowError(f"{name}={val} overflows signed int64 bounds [{INT64_MIN}, {INT64_MAX}]")
    return val


def price_from_str(price_str: str) -> int:
    """Deterministically parse a decimal string into exact integer PriceTicks."""
    d = Decimal(price_str) * PRICE_SCALE
    if d != int(d):
        raise ValueError(f"Price {price_str!r} exceeds minimum tick precision (1e-4)")
    return check_i64(int(d), "price_tick")


def cash_from_str(cash_str: str) -> int:
    """Deterministically parse a decimal string into exact integer CashMicro units."""
    d = Decimal(cash_str) * CASH_SCALE
    if d != int(d):
        raise ValueError(f"Cash {cash_str!r} exceeds minimum micro precision (1e-6)")
    return check_i64(int(d), "cash_micro")


def format_cash(cash_micro: int, decimals: int = 6) -> str:
    """Format CashMicro integer into human-readable decimal string for UI/API boundaries."""
    d = (Decimal(cash_micro) / Decimal(CASH_SCALE)).quantize(
        Decimal(10) ** -decimals, rounding=ROUND_HALF_EVEN
    )
    return f"{d:f}"


def format_price(price_tick: int) -> str:
    """Format PriceTick integer into 4-decimal price string."""
    return f"{Decimal(price_tick) / Decimal(PRICE_SCALE):.4f}"


def muldiv64_ceil(a: int, b: int, denom: int = FEE_PPM_SCALE) -> int:
    """Overflow-safe int64 ceiling(a * b / denom) for Cython/MSVC compatibility.

    Uses quotient-remainder decomposition:
        a = q * denom + r
        ceil(a * b / denom) = q * b + ceil(r * b / denom)
    Since r < 1e6 and b <= 1e6, r * b < 1e12 << INT64_MAX (9.22e18),
    completely preventing intermediate int64 multiplication overflow even on billion-yuan trades.
    """
    if a < 0 or b < 0 or denom <= 0:
        raise ValueError(f"muldiv64_ceil requires non-negative operands: a={a}, b={b}, denom={denom}")
    q = a // denom
    r = a % denom
    rem_term = (r * b + denom - 1) // denom
    return check_i64(q * b + rem_term, "muldiv64_ceil")


def calc_notional_micro(price_tick: int, qty: int) -> int:
    """Exact integer trade notional in CashMicro (zero division, zero rounding loss)."""
    if price_tick < 0 or qty < 0:
        raise ValueError("price_tick and qty must be non-negative")
    return check_i64(price_tick * qty * CASH_PER_PRICE_TICK, "notional_micro")


def calc_fee_micro(notional_micro: int, fee_ppm: int) -> int:
    """Deterministic ceiling commission in CashMicro."""
    return muldiv64_ceil(notional_micro, fee_ppm, FEE_PPM_SCALE)


def calc_unit_worst_cost_micro(limit_price_tick: int, max_fee_ppm: int) -> int:
    """Worst-case cash required for 1 QtyUnit at limit_price_tick and max_fee_ppm."""
    unit_notional = limit_price_tick * CASH_PER_PRICE_TICK
    unit_fee = muldiv64_ceil(unit_notional, max_fee_ppm, FEE_PPM_SCALE)
    return check_i64(unit_notional + unit_fee, "unit_worst_cost")


def calc_worst_freeze_micro(limit_price_tick: int, qty: int, max_fee_ppm: int) -> int:
    """Linear worst-case pre-freeze formula immune to partial-fill ceiling subadditivity."""
    if qty < 0:
        raise ValueError("qty must be non-negative")
    return check_i64(qty * calc_unit_worst_cost_micro(limit_price_tick, max_fee_ppm), "worst_freeze")
