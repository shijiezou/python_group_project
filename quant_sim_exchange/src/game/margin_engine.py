"""Module 1: Double-Entry Zero-Drift High-Leverage Margin & 5-Level Forced Liquidation Engine.

Design invariants:
1. Strict conservation (`reconcile_audit.py` `net_drift == 0` at every instant):
   All cash borrowing, principal repayment, margin interest, and short-sale stock lending occur
   exclusively via atomic double-entry transfers (`exchange.transfer_cash` / `transfer_security`)
   between `MARGIN_POOL_ACCOUNT_ID` (#0) and `PLAYER_ACCOUNT_ID` (#1).
2. Zero `float64` in accounting:
   All balances, debts, interest accruals, notional values, collateral bases, and maintenance
   ratios use exact `int64` fixed-point units (`CashMicro` 10^6, `PriceTick` 10^4, `Ppm` 10^6)
   and overflow-safe `muldiv64_ceil`.
3. Real microstructure forced liquidation:
   When Maintenance Margin Ratio `< 130%` -> `MARGIN_CALL`;
   When Maintenance Margin Ratio `< 110%` -> `FORCED_LIQUIDATION`:
     (a) Cancel all active resting orders of Player (#1),
     (b) Submit real `MARKET_5LVL_IOC` liquidation orders into `FastClearingExchange` to sweep
         the live 10-level order book and realize genuine microstructure slippage,
     (c) Auto-repay principal & interest to Margin Pool (#0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from src.core.fixed_point import (
    CASH_SCALE,
    FEE_PPM_SCALE,
    PRICE_SCALE,
    calc_fee_micro,
    calc_notional_micro,
    calc_worst_freeze_micro,
    cash_from_str,
    check_i64,
    format_cash,
    format_price,
    muldiv64_ceil,
)

PPM_SCALE = FEE_PPM_SCALE


def cash_to_str(cash_micro: int) -> str:
    return format_cash(cash_micro, decimals=2)


def price_to_str(price_tick: int) -> str:
    return format_price(price_tick)
from src.core.models import OrderType, Side, STPMode, TimeInForce
from src.matching._fast_core import FastClearingExchange

MARGIN_POOL_ACCOUNT_ID: int = 0
PLAYER_ACCOUNT_ID: int = 1

VALID_LEVERAGES: tuple[int, ...] = (1, 5, 10, 20)

# Maintenance margin thresholds in parts-per-million (1_000_000 == 100.00%)
MAINT_HEALTHY_PPM: int = 1_500_000      # 150.0%
MARGIN_CALL_PPM: int = 1_300_000        # 130.0%
FORCED_LIQUIDATION_PPM: int = 1_100_000 # 110.0%
LIQUIDATION_BUFFER_PPM: int = 100_000   # 10.0% maintenance buffer above 100%

# Per-step financing interest rate in ppm (2 ppm per step ~= intraday high-leverage carry cost)
DEFAULT_STEP_INTEREST_PPM: int = 2

DEFAULT_PLAYER_INITIAL_CASH_MICRO: int = cash_from_str("300000.000000")     # 300,000 CNY
DEFAULT_POOL_INITIAL_CASH_MICRO: int = cash_from_str("500000000.000000")    # 500,000,000 CNY
DEFAULT_POOL_INITIAL_SEC_SHARES: int = 2_000_000


class MarginRiskState(str, Enum):
    NORMAL = "NORMAL"
    MARGIN_CALL = "MARGIN_CALL"
    FORCED_LIQUIDATION = "FORCED_LIQUIDATION"
    BANKRUPT = "BANKRUPT"


@dataclass(slots=True)
class FillAttributionRecord:
    order_id: int
    symbol: str
    side: str
    qty: int
    decision_px_tick: int
    avg_fill_px_tick: int
    worst_fill_px_tick: int
    fee_micro: int
    slippage_micro: int
    is_maker: bool
    is_forced_liquidation: bool
    ts_ns: int


@dataclass(slots=True)
class LiquidationEvent:
    ts_ns: int
    symbol: str
    trigger_maint_ratio_ppm: int
    cancelled_orders: int
    liquidation_order_ids: list[int]
    liquidated_qty: int
    side: str
    decision_px_tick: int
    worst_fill_px_tick: int
    slippage_loss_micro: int
    fee_loss_micro: int
    post_equity_micro: int
    unpaid_bad_debt_micro: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts_ns": self.ts_ns,
            "symbol": self.symbol,
            "trigger_maint_ratio_pct": round(self.trigger_maint_ratio_ppm / 10_000, 2),
            "cancelled_orders": self.cancelled_orders,
            "liquidation_order_ids": list(self.liquidation_order_ids),
            "liquidated_qty": self.liquidated_qty,
            "side": self.side,
            "decision_price_str": price_to_str(self.decision_px_tick),
            "worst_fill_price_str": price_to_str(self.worst_fill_px_tick),
            "slippage_loss_micro": self.slippage_loss_micro,
            "slippage_loss_str": cash_to_str(self.slippage_loss_micro),
            "fee_loss_micro": self.fee_loss_micro,
            "post_equity_micro": self.post_equity_micro,
            "post_equity_str": cash_to_str(self.post_equity_micro),
            "unpaid_bad_debt_micro": self.unpaid_bad_debt_micro,
        }


@dataclass(slots=True)
class MarginSnapshot:
    leverage: int
    unlocked_leverages: tuple[int, ...]
    cash_avail_micro: int
    cash_frozen_micro: int
    position_market_value_micro: int
    short_liability_micro: int
    cash_debt_micro: int
    accrued_interest_micro: int
    total_assets_micro: int
    total_liabilities_micro: int
    net_equity_micro: int
    credit_base_micro: int
    maint_ratio_ppm: int | None          # None == infinity (zero debt)
    raw_asset_to_debt_ppm: int | None    # Raw TotalAssets / TotalLiabilities in ppm
    risk_state: MarginRiskState
    estimated_liq_price_tick: int | None
    safe_distance_bps: int | None        # Basis points (10_000 == 100.00%)
    max_buying_power_micro: int
    available_buying_power_micro: int
    active_symbol: str
    net_position_qty: int
    avg_entry_px_tick: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "leverage": self.leverage,
            "unlocked_leverages": list(self.unlocked_leverages),
            "cash_avail_micro": self.cash_avail_micro,
            "cash_avail_cny": self.cash_avail_micro // 10_000 / 100.0,
            "cash_frozen_micro": self.cash_frozen_micro,
            "position_market_value_micro": self.position_market_value_micro,
            "short_liability_micro": self.short_liability_micro,
            "cash_debt_micro": self.cash_debt_micro,
            "accrued_interest_micro": self.accrued_interest_micro,
            "total_assets_micro": self.total_assets_micro,
            "total_assets_str": cash_to_str(self.total_assets_micro),
            "total_liabilities_micro": self.total_liabilities_micro,
            "total_liabilities_str": cash_to_str(self.total_liabilities_micro),
            "net_equity_micro": self.net_equity_micro,
            "net_equity_str": cash_to_str(self.net_equity_micro),
            "net_equity_cny": self.net_equity_micro // 10_000 / 100.0,
            "maint_ratio_ppm": self.maint_ratio_ppm,
            "maint_ratio_pct": None if self.maint_ratio_ppm is None else (self.maint_ratio_ppm // 100) / 100.0,
            "maint_ratio_infinite": self.maint_ratio_ppm is None,
            "raw_asset_to_debt_pct": (
                None if self.raw_asset_to_debt_ppm is None else (self.raw_asset_to_debt_ppm // 100) / 100.0
            ),
            "risk_state": self.risk_state.value,
            "estimated_liq_price_tick": self.estimated_liq_price_tick,
            "estimated_liq_price": (
                None if self.estimated_liq_price_tick is None else self.estimated_liq_price_tick / PRICE_SCALE
            ),
            "estimated_liq_price_str": (
                None if self.estimated_liq_price_tick is None else price_to_str(self.estimated_liq_price_tick)
            ),
            "safe_distance_bps": self.safe_distance_bps,
            "safe_distance_pct": None if self.safe_distance_bps is None else self.safe_distance_bps / 100.0,
            "max_buying_power_micro": self.max_buying_power_micro,
            "available_buying_power_micro": self.available_buying_power_micro,
            "available_buying_power_cny": self.available_buying_power_micro // 10_000 / 100.0,
            "active_symbol": self.active_symbol,
            "net_position_qty": self.net_position_qty,
            "avg_entry_price_tick": self.avg_entry_px_tick,
            "avg_entry_price": self.avg_entry_px_tick / PRICE_SCALE if self.avg_entry_px_tick > 0 else 0.0,
        }


@dataclass(slots=True)
class MarginOrderOutcome:
    accepted: bool
    return_code: int
    order_id: int
    reject_reason: str
    borrowed_cash_micro: int
    borrowed_sec_qty: int
    repaid_cash_micro: int
    repaid_sec_qty: int
    filled_qty: int
    avg_fill_px_tick: int
    fee_micro: int
    slippage_micro: int
    is_maker_fill: bool


class MarginAccountEngine:
    """Strict `int64` double-entry margin, short-lending, and 5-level forced liquidation engine."""

    def __init__(
        self,
        *,
        pool_account_id: int = MARGIN_POOL_ACCOUNT_ID,
        player_account_id: int = PLAYER_ACCOUNT_ID,
        initial_cash_micro: int = DEFAULT_PLAYER_INITIAL_CASH_MICRO,
        step_interest_ppm: int = DEFAULT_STEP_INTEREST_PPM,
        unlocked_leverages: set[int] | None = None,
    ) -> None:
        self.pool_account_id: int = pool_account_id
        self.player_account_id: int = player_account_id
        self.initial_cash_micro: int = check_i64(initial_cash_micro, "initial_cash_micro")
        self.step_interest_ppm: int = check_i64(step_interest_ppm, "step_interest_ppm")

        self.leverage: int = 1
        self.unlocked_leverages: set[int] = (
            set(unlocked_leverages) if unlocked_leverages is not None else set(VALID_LEVERAGES)
        )
        self.unlocked_leverages.add(1)

        # Strict int64 liability & attribution registers
        self.cash_debt_micro: int = 0
        self.accrued_interest_micro: int = 0
        self.credit_base_micro: int = 0
        self.sec_debt_shares: dict[str, int] = {}
        self.short_credit_base_micro: dict[str, int] = {}

        # Position entry cost tracking (PriceTick)
        self.avg_entry_px_tick: dict[str, int] = {}

        # Cumulative int64 attribution counters
        self.total_borrowed_cash_micro: int = 0
        self.total_repaid_cash_micro: int = 0
        self.total_interest_paid_micro: int = 0
        self.total_exchange_fee_micro: int = 0
        self.total_adverse_slippage_micro: int = 0
        self.total_signed_slippage_micro: int = 0
        self.maker_fill_count: int = 0
        self.taker_fill_count: int = 0

        self.risk_state: MarginRiskState = MarginRiskState.NORMAL
        self.liquidation_events: list[LiquidationEvent] = []
        self.fill_records: list[FillAttributionRecord] = []
        self.equity_curve_micro: list[int] = [self.initial_cash_micro]

    # ------------------------------------------------------------------
    # Initialization & Double-Entry Pool Provisioning
    # ------------------------------------------------------------------
    def setup_accounts(
        self,
        exchange: FastClearingExchange,
        *,
        pool_cash_micro: int = DEFAULT_POOL_INITIAL_CASH_MICRO,
        pool_sec_shares: int = DEFAULT_POOL_INITIAL_SEC_SHARES,
    ) -> None:
        """Provision Margin Pool (#0) and reset Player (#1) strictly via double-entry transfers."""
        pool_avail = exchange.get_cash_available(self.pool_account_id)
        if pool_avail < pool_cash_micro:
            exchange.deposit_cash(self.pool_account_id, pool_cash_micro - pool_avail)

        for sid, sym in enumerate(exchange.id_to_sym):
            p_sec = exchange.get_sec_available(self.pool_account_id, sid)
            if p_sec < pool_sec_shares:
                exchange.deposit_security(self.pool_account_id, sid, pool_sec_shares - p_sec)
            self.sec_debt_shares.setdefault(sym, 0)
            self.short_credit_base_micro.setdefault(sym, 0)
            self.avg_entry_px_tick.setdefault(sym, 0)

        # Cancel any resting orders of player before resetting player capital
        for o in exchange.list_open_orders(account_id=self.player_account_id, limit=500):
            exchange.cancel_order(int(o["order_id"]), 0)

        # Return any player securities to Margin Pool so player starts flat
        for sid in range(len(exchange.id_to_sym)):
            q_avail = exchange.get_sec_available(self.player_account_id, sid)
            if q_avail > 0:
                exchange.transfer_security(self.player_account_id, self.pool_account_id, sid, q_avail)

        # Align player cash exactly to `self.initial_cash_micro` via Pool transfer
        cur_cash = exchange.get_cash_available(self.player_account_id)
        if cur_cash > self.initial_cash_micro:
            exchange.transfer_cash(
                self.player_account_id, self.pool_account_id, cur_cash - self.initial_cash_micro
            )
        elif cur_cash < self.initial_cash_micro:
            diff = self.initial_cash_micro - cur_cash
            if exchange.get_cash_available(self.pool_account_id) >= diff:
                exchange.transfer_cash(self.pool_account_id, self.player_account_id, diff)
            else:
                exchange.deposit_cash(self.player_account_id, diff)

        self.cash_debt_micro = 0
        self.accrued_interest_micro = 0
        self.credit_base_micro = 0
        for sym in self.sec_debt_shares:
            self.sec_debt_shares[sym] = 0
            self.short_credit_base_micro[sym] = 0
            self.avg_entry_px_tick[sym] = 0

        self.total_borrowed_cash_micro = 0
        self.total_repaid_cash_micro = 0
        self.total_interest_paid_micro = 0
        self.total_exchange_fee_micro = 0
        self.total_adverse_slippage_micro = 0
        self.total_signed_slippage_micro = 0
        self.maker_fill_count = 0
        self.taker_fill_count = 0
        self.risk_state = MarginRiskState.NORMAL
        self.liquidation_events.clear()
        self.fill_records.clear()
        self.equity_curve_micro = [self.initial_cash_micro]

    # ------------------------------------------------------------------
    # Leverage Control & Margin Math (100% int64)
    # ------------------------------------------------------------------
    def unlock_leverage(self, lev: int) -> None:
        if lev in VALID_LEVERAGES:
            self.unlocked_leverages.add(lev)

    def _mark_price_tick(self, exchange: FastClearingExchange, sid: int) -> int:
        snap = exchange.snapshot_l2(sid, 1)
        bids = snap["bids"]
        asks = snap["asks"]
        if bids and asks:
            return (int(bids[0][0]) + int(asks[0][0])) // 2
        return int(snap["last_price_tick"])

    def _gross_exposure_and_orders_micro(self, exchange: FastClearingExchange) -> tuple[int, int, bool]:
        pos_gross = 0
        has_pos_or_debt = self.cash_debt_micro > 0 or self.accrued_interest_micro > 0
        for sid, sym in enumerate(exchange.id_to_sym):
            tot_q = exchange.get_sec_available(self.player_account_id, sid) + exchange.get_sec_frozen(
                self.player_account_id, sid
            )
            short_q = self.sec_debt_shares.get(sym, 0)
            mpx = self._mark_price_tick(exchange, sid)
            if tot_q > 0:
                has_pos_or_debt = True
                pos_gross = check_i64(pos_gross + calc_notional_micro(mpx, tot_q), "pos_gross")
            if short_q > 0:
                has_pos_or_debt = True
                pos_gross = check_i64(pos_gross + calc_notional_micro(mpx, short_q), "short_gross")

        open_orders = exchange.list_open_orders(account_id=self.player_account_id, limit=500)
        order_notional = 0
        for o in open_orders:
            has_pos_or_debt = True
            if o["side"] == "BUY":
                order_notional = check_i64(order_notional + int(o["frozen_cash_micro"]), "order_notional")
            else:
                sid = int(o["sym_id"])
                mpx = self._mark_price_tick(exchange, sid)
                order_notional = check_i64(
                    order_notional + calc_notional_micro(mpx, int(o["open_qty"])), "order_notional_s"
                )
        return pos_gross, order_notional, has_pos_or_debt

    def set_leverage(self, exchange: FastClearingExchange, new_leverage: int) -> int:
        if new_leverage not in VALID_LEVERAGES:
            raise ValueError(f"不支持的杠杆档位 {new_leverage}x，可选档位：{VALID_LEVERAGES}")
        if new_leverage not in self.unlocked_leverages:
            raise ValueError(f"{new_leverage}x 杠杆尚未解锁，请先完成新手 Maker 任务解锁高倍杠杆")
        if new_leverage == self.leverage:
            return self.leverage

        if new_leverage < self.leverage:
            snap = self.snapshot(exchange)
            pos_gross, order_notional, has_active = self._gross_exposure_and_orders_micro(exchange)
            if has_active:
                if new_leverage == 1 and snap.total_liabilities_micro > 0:
                    raise ValueError("当前存在融资/融券负债，无法切换回 1x 全额现钞模式")
                # Count unfrozen open BUY orders on top of existing holdings (avoid double-counting frozen sell shares)
                open_buy_frozen = exchange.get_cash_frozen(self.player_account_id)
                total_committed = check_i64(pos_gross + open_buy_frozen, "total_committed")
                max_allowed = check_i64(max(0, snap.net_equity_micro) * new_leverage, "max_allowed")
                if total_committed > max_allowed:
                    raise ValueError(
                        f"存在未平仓头寸或未成交挂单，降至 {new_leverage}x 所需保证金不足"
                    )
                if snap.maint_ratio_ppm is not None and snap.maint_ratio_ppm < MAINT_HEALTHY_PPM:
                    raise ValueError("当前维持担保比例低于 150%，禁止下调杠杆档位")
        self.leverage = new_leverage
        return self.leverage

    def auto_repay(self, exchange: FastClearingExchange) -> tuple[int, int]:
        """Automatically sweep excess player cash/shares back to Margin Pool (#0)."""
        repaid_cash = 0
        repaid_sec = 0

        # 1. Return borrowed securities first whenever player holds available shares and owes shares
        for sid, sym in enumerate(exchange.id_to_sym):
            owed_sh = self.sec_debt_shares.get(sym, 0)
            if owed_sh <= 0:
                continue
            avail_sh = exchange.get_sec_available(self.player_account_id, sid)
            if avail_sh <= 0:
                continue
            ret_sh = min(avail_sh, owed_sh)
            exchange.transfer_security(self.player_account_id, self.pool_account_id, sid, ret_sh)
            old_base = self.short_credit_base_micro.get(sym, 0)
            new_owed = owed_sh - ret_sh
            self.sec_debt_shares[sym] = new_owed
            if new_owed == 0:
                self.short_credit_base_micro[sym] = 0
                self.avg_entry_px_tick[sym] = 0
            elif old_base > 0:
                self.short_credit_base_micro[sym] = muldiv64_ceil(old_base, new_owed, owed_sh)
            repaid_sec += ret_sh

        # 2. Repay accrued interest and cash principal only when no short stock debt holds cash collateral
        any_short_debt = any(v > 0 for v in self.sec_debt_shares.values())
        if not any_short_debt:
            avail_cash = exchange.get_cash_available(self.player_account_id)
            if avail_cash > 0 and self.accrued_interest_micro > 0:
                pay_int = min(avail_cash, self.accrued_interest_micro)
                exchange.transfer_cash(self.player_account_id, self.pool_account_id, pay_int)
                self.accrued_interest_micro -= pay_int
                self.total_interest_paid_micro = check_i64(
                    self.total_interest_paid_micro + pay_int, "total_interest_paid_micro"
                )
                avail_cash -= pay_int
                repaid_cash += pay_int

            if avail_cash > 0 and self.cash_debt_micro > 0:
                old_debt = self.cash_debt_micro
                pay_prin = min(avail_cash, old_debt)
                exchange.transfer_cash(self.player_account_id, self.pool_account_id, pay_prin)
                new_debt = old_debt - pay_prin
                self.cash_debt_micro = new_debt
                if new_debt == 0:
                    self.credit_base_micro = 0
                elif self.credit_base_micro > 0:
                    self.credit_base_micro = muldiv64_ceil(self.credit_base_micro, new_debt, old_debt)
                self.total_repaid_cash_micro = check_i64(
                    self.total_repaid_cash_micro + pay_prin, "total_repaid_cash_micro"
                )
                repaid_cash += pay_prin

        return repaid_cash, repaid_sec

    def accrue_step_interest(self, exchange: FastClearingExchange) -> int:
        """Accrue integer `CashMicro` financing interest on active liabilities and settle if cash available."""
        if self.step_interest_ppm <= 0:
            return 0
        short_liab = 0
        for sid, sym in enumerate(exchange.id_to_sym):
            sq = self.sec_debt_shares.get(sym, 0)
            if sq > 0:
                short_liab = check_i64(
                    short_liab + calc_notional_micro(self._mark_price_tick(exchange, sid), sq),
                    "short_liab",
                )
        debt_base = check_i64(self.cash_debt_micro + short_liab, "debt_base")
        if debt_base <= 0:
            return 0
        interest_delta = muldiv64_ceil(debt_base, self.step_interest_ppm, PPM_SCALE)
        self.accrued_interest_micro = check_i64(
            self.accrued_interest_micro + interest_delta, "accrued_interest_micro"
        )
        # Immediately settle accrued interest via double-entry transfer if player holds free cash
        avail_cash = exchange.get_cash_available(self.player_account_id)
        any_short_debt = short_liab > 0
        if avail_cash > 0 and not any_short_debt and self.accrued_interest_micro > 0:
            pay_int = min(avail_cash, self.accrued_interest_micro)
            exchange.transfer_cash(self.player_account_id, self.pool_account_id, pay_int)
            self.accrued_interest_micro -= pay_int
            self.total_interest_paid_micro = check_i64(
                self.total_interest_paid_micro + pay_int, "total_interest_paid_micro"
            )
        return interest_delta

    # ------------------------------------------------------------------
    # Real-Time Margin Ratio & Estimated Liquidation Price
    # ------------------------------------------------------------------
    def snapshot(self, exchange: FastClearingExchange, active_symbol: str = "000001.SZ") -> MarginSnapshot:
        if active_symbol not in exchange.sym_to_id and exchange.id_to_sym:
            active_symbol = exchange.id_to_sym[0]

        cash_avail = exchange.get_cash_available(self.player_account_id)
        cash_frozen = exchange.get_cash_frozen(self.player_account_id)

        pos_mkt_micro = 0
        short_liab_micro = 0
        total_short_credit_base = 0
        active_net_qty = 0
        other_net_micro = cash_avail + cash_frozen - self.cash_debt_micro - self.accrued_interest_micro

        for sid, sym in enumerate(exchange.id_to_sym):
            avail_q = exchange.get_sec_available(self.player_account_id, sid)
            froz_q = exchange.get_sec_frozen(self.player_account_id, sid)
            tot_q = avail_q + froz_q
            short_q = self.sec_debt_shares.get(sym, 0)
            mpx = self._mark_price_tick(exchange, sid)

            sym_long_val = calc_notional_micro(mpx, tot_q) if tot_q > 0 else 0
            sym_short_val = calc_notional_micro(mpx, short_q) if short_q > 0 else 0

            pos_mkt_micro = check_i64(pos_mkt_micro + sym_long_val, "pos_mkt_micro")
            short_liab_micro = check_i64(short_liab_micro + sym_short_val, "short_liab_micro")
            total_short_credit_base = check_i64(
                total_short_credit_base + self.short_credit_base_micro.get(sym, 0),
                "total_short_credit_base",
            )

            if sym == active_symbol:
                active_net_qty = tot_q - short_q
            else:
                other_net_micro = check_i64(
                    other_net_micro + sym_long_val - sym_short_val, "other_net_micro"
                )

        total_assets_micro = check_i64(cash_avail + cash_frozen + pos_mkt_micro, "total_assets_micro")
        total_liabilities_micro = check_i64(
            self.cash_debt_micro + self.accrued_interest_micro + short_liab_micro,
            "total_liabilities_micro",
        )
        net_equity_micro = total_assets_micro - total_liabilities_micro
        eff_credit_base = check_i64(self.credit_base_micro + total_short_credit_base, "eff_credit_base")

        maint_ratio_ppm: int | None = None
        raw_asset_to_debt_ppm: int | None = None
        if total_liabilities_micro > 0:
            raw_asset_to_debt_ppm = (total_assets_micro * PPM_SCALE) // total_liabilities_micro
            if eff_credit_base <= 0:
                eff_mult = max(1, self.leverage - 1)
                eff_credit_base = max(1, muldiv64_ceil(total_liabilities_micro, 1, eff_mult))
            numer = eff_credit_base + net_equity_micro
            if numer <= 0:
                maint_ratio_ppm = 0
            else:
                maint_ratio_ppm = (numer * PPM_SCALE) // eff_credit_base

        # Determine risk state
        if total_liabilities_micro == 0 and net_equity_micro < cash_from_str("1500.000000") and self.liquidation_events:
            risk_state = MarginRiskState.BANKRUPT
        elif net_equity_micro <= 0 and (total_liabilities_micro > 0 or self.liquidation_events):
            risk_state = MarginRiskState.BANKRUPT
        elif maint_ratio_ppm is not None and maint_ratio_ppm < FORCED_LIQUIDATION_PPM:
            risk_state = MarginRiskState.FORCED_LIQUIDATION
        elif maint_ratio_ppm is not None and maint_ratio_ppm < MARGIN_CALL_PPM:
            risk_state = MarginRiskState.MARGIN_CALL
        else:
            risk_state = MarginRiskState.NORMAL

        # Estimate liquidation price tick on `active_symbol`
        est_liq_tick: int | None = None
        safe_dist_bps: int | None = None
        if total_liabilities_micro > 0 and active_net_qty != 0 and active_symbol in exchange.sym_to_id:
            sid = exchange.sym_to_id[active_symbol]
            snap_l2 = exchange.snapshot_l2(sid, 1)
            tick_step = max(1, int(snap_l2["tick_step"]))
            mpx = self._mark_price_tick(exchange, sid)
            req_maint_eq = muldiv64_ceil(eff_credit_base, LIQUIDATION_BUFFER_PPM, PPM_SCALE)

            if active_net_qty > 0:
                needed_pos_val = req_maint_eq - other_net_micro
                if needed_pos_val <= 0:
                    est_liq_tick = 0
                else:
                    denom = active_net_qty * 100
                    raw_tick = (needed_pos_val + denom - 1) // denom
                    est_liq_tick = ((raw_tick + tick_step - 1) // tick_step) * tick_step
                if est_liq_tick is not None and mpx > 0:
                    diff_tick = max(0, mpx - est_liq_tick)
                    safe_dist_bps = (diff_tick * 10_000) // mpx
            else:
                short_q = -active_net_qty
                max_short_val = other_net_micro - req_maint_eq
                if max_short_val <= 0:
                    est_liq_tick = 0
                else:
                    denom = short_q * 100
                    raw_tick = max_short_val // denom
                    est_liq_tick = (raw_tick // tick_step) * tick_step
                if est_liq_tick is not None and mpx > 0:
                    diff_tick = max(0, est_liq_tick - mpx)
                    safe_dist_bps = (diff_tick * 10_000) // mpx

        pos_gross, _, _ = self._gross_exposure_and_orders_micro(exchange)
        open_buy_frozen = cash_frozen
        max_bp = max(0, net_equity_micro) * self.leverage
        avail_bp = max(0, max_bp - pos_gross - open_buy_frozen)

        return MarginSnapshot(
            leverage=self.leverage,
            unlocked_leverages=tuple(sorted(self.unlocked_leverages)),
            cash_avail_micro=cash_avail,
            cash_frozen_micro=cash_frozen,
            position_market_value_micro=pos_mkt_micro,
            short_liability_micro=short_liab_micro,
            cash_debt_micro=self.cash_debt_micro,
            accrued_interest_micro=self.accrued_interest_micro,
            total_assets_micro=total_assets_micro,
            total_liabilities_micro=total_liabilities_micro,
            net_equity_micro=net_equity_micro,
            credit_base_micro=eff_credit_base,
            maint_ratio_ppm=maint_ratio_ppm,
            raw_asset_to_debt_ppm=raw_asset_to_debt_ppm,
            risk_state=risk_state,
            estimated_liq_price_tick=est_liq_tick,
            safe_distance_bps=safe_dist_bps,
            max_buying_power_micro=max_bp,
            available_buying_power_micro=avail_bp,
            active_symbol=active_symbol,
            net_position_qty=active_net_qty,
            avg_entry_px_tick=self.avg_entry_px_tick.get(active_symbol, 0),
        )

    # ------------------------------------------------------------------
    # Leveraged Order Submission & Fill Attribution
    # ------------------------------------------------------------------
    def _extract_order_fills(
        self,
        events: list[tuple[Any, ...]],
        target_order_id: int,
    ) -> list[tuple[int, int, bool]]:
        """Extract `(price_tick, qty, is_maker)` fills for `target_order_id` from drained Cython ring events."""
        fills: list[tuple[int, int, bool]] = []
        for ev in events:
            # Event tuple: (seq_id, ts_ns, event_type, sym_id, order_id, maker_order_id, acc, maker_acc, side, px, qty, reason)
            ev_type = int(ev[2])
            if ev_type != 2:  # 2 == TRADE
                continue
            taker_oid = int(ev[4])
            maker_oid = int(ev[5])
            px_tick = int(ev[9])
            qty = int(ev[10])
            if taker_oid == target_order_id:
                fills.append((px_tick, qty, False))
            elif maker_oid == target_order_id:
                fills.append((px_tick, qty, True))
        return fills

    def ingest_passive_player_fills(self, events: list[tuple[Any, ...]], id_to_sym: list[str]) -> None:
        """Attribute passive Maker fills of resting player orders drained during background market steps."""
        for ev in events:
            if int(ev[2]) != 2:
                continue
            maker_acc = int(ev[7])
            if maker_acc != self.player_account_id:
                continue
            sid = int(ev[3])
            sym = id_to_sym[sid] if 0 <= sid < len(id_to_sym) else "000001.SZ"
            taker_side = int(ev[8])
            # Maker side is opposite to taker_side (1=BUY, 2=SELL)
            maker_is_buy = taker_side == 2
            px_tick = int(ev[9])
            qty = int(ev[10])
            notional = calc_notional_micro(px_tick, qty)
            fee = calc_fee_micro(notional, 100)  # maker_fee_ppm = 100
            self.total_exchange_fee_micro = check_i64(self.total_exchange_fee_micro + fee, "fee")
            self.maker_fill_count += 1
            self._update_entry_cost(sym, "BUY" if maker_is_buy else "SELL", px_tick, qty)
            self.fill_records.append(
                FillAttributionRecord(
                    order_id=int(ev[5]),
                    symbol=sym,
                    side="BUY" if maker_is_buy else "SELL",
                    qty=qty,
                    decision_px_tick=px_tick,
                    avg_fill_px_tick=px_tick,
                    worst_fill_px_tick=px_tick,
                    fee_micro=fee,
                    slippage_micro=0,
                    is_maker=True,
                    is_forced_liquidation=False,
                    ts_ns=int(ev[1]),
                )
            )

    def _update_entry_cost(self, symbol: str, side_str: str, fill_px_tick: int, fill_qty: int) -> None:
        if fill_qty <= 0:
            return
        cur = self.avg_entry_px_tick.get(symbol, 0)
        if cur <= 0:
            self.avg_entry_px_tick[symbol] = fill_px_tick
        else:
            # Smooth weighted update
            self.avg_entry_px_tick[symbol] = (cur + fill_px_tick) // 2 if side_str == "BUY" else cur

    def submit_leveraged_order(
        self,
        exchange: FastClearingExchange,
        oid_gen: Callable[[], int],
        *,
        symbol: str,
        side: Side,
        order_type: OrderType,
        tif: TimeInForce,
        price_tick: int,
        qty: int,
        ts_ns: int,
        drain_events_cb: Callable[[], list[tuple[Any, ...]]] | None = None,
    ) -> MarginOrderOutcome:
        """Submit a player order with automatic double-entry cash/security borrowing & repayment."""
        if qty <= 0 or qty % 100 != 0:
            raise ValueError("委托数量须为 100 股的整数倍")
        if symbol not in exchange.sym_to_id:
            raise ValueError(f"未知标的 {symbol!r}")
        if self.risk_state == MarginRiskState.BANKRUPT:
            raise ValueError("账户已触发破产保护，请使用后悔药读档或重新开始章节")

        sid = exchange.sym_to_id[symbol]
        snap_l2 = exchange.snapshot_l2(sid, 5)
        upper_px = int(snap_l2["upper_limit_tick"])
        lower_px = int(snap_l2["lower_limit_tick"])
        decision_px = self._mark_price_tick(exchange, sid)

        if order_type != OrderType.MARKET_5LVL_IOC:
            if price_tick < lower_px or price_tick > upper_px:
                raise ValueError("委托价格超出涨跌停价格笼子范围")

        m_snap = self.snapshot(exchange, active_symbol=symbol)
        borrowed_cash = 0
        borrowed_sec = 0

        if side == Side.BUY:
            # Estimate effective execution notional for buying-power check
            est_px = (
                (int(snap_l2["asks"][0][0]) if snap_l2["asks"] else decision_px)
                if order_type == OrderType.MARKET_5LVL_IOC
                else price_tick
            )
            est_notional = calc_worst_freeze_micro(est_px, qty, 250)
            freeze_px = upper_px if order_type == OrderType.MARKET_5LVL_IOC else price_tick
            req_freeze = calc_worst_freeze_micro(freeze_px, qty, 250)

            # Covering an existing short position does not consume fresh buying power
            covering_short = min(qty, self.sec_debt_shares.get(symbol, 0))
            fresh_qty = qty - covering_short
            if fresh_qty > 0:
                fresh_notional = calc_worst_freeze_micro(est_px, fresh_qty, 250)
                if fresh_notional > m_snap.available_buying_power_micro:
                    raise ValueError(
                        f"可用杠杆购买力不足（当前 {self.leverage}x 可用购买力 {cash_to_str(m_snap.available_buying_power_micro)} 元）"
                    )

            avail_cash = exchange.get_cash_available(self.player_account_id)
            if req_freeze > avail_cash:
                if self.leverage == 1 and covering_short == 0:
                    raise ValueError("1x 现钞模式下可用资金不足，请调高杠杆或减少委托数量")
                shortfall = req_freeze - avail_cash
                pool_avail = exchange.get_cash_available(self.pool_account_id)
                if pool_avail < shortfall:
                    raise ValueError("融资资金池可用额度不足")
                exchange.transfer_cash(self.pool_account_id, self.player_account_id, shortfall)
                self.cash_debt_micro = check_i64(self.cash_debt_micro + shortfall, "cash_debt_micro")
                eff_mult = max(1, self.leverage - 1)
                self.credit_base_micro = check_i64(
                    self.credit_base_micro + muldiv64_ceil(shortfall, 1, eff_mult),
                    "credit_base_micro",
                )
                self.total_borrowed_cash_micro = check_i64(
                    self.total_borrowed_cash_micro + shortfall, "total_borrowed_cash_micro"
                )
                borrowed_cash = shortfall
        else:
            # Side.SELL: sell owned shares first; borrow shares for margin short if leverage > 1
            avail_sec = exchange.get_sec_available(self.player_account_id, sid)
            if qty > avail_sec:
                if self.leverage == 1:
                    raise ValueError("1x 现钞模式下持仓不足，开启 5x+ 杠杆可进行融券做空")
                short_qty = qty - avail_sec
                est_px = (
                    (int(snap_l2["bids"][0][0]) if snap_l2["bids"] else decision_px)
                    if order_type == OrderType.MARKET_5LVL_IOC
                    else price_tick
                )
                short_notional = calc_notional_micro(est_px, short_qty)
                if short_notional > m_snap.available_buying_power_micro:
                    raise ValueError("融券做空所需杠杆保证金不足")
                if self.cash_debt_micro > 0:
                    raise ValueError("当前持有融资多头负债，请先平多头仓位再反手融券做空")
                pool_sec = exchange.get_sec_available(self.pool_account_id, sid)
                if pool_sec < short_qty:
                    raise ValueError("融券池可借券源不足")
                exchange.transfer_security(self.pool_account_id, self.player_account_id, sid, short_qty)
                self.sec_debt_shares[symbol] = self.sec_debt_shares.get(symbol, 0) + short_qty
                eff_mult = max(1, self.leverage - 1)
                self.short_credit_base_micro[symbol] = check_i64(
                    self.short_credit_base_micro.get(symbol, 0)
                    + muldiv64_ceil(short_notional, 1, eff_mult),
                    "short_credit_base_micro",
                )
                borrowed_sec = short_qty

        oid = oid_gen()
        eff_tif = TimeInForce.IOC if order_type == OrderType.MARKET_5LVL_IOC else tif
        eff_px = 0 if order_type == OrderType.MARKET_5LVL_IOC else price_tick

        rc = exchange.submit_order(
            oid,
            self.player_account_id,
            sid,
            int(side),
            int(order_type),
            int(eff_tif),
            eff_px,
            qty,
            int(STPMode.CANCEL_OLDEST),
            ts_ns,
        )

        events = drain_events_cb() if drain_events_cb is not None else []
        fills = self._extract_order_fills(events, oid)

        filled_qty = 0
        notional_sum = 0
        fee_sum = 0
        signed_slip_sum = 0
        worst_px = decision_px
        any_maker = False

        for f_px, f_qty, is_maker in fills:
            filled_qty += f_qty
            f_notional = calc_notional_micro(f_px, f_qty)
            notional_sum += f_notional
            f_fee = calc_fee_micro(f_notional, 100 if is_maker else 250)
            fee_sum += f_fee
            if side == Side.BUY:
                slip = (f_px - decision_px) * f_qty * 100
                worst_px = max(worst_px, f_px)
            else:
                slip = (decision_px - f_px) * f_qty * 100
                worst_px = min(worst_px, f_px)
            signed_slip_sum += slip
            if is_maker:
                any_maker = True
                self.maker_fill_count += 1
            else:
                self.taker_fill_count += 1

        if filled_qty > 0:
            avg_px = notional_sum // (filled_qty * 100)
            self.total_exchange_fee_micro = check_i64(self.total_exchange_fee_micro + fee_sum, "total_fee")
            self.total_signed_slippage_micro = check_i64(
                self.total_signed_slippage_micro + signed_slip_sum, "signed_slip"
            )
            if signed_slip_sum > 0:
                self.total_adverse_slippage_micro = check_i64(
                    self.total_adverse_slippage_micro + signed_slip_sum, "adverse_slip"
                )
            self._update_entry_cost(symbol, "BUY" if side == Side.BUY else "SELL", avg_px, filled_qty)
            self.fill_records.append(
                FillAttributionRecord(
                    order_id=oid,
                    symbol=symbol,
                    side="BUY" if side == Side.BUY else "SELL",
                    qty=filled_qty,
                    decision_px_tick=decision_px,
                    avg_fill_px_tick=avg_px,
                    worst_fill_px_tick=worst_px,
                    fee_micro=fee_sum,
                    slippage_micro=signed_slip_sum,
                    is_maker=any_maker,
                    is_forced_liquidation=False,
                    ts_ns=ts_ns,
                )
            )
        else:
            avg_px = 0

        # Auto-repay any unused freeze buffer (e.g. from MARKET_5LVL_IOC or rejected/cancelled IOC) or sale proceeds
        repaid_cash, repaid_sec = self.auto_repay(exchange)

        # Reset entry price when flat
        rem_pos = exchange.get_sec_available(self.player_account_id, sid) + exchange.get_sec_frozen(
            self.player_account_id, sid
        )
        if rem_pos == 0 and self.sec_debt_shares.get(symbol, 0) == 0:
            self.avg_entry_px_tick[symbol] = 0

        accepted = rc in (1, 2, 3, 4)
        reject_map = {
            5: "POST_ONLY_WOULD_CROSS_MAKER_GUARD",
            6: "FOK_INSUFFICIENT_LIQUIDITY_ROLLBACK",
            10: "INSUFFICIENT_FUNDS_OR_POSITION",
            11: "PRICE_OUT_OF_CAGE",
        }
        return MarginOrderOutcome(
            accepted=accepted,
            return_code=rc,
            order_id=oid,
            reject_reason="" if accepted else reject_map.get(rc, f"REJECT_CODE_{rc}"),
            borrowed_cash_micro=borrowed_cash,
            borrowed_sec_qty=borrowed_sec,
            repaid_cash_micro=repaid_cash,
            repaid_sec_qty=repaid_sec,
            filled_qty=filled_qty,
            avg_fill_px_tick=avg_px,
            fee_micro=fee_sum,
            slippage_micro=signed_slip_sum,
            is_maker_fill=any_maker,
        )

    def cancel_player_order(self, exchange: FastClearingExchange, order_id: int, ts_ns: int) -> bool:
        rc = exchange.cancel_order(order_id, ts_ns)
        self.auto_repay(exchange)
        return rc == 0 or rc is True

    # ------------------------------------------------------------------
    # Real-Time Risk Evaluation & 5-Level Forced Liquidation
    # ------------------------------------------------------------------
    def check_and_enforce_risk(
        self,
        exchange: FastClearingExchange,
        oid_gen: Callable[[], int],
        ts_ns: int,
        *,
        active_symbol: str = "000001.SZ",
        drain_events_cb: Callable[[], list[tuple[Any, ...]]] | None = None,
    ) -> tuple[MarginSnapshot, LiquidationEvent | None]:
        """Evaluate Maintenance Margin Ratio and execute real `MARKET_5LVL_IOC` liquidation if `< 110%`."""
        self.auto_repay(exchange)
        snap = self.snapshot(exchange, active_symbol=active_symbol)
        self.risk_state = snap.risk_state

        liq_event: LiquidationEvent | None = None
        if snap.maint_ratio_ppm is not None and snap.maint_ratio_ppm < FORCED_LIQUIDATION_PPM:
            liq_event = self._execute_forced_liquidation(
                exchange=exchange,
                oid_gen=oid_gen,
                ts_ns=ts_ns,
                trigger_ratio_ppm=snap.maint_ratio_ppm,
                active_symbol=active_symbol,
                drain_events_cb=drain_events_cb,
            )
            snap = self.snapshot(exchange, active_symbol=active_symbol)
            self.risk_state = snap.risk_state

        self.equity_curve_micro.append(max(0, snap.net_equity_micro))
        if len(self.equity_curve_micro) > 4096:
            self.equity_curve_micro = self.equity_curve_micro[-4096:]
        return snap, liq_event

    def _execute_forced_liquidation(
        self,
        exchange: FastClearingExchange,
        oid_gen: Callable[[], int],
        ts_ns: int,
        trigger_ratio_ppm: int,
        active_symbol: str,
        drain_events_cb: Callable[[], list[tuple[Any, ...]]] | None = None,
    ) -> LiquidationEvent:
        """Cancel all active player orders, then sweep the real LOB with `MARKET_5LVL_IOC` orders."""
        # 1. Cancel every active resting order of Player (#1)
        open_orders = exchange.list_open_orders(account_id=self.player_account_id, limit=500)
        cancelled_cnt = 0
        for o in open_orders:
            exchange.cancel_order(int(o["order_id"]), ts_ns)
            cancelled_cnt += 1
        if drain_events_cb is not None:
            drain_events_cb()
        self.auto_repay(exchange)

        liq_oids: list[int] = []
        total_liq_qty = 0
        total_slip_micro = 0
        total_fee_micro = 0
        liq_side_str = "SELL"
        primary_sym = active_symbol
        decision_px_primary = 0
        worst_px_primary = 0

        # 2. Liquidate long positions across all symbols via real `MARKET_5LVL_IOC` sweeps (up to 4 sweeps for 10+ levels)
        for sid, sym in enumerate(exchange.id_to_sym):
            avail_q = exchange.get_sec_available(self.player_account_id, sid)
            if avail_q > 0:
                primary_sym = sym
                liq_side_str = "SELL"
                decision_px = self._mark_price_tick(exchange, sid)
                decision_px_primary = decision_px
                worst_px_primary = decision_px

                for sweep_idx in range(4):
                    rem_q = exchange.get_sec_available(self.player_account_id, sid)
                    if rem_q <= 0:
                        break
                    snap_l2 = exchange.snapshot_l2(sid, 1)
                    if not snap_l2["bids"]:
                        break
                    oid = oid_gen()
                    liq_oids.append(oid)
                    exchange.submit_order(
                        oid,
                        self.player_account_id,
                        sid,
                        int(Side.SELL),
                        int(OrderType.MARKET_5LVL_IOC),
                        int(TimeInForce.IOC),
                        0,
                        rem_q,
                        int(STPMode.CANCEL_OLDEST),
                        ts_ns + sweep_idx + 1,
                    )
                    evs = drain_events_cb() if drain_events_cb is not None else []
                    fills = self._extract_order_fills(evs, oid)
                    if not fills:
                        break
                    for f_px, f_qty, _ in fills:
                        total_liq_qty += f_qty
                        f_notional = calc_notional_micro(f_px, f_qty)
                        f_fee = calc_fee_micro(f_notional, 250)
                        slip = max(0, (decision_px - f_px) * f_qty * 100)
                        total_fee_micro += f_fee
                        total_slip_micro += slip
                        worst_px_primary = min(worst_px_primary, f_px)

            # 3. Cover any margin short positions via real `MARKET_5LVL_IOC` BUY sweeps
            owed_sh = self.sec_debt_shares.get(sym, 0)
            if owed_sh > 0:
                primary_sym = sym
                liq_side_str = "BUY"
                decision_px = self._mark_price_tick(exchange, sid)
                decision_px_primary = decision_px
                worst_px_primary = decision_px
                upper_px = int(exchange.snapshot_l2(sid, 1)["upper_limit_tick"])

                for sweep_idx in range(4):
                    rem_short = self.sec_debt_shares.get(sym, 0)
                    if rem_short <= 0:
                        break
                    snap_l2 = exchange.snapshot_l2(sid, 1)
                    if not snap_l2["asks"]:
                        break
                    req_freeze = calc_worst_freeze_micro(upper_px, rem_short, 250)
                    avail_c = exchange.get_cash_available(self.player_account_id)
                    temp_adv = 0
                    if avail_c < req_freeze:
                        temp_adv = req_freeze - avail_c
                        pool_c = exchange.get_cash_available(self.pool_account_id)
                        temp_adv = min(temp_adv, pool_c)
                        if temp_adv > 0:
                            exchange.transfer_cash(self.pool_account_id, self.player_account_id, temp_adv)
                            self.cash_debt_micro += temp_adv

                    oid = oid_gen()
                    liq_oids.append(oid)
                    exchange.submit_order(
                        oid,
                        self.player_account_id,
                        sid,
                        int(Side.BUY),
                        int(OrderType.MARKET_5LVL_IOC),
                        int(TimeInForce.IOC),
                        0,
                        rem_short,
                        int(STPMode.CANCEL_OLDEST),
                        ts_ns + 10 + sweep_idx,
                    )
                    evs = drain_events_cb() if drain_events_cb is not None else []
                    fills = self._extract_order_fills(evs, oid)
                    self.auto_repay(exchange)
                    if not fills:
                        break
                    for f_px, f_qty, _ in fills:
                        total_liq_qty += f_qty
                        f_notional = calc_notional_micro(f_px, f_qty)
                        f_fee = calc_fee_micro(f_notional, 250)
                        slip = max(0, (f_px - decision_px) * f_qty * 100)
                        total_fee_micro += f_fee
                        total_slip_micro += slip
                        worst_px_primary = max(worst_px_primary, f_px)

        self.auto_repay(exchange)

        if total_liq_qty > 0:
            self.total_exchange_fee_micro = check_i64(
                self.total_exchange_fee_micro + total_fee_micro, "liq_fee"
            )
            self.total_adverse_slippage_micro = check_i64(
                self.total_adverse_slippage_micro + total_slip_micro, "liq_slip"
            )
            self.total_signed_slippage_micro = check_i64(
                self.total_signed_slippage_micro + total_slip_micro, "liq_signed_slip"
            )
            self.taker_fill_count += len(liq_oids)
            self.fill_records.append(
                FillAttributionRecord(
                    order_id=liq_oids[-1] if liq_oids else 0,
                    symbol=primary_sym,
                    side=liq_side_str,
                    qty=total_liq_qty,
                    decision_px_tick=decision_px_primary,
                    avg_fill_px_tick=worst_px_primary,
                    worst_fill_px_tick=worst_px_primary,
                    fee_micro=total_fee_micro,
                    slippage_micro=total_slip_micro,
                    is_maker=False,
                    is_forced_liquidation=True,
                    ts_ns=ts_ns,
                )
            )

        # Reset leverage to 1x after forced liquidation & check residual bad debt
        self.leverage = 1
        post_snap = self.snapshot(exchange, active_symbol=primary_sym)
        unpaid_debt = post_snap.total_liabilities_micro
        if unpaid_debt > 0 and post_snap.cash_avail_micro == 0 and post_snap.position_market_value_micro == 0:
            # Write off bad debt register while keeping physical Cython ledger strictly zero-drift!
            self.cash_debt_micro = 0
            self.accrued_interest_micro = 0
            self.credit_base_micro = 0
            for k in self.sec_debt_shares:
                self.sec_debt_shares[k] = 0
                self.short_credit_base_micro[k] = 0
        self.avg_entry_px_tick[primary_sym] = 0

        ev_obj = LiquidationEvent(
            ts_ns=ts_ns,
            symbol=primary_sym,
            trigger_maint_ratio_ppm=trigger_ratio_ppm,
            cancelled_orders=cancelled_cnt,
            liquidation_order_ids=liq_oids,
            liquidated_qty=total_liq_qty,
            side=liq_side_str,
            decision_px_tick=decision_px_primary,
            worst_fill_px_tick=worst_px_primary,
            slippage_loss_micro=total_slip_micro,
            fee_loss_micro=total_fee_micro,
            post_equity_micro=max(0, post_snap.net_equity_micro),
            unpaid_bad_debt_micro=unpaid_debt,
        )
        self.liquidation_events.append(ev_obj)
        return ev_obj

    # ------------------------------------------------------------------
    # State Export / Restore for SL ("后悔药") Fate Checkpoints
    # ------------------------------------------------------------------
    def export_state(self) -> dict[str, Any]:
        return {
            "initial_cash_micro": self.initial_cash_micro,
            "step_interest_ppm": self.step_interest_ppm,
            "leverage": self.leverage,
            "unlocked_leverages": sorted(self.unlocked_leverages),
            "cash_debt_micro": self.cash_debt_micro,
            "accrued_interest_micro": self.accrued_interest_micro,
            "credit_base_micro": self.credit_base_micro,
            "sec_debt_shares": dict(self.sec_debt_shares),
            "short_credit_base_micro": dict(self.short_credit_base_micro),
            "avg_entry_px_tick": dict(self.avg_entry_px_tick),
            "total_borrowed_cash_micro": self.total_borrowed_cash_micro,
            "total_repaid_cash_micro": self.total_repaid_cash_micro,
            "total_interest_paid_micro": self.total_interest_paid_micro,
            "total_exchange_fee_micro": self.total_exchange_fee_micro,
            "total_adverse_slippage_micro": self.total_adverse_slippage_micro,
            "total_signed_slippage_micro": self.total_signed_slippage_micro,
            "maker_fill_count": self.maker_fill_count,
            "taker_fill_count": self.taker_fill_count,
            "risk_state": self.risk_state.value,
            "equity_curve_micro": list(self.equity_curve_micro),
        }

    def restore_state(self, data: dict[str, Any]) -> None:
        self.initial_cash_micro = int(data["initial_cash_micro"])
        self.step_interest_ppm = int(data["step_interest_ppm"])
        self.leverage = int(data["leverage"])
        self.unlocked_leverages = {int(x) for x in data["unlocked_leverages"]}
        self.cash_debt_micro = int(data["cash_debt_micro"])
        self.accrued_interest_micro = int(data["accrued_interest_micro"])
        self.credit_base_micro = int(data["credit_base_micro"])
        self.sec_debt_shares = {str(k): int(v) for k, v in data["sec_debt_shares"].items()}
        self.short_credit_base_micro = {str(k): int(v) for k, v in data["short_credit_base_micro"].items()}
        self.avg_entry_px_tick = {str(k): int(v) for k, v in data["avg_entry_px_tick"].items()}
        self.total_borrowed_cash_micro = int(data["total_borrowed_cash_micro"])
        self.total_repaid_cash_micro = int(data["total_repaid_cash_micro"])
        self.total_interest_paid_micro = int(data["total_interest_paid_micro"])
        self.total_exchange_fee_micro = int(data["total_exchange_fee_micro"])
        self.total_adverse_slippage_micro = int(data["total_adverse_slippage_micro"])
        self.total_signed_slippage_micro = int(data["total_signed_slippage_micro"])
        self.maker_fill_count = int(data["maker_fill_count"])
        self.taker_fill_count = int(data["taker_fill_count"])
        self.risk_state = MarginRiskState(str(data["risk_state"]))
        self.equity_curve_micro = [int(x) for x in data["equity_curve_micro"]]
        self.liquidation_events.clear()
