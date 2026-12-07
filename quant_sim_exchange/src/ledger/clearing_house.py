"""Module 2 Prototype (v0.2): A-Share Upper-Limit Pre-Freeze & Pure Proportional Fee Clearing."""

from __future__ import annotations

from dataclasses import dataclass

from src.core.fixed_point import (
    calc_fee_micro,
    calc_notional_micro,
    calc_worst_freeze_micro,
    check_i64,
)
from src.core.models import (
    JournalBatch,
    JournalLeg,
    OrderCancelEvent,
    OrderCommand,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
    TradeExecution,
)
from src.matching.order_book import ArrayOrderBook


@dataclass(slots=True)
class _OrderEscrow:
    order_id: int
    account_id: int
    symbol: str
    side: Side
    limit_price_tick: int
    open_qty: int
    frozen_cash_micro: int


@dataclass(slots=True, frozen=True)
class OrderSubmitResult:
    accepted: bool
    status: OrderStatus
    reject_reason: str
    effective_command: OrderCommand
    trades: tuple[TradeExecution, ...]
    cancels: tuple[OrderCancelEvent, ...]


class ClearingExchangeEngine:
    """Deterministic single-writer exchange core (v0.2 finalized rules):
    1. A-Share 5-level IOC Market Order: freezes Buy cash at `upper_limit_tick` (涨停价),
       sweeps at most 5 distinct opposite price levels, and auto-cancels/unfreezes remainder.
    2. Pure proportional Maker/Taker fee schedule (`enable_min_commission = False` enforced).
    3. FOK + STP full atomic rollback with complete escrow release.
    """

    def __init__(
        self,
        maker_fee_ppm: int = 100,          # 1.0 bp = 0.01%
        taker_fee_ppm: int = 250,          # 2.5 bps = 0.025%
        enable_min_commission: bool = False,
        record_journal_log: bool = False,
    ) -> None:
        if enable_min_commission:
            raise ValueError(
                "Minimum per-order commission is disabled by architecture specification (pure proportional Maker/Taker fees only)."
            )
        if maker_fee_ppm < 0 or taker_fee_ppm < 0:
            raise ValueError("Proportional Maker/Taker fee rates must be non-negative")

        self.maker_fee_ppm: int = maker_fee_ppm
        self.taker_fee_ppm: int = taker_fee_ppm
        self.max_fee_ppm: int = max(maker_fee_ppm, taker_fee_ppm)
        self.enable_min_commission: bool = False
        self.record_journal_log: bool = record_journal_log

        self.books: dict[str, ArrayOrderBook] = {}
        self._upper_limits: dict[str, int] = {}
        self._lower_limits: dict[str, int] = {}

        # Double-entry balances (signed int64)
        self.cash_available: dict[int, int] = {}
        self.cash_frozen: dict[int, int] = {}
        self.exchange_fee_revenue: int = 0
        self.equity_initial_issuance: int = 0

        self.sec_available: dict[str, dict[int, int]] = {}
        self.sec_frozen: dict[str, dict[int, int]] = {}
        self.sec_initial_custody: dict[str, int] = {}

        self._escrows: dict[int, _OrderEscrow] = {}
        self._seen_order_ids: set[int] = set()
        self.journal_seq: int = 0
        self.journal_log: list[JournalBatch] = []

    def register_symbol(
        self,
        symbol: str,
        lower_limit_tick: int = 90_000,    # e.g., 9.0000 (-10% limit down)
        upper_limit_tick: int = 110_000,   # e.g., 11.0000 (+10% limit up)
        initial_capacity: int = 65_536,
    ) -> None:
        if lower_limit_tick <= 0 or upper_limit_tick < lower_limit_tick:
            raise ValueError("Invalid lower/upper price limit ticks")
        self.books[symbol] = ArrayOrderBook(symbol, initial_capacity=initial_capacity)
        self._lower_limits[symbol] = lower_limit_tick
        self._upper_limits[symbol] = upper_limit_tick
        self.sec_available.setdefault(symbol, {})
        self.sec_frozen.setdefault(symbol, {})
        self.sec_initial_custody.setdefault(symbol, 0)

    def deposit_cash(self, account_id: int, amount_micro: int, ts_ns: int = 0) -> None:
        if amount_micro <= 0:
            raise ValueError("Deposit amount must be positive")
        self.cash_available[account_id] = check_i64(
            self.cash_available.get(account_id, 0) + amount_micro, "cash_available"
        )
        self.cash_frozen.setdefault(account_id, 0)
        self.equity_initial_issuance = check_i64(
            self.equity_initial_issuance - amount_micro, "equity_initial_issuance"
        )
        self._emit_journal(
            "DEPOSIT_CASH",
            account_id,
            "CASH",
            (
                JournalLeg(f"ASSET:USER_AVAILABLE:{account_id}", amount_micro),
                JournalLeg("EQUITY:INITIAL_ISSUANCE", -amount_micro),
            ),
            ts_ns,
        )

    def deposit_security(self, account_id: int, symbol: str, qty: int, ts_ns: int = 0) -> None:
        if qty <= 0:
            raise ValueError("Security deposit qty must be positive")
        if symbol not in self.books:
            raise KeyError(f"Unregistered symbol {symbol!r}")
        self.sec_available[symbol][account_id] = check_i64(
            self.sec_available[symbol].get(account_id, 0) + qty, "sec_available"
        )
        self.sec_frozen[symbol].setdefault(account_id, 0)
        self.sec_initial_custody[symbol] = check_i64(
            self.sec_initial_custody[symbol] - qty, "sec_initial_custody"
        )
        self._emit_journal(
            "DEPOSIT_SEC",
            account_id,
            f"SEC:{symbol}",
            (
                JournalLeg(f"SEC:USER_AVAILABLE:{account_id}:{symbol}", qty),
                JournalLeg(f"SEC:INITIAL_CUSTODY:{symbol}", -qty),
            ),
            ts_ns,
        )

    def transfer_cash(
        self,
        from_account_id: int,
        to_account_id: int,
        amount_micro: int,
        ts_ns: int = 0,
    ) -> None:
        if amount_micro < 0:
            raise ValueError("Transfer amount must be non-negative")
        if amount_micro == 0 or from_account_id == to_account_id:
            return
        avail = self.cash_available.get(from_account_id, 0)
        if avail < amount_micro:
            raise ValueError("Insufficient available cash for transfer")
        self.cash_available[from_account_id] = check_i64(avail - amount_micro, "cash_available_from")
        self.cash_available[to_account_id] = check_i64(
            self.cash_available.get(to_account_id, 0) + amount_micro, "cash_available_to"
        )
        self.cash_frozen.setdefault(to_account_id, 0)
        self._emit_journal(
            "TRANSFER_CASH",
            from_account_id,
            "CASH",
            (
                JournalLeg(f"ASSET:USER_AVAILABLE:{from_account_id}", -amount_micro),
                JournalLeg(f"ASSET:USER_AVAILABLE:{to_account_id}", amount_micro),
            ),
            ts_ns,
        )

    def transfer_security(
        self,
        from_account_id: int,
        to_account_id: int,
        symbol: str,
        qty: int,
        ts_ns: int = 0,
    ) -> None:
        if qty < 0:
            raise ValueError("Transfer qty must be non-negative")
        if symbol not in self.books:
            raise KeyError(f"Unregistered symbol {symbol!r}")
        if qty == 0 or from_account_id == to_account_id:
            return
        avail = self.sec_available[symbol].get(from_account_id, 0)
        if avail < qty:
            raise ValueError("Insufficient available security for transfer")
        self.sec_available[symbol][from_account_id] = check_i64(avail - qty, "sec_available_from")
        self.sec_available[symbol][to_account_id] = check_i64(
            self.sec_available[symbol].get(to_account_id, 0) + qty, "sec_available_to"
        )
        self.sec_frozen[symbol].setdefault(to_account_id, 0)
        self._emit_journal(
            "TRANSFER_SEC",
            from_account_id,
            f"SEC:{symbol}",
            (
                JournalLeg(f"SEC:USER_AVAILABLE:{from_account_id}:{symbol}", -qty),
                JournalLeg(f"SEC:USER_AVAILABLE:{to_account_id}:{symbol}", qty),
            ),
            ts_ns,
        )

    def _emit_journal(
        self,
        ref_type: str,
        ref_id: int,
        unit_domain: str,
        legs: tuple[JournalLeg, ...],
        ts_ns: int,
    ) -> None:
        net = sum(leg.delta_amount for leg in legs)
        if net != 0:
            raise AssertionError(
                f"CRITICAL DOUBLE-ENTRY VIOLATION in {ref_type}#{ref_id} ({unit_domain}): sum={net} != 0"
            )
        self.journal_seq += 1
        if self.record_journal_log:
            self.journal_log.append(
                JournalBatch(
                    seq_id=self.journal_seq,
                    ref_type=ref_type,
                    ref_id=ref_id,
                    unit_domain=unit_domain,
                    legs=legs,
                    ts_ns=ts_ns,
                )
            )

    def submit_order(self, cmd: OrderCommand) -> OrderSubmitResult:
        """Full closed-loop pipeline: Pre-Risk -> Upper-Limit/Limit Freeze -> LOB Match -> Atomic Clearing."""
        if cmd.order_id in self._seen_order_ids:
            return OrderSubmitResult(False, OrderStatus.REJECTED, "DUPLICATE_ORDER_ID", cmd, (), ())
        if cmd.symbol not in self.books:
            return OrderSubmitResult(False, OrderStatus.REJECTED, "UNKNOWN_SYMBOL", cmd, (), ())
        if cmd.qty <= 0:
            return OrderSubmitResult(False, OrderStatus.REJECTED, "NON_POSITIVE_QTY", cmd, (), ())

        book = self.books[cmd.symbol]
        lo = self._lower_limits[cmd.symbol]
        hi = self._upper_limits[cmd.symbol]
        eff_cmd = cmd

        # A-Share 5-Level Immediate-Or-Cancel Market Order:
        # Freeze Buy cash strictly at `upper_limit_tick` (涨停价); cap sweep to 5 levels; auto-cancel remainder.
        if cmd.order_type == OrderType.MARKET_5LVL_IOC:
            bound_px = hi if cmd.side == Side.BUY else lo
            eff_cmd = OrderCommand(
                order_id=cmd.order_id,
                account_id=cmd.account_id,
                symbol=cmd.symbol,
                side=cmd.side,
                order_type=OrderType.MARKET_5LVL_IOC,
                tif=TimeInForce.IOC,
                price_tick=bound_px,
                qty=cmd.qty,
                ts_ns=cmd.ts_ns,
                stp_mode=cmd.stp_mode,
                max_price_levels=5,
            )
        else:
            if not (lo <= eff_cmd.price_tick <= hi):
                return OrderSubmitResult(
                    False, OrderStatus.REJECTED, "PRICE_OUT_OF_LIMIT_BANDS", eff_cmd, (), ()
                )

        # Pre-Risk Validation & Atomic Pre-Freeze
        acc = eff_cmd.account_id
        sym = eff_cmd.symbol
        if eff_cmd.side == Side.BUY:
            freeze_cash = calc_worst_freeze_micro(eff_cmd.price_tick, eff_cmd.qty, self.max_fee_ppm)
            avail_cash = self.cash_available.get(acc, 0)
            if avail_cash < freeze_cash:
                return OrderSubmitResult(
                    False, OrderStatus.REJECTED, "INSUFFICIENT_CASH_FOR_MAX_FREEZE", eff_cmd, (), ()
                )
            self.cash_available[acc] = avail_cash - freeze_cash
            self.cash_frozen[acc] = self.cash_frozen.get(acc, 0) + freeze_cash
            self._emit_journal(
                "PRE_FREEZE_BUY",
                eff_cmd.order_id,
                "CASH",
                (
                    JournalLeg(f"ASSET:USER_AVAILABLE:{acc}", -freeze_cash),
                    JournalLeg(f"ASSET:USER_FROZEN:{acc}", freeze_cash),
                ),
                eff_cmd.ts_ns,
            )
            self._escrows[eff_cmd.order_id] = _OrderEscrow(
                order_id=eff_cmd.order_id,
                account_id=acc,
                symbol=sym,
                side=Side.BUY,
                limit_price_tick=eff_cmd.price_tick,
                open_qty=eff_cmd.qty,
                frozen_cash_micro=freeze_cash,
            )
        else:
            avail_sec = self.sec_available[sym].get(acc, 0)
            if avail_sec < eff_cmd.qty:
                return OrderSubmitResult(
                    False, OrderStatus.REJECTED, "INSUFFICIENT_POSITION", eff_cmd, (), ()
                )
            self.sec_available[sym][acc] = avail_sec - eff_cmd.qty
            self.sec_frozen[sym][acc] = self.sec_frozen[sym].get(acc, 0) + eff_cmd.qty
            self._emit_journal(
                "PRE_FREEZE_SELL",
                eff_cmd.order_id,
                f"SEC:{sym}",
                (
                    JournalLeg(f"SEC:USER_AVAILABLE:{acc}:{sym}", -eff_cmd.qty),
                    JournalLeg(f"SEC:USER_FROZEN:{acc}:{sym}", eff_cmd.qty),
                ),
                eff_cmd.ts_ns,
            )
            self._escrows[eff_cmd.order_id] = _OrderEscrow(
                order_id=eff_cmd.order_id,
                account_id=acc,
                symbol=sym,
                side=Side.SELL,
                limit_price_tick=eff_cmd.price_tick,
                open_qty=eff_cmd.qty,
                frozen_cash_micro=0,
            )

        self._seen_order_ids.add(eff_cmd.order_id)

        trades, cancels = book.process_order(eff_cmd)
        for tr in trades:
            self._settle_trade(tr)
        for cx in cancels:
            self._settle_cancel(cx)

        esc = self._escrows.get(eff_cmd.order_id)
        if esc is None:
            status = OrderStatus.FILLED if trades and not any(
                c.order_id == eff_cmd.order_id for c in cancels
            ) else OrderStatus.CANCELED
        elif esc.open_qty < eff_cmd.qty:
            status = OrderStatus.PARTIALLY_FILLED
        else:
            status = OrderStatus.ACCEPTED

        return OrderSubmitResult(True, status, "", eff_cmd, tuple(trades), tuple(cancels))

    def cancel_order(self, symbol: str, order_id: int, ts_ns: int = 0) -> OrderCancelEvent | None:
        book = self.books[symbol]
        ev = book.cancel_order(order_id, ts_ns)
        if ev is not None:
            self._settle_cancel(ev)
        return ev

    def _settle_trade(self, tr: TradeExecution) -> None:
        if tr.taker_side == Side.BUY:
            buy_oid, buy_acc = tr.taker_order_id, tr.taker_account_id
            sell_oid, sell_acc = tr.maker_order_id, tr.maker_account_id
            buy_fee_ppm, sell_fee_ppm = self.taker_fee_ppm, self.maker_fee_ppm
        else:
            buy_oid, buy_acc = tr.maker_order_id, tr.maker_account_id
            sell_oid, sell_acc = tr.taker_order_id, tr.taker_account_id
            buy_fee_ppm, sell_fee_ppm = self.maker_fee_ppm, self.taker_fee_ppm

        b_esc = self._escrows[buy_oid]
        s_esc = self._escrows[sell_oid]

        notional = calc_notional_micro(tr.price_tick, tr.qty)
        buy_fee = calc_fee_micro(notional, buy_fee_ppm)
        sell_fee = calc_fee_micro(notional, sell_fee_ppm)

        new_buy_open = b_esc.open_qty - tr.qty
        req_frozen_after = calc_worst_freeze_micro(
            b_esc.limit_price_tick, new_buy_open, self.max_fee_ppm
        )
        frozen_release = b_esc.frozen_cash_micro - req_frozen_after
        buyer_refund = frozen_release - (notional + buy_fee)
        if buyer_refund < 0:
            raise AssertionError(
                f"Subadditivity freeze breach on order {buy_oid}: refund={buyer_refund} < 0"
            )

        seller_net_cash = notional - sell_fee
        if self.cash_available.get(sell_acc, 0) + seller_net_cash < 0:
            raise AssertionError("Seller net cash would turn account negative")

        self.cash_frozen[buy_acc] -= frozen_release
        self.cash_available[buy_acc] = self.cash_available.get(buy_acc, 0) + buyer_refund
        self.cash_available[sell_acc] = self.cash_available.get(sell_acc, 0) + seller_net_cash
        self.exchange_fee_revenue += buy_fee + sell_fee

        self._emit_journal(
            "TRADE_CASH",
            tr.trade_id,
            "CASH",
            (
                JournalLeg(f"ASSET:USER_FROZEN:{buy_acc}", -frozen_release),
                JournalLeg(f"ASSET:USER_AVAILABLE:{buy_acc}", buyer_refund),
                JournalLeg(f"ASSET:USER_AVAILABLE:{sell_acc}", seller_net_cash),
                JournalLeg("REVENUE:EXCHANGE_FEE", buy_fee + sell_fee),
            ),
            tr.ts_ns,
        )

        sym = tr.symbol
        self.sec_frozen[sym][sell_acc] -= tr.qty
        self.sec_available[sym][buy_acc] = self.sec_available[sym].get(buy_acc, 0) + tr.qty

        self._emit_journal(
            "TRADE_SEC",
            tr.trade_id,
            f"SEC:{sym}",
            (
                JournalLeg(f"SEC:USER_FROZEN:{sell_acc}:{sym}", -tr.qty),
                JournalLeg(f"SEC:USER_AVAILABLE:{buy_acc}:{sym}", tr.qty),
            ),
            tr.ts_ns,
        )

        b_esc.open_qty = new_buy_open
        b_esc.frozen_cash_micro = req_frozen_after
        if new_buy_open == 0:
            del self._escrows[buy_oid]

        s_esc.open_qty -= tr.qty
        if s_esc.open_qty == 0:
            del self._escrows[sell_oid]

    def _settle_cancel(self, cx: OrderCancelEvent) -> None:
        esc = self._escrows.pop(cx.order_id)
        if cx.canceled_qty != esc.open_qty:
            raise AssertionError(
                f"Cancel qty mismatch on order {cx.order_id}: {cx.canceled_qty} != {esc.open_qty}"
            )
        acc = esc.account_id
        sym = esc.symbol
        if esc.side == Side.BUY:
            rel = esc.frozen_cash_micro
            self.cash_frozen[acc] -= rel
            self.cash_available[acc] += rel
            self._emit_journal(
                "CANCEL_UNFREEZE_BUY",
                cx.order_id,
                "CASH",
                (
                    JournalLeg(f"ASSET:USER_FROZEN:{acc}", -rel),
                    JournalLeg(f"ASSET:USER_AVAILABLE:{acc}", rel),
                ),
                cx.ts_ns,
            )
        else:
            rel_q = esc.open_qty
            self.sec_frozen[sym][acc] -= rel_q
            self.sec_available[sym][acc] += rel_q
            self._emit_journal(
                "CANCEL_UNFREEZE_SELL",
                cx.order_id,
                f"SEC:{sym}",
                (
                    JournalLeg(f"SEC:USER_FROZEN:{acc}:{sym}", -rel_q),
                    JournalLeg(f"SEC:USER_AVAILABLE:{acc}:{sym}", rel_q),
                ),
                cx.ts_ns,
            )

    def verify_global_invariants(self) -> dict[str, int]:
        for acc, bal in self.cash_available.items():
            assert bal >= 0, f"Negative cash_available for account {acc}: {bal}"
        for acc, fbal in self.cash_frozen.items():
            assert fbal >= 0, f"Negative cash_frozen for account {acc}: {fbal}"

        total_user_cash = sum(self.cash_available.values()) + sum(self.cash_frozen.values())
        cash_net_drift = total_user_cash + self.exchange_fee_revenue + self.equity_initial_issuance
        assert cash_net_drift == 0, f"CASH CONSERVATION DRIFT DETECTED: {cash_net_drift}"

        for sym in self.books:
            total_sec = sum(self.sec_available[sym].values()) + sum(self.sec_frozen[sym].values())
            sec_net_drift = total_sec + self.sec_initial_custody[sym]
            assert sec_net_drift == 0, f"SECURITY DRIFT ON {sym}: {sec_net_drift}"
            for acc, q in self.sec_available[sym].items():
                assert q >= 0, f"Negative sec_available for {acc} on {sym}: {q}"
            for acc, fq in self.sec_frozen[sym].items():
                assert fq >= 0, f"Negative sec_frozen for {acc} on {sym}: {fq}"

        expected_cash_frozen: dict[int, int] = {}
        expected_sec_frozen: dict[str, dict[int, int]] = {s: {} for s in self.books}
        expected_book_qty: dict[str, int] = {s: 0 for s in self.books}

        for esc in self._escrows.values():
            if esc.side == Side.BUY:
                expected_cash_frozen[esc.account_id] = (
                    expected_cash_frozen.get(esc.account_id, 0) + esc.frozen_cash_micro
                )
            else:
                expected_sec_frozen[esc.symbol][esc.account_id] = (
                    expected_sec_frozen[esc.symbol].get(esc.account_id, 0) + esc.open_qty
                )
            expected_book_qty[esc.symbol] += esc.open_qty

        for acc, actual_fz in self.cash_frozen.items():
            exp_fz = expected_cash_frozen.get(acc, 0)
            assert actual_fz == exp_fz, (
                f"Frozen cash mismatch for acc {acc}: ledger={actual_fz} vs escrows={exp_fz}"
            )

        for sym, book in self.books.items():
            snap = book.snapshot_l2(depth=1_000_000)
            book_total_qty = sum(b[1] for b in snap.bids) + sum(a[1] for a in snap.asks)
            assert book_total_qty == expected_book_qty[sym], (
                f"LOB open qty ({book_total_qty}) != escrow open qty ({expected_book_qty[sym]}) on {sym}"
            )
            for acc, actual_sfz in self.sec_frozen[sym].items():
                exp_sfz = expected_sec_frozen[sym].get(acc, 0)
                assert actual_sfz == exp_sfz, (
                    f"Frozen sec mismatch for acc {acc} on {sym}: {actual_sfz} vs {exp_sfz}"
                )

        return {
            "cash_net_drift": cash_net_drift,
            "total_user_cash_micro": total_user_cash,
            "exchange_fee_micro": self.exchange_fee_revenue,
            "active_resting_orders": len(self._escrows),
        }
