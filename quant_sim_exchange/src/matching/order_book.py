"""Module 1 Prototype (v0.2): Pre-allocated Intrusive Slot-Array Limit Order Book.

Updates in v0.2:
- A-Share 5-level Immediate-Or-Cancel (`MARKET_5LVL_IOC`, `max_price_levels=5`): sweeps at most
  the top 5 distinct opposite price levels and auto-cancels any unfilled remainder.
- Atomic `FOK + STP` Full Rollback: if an incoming FOK order collides with ANY resting order
  from the same account while sweeping levels to reach full size, the entire FOK order is
  aborted/rolled back (`CancelReason.FOK_STP_ROLLBACK`) without executing earlier levels
  or canceling resting orders.
"""

from __future__ import annotations

from array import array
import heapq

from src.core.models import (
    CancelReason,
    L2Snapshot,
    OrderCancelEvent,
    OrderCommand,
    OrderType,
    Side,
    STPMode,
    TimeInForce,
    TradeExecution,
)

NULL_SLOT: int = -1


class _PriceLevel:
    __slots__ = ("price_tick", "head_slot", "tail_slot", "total_qty", "order_count")

    def __init__(self, price_tick: int) -> None:
        self.price_tick: int = price_tick
        self.head_slot: int = NULL_SLOT
        self.tail_slot: int = NULL_SLOT
        self.total_qty: int = 0
        self.order_count: int = 0


class ArrayOrderBook:
    """Single-symbol deterministic Limit Order Book with A-Share 5-level IOC & FOK-STP Rollback."""

    def __init__(self, symbol: str, initial_capacity: int = 65_536) -> None:
        self.symbol: str = symbol
        self._capacity: int = initial_capacity

        self._order_id = array("q", [0]) * initial_capacity
        self._account_id = array("q", [0]) * initial_capacity
        self._price_tick = array("q", [0]) * initial_capacity
        self._open_qty = array("q", [0]) * initial_capacity
        self._side = array("b", [0]) * initial_capacity
        self._prev_slot = array("i", [NULL_SLOT]) * initial_capacity
        self._next_slot = array("i", [NULL_SLOT]) * initial_capacity

        self._free_slots: list[int] = list(range(initial_capacity - 1, -1, -1))
        self._oid_to_slot: dict[int, int] = {}

        self._bid_levels: dict[int, _PriceLevel] = {}
        self._ask_levels: dict[int, _PriceLevel] = {}
        self._bid_heap: list[int] = []
        self._ask_heap: list[int] = []

        self.seq_id: int = 0
        self.trade_id: int = 0
        self.last_price_tick: int = 0

    def _next_seq(self) -> int:
        self.seq_id += 1
        return self.seq_id

    def _grow_arena(self) -> None:
        old_cap = self._capacity
        new_cap = old_cap * 2
        zeros = [0] * old_cap
        self._order_id.extend(zeros)
        self._account_id.extend(zeros)
        self._price_tick.extend(zeros)
        self._open_qty.extend(zeros)
        self._side.extend([0] * old_cap)
        self._prev_slot.extend([NULL_SLOT] * old_cap)
        self._next_slot.extend([NULL_SLOT] * old_cap)
        self._free_slots.extend(range(new_cap - 1, old_cap - 1, -1))
        self._capacity = new_cap

    def _alloc_slot(self) -> int:
        if not self._free_slots:
            self._grow_arena()
        return self._free_slots.pop()

    def _free_slot(self, slot: int) -> None:
        self._open_qty[slot] = 0
        self._prev_slot[slot] = NULL_SLOT
        self._next_slot[slot] = NULL_SLOT
        self._free_slots.append(slot)

    def best_bid_tick(self) -> int | None:
        levels = self._bid_levels
        heap = self._bid_heap
        while heap:
            px = -heap[0]
            lvl = levels.get(px)
            if lvl is not None and lvl.total_qty > 0:
                return px
            heapq.heappop(heap)
        return None

    def best_ask_tick(self) -> int | None:
        levels = self._ask_levels
        heap = self._ask_heap
        while heap:
            px = heap[0]
            lvl = levels.get(px)
            if lvl is not None and lvl.total_qty > 0:
                return px
            heapq.heappop(heap)
        return None

    def _rest_order(self, cmd: OrderCommand, rem_qty: int) -> None:
        slot = self._alloc_slot()
        self._order_id[slot] = cmd.order_id
        self._account_id[slot] = cmd.account_id
        self._price_tick[slot] = cmd.price_tick
        self._open_qty[slot] = rem_qty
        self._side[slot] = int(cmd.side)
        self._oid_to_slot[cmd.order_id] = slot

        if cmd.side == Side.BUY:
            lvl = self._bid_levels.get(cmd.price_tick)
            if lvl is None:
                lvl = _PriceLevel(cmd.price_tick)
                self._bid_levels[cmd.price_tick] = lvl
                heapq.heappush(self._bid_heap, -cmd.price_tick)
        else:
            lvl = self._ask_levels.get(cmd.price_tick)
            if lvl is None:
                lvl = _PriceLevel(cmd.price_tick)
                self._ask_levels[cmd.price_tick] = lvl
                heapq.heappush(self._ask_heap, cmd.price_tick)

        tail = lvl.tail_slot
        self._prev_slot[slot] = tail
        self._next_slot[slot] = NULL_SLOT
        if tail == NULL_SLOT:
            lvl.head_slot = slot
        else:
            self._next_slot[tail] = slot
        lvl.tail_slot = slot
        lvl.total_qty += rem_qty
        lvl.order_count += 1

    def _unlink_slot(self, slot: int, lvl: _PriceLevel) -> int:
        removed_qty = self._open_qty[slot]
        oid = self._order_id[slot]
        prev_s = self._prev_slot[slot]
        next_s = self._next_slot[slot]

        if prev_s == NULL_SLOT:
            lvl.head_slot = next_s
        else:
            self._next_slot[prev_s] = next_s

        if next_s == NULL_SLOT:
            lvl.tail_slot = prev_s
        else:
            self._prev_slot[next_s] = prev_s

        lvl.total_qty -= removed_qty
        lvl.order_count -= 1
        if lvl.order_count == 0:
            if self._side[slot] == int(Side.BUY):
                self._bid_levels.pop(lvl.price_tick, None)
            else:
                self._ask_levels.pop(lvl.price_tick, None)

        self._oid_to_slot.pop(oid, None)
        self._free_slot(slot)
        return removed_qty

    def _precheck_fok(self, cmd: OrderCommand) -> CancelReason:
        """Non-mutating precheck for FOK orders (equivalent to transactional rollback).

        Rule (v0.2):
        - If while sweeping levels in price-time order before `needed == 0` we hit ANY resting
          order of the same `account_id` (when `stp_mode != STPMode.NONE`), abort/rollback the
          entire FOK order (`CancelReason.FOK_STP_ROLLBACK`) so earlier levels are NOT filled
          and own resting order is NOT canceled.
        - If total valid depth within `price_tick` (and `max_price_levels` if set) < `cmd.qty`,
          return `CancelReason.FOK_UNFILLABLE`.
        - Otherwise return `CancelReason.NONE` (guaranteed 100% clean fill).
        """
        needed = cmd.qty
        if cmd.side == Side.BUY:
            prices = sorted(
                px for px, lvl in self._ask_levels.items() if lvl.total_qty > 0 and px <= cmd.price_tick
            )
            levels = self._ask_levels
        else:
            prices = sorted(
                (px for px, lvl in self._bid_levels.items() if lvl.total_qty > 0 and px >= cmd.price_tick),
                reverse=True,
            )
            levels = self._bid_levels

        if cmd.max_price_levels > 0:
            prices = prices[: cmd.max_price_levels]

        for px in prices:
            lvl = levels[px]
            cur = lvl.head_slot
            while cur != NULL_SLOT:
                if cmd.stp_mode != STPMode.NONE and self._account_id[cur] == cmd.account_id:
                    return CancelReason.FOK_STP_ROLLBACK
                needed -= self._open_qty[cur]
                if needed <= 0:
                    return CancelReason.NONE
                cur = self._next_slot[cur]
        return CancelReason.FOK_UNFILLABLE

    def process_order(
        self, cmd: OrderCommand
    ) -> tuple[list[TradeExecution], list[OrderCancelEvent]]:
        """Execute incoming order deterministically under Price-Time Priority, 5-Level Cap & STP."""
        trades: list[TradeExecution] = []
        cancels: list[OrderCancelEvent] = []
        rem_qty = cmd.qty

        # 1. Post-Only spread crossing guard
        if cmd.order_type == OrderType.POST_ONLY:
            opp_best = self.best_ask_tick() if cmd.side == Side.BUY else self.best_bid_tick()
            if opp_best is not None and (
                (cmd.side == Side.BUY and cmd.price_tick >= opp_best)
                or (cmd.side == Side.SELL and cmd.price_tick <= opp_best)
            ):
                cancels.append(
                    OrderCancelEvent(
                        seq_id=self._next_seq(),
                        order_id=cmd.order_id,
                        account_id=cmd.account_id,
                        symbol=self.symbol,
                        side=cmd.side,
                        canceled_qty=rem_qty,
                        reason=CancelReason.POST_ONLY_CROSS,
                        ts_ns=cmd.ts_ns,
                    )
                )
                return trades, cancels

        # 2. FOK transactional pre-verification (all-or-nothing rollback on STP or insufficient depth)
        if cmd.tif == TimeInForce.FOK:
            abort_reason = self._precheck_fok(cmd)
            if abort_reason != CancelReason.NONE:
                cancels.append(
                    OrderCancelEvent(
                        seq_id=self._next_seq(),
                        order_id=cmd.order_id,
                        account_id=cmd.account_id,
                        symbol=self.symbol,
                        side=cmd.side,
                        canceled_qty=rem_qty,
                        reason=abort_reason,
                        ts_ns=cmd.ts_ns,
                    )
                )
                return trades, cancels

        # 3. Core Price-Time Matching Loop (with optional A-share max_price_levels=5 cap)
        is_buy = cmd.side == Side.BUY
        opp_levels = self._ask_levels if is_buy else self._bid_levels
        max_lvls = cmd.max_price_levels
        touched_levels = 0
        last_touched_px: int | None = None

        while rem_qty > 0:
            best_opp_px = self.best_ask_tick() if is_buy else self.best_bid_tick()
            if best_opp_px is None:
                break
            if is_buy and best_opp_px > cmd.price_tick:
                break
            if not is_buy and best_opp_px < cmd.price_tick:
                break

            if best_opp_px != last_touched_px:
                if max_lvls > 0 and touched_levels >= max_lvls:
                    # Reached A-Share 5-level sweep boundary; halt sweep and auto-cancel remainder!
                    break
                touched_levels += 1
                last_touched_px = best_opp_px

            lvl = opp_levels[best_opp_px]
            maker_slot = lvl.head_slot
            if maker_slot == NULL_SLOT:
                opp_levels.pop(best_opp_px, None)
                continue

            maker_acc = self._account_id[maker_slot]
            maker_oid = self._order_id[maker_slot]

            # Atomic In-Engine Self-Trade Prevention (STP) for non-FOK orders
            if cmd.stp_mode != STPMode.NONE and maker_acc == cmd.account_id:
                maker_side = Side.SELL if is_buy else Side.BUY
                if cmd.stp_mode == STPMode.CANCEL_OLDEST:
                    canceled_maker_qty = self._unlink_slot(maker_slot, lvl)
                    cancels.append(
                        OrderCancelEvent(
                            seq_id=self._next_seq(),
                            order_id=maker_oid,
                            account_id=maker_acc,
                            symbol=self.symbol,
                            side=maker_side,
                            canceled_qty=canceled_maker_qty,
                            reason=CancelReason.SELF_TRADE_PREVENTION,
                            ts_ns=cmd.ts_ns,
                        )
                    )
                    continue
                elif cmd.stp_mode == STPMode.CANCEL_NEWEST:
                    cancels.append(
                        OrderCancelEvent(
                            seq_id=self._next_seq(),
                            order_id=cmd.order_id,
                            account_id=cmd.account_id,
                            symbol=self.symbol,
                            side=cmd.side,
                            canceled_qty=rem_qty,
                            reason=CancelReason.SELF_TRADE_PREVENTION,
                            ts_ns=cmd.ts_ns,
                        )
                    )
                    rem_qty = 0
                    break
                elif cmd.stp_mode == STPMode.CANCEL_BOTH:
                    canceled_maker_qty = self._unlink_slot(maker_slot, lvl)
                    cancels.append(
                        OrderCancelEvent(
                            seq_id=self._next_seq(),
                            order_id=maker_oid,
                            account_id=maker_acc,
                            symbol=self.symbol,
                            side=maker_side,
                            canceled_qty=canceled_maker_qty,
                            reason=CancelReason.SELF_TRADE_PREVENTION,
                            ts_ns=cmd.ts_ns,
                        )
                    )
                    cancels.append(
                        OrderCancelEvent(
                            seq_id=self._next_seq(),
                            order_id=cmd.order_id,
                            account_id=cmd.account_id,
                            symbol=self.symbol,
                            side=cmd.side,
                            canceled_qty=rem_qty,
                            reason=CancelReason.SELF_TRADE_PREVENTION,
                            ts_ns=cmd.ts_ns,
                        )
                    )
                    rem_qty = 0
                    break

            maker_open = self._open_qty[maker_slot]
            fill_qty = rem_qty if rem_qty < maker_open else maker_open
            exec_px = best_opp_px

            self.trade_id += 1
            trades.append(
                TradeExecution(
                    seq_id=self._next_seq(),
                    trade_id=self.trade_id,
                    symbol=self.symbol,
                    price_tick=exec_px,
                    qty=fill_qty,
                    maker_order_id=maker_oid,
                    maker_account_id=maker_acc,
                    taker_order_id=cmd.order_id,
                    taker_account_id=cmd.account_id,
                    taker_side=cmd.side,
                    ts_ns=cmd.ts_ns,
                )
            )
            self.last_price_tick = exec_px
            rem_qty -= fill_qty

            if fill_qty == maker_open:
                self._unlink_slot(maker_slot, lvl)
            else:
                self._open_qty[maker_slot] = maker_open - fill_qty
                lvl.total_qty -= fill_qty

        # 4. Handle unfilled remainder
        if rem_qty > 0:
            if cmd.order_type == OrderType.MARKET_5LVL_IOC:
                cancels.append(
                    OrderCancelEvent(
                        seq_id=self._next_seq(),
                        order_id=cmd.order_id,
                        account_id=cmd.account_id,
                        symbol=self.symbol,
                        side=cmd.side,
                        canceled_qty=rem_qty,
                        reason=CancelReason.FIVE_LEVEL_IOC_REMAINDER,
                        ts_ns=cmd.ts_ns,
                    )
                )
            elif cmd.tif == TimeInForce.IOC:
                cancels.append(
                    OrderCancelEvent(
                        seq_id=self._next_seq(),
                        order_id=cmd.order_id,
                        account_id=cmd.account_id,
                        symbol=self.symbol,
                        side=cmd.side,
                        canceled_qty=rem_qty,
                        reason=CancelReason.IOC_UNFILLED,
                        ts_ns=cmd.ts_ns,
                    )
                )
            else:
                self._next_seq()
                self._rest_order(cmd, rem_qty)

        return trades, cancels

    def cancel_order(self, order_id: int, ts_ns: int) -> OrderCancelEvent | None:
        slot = self._oid_to_slot.get(order_id)
        if slot is None:
            return None
        px = self._price_tick[slot]
        side = Side(self._side[slot])
        acc_id = self._account_id[slot]
        lvl = self._bid_levels[px] if side == Side.BUY else self._ask_levels[px]
        canceled_qty = self._unlink_slot(slot, lvl)
        return OrderCancelEvent(
            seq_id=self._next_seq(),
            order_id=order_id,
            account_id=acc_id,
            symbol=self.symbol,
            side=side,
            canceled_qty=canceled_qty,
            reason=CancelReason.USER_REQUEST,
            ts_ns=ts_ns,
        )

    def snapshot_l2(self, depth: int = 10, ts_ns: int = 0) -> L2Snapshot:
        bid_pxs = sorted(
            (px for px, lvl in self._bid_levels.items() if lvl.total_qty > 0),
            reverse=True,
        )[:depth]
        ask_pxs = sorted(
            (px for px, lvl in self._ask_levels.items() if lvl.total_qty > 0),
        )[:depth]
        bids = tuple(
            (px, self._bid_levels[px].total_qty, self._bid_levels[px].order_count)
            for px in bid_pxs
        )
        asks = tuple(
            (px, self._ask_levels[px].total_qty, self._ask_levels[px].order_count)
            for px in ask_pxs
        )
        return L2Snapshot(
            symbol=self.symbol,
            last_seq_id=self.seq_id,
            ts_ns=ts_ns,
            last_price_tick=self.last_price_tick,
            bids=bids,
            asks=asks,
        )
