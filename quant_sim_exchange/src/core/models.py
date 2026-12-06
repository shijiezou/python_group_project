"""Unified domain models and event contracts shared by Live Sim and Backtest (v0.2)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Side(IntEnum):
    BUY = 1
    SELL = -1


class OrderType(IntEnum):
    LIMIT = 1
    MARKET_5LVL_IOC = 2   # A-Share rule: freeze at upper limit, sweep <= 5 levels, auto-cancel remainder
    POST_ONLY = 3         # Maker-only; canceled immediately if it would cross spread


class TimeInForce(IntEnum):
    GTC = 1  # Good-Till-Cancel
    IOC = 2  # Immediate-Or-Cancel (FAK)
    FOK = 3  # Fill-Or-Kill (atomic all-or-nothing; any STP hit triggers full rollback)


class STPMode(IntEnum):
    NONE = 0
    CANCEL_OLDEST = 1  # Cancel resting order of same account, continue matching incoming
    CANCEL_NEWEST = 2  # Cancel incoming remaining qty, keep resting order untouched
    CANCEL_BOTH = 3    # Cancel both resting and incoming remaining qty


class OrderStatus(IntEnum):
    PENDING_RISK = 0
    ACCEPTED = 1
    PARTIALLY_FILLED = 2
    FILLED = 3
    CANCELED = 4
    REJECTED = 5


class CancelReason(IntEnum):
    NONE = 0
    USER_REQUEST = 1
    IOC_UNFILLED = 2
    FIVE_LEVEL_IOC_REMAINDER = 3  # A-Share 5-level sweep remainder auto-canceled
    FOK_UNFILLABLE = 4
    FOK_STP_ROLLBACK = 5          # FOK hit own resting order mid-sweep -> full atomic rollback
    POST_ONLY_CROSS = 6
    SELF_TRADE_PREVENTION = 7


@dataclass(slots=True, frozen=True)
class OrderCommand:
    order_id: int
    account_id: int
    symbol: str
    side: Side
    order_type: OrderType
    tif: TimeInForce
    price_tick: int       # For MARKET_5LVL_IOC: populated with upper/lower limit cage by Pre-Risk
    qty: int
    ts_ns: int
    stp_mode: STPMode = STPMode.CANCEL_OLDEST
    max_price_levels: int = 0  # 0 = unlimited; 5 = A-share 5-level market order cap


@dataclass(slots=True, frozen=True)
class TradeExecution:
    seq_id: int
    trade_id: int
    symbol: str
    price_tick: int
    qty: int
    maker_order_id: int
    maker_account_id: int
    taker_order_id: int
    taker_account_id: int
    taker_side: Side
    ts_ns: int


@dataclass(slots=True, frozen=True)
class OrderCancelEvent:
    seq_id: int
    order_id: int
    account_id: int
    symbol: str
    side: Side
    canceled_qty: int
    reason: CancelReason
    ts_ns: int


@dataclass(slots=True, frozen=True)
class L2Snapshot:
    symbol: str
    last_seq_id: int
    ts_ns: int
    last_price_tick: int
    bids: tuple[tuple[int, int, int], ...]  # (price_tick, total_qty, order_count)
    asks: tuple[tuple[int, int, int], ...]  # (price_tick, total_qty, order_count)


@dataclass(slots=True, frozen=True)
class JournalLeg:
    ledger_account: str
    delta_amount: int  # Signed CashMicro or QtyUnit; sum across legs in a batch MUST == 0


@dataclass(slots=True, frozen=True)
class JournalBatch:
    seq_id: int
    ref_type: str
    ref_id: int
    unit_domain: str  # "CASH" or f"SEC:{symbol}"
    legs: tuple[JournalLeg, ...]
    ts_ns: int
