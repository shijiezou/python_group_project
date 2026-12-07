"""Cash-funded positions opened by an event choice and closed through matching."""

from dataclasses import dataclass

from src.bots.simulation_agents import MultiAgentExchangeArena
from src.core.fixed_point import CASH_SCALE, PRICE_SCALE, calc_fee_micro, calc_notional_micro
from src.core.models import OrderType, Side, STPMode, TimeInForce


EVENT_ACCOUNT = 86
EVENT_BUDGET_CAP = 15_000 * CASH_SCALE


@dataclass(frozen=True)
class EventPulse:
    symbol: str
    anchor_tick: int
    starts_at: float
    turns_at: float
    first_move: float
    later_move: float
    drought: bool = False

    @property
    def ends_at(self) -> float:
        return self.turns_at + 18

    def price_factor(self, now: float) -> float:
        if now < self.turns_at:
            return 1 + self.first_move * max(0, min(1, (now - self.starts_at) / 6))
        progress = min(1, (now - self.turns_at) / 5)
        move = self.first_move + (self.later_move - self.first_move) * progress
        fade = max(0, min(1, (self.ends_at - now) / 9))
        return 1 + move * fade


@dataclass
class EventTrade:
    symbol: str
    mode: str
    budget_micro: int
    entry_at: float
    entry_until: float
    close_at: float
    entry_order: int | None = None
    entered_qty: int | None = None
    spent_micro: int = 0
    returned_micro: int | None = None

    @property
    def settled(self) -> bool:
        return self.returned_micro is not None

    def advance(self, arena: MultiAgentExchangeArena, player: int, now: float, ts_ns: int, *, exit_now: bool = False) -> bool:
        if self.settled:
            return False
        ex = arena.exchange
        sid = ex.sym_to_id[self.symbol]
        changed = False
        if not exit_now and self.entry_at <= now < self.entry_until and self.entry_order is None:
            changed = self._submit_entry(arena, sid, ts_ns)

        if now >= self.entry_until or exit_now:
            if self.entered_qty is None:
                if self.entry_order is not None:
                    changed = ex.cancel_order(self.entry_order, ts_ns) or changed
                self.entered_qty = ex.get_sec_available(EVENT_ACCOUNT, sid)
                self.spent_micro = self.budget_micro - ex.get_cash_available(EVENT_ACCOUNT)
            if self.entered_qty == 0 or exit_now or now >= self.close_at:
                remaining = ex.get_sec_available(EVENT_ACCOUNT, sid)
                if remaining:
                    ex.submit_order(arena.next_order_id(), EVENT_ACCOUNT, sid, int(Side.SELL),
                                    int(OrderType.MARKET_5LVL_IOC), int(TimeInForce.IOC), 0, remaining,
                                    int(STPMode.CANCEL_OLDEST), ts_ns)
                    changed = True
                if ex.get_sec_available(EVENT_ACCOUNT, sid) == 0:
                    self.returned_micro = ex.get_cash_available(EVENT_ACCOUNT)
                    ex.transfer_cash(EVENT_ACCOUNT, player, self.returned_micro)
        return changed

    def _submit_entry(self, arena: MultiAgentExchangeArena, sid: int, ts_ns: int) -> bool:
        ex = arena.exchange
        book = ex.snapshot_l2(sid, 5)
        passive = self.mode == "maker"
        levels = book["bids"] if passive else book["asks"]
        if not levels:
            return False
        limit = levels[0 if passive else -1][0]
        per_share = calc_notional_micro(limit, 1)
        fee_ppm = max(ex.maker_fee_ppm, ex.taker_fee_ppm)
        qty = self.budget_micro // (per_share + calc_fee_micro(per_share, fee_ppm))
        if not passive:
            qty = min(qty, sum(level[1] for level in levels))
        if qty == 0:
            return False
        self.entry_order = arena.next_order_id()
        order_type = OrderType.POST_ONLY if passive else OrderType.LIMIT
        tif = TimeInForce.GTC if passive else TimeInForce.IOC
        ex.submit_order(self.entry_order, EVENT_ACCOUNT, sid, int(Side.BUY), int(order_type),
                        int(tif), limit, qty, int(STPMode.CANCEL_OLDEST), ts_ns)
        return True

    def state(self, arena: MultiAgentExchangeArena, now: float) -> dict:
        ex = arena.exchange
        sid = ex.sym_to_id[self.symbol]
        qty = ex.get_sec_available(EVENT_ACCOUNT, sid)
        filled = self.entered_qty if self.entered_qty is not None else qty
        spent = self.spent_micro
        if self.entered_qty is None:
            spent = self.budget_micro - ex.get_cash_available(EVENT_ACCOUNT) - ex.get_cash_frozen(EVENT_ACCOUNT)
        if self.settled:
            status = "已结算" if filled else "未成交，资金已退回"
        elif now >= self.close_at:
            status = "平仓中"
        elif qty:
            status = "持仓中"
        elif self.entry_order and self.mode == "maker":
            status = "挂单等待成交"
        else:
            status = "等待入场"
        return {
            "status": status, "symbol": self.symbol, "budget_cny": self.budget_micro / CASH_SCALE,
            "entry_qty": filled, "remaining_qty": qty,
            "entry_cost_cny": spent / CASH_SCALE,
            "seconds_until_close": max(0, round(self.close_at - now, 1)),
            "pnl_cny": None if not self.settled else round((self.returned_micro - self.budget_micro) / CASH_SCALE, 6),
        }
