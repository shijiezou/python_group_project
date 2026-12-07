"""Paid game research and one cash-funded institutional copy position."""

from dataclasses import dataclass

from src.bots.simulation_agents import MultiAgentExchangeArena
from src.core.fixed_point import CASH_SCALE, PRICE_SCALE, calc_fee_micro, calc_notional_micro
from src.core.models import OrderType, Side, STPMode, TimeInForce
from src.game.fictional_market import FictionalMarket, Headline


INSTITUTION_ACCOUNT = 85
FOLLOW_ACCOUNT = 84
INTEL_PRICE = 800
FOLLOW_MIN_BUDGET = 5_000
FOLLOW_MAX_BUDGET = 50_000
FOLLOW_HOLD_SECONDS = 24
FOLLOW_SHARE_PERCENT = 20


@dataclass
class Research:
    kind: str
    story: Headline
    message: str
    verified: bool | None = None


@dataclass
class FollowPosition:
    symbol: str
    budget_micro: int
    entry_qty: int
    institution_qty: int
    exit_at: float
    closing: bool = False


class InstitutionDesk:
    def __init__(self) -> None:
        self.research: list[Research] = []
        self.follow: FollowPosition | None = None
        self.last_settlement: dict | None = None
        self.research_spent_micro = 0
        self.follow_fees_micro = 0
        self.follow_pnl_micro = 0

    def buy_intel(self, arena: MultiAgentExchangeArena, market: FictionalMarket, player: int,
                  free_cash: int, kind: str, elapsed: float) -> None:
        story = market.upcoming
        if story is None or story.release_at - elapsed < 2:
            raise ValueError("这条消息即将公布，请等下一条情报")
        if self.research and self.research[-1].story.release_at == story.release_at:
            raise ValueError("本轮情报已购买")
        payment = INTEL_PRICE * CASH_SCALE
        if free_cash < payment:
            raise ValueError("可用自有现金不足以购买情报")
        if kind == "announcement":
            direction = story.direction if story.genuine else -story.direction
            headline = market.describe(story.symbol, direction)
            message = f"预计将公布{'利好' if direction > 0 else '利空'}：{headline}。"
        else:
            target, floor = story.target_tick, story.floor_tick
            if not story.genuine:
                scale = 1 - story.direction * 0.10
                target, floor = round(target * scale), round(floor * scale)
            message = f"做市目标价约 {target / PRICE_SCALE:.2f}，防守参考价约 {floor / PRICE_SCALE:.2f} 元。"
        arena.exchange.transfer_cash(player, INSTITUTION_ACCOUNT, payment)
        self.research_spent_micro += payment
        self.research = [*self.research[-7:], Research(kind, story, message)]

    def start_follow(self, arena: MultiAgentExchangeArena, market: FictionalMarket, player: int, free_cash: int,
                     symbol: str, budget_cny: int, elapsed: float, ts_ns: int) -> None:
        if self.follow:
            raise ValueError("请先结清当前跟单")
        if symbol not in market.sids:
            raise ValueError("机构跟单只开放虚构标的")
        if not FOLLOW_MIN_BUDGET <= budget_cny <= FOLLOW_MAX_BUDGET:
            raise ValueError("跟单预算须为 5,000 至 50,000 元")
        budget = budget_cny * CASH_SCALE
        if free_cash < budget:
            raise ValueError("可用自有现金不足以覆盖跟单预算")

        exchange = arena.exchange
        sid = market.sids[symbol]
        asks = exchange.snapshot_l2(sid, 5)["asks"]
        if sum(level[1] for level in asks) < 200:
            raise ValueError("卖盘深度不足，请稍后尝试")
        limit = asks[-1][0]
        lot = calc_notional_micro(limit, 100)
        fee_ppm = max(exchange.maker_fee_ppm, exchange.taker_fee_ppm)
        max_available_lots = min(budget // (lot + calc_fee_micro(lot, fee_ppm)),
                                 (sum(s[1] for s in asks) - 100) // 100)
        if not max_available_lots:
            raise ValueError("预算不足以跟随买入一手")

        exchange.transfer_cash(player, FOLLOW_ACCOUNT, budget)
        old_institution_qty = exchange.get_sec_available(INSTITUTION_ACCOUNT, sid)
        self._trade(arena, INSTITUTION_ACCOUNT, sid, Side.BUY, 100, ts_ns, limit)
        institution_qty = exchange.get_sec_available(INSTITUTION_ACCOUNT, sid) - old_institution_qty
        if institution_qty:
            self._trade(arena, FOLLOW_ACCOUNT, sid, Side.BUY, max_available_lots * 100, ts_ns, limit)
        qty = exchange.get_sec_available(FOLLOW_ACCOUNT, sid)
        if not qty:
            exchange.transfer_cash(FOLLOW_ACCOUNT, player, budget)
            if institution_qty:
                self._trade(arena, INSTITUTION_ACCOUNT, sid, Side.SELL, institution_qty, ts_ns)
            raise ValueError("这次跟单没有成交，预算已退回")
        self.follow = FollowPosition(symbol, budget, qty, institution_qty, elapsed + FOLLOW_HOLD_SECONDS)
        self.last_settlement = None

    def sync_verification(self, verified: dict[float, bool]) -> None:
        for card in self.research:
            if card.story.release_at in verified:
                card.verified = verified[card.story.release_at]

    def close_follow(self, arena: MultiAgentExchangeArena, player: int, ts_ns: int) -> dict | None:
        position = self.follow
        if position is None:
            raise ValueError("当前没有可平仓的跟单")
        position.closing = True
        ex = arena.exchange
        sid = ex.sym_to_id[position.symbol]
        qty = ex.get_sec_available(FOLLOW_ACCOUNT, sid)
        if qty:
            self._trade(arena, FOLLOW_ACCOUNT, sid, Side.SELL, qty, ts_ns)
        if position.institution_qty:
            before = ex.get_sec_available(INSTITUTION_ACCOUNT, sid)
            self._trade(arena, INSTITUTION_ACCOUNT, sid, Side.SELL, position.institution_qty, ts_ns)
            position.institution_qty -= before - ex.get_sec_available(INSTITUTION_ACCOUNT, sid)
        if ex.get_sec_available(FOLLOW_ACCOUNT, sid):
            return None
        returned = ex.get_cash_available(FOLLOW_ACCOUNT)
        net = returned - position.budget_micro
        fee = max(0, net) * FOLLOW_SHARE_PERCENT // 100
        ex.transfer_cash(FOLLOW_ACCOUNT, INSTITUTION_ACCOUNT, fee)
        ex.transfer_cash(FOLLOW_ACCOUNT, player, returned - fee)
        self.follow_fees_micro += fee
        self.follow_pnl_micro += net - fee
        self.last_settlement = {
            "symbol": position.symbol, "pnl_cny": net / CASH_SCALE, "share_cny": fee / CASH_SCALE,
            "player_pnl_cny": (net - fee) / CASH_SCALE, "returned_cny": (returned - fee) / CASH_SCALE,
        }
        self.follow = None
        return self.last_settlement

    @staticmethod
    def _trade(arena: MultiAgentExchangeArena, account: int, sid: int, side: Side, qty: int, ts_ns: int,
               limit: int = 0) -> None:
        order_type = OrderType.LIMIT if limit else OrderType.MARKET_5LVL_IOC
        arena.exchange.submit_order(arena.next_order_id(), account, sid, int(side), int(order_type),
                                    int(TimeInForce.IOC), limit, qty, int(STPMode.CANCEL_OLDEST), ts_ns)

    def state(self, arena: MultiAgentExchangeArena, market: FictionalMarket, elapsed: float) -> dict:
        stories = []
        for card in reversed(self.research):
            story = card.story
            genuine = market.verified.get(story.release_at, card.verified)
            stories.append({
                "symbol": story.symbol, "kind": card.kind, "message": card.message,
                "seconds_until_public": max(0, round(story.release_at - elapsed, 1)),
                "status": "待核实" if genuine is None else "已证实" if genuine else "已辟谣",
            })
        position = self.follow
        current = None
        if position:
            sid = arena.exchange.sym_to_id[position.symbol]
            equity = arena.exchange.get_cash_available(FOLLOW_ACCOUNT)
            qty = arena.exchange.get_sec_available(FOLLOW_ACCOUNT, sid)
            mark = arena.exchange.snapshot_l2(sid, 1)["last_price_tick"]
            equity += calc_notional_micro(mark, qty)
            current = {"symbol": position.symbol, "quantity": qty, "budget_cny": position.budget_micro / CASH_SCALE,
                       "equity_cny": equity / CASH_SCALE, "closing": position.closing,
                       "seconds_until_exit": max(0, round(position.exit_at - elapsed, 1))}
        upcoming = market.upcoming
        return {
            "intel_price_cny": INTEL_PRICE,
            "intel_available": bool(upcoming and upcoming.release_at - elapsed >= 2
                                    and (not self.research or self.research[-1].story.release_at != upcoming.release_at)),
            "research": stories, "follow": current, "last_settlement": self.last_settlement,
            "share_percent": FOLLOW_SHARE_PERCENT, "min_budget_cny": FOLLOW_MIN_BUDGET,
            "max_budget_cny": FOLLOW_MAX_BUDGET, "hold_seconds": FOLLOW_HOLD_SECONDS,
        }
