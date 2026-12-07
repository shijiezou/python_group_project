"""Seeded fictional reference prices, order flow and simulated news."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from math import exp, log, tanh
from random import Random

from src.bots.simulation_agents import MultiAgentExchangeArena, SimulationAgent, SymbolSpec
from src.core.fixed_point import cash_from_str, price_from_str
from src.core.models import OrderType, Side, STPMode, TimeInForce
from src.matching._fast_core import FastClearingExchange


def _stock(code: str, name: str, price: str) -> SymbolSpec:
    tick = price_from_str(price)
    return SymbolSpec(code, name, tick, tick // 2, tick * 2, 100)


FICTIONAL_SYMBOLS = (
    _stock("SIM01", "星屿半导体", "48"),
    _stock("SIM02", "风栖能源", "26"),
    _stock("SIM03", "弦川物流", "17"),
    _stock("SIM04", "北辰制药", "35"),
)

SECOND_NS = 1_000_000_000
FIRST_HEADLINE_SECONDS = 45.0
NEWS_TEXT = (
    ("订单超出预期，市场上调业绩预测", "关键客户暂停采购，营收承压"),
    ("中标储能项目，未来产能利用率有望上升", "新项目推迟，资本开支高于预期"),
    ("新增运输长约，预计毛利率改善", "主要航线中断，运营成本可能上升"),
    ("临床试验达到主要终点", "关键试验进度延迟"),
)


@dataclass
class PriceState:
    log_price: float = 0.0
    fundamental: float = 0.0
    sentiment: float = 0.0
    move: float = 0.0


@dataclass(frozen=True)
class Headline:
    symbol: str
    direction: int
    impact: float
    genuine: bool
    verify_at: float
    release_at: float
    reaction_at: float
    target_tick: int
    floor_tick: int


@dataclass
class NewsReaction:
    symbol: str
    starts_at: float
    duration: float
    sentiment: float
    fundamental: float = 0.0
    delivered: float = 0.0


class FictionalMarket(SimulationAgent):
    """Market makers quote around a stochastic reference. Trades clear in the exchange."""

    def __init__(self, arena: MultiAgentExchangeArena, seed: int) -> None:
        self.rng = Random(seed ^ 0xF17C)
        self.quotes = {spec.symbol: PriceState() for spec in FICTIONAL_SYMBOLS}
        self.sids = {spec.symbol: arena.exchange.sym_to_id[spec.symbol] for spec in FICTIONAL_SYMBOLS}
        self.accounts = {spec.symbol: 80 + i for i, spec in enumerate(FICTIONAL_SYMBOLS)}
        self.next_headline = FIRST_HEADLINE_SECONDS
        self.pending: list[Headline] = []
        self.upcoming: Headline | None = None
        self.reactions: list[NewsReaction] = []
        self.maker_plans: list[Headline] = []
        self.verified: dict[float, bool] = {}
        self.published: list[Headline] = []
        for symbol, account in self.accounts.items():
            arena.exchange.deposit_cash(account, cash_from_str("100000000"))
            arena.exchange.deposit_security(account, self.sids[symbol], 200_000)

    def prepare_quotes(self, elapsed: float = 0.0) -> dict[int, int]:
        common = self.rng.gauss(0, 1)
        references = {}
        for i, spec in enumerate(FICTIONAL_SYMBOLS):
            state = self.quotes[spec.symbol]
            target = state.fundamental + state.sentiment
            maker_plan = next((plan for plan in reversed(self.maker_plans)
                               if plan.symbol == spec.symbol and plan.reaction_at <= elapsed < plan.verify_at + 14), None)
            if maker_plan:
                confidence = min(0.7, (elapsed - maker_plan.reaction_at) / 10)
                target += (log(maker_plan.target_tick / spec.ref_px_tick) - state.fundamental) * confidence
            volatility = 0.0016 + i * 0.0004
            noise = 0.35 * common + 0.94 * self.rng.gauss(0, 1)
            state.move = 0.025 * (target - state.log_price) + volatility * noise
            state.log_price = max(-0.5, min(0.5, state.log_price + state.move))
            state.sentiment *= 0.96
            raw_price = spec.ref_px_tick * exp(state.log_price)
            if maker_plan:
                raw_price = max(raw_price, maker_plan.floor_tick)
            references[self.sids[spec.symbol]] = round(raw_price / spec.tick_step) * spec.tick_step
        return references

    def step(self, exchange: FastClearingExchange, oid_gen: Callable[[], int], _rng: Random, ts_ns: int) -> None:
        for spec in FICTIONAL_SYMBOLS:
            sid = self.sids[spec.symbol]
            state = self.quotes[spec.symbol]
            book = exchange.snapshot_l2(sid, 1)
            if not book["bids"] or not book["asks"]:
                continue
            bid, ask = book["bids"][0][1], book["asks"][0][1]
            imbalance = (bid - ask) / max(1, bid + ask)
            buy_probability = 0.5 + 0.42 * tanh(75 * state.move + 0.8 * imbalance + 8 * state.sentiment)
            side = Side.BUY if self.rng.random() < buy_probability else Side.SELL
            base_lots = exp(self.rng.gauss(log(2.5), 0.55))
            size_scale = 1 + min(1.5, 220 * abs(state.move))
            lots = max(1, min(18, round(base_lots * size_scale)))
            exchange.submit_order(
                oid_gen(), self.accounts[spec.symbol], sid, int(side), int(OrderType.MARKET_5LVL_IOC),
                int(TimeInForce.IOC), 0, lots * 100, int(STPMode.CANCEL_OLDEST), ts_ns,
            )

    def reset_news(self) -> None:
        self.pending.clear()
        self.reactions.clear()
        self.maker_plans.clear()
        self.verified.clear()
        self.published.clear()
        self.next_headline = FIRST_HEADLINE_SECONDS
        self._plan_headline(self.next_headline)

    def export_news(self) -> dict:
        return deepcopy({
            "pending": self.pending, "reactions": self.reactions, "maker_plans": self.maker_plans,
            "verified": self.verified, "published": self.published,
            "next_headline": self.next_headline, "upcoming": self.upcoming,
        })

    def restore_news(self, saved: dict) -> None:
        snapshot = deepcopy(saved)
        self.pending = snapshot["pending"]
        self.reactions = snapshot["reactions"]
        self.maker_plans = snapshot["maker_plans"]
        self.verified = snapshot["verified"]
        self.published = snapshot["published"]
        self.next_headline = snapshot["next_headline"]
        self.upcoming = snapshot["upcoming"]

    def _plan_headline(self, release_at: float) -> None:
        spec = self.rng.choice(FICTIONAL_SYMBOLS)
        direction = 1 if self.rng.random() < 0.5 else -1
        impact = self.rng.uniform(0.025, 0.06)
        genuine = self.rng.random() < 0.65
        state = self.quotes[spec.symbol]
        current = spec.ref_px_tick * exp(state.log_price)
        target = current * exp(direction * impact)
        reaction_at = release_at + self.rng.uniform(12, 22)
        self.upcoming = Headline(
            spec.symbol, direction, impact, genuine, reaction_at + self.rng.uniform(18, 28),
            release_at, reaction_at,
            round(target / spec.tick_step) * spec.tick_step,
            round(min(current, target) * 0.975 / spec.tick_step) * spec.tick_step,
        )

    def describe(self, symbol: str, direction: int) -> str:
        index = next(i for i, spec in enumerate(FICTIONAL_SYMBOLS) if spec.symbol == symbol)
        return NEWS_TEXT[index][0 if direction > 0 else 1]

    def advance_news(self, elapsed: float, publish: Callable[[str, str, str], None]) -> None:
        self.maker_plans = [plan for plan in self.maker_plans if plan.verify_at + 14 >= elapsed]
        for story in self.pending[:]:
            if story.verify_at > elapsed:
                continue
            self.pending.remove(story)
            self.verified[story.release_at] = story.genuine
            if len(self.verified) > 40:
                del self.verified[next(iter(self.verified))]
            name = next(spec.name for spec in FICTIONAL_SYMBOLS if spec.symbol == story.symbol)
            if story.genuine:
                publish("消息已证实", f"{name}确认此前传闻。", "INFO")
            else:
                self.reactions.append(NewsReaction(story.symbol, story.verify_at + 10, 12, -story.direction * story.impact))
                publish("传闻遭辟谣", f"{name}否认此前传闻，短线订单可能反向。", "WARN")
        story = self.upcoming
        if story and elapsed >= story.release_at:
            positive = story.direction > 0
            self.pending.append(story)
            self.published = [*self.published[-19:], story]
            signed_impact = story.direction * story.impact
            self.reactions.append(NewsReaction(story.symbol, story.reaction_at, 14, signed_impact,
                                               signed_impact if story.genuine else 0.0))
            if story.genuine:
                self.maker_plans.append(story)
            detail = self.describe(story.symbol, story.direction)
            publish("利好传闻 · 待核实" if positive else "利空传闻 · 待核实",
                    f"{story.symbol} {detail}。", "GOOD" if positive else "WARN")
            self.next_headline = elapsed + self.rng.uniform(75, 120)
            self._plan_headline(self.next_headline)
        for reaction in self.reactions[:]:
            fraction = max(0.0, min(1.0, (elapsed - reaction.starts_at) / reaction.duration))
            delta = fraction - reaction.delivered
            if delta <= 0:
                continue
            state = self.quotes[reaction.symbol]
            state.sentiment += reaction.sentiment * delta
            state.fundamental = max(-0.25, min(0.25, state.fundamental + reaction.fundamental * delta))
            reaction.delivered = fraction
            if fraction == 1:
                self.reactions.remove(reaction)
