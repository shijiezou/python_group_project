"""Module 2: Kurumi Scenario Director, SAN/BPM Psychological Engine, StopHunter NPC & SL Checkpoints.

Components:
1. `StopHunterAgent(SimulationAgent)`: Adversarial Ginza desk operator (#95) that monitors Player's
   leverage (`>= 10x`), distance to estimated liquidation price (`< 3%`), and top-5 order book depth;
   injects opposing `MARKET_5LVL_IOC` ambush sweeps to pierce price and trigger real forced liquidation.
2. `PsychologicalEngine`: Models Kurumi's `SAN` (`0..100`) and heart rate `BPM` (`68..190`),
   4 portrait expressions (`CONFIDENT_SMILE`, `SWEATING`, `PUPIL_QUAKE`, `BANKRUPT_YANYI`),
   `SAN < 50` Hand-Tremor (`±1~3 Tick` order price offset), `SAN < 25` Tilt (`1.5s` close hesitation +
   double-down inducement), and `"喝冰美式"` (`+20 SAN`, `30s` cooldown).
3. `KurumiScenarioDirector`: Orchestrates Chapters 1–4, macro event choice cards (with auto-pause /
   auto-resume), SL Fate Checkpoints via `ExchangeSnapshotStore`, and attribution report generation.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import chain
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from src.analytics.attribution import compute_attribution_from_equity
from src.bots.simulation_agents import (
    BotSettings,
    DEFAULT_SYMBOLS,
    MultiAgentExchangeArena,
    POISSON_REGIMES,
    SimulationAgent,
    SymbolSpec,
)
from src.core.fixed_point import (
    CASH_SCALE,
    PRICE_SCALE,
    cash_from_str,
    format_cash,
    format_price,
)


def cash_to_str(cash_micro: int) -> str:
    return format_cash(cash_micro, decimals=2)


def price_to_str(price_tick: int) -> str:
    return format_price(price_tick)
from src.core.models import OrderType, Side, STPMode, TimeInForce
from src.game.event_trade import EVENT_ACCOUNT, EVENT_BUDGET_CAP, EventPulse, EventTrade
from src.game.fictional_market import FICTIONAL_SYMBOLS, SECOND_NS, FictionalMarket
from src.game.institution import FOLLOW_ACCOUNT, INSTITUTION_ACCOUNT, InstitutionDesk
from src.game.resting_liquidity import RestingLiquidity
from src.game.margin_engine import (
    DEFAULT_PLAYER_INITIAL_CASH_MICRO,
    LiquidationEvent,
    MarginAccountEngine,
    MarginOrderOutcome,
    MarginRiskState,
    MarginSnapshot,
    VALID_LEVERAGES,
)
from src.ledger.reconcile_audit import run_independent_reconciliation
from src.matching._fast_core import FastClearingExchange
from src.storage.snapshot_store import ExchangeSnapshotStore

STOP_HUNTER_ACCOUNT_ID: int = 95
COFFEE_SAN_RESTORE: int = 20
COFFEE_COOLDOWN_SEC: float = 30.0
FIRST_MACRO_EVENT_SECONDS = 120
MACRO_EVENT_INTERVAL_SECONDS = 240
MIN_EVENT_WALL_SECONDS = 45
EVENT_DROUGHT = replace(next(regime for regime in POISSON_REGIMES if regime.code == "LIQUIDITY_DROUGHT"),
                        depth_scale=0.25)


@dataclass(frozen=True, slots=True)
class ChapterSpec:
    chapter_id: int
    title: str
    subtitle: str
    initial_cash_micro: int
    target_equity_micro: int
    default_speed: float
    poisson_enabled: bool
    initial_unlocked_leverages: tuple[int, ...]
    sl_charges: int
    intro_line: str
    objective_hint: str


CHAPTER_SPECS: dict[int, ChapterSpec] = {
    1: ChapterSpec(
        chapter_id=1,
        title="第 1 章《新手村的甜头》",
        subtitle="低波动均值回归 · Post-Only 赚取价差解锁高倍杠杆",
        initial_cash_micro=cash_from_str("300000.000000"),
        target_equity_micro=cash_from_str("303000.000000"),
        default_speed=1.0,
        poisson_enabled=False,
        initial_unlocked_leverages=(1, 5),
        sl_charges=1,
        intro_line="「30 万本金入场！盘口这么厚，只要挂 Post-Only 吃 Maker 价差，交易好像也没那么难嘛♪」",
        objective_hint="使用 Post-Only 限价单完成至少 1 笔被动成交以解锁 10x/20x 杠杆，并将净资产提升至 30.30 万元。",
    ),
    2: ChapterSpec(
        chapter_id=2,
        title="第 2 章《决议之夜的双向插针》",
        subtitle="流动性瞬间枯竭（20% 深度）· 10 秒天地双针洗盘",
        initial_cash_micro=cash_from_str("300000.000000"),
        target_equity_micro=cash_from_str("330000.000000"),
        default_speed=1.0,
        poisson_enabled=True,
        initial_unlocked_leverages=(1, 5, 10, 20),
        sl_charges=1,
        intro_line="「等等……做市商怎么突然集体撤单了？！买一卖一中间全是空的——决议数据要公布了！！」",
        objective_hint="在盘口厚度骤降至 20% 与连续一买一卖五档市价双向插针中存活，并将净资产推进至 33.00 万元。",
    ),
    3: ChapterSpec(
        chapter_id=3,
        title="第 3 章《猎杀止损的银座操盘手》",
        subtitle="对手盘高倍强平线侦测 · 五档市价精准定点爆破",
        initial_cash_micro=cash_from_str("300000.000000"),
        target_equity_micro=cash_from_str("420000.000000"),
        default_speed=1.0,
        poisson_enabled=True,
        initial_unlocked_leverages=(1, 5, 10, 20),
        sl_charges=1,
        intro_line="「屏幕对面有人在盯着我的强平线……只要杠杆超过 10x 且贴近强平价 3% 以内，银座大鳄就会砸盘猎杀！」",
        objective_hint="在银座操盘手 StopHunter 的盯盘下守住强平安全垫（或诱敌反击），将净资产提升至 42.00 万元。",
    ),
    4: ChapterSpec(
        chapter_id=4,
        title="第 4 章《2,000 万终极偿债挑战》",
        subtitle="5x 高倍速非齐次泊松流 · 45 秒宏观黑天鹅事件抉择",
        initial_cash_micro=cash_from_str("300000.000000"),
        target_equity_micro=cash_from_str("20000000.000000"),
        default_speed=5.0,
        poisson_enabled=True,
        initial_unlocked_leverages=(1, 5, 10, 20),
        sl_charges=2,
        intro_line="「2,000 万终极目标开启！5 倍速订单流加上突发黑天鹅快讯……这一次，绝对不能在黎明前爆仓！」",
        objective_hint="在 5x 仿真倍速与每 45 秒触发的宏观黑天鹅抉择中利用复利与风控，向 2,000 万元终极净资产发起冲击！",
    ),
}


MACRO_EVENT_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "event_id": "RRR_CUT_SURPRISE",
        "title": "突发快讯 · 央行宣布意外降准 50BP",
        "speaker": "财经急电 · 午间突发",
        "dialogue": "流动性宽松预期开始发酵，买盘尚未全面入场。高频量化席位正在提前挂出冰山卖单，久留美该如何应对？",
        "choices": [
            {
                "choice_id": "ride_bull_pulse",
                "label": "顺势买入 · 立即开仓，等待市场反应 (+5 SAN)",
                "effect": "BULL_SWEEP",
                "san_delta": 5,
            },
            {
                "choice_id": "calm_maker_spread",
                "label": "被动做市 · 买一挂单，等待成交 (+10 SAN)",
                "effect": "CALM_BOOK",
                "san_delta": 10,
            },
        ],
    },
    {
        "event_id": "BLOCK_DISCOUNT_DUMP",
        "title": "异动警报 · 神秘机构折价 8% 大宗减持传闻",
        "speaker": "市场流言 · 席位追踪",
        "dialogue": "买盘前五档挂单正在急速变薄，空头冲击波随时可能砸穿支撑位！",
        "choices": [
            {
                "choice_id": "cancel_and_hedge",
                "label": "撤买单并减仓 · 卖出该标的至多半数净多仓 (+8 SAN)",
                "effect": "CANCEL_PLAYER_BUYS_BEAR_SWEEP",
                "san_delta": 8,
            },
            {
                "choice_id": "tank_the_dump",
                "label": "等待抛压后接盘 · 卖盘传导后买入，博反弹 (-10 SAN)",
                "effect": "BEAR_SWEEP",
                "san_delta": -10,
            },
        ],
    },
    {
        "event_id": "MM_CIRCUIT_DROUGHT",
        "title": "微结构危机 · 跨市场做市商风控熔断撤单",
        "speaker": "风控雷达 · 深度预警",
        "dialogue": "全市场做市商算法因波动率超限集体收缩报价，未来十余秒盘口深度将跌至冰点！",
        "choices": [
            {
                "choice_id": "sip_espresso_focus",
                "label": "撤买单并观望 · 保留现有持仓 (+12 SAN)",
                "effect": "DROUGHT_FOCUS",
                "san_delta": 12,
            },
            {
                "choice_id": "gamble_volatility",
                "label": "薄盘口抢反弹 · 深度收缩后买入，承担滑点 (-8 SAN)",
                "effect": "DROUGHT_VOLATILITY",
                "san_delta": -8,
            },
        ],
    },
)


class StopHunterAgent(SimulationAgent):
    """Ginza adversarial operator hunting high-leverage (`>=10x`) player positions near liquidation (`<3%`)."""

    def __init__(
        self,
        account_id: int,
        margin_engine: MarginAccountEngine,
        *,
        thin_depth_threshold_shares: int = 3_500,
        ambush_order_qty: int = 2_400,
        ambush_burst_count: int = 3,
        cooldown_ns: int = 4_000_000_000,
    ) -> None:
        super().__init__(account_id=account_id)
        self.margin_engine = margin_engine
        self.thin_depth_threshold_shares = thin_depth_threshold_shares
        self.ambush_order_qty = ambush_order_qty
        self.ambush_burst_count = ambush_burst_count
        self.cooldown_ns = cooldown_ns

        self.enabled: bool = False
        self.active_symbol: str = "000001.SZ"
        self.ambush_count: int = 0
        self.last_ambush_ts_ns: int = 0
        self.last_ambush_info: dict[str, Any] | None = None

    def evaluate_target(
        self,
        exchange: FastClearingExchange,
        active_symbol: str = "000001.SZ",
    ) -> tuple[bool, Side | None, int, MarginSnapshot]:
        """Check all 3 StopHunter trigger conditions:
        1. Player `leverage >= 10`
        2. Player holds open leveraged position with `safe_distance_bps < 300` (`< 3.00%`)
        3. Vulnerable side top-5 book depth `<= thin_depth_threshold_shares`
        """
        snap = self.margin_engine.snapshot(exchange, active_symbol=active_symbol)
        if not self.enabled:
            return False, None, 0, snap
        if snap.leverage < 10:
            return False, None, 0, snap
        if snap.net_position_qty == 0 or snap.total_liabilities_micro <= 0:
            return False, None, 0, snap
        if snap.safe_distance_bps is None or snap.safe_distance_bps >= 300:
            return False, None, 0, snap

        sid = exchange.sym_to_id.get(active_symbol, 0)
        l2 = exchange.snapshot_l2(sid, 5)
        if snap.net_position_qty > 0:
            # Player is Long -> vulnerable side is BID book; Hunter attacks with SELL sweep
            top5_depth = sum(int(lvl[1]) for lvl in l2["bids"][:5])
            attack_side = Side.SELL
        else:
            # Player is Short -> vulnerable side is ASK book; Hunter attacks with BUY sweep
            top5_depth = sum(int(lvl[1]) for lvl in l2["asks"][:5])
            attack_side = Side.BUY

        if top5_depth <= 0 or top5_depth > self.thin_depth_threshold_shares:
            return False, None, top5_depth, snap

        return True, attack_side, top5_depth, snap

    def step(
        self,
        exchange: FastClearingExchange,
        oid_gen: Any,
        rng: random.Random,
        ts_ns: int,
        *,
        active_symbol: str | None = None,
    ) -> dict[str, Any] | None:
        if ts_ns - self.last_ambush_ts_ns < self.cooldown_ns:
            return None

        sym = active_symbol or self.active_symbol
        should_fire, attack_side, top5_depth, snap = self.evaluate_target(exchange, active_symbol=sym)
        if not should_fire or attack_side is None:
            return None

        sid = exchange.sym_to_id[sym]
        before_vol = int(exchange.snapshot_l2(sid, 1)["cum_volume"])
        oids: list[int] = []
        for idx in range(self.ambush_burst_count):
            oid = oid_gen()
            rc = exchange.submit_order(
                oid,
                self.account_id,
                sid,
                int(attack_side),
                int(OrderType.MARKET_5LVL_IOC),
                int(TimeInForce.IOC),
                0,
                self.ambush_order_qty,
                int(STPMode.CANCEL_OLDEST),
                ts_ns + idx,
            )
            if rc in (1, 2, 3, 4):
                oids.append(oid)

        after_l2 = exchange.snapshot_l2(sid, 1)
        swept_qty = int(after_l2["cum_volume"]) - before_vol
        if not oids:
            return None

        self.ambush_count += 1
        self.last_ambush_ts_ns = ts_ns
        self.last_ambush_info = {
            "ambush_seq": self.ambush_count,
            "ts_ns": ts_ns,
            "symbol": sym,
            "attack_side": "SELL" if attack_side == Side.SELL else "BUY",
            "pre_top5_depth": top5_depth,
            "player_leverage": snap.leverage,
            "player_safe_distance_pct": (snap.safe_distance_bps or 0) / 100.0,
            "swept_qty": swept_qty,
            "post_price": round(int(after_l2["last_price_tick"]) / PRICE_SCALE, 4),
            "order_ids": oids,
        }
        return self.last_ambush_info


class PsychologicalEngine:
    """Kurumi's real-time SAN (`0..100`) & ECG Heart Rate `BPM` (`68..190`) state machine."""

    def __init__(self, seed: int = 20261207) -> None:
        self._rng = random.Random(seed)
        self.san: int = 100
        self.bpm: int = 72
        self.last_coffee_mono: float = -1000.0
        self.peak_equity_micro: int = DEFAULT_PLAYER_INITIAL_CASH_MICRO
        self.last_tremor_offset_ticks: int = 0

    def reset(self, initial_equity_micro: int) -> None:
        self.san = 100
        self.bpm = 72
        self.last_coffee_mono = -1000.0
        self.peak_equity_micro = initial_equity_micro
        self.last_tremor_offset_ticks = 0

    @property
    def hand_tremor_active(self) -> bool:
        return self.san < 50

    @property
    def tilt_active(self) -> bool:
        return self.san < 25

    def coffee_cooldown_remaining(self, now_mono: float | None = None) -> float:
        now = time.monotonic() if now_mono is None else now_mono
        rem = COFFEE_COOLDOWN_SEC - (now - self.last_coffee_mono)
        return round(max(0.0, rem), 2)

    def drink_coffee(self, now_mono: float | None = None) -> dict[str, Any]:
        now = time.monotonic() if now_mono is None else now_mono
        rem = self.coffee_cooldown_remaining(now)
        if rem > 0.0:
            raise ValueError(f"冰美式技能冷却中，剩余 {rem:.1f} 秒")
        old_san = self.san
        self.san = min(100, self.san + COFFEE_SAN_RESTORE)
        self.bpm = max(68, self.bpm - 18)
        self.last_coffee_mono = now
        return {
            "old_san": old_san,
            "new_san": self.san,
            "restored": self.san - old_san,
            "bpm": self.bpm,
            "cooldown_sec": COFFEE_COOLDOWN_SEC,
        }

    def apply_san_delta(self, delta: int, bpm_spike: int = 0) -> None:
        self.san = max(0, min(100, self.san + int(delta)))
        if bpm_spike != 0:
            self.bpm = max(68, min(190, self.bpm + int(bpm_spike)))

    def on_order_slippage(self, slippage_micro: int, notional_micro: int) -> None:
        if slippage_micro <= 0 or notional_micro <= 0:
            return
        slip_bps = (slippage_micro * 10_000) // max(1, notional_micro)
        if slip_bps >= 15:
            san_hit = min(18, max(3, int(slip_bps // 8)))
            self.apply_san_delta(-san_hit, bpm_spike=min(35, int(slip_bps // 3)))

    def update_from_margin(self, snap: MarginSnapshot, is_bankrupt_or_liquidated: bool = False) -> None:
        if is_bankrupt_or_liquidated:
            self.san = min(self.san, 8)
            self.bpm = 186
            return

        if snap.net_equity_micro > self.peak_equity_micro:
            self.peak_equity_micro = snap.net_equity_micro

        drawdown_bps = 0
        if self.peak_equity_micro > 0 and snap.net_equity_micro < self.peak_equity_micro:
            drawdown_bps = ((self.peak_equity_micro - snap.net_equity_micro) * 10_000) // self.peak_equity_micro

        # Gradual SAN pressure from severe drawdown or Margin Call
        if snap.risk_state == MarginRiskState.MARGIN_CALL:
            self.san = max(0, self.san - 2)
        elif drawdown_bps >= 800:  # >= 8% drawdown from peak
            if self._rng.random() < 0.35:
                self.san = max(0, self.san - 1)

        # Compute target BPM in [68, 190] from SAN, leverage stress, drawdown, and risk state
        stress_from_san = ((100 - self.san) * 90) // 100
        lev_stress = 0 if snap.total_liabilities_micro == 0 else snap.leverage
        dd_stress = min(28, drawdown_bps // 50)
        call_stress = 26 if snap.risk_state == MarginRiskState.MARGIN_CALL else 0
        jitter = self._rng.randint(-2, 2)
        target_bpm = 70 + stress_from_san + lev_stress + dd_stress + call_stress + jitter
        self.bpm = max(68, min(190, (self.bpm * 2 + target_bpm) // 3))

    def maybe_apply_hand_tremor(
        self,
        price_tick: int,
        lower_limit_tick: int,
        upper_limit_tick: int,
        tick_step: int,
        *,
        force_deterministic: bool = False,
    ) -> tuple[int, int]:
        """When `SAN < 50`, shift manual limit order price by `±1 ~ 3 Tick` inside price cage."""
        self.last_tremor_offset_ticks = 0
        if not self.hand_tremor_active:
            return price_tick, 0

        # Higher probability as SAN approaches 0 (75% at SAN=49 -> 100% when SAN<=25 or forced)
        prob = 1.0 if (force_deterministic or self.san <= 25) else 0.75
        if self._rng.random() > prob:
            return price_tick, 0

        mag = self._rng.randint(1, 3)
        sign = 1 if self._rng.random() < 0.5 else -1
        offset_ticks = sign * mag
        shifted = price_tick + offset_ticks * tick_step
        clamped = max(lower_limit_tick, min(upper_limit_tick, shifted))
        if clamped == price_tick:
            # Flip sign if clamped hit boundary
            clamped = max(lower_limit_tick, min(upper_limit_tick, price_tick - offset_ticks * tick_step))
        actual_offset = (clamped - price_tick) // max(1, tick_step)
        self.last_tremor_offset_ticks = actual_offset
        return clamped, actual_offset

    def expression_state(self, snap: MarginSnapshot, game_status: str) -> str:
        if game_status in ("LIQUIDATED", "BANKRUPT"):
            return "BANKRUPT_YANYI"
        if self.san < 35 or snap.risk_state in (MarginRiskState.MARGIN_CALL, MarginRiskState.FORCED_LIQUIDATION):
            return "PUPIL_QUAKE"
        if self.san < 65 or snap.net_equity_micro < self.peak_equity_micro * 97 // 100:
            return "SWEATING"
        return "CONFIDENT_SMILE"

    def to_dict(self, snap: MarginSnapshot, game_status: str, now_mono: float | None = None) -> dict[str, Any]:
        expr = self.expression_state(snap, game_status)
        expr_labels = {
            "CONFIDENT_SMILE": "自信微笑",
            "SWEATING": "扶额冒汗",
            "PUPIL_QUAKE": "瞳孔地震",
            "BANKRUPT_YANYI": "破产颜艺",
        }
        debuffs: list[dict[str, Any]] = []
        if self.hand_tremor_active:
            debuffs.append(
                {
                    "code": "HAND_TREMOR",
                    "name": "手抖状态 (SAN < 50)",
                    "desc": "手动限价单有概率发生 ±1~3 Tick 价格偏移",
                }
            )
        if self.tilt_active:
            debuffs.append(
                {
                    "code": "TILT_OVERHEAD",
                    "name": "上头状态 (SAN < 25)",
                    "desc": "平仓触发 1.5s 犹豫延迟确认，并浮现加倍杠杆补仓诱导",
                }
            )
        return {
            "san": self.san,
            "bpm": self.bpm,
            "expression": expr,
            "expression_label": expr_labels[expr],
            "hand_tremor": self.hand_tremor_active,
            "tilt_overhead": self.tilt_active,
            "close_hesitation_ms": 1500 if self.tilt_active else 0,
            "induce_double_down": self.tilt_active,
            "debuffs": debuffs,
            "coffee_cooldown_sec": self.coffee_cooldown_remaining(now_mono),
            "last_tremor_offset_ticks": self.last_tremor_offset_ticks,
        }

    def export_state(self) -> dict[str, Any]:
        return {
            "san": self.san,
            "bpm": self.bpm,
            "peak_equity_micro": self.peak_equity_micro,
            "last_tremor_offset_ticks": self.last_tremor_offset_ticks,
        }

    def restore_state(self, data: dict[str, Any]) -> None:
        self.san = int(data["san"])
        self.bpm = int(data["bpm"])
        self.peak_equity_micro = int(data["peak_equity_micro"])
        self.last_tremor_offset_ticks = int(data.get("last_tremor_offset_ticks", 0))
        self.last_coffee_mono = -1000.0


@dataclass(slots=True)
class FateCheckpointRecord:
    snapshot_id: str
    chapter_id: int
    label: str
    created_at_mono: float
    margin_state: dict[str, Any]
    psych_state: dict[str, Any]
    director_meta: dict[str, Any]


class KurumiScenarioDirector:
    """Master game session controller coupling `MultiAgentExchangeArena`, Margin, SAN/BPM & SL Store."""

    def __init__(self, snapshot_db_path: Path, seed: int = 20261207) -> None:
        self.snapshot_db_path = snapshot_db_path
        self.snapshot_store = ExchangeSnapshotStore(snapshot_db_path)
        self.seed = seed
        self.rng = random.Random(seed)

        self.market_time_ns = time.time_ns()
        self.market_mono = time.monotonic()
        self.arena = MultiAgentExchangeArena(seed=seed, symbols=DEFAULT_SYMBOLS + FICTIONAL_SYMBOLS, warmup_steps=0)
        self.fictional_market = FictionalMarket(self.arena, seed)
        self.institution = InstitutionDesk()
        self.pending_sweeps: list[tuple[float, str, Side, int, int]] = []
        self.event_trade: EventTrade | None = None
        self.event_pulse: EventPulse | None = None
        self.event_result: dict[str, Any] | None = None
        self.arena.exchange.deposit_cash(INSTITUTION_ACCOUNT, cash_from_str("5000000"))
        self._warm_up_market()
        self.resting_liquidity = RestingLiquidity(self.arena, seed)
        self._provision_special_accounts()

        self.margin = MarginAccountEngine()
        self.psych = PsychologicalEngine(seed=seed)
        self.stop_hunter = StopHunterAgent(account_id=STOP_HUNTER_ACCOUNT_ID, margin_engine=self.margin)
        self.arena.custom_agents.extend((self.fictional_market, self.stop_hunter))

        # Hook MarketDataHub trade stream so every fill (sync or background passive) is observable
        self._staged_trade_tuples: list[tuple[Any, ...]] = []
        self._install_hub_hook()

        self.active: bool = False
        self.sim_running: bool = True
        self.paused_for_event: bool = False
        self.sim_speed: float = 1.0
        self.poisson_mode: bool = False
        self.active_symbol: str = "000001.SZ"

        self.chapter_id: int = 1
        self.game_status: str = "IDLE"  # IDLE | PLAYING | VICTORY | LIQUIDATED | BANKRUPT
        self.step_counter: int = 0
        self.chapter_started_mono: float = time.monotonic()
        self.next_macro_event_mono: float = 0
        self.next_macro_event_wall: float = 0

        # Chapter 2 scripted dual-whipsaw timeline
        self._ch2_drought_triggered: bool = False
        self._ch2_leg1_fired: bool = False
        self._ch2_leg2_fired: bool = False
        self._ch2_whipsaw_start_mono: float = 0.0

        # Fate SL checkpoints & News feed
        self.sl_charges_remaining: int = 1
        self.latest_checkpoint: FateCheckpointRecord | None = None
        self.pending_event_card: dict[str, Any] | None = None
        self.news_feed: deque[dict[str, Any]] = deque(maxlen=40)
        self.chart_marks: dict[str, deque] = {symbol: deque(maxlen=60) for symbol in self.arena.specs}
        self.dialogue_line: str = CHAPTER_SPECS[1].intro_line
        self.market_epoch: int = 0

        # Initialize default Chapter 1 ready-to-view state
        self.start_chapter(1, symbol=FICTIONAL_SYMBOLS[0].symbol)

    def _warm_up_market(self) -> None:
        # Coarse early trades and dense recent trades produce actual fills at every chart scale.
        end = self.market_time_ns // SECOND_NS
        hour = 3600
        day = 24 * hour
        warmup_rng = random.Random(self.seed ^ 0xCA11)
        listed = {self.arena.exchange.sym_to_id[spec.symbol]: spec for spec in DEFAULT_SYMBOLS}
        paths = {sid: 0.0 for sid in listed}
        spacings = (
            range(-10 * day, -4 * day, 3 * hour),
            range(-4 * day, -4 * hour, hour),
            range(-4 * hour, -360, 60),
            range(-360, 0),
        )
        for offset in chain.from_iterable(spacings):
            stamp = (end + offset) * SECOND_NS
            quotes = self.fictional_market.prepare_quotes()
            for sid, spec in listed.items():
                move = max(-0.006, min(0.006, paths[sid] * 0.86 + warmup_rng.gauss(0, 0.0008)))
                paths[sid] = move
                quotes[sid] = round(spec.ref_px_tick * (1 + move) / spec.tick_step) * spec.tick_step
            for maker in self.arena.mm_bots:
                maker.step(self.arena.exchange, self.arena.next_order_id, warmup_rng, stamp,
                           reference_px_tick=quotes[maker.sym_id])
            self.fictional_market.step(self.arena.exchange, self.arena.next_order_id, self.arena.rng, stamp)
            for sid in listed:
                side = Side.BUY if warmup_rng.random() < 0.5 else Side.SELL
                self.arena.shock_bot.trigger_shock_wave(
                    self.arena.exchange, sid, side, self.arena.next_order_id,
                    burst_orders=1, order_qty=100 * warmup_rng.randint(1, 3), ts_ns=stamp, same_timestamp=True,
                )
            self.arena.hub.ingest_from_exchange(emit_snapshots=False, retain_book_deltas=False)

    def _provision_special_accounts(self) -> None:
        """Fund StopHunter (#95) and disable Account #2 auto-strategy interference if needed."""
        ex = self.arena.exchange
        if ex.get_cash_available(STOP_HUNTER_ACCOUNT_ID) == 0:
            ex.deposit_cash(STOP_HUNTER_ACCOUNT_ID, cash_from_str("300000000.000000"))
            for sid in range(len(self.arena.specs)):
                ex.deposit_security(STOP_HUNTER_ACCOUNT_ID, sid, 800_000)

    def _install_hub_hook(self) -> None:
        director = self
        # The UI displays ten rows after merging up to ten ticks per price bucket.
        self.arena.hub.snapshot_depth = 100

        def _on_trade(frame: dict[str, Any]) -> None:
            sym = str(frame.get("symbol", "000001.SZ"))
            sid = director.arena.exchange.sym_to_id.get(sym, 0)
            side_int = 1 if frame.get("taker_side") == "BUY" else 2
            tup = (
                int(frame.get("engine_seq", 0)),
                int(frame.get("ts_ns", 0)),
                2,
                sid,
                int(frame.get("taker_order_id", 0)),
                int(frame.get("maker_order_id", 0)),
                int(frame.get("taker_account_id", 0)),
                int(frame.get("maker_account_id", 0)),
                side_int,
                int(frame.get("price_tick", 0)),
                int(frame.get("qty", 0)),
                0,
            )
            director._staged_trade_tuples.append(tup)
            player = director.margin.player_account_id
            involved_account = next((acc for acc in (player, FOLLOW_ACCOUNT, EVENT_ACCOUNT)
                                     if acc in (tup[6], tup[7])), None)
            if involved_account is not None:
                bought = (side_int == 1) == (involved_account == tup[6])
                director.chart_marks[sym].append({"time": tup[1] // SECOND_NS, "side": "BUY" if bought else "SELL"})

        self.arena.hub.on_trade = _on_trade  # type: ignore[method-assign]

    def _drain_and_ingest_trades(self) -> list[tuple[Any, ...]]:
        self._staged_trade_tuples.clear()
        self.arena.hub.ingest_from_exchange(emit_snapshots=True)
        out = list(self._staged_trade_tuples)
        self._staged_trade_tuples.clear()
        return out

    def push_news(self, tag: str, text: str, level: str = "INFO") -> None:
        self.news_feed.appendleft(
            {
                "ts": time.strftime("%H:%M:%S", time.localtime(self.market_time_ns // SECOND_NS)),
                "tag": tag,
                "text": text,
                "level": level,
            }
        )

    def _unborrowed_cash(self) -> int:
        cash = self.arena.exchange.get_cash_available(self.margin.player_account_id)
        return max(0, cash - self.margin.cash_debt_micro - self.margin.accrued_interest_micro)

    def buy_intel(self, kind: str) -> None:
        if self.game_status != "PLAYING":
            raise ValueError("本局已结束")
        self.institution.buy_intel(
            self.arena, self.fictional_market, self.margin.player_account_id, self._unborrowed_cash(),
            kind, self.market_mono - self.chapter_started_mono,
        )

    def start_follow(self, symbol: str, budget_cny: int) -> None:
        if self.game_status != "PLAYING":
            raise ValueError("本局已结束")
        self.institution.start_follow(
            self.arena, self.fictional_market, self.margin.player_account_id, self._unborrowed_cash(),
            symbol, budget_cny, self.market_mono - self.chapter_started_mono, self.market_time_ns,
        )
        self._ingest_player_fills(self._drain_and_ingest_trades())

    def _ingest_player_fills(self, events: list) -> None:
        self.margin.ingest_passive_player_fills(events, list(self.arena.exchange.id_to_sym))

    def _close_follow(self) -> dict | None:
        receipt = self.institution.close_follow(self.arena, self.margin.player_account_id, self.market_time_ns)
        self.arena.hub.ingest_from_exchange()
        if receipt:
            self.push_news("跟单结算", f"{receipt['symbol']} 玩家净收益 {receipt['player_pnl_cny']:+,.2f} 元，机构分成 {receipt['share_cny']:,.2f} 元。")
        return receipt

    def close_follow(self) -> dict | None:
        self._staged_trade_tuples.clear()
        receipt = self._close_follow()
        self._ingest_player_fills(self._staged_trade_tuples)
        self._staged_trade_tuples.clear()
        return receipt

    @property
    def has_open_event_trade(self) -> bool:
        return self.event_trade is not None and not self.event_trade.settled

    def _advance_event_trade(self, *, exit_now: bool = False) -> None:
        trade = self.event_trade
        if trade is None or trade.settled:
            return
        changed = trade.advance(
            self.arena, self.margin.player_account_id, self.market_mono, self.market_time_ns, exit_now=exit_now
        )
        if changed:
            self.arena.hub.ingest_from_exchange()
        if trade.settled:
            state = trade.state(self.arena, self.market_mono)
            if state["entry_qty"]:
                pnl = state["pnl_cny"]
                self.push_news("事件交易结算", f"{trade.symbol} 成交 {state['entry_qty']} 股，净盈亏 {pnl:+,.2f} 元。",
                               "GOOD" if pnl > 0 else "WARN" if pnl < 0 else "INFO")
            else:
                self.push_news("事件交易结算", f"{trade.symbol} 未成交，事件预算已退回。")

    def _open_event_trade(self, pulse: EventPulse, mode: str, *, entry_at: float) -> None:
        budget = min(EVENT_BUDGET_CAP, self._unborrowed_cash() // 20)
        if budget <= 0:
            self.event_result["note"] = "可用自有现金不足，事件交易未下单。"
            return
        self.arena.exchange.transfer_cash(self.margin.player_account_id, EVENT_ACCOUNT, budget)
        entry_until = pulse.starts_at + 5 if mode == "maker" else entry_at + 4
        self.event_trade = EventTrade(pulse.symbol, mode, budget, entry_at, entry_until, pulse.turns_at + 7)
        self._advance_event_trade()

    def _defensive_event(self, symbol: str, *, reduce: bool) -> None:
        exchange = self.arena.exchange
        player = self.margin.player_account_id
        sid = exchange.sym_to_id[symbol]
        cancelled = 0
        for order in exchange.list_open_orders(account_id=player, sym_id=sid, limit=500):
            if order["side"] == "BUY" and self.margin.cancel_player_order(exchange, order["order_id"], self.market_time_ns):
                cancelled += 1
        self.event_result["cancelled"] = cancelled
        if not reduce:
            return
        net = self.margin.snapshot(exchange, active_symbol=symbol).net_position_qty
        qty = min(max(0, net // 2), exchange.get_sec_available(player, sid))
        if qty:
            result = self.margin.submit_leveraged_order(
                exchange, self.arena.next_order_id, symbol=symbol, side=Side.SELL,
                order_type=OrderType.MARKET_5LVL_IOC, tif=TimeInForce.IOC, price_tick=0,
                qty=qty, ts_ns=self.market_time_ns, drain_events_cb=self._drain_and_ingest_trades,
            )
            self.event_result["reduced_qty"] = result.filled_qty
            self.event_result["reduce_avg_price"] = result.avg_fill_px_tick / PRICE_SCALE
            self.event_result["reduce_fee_cny"] = result.fee_micro / CASH_SCALE

    # ------------------------------------------------------------------
    # Chapter Initialization
    # ------------------------------------------------------------------
    def start_chapter(
        self,
        chapter_id: int = 1,
        *,
        initial_cash_micro: int | None = None,
        symbol: str = "000001.SZ",
    ) -> dict[str, Any]:
        if chapter_id not in CHAPTER_SPECS:
            raise ValueError(f"未知章节编号 {chapter_id}，可选章节：1..4")
        if symbol not in self.arena.specs:
            raise ValueError(f"未知标的 {symbol!r}")
        if self.institution.follow:
            raise ValueError("请先结清机构跟单，再开启新章节")
        if self.has_open_event_trade:
            raise ValueError("请先等事件持仓结算，再开启新章节")

        spec = CHAPTER_SPECS[chapter_id]
        self.chapter_id = chapter_id
        self.active = True
        self.sim_running = True
        self.paused_for_event = False
        self.pending_event_card = None
        self.active_symbol = symbol

        init_cash = initial_cash_micro if initial_cash_micro is not None else spec.initial_cash_micro
        self.margin = MarginAccountEngine(
            initial_cash_micro=init_cash,
            unlocked_leverages=set(spec.initial_unlocked_leverages),
        )
        self.margin.setup_accounts(self.arena.exchange)
        self.stop_hunter.margin_engine = self.margin
        self.stop_hunter.ambush_count = 0
        self.stop_hunter.last_ambush_info = None
        self.stop_hunter.last_ambush_ts_ns = 0

        self.psych.reset(init_cash)
        self.sim_speed = spec.default_speed
        self.poisson_mode = spec.poisson_enabled
        self.sl_charges_remaining = spec.sl_charges
        self.game_status = "PLAYING"
        self.step_counter = 0
        now_mono = time.monotonic()
        self.market_mono = now_mono
        self.market_time_ns = max(self.market_time_ns, time.time_ns())
        self.chapter_started_mono = now_mono
        self.next_macro_event_mono = now_mono + FIRST_MACRO_EVENT_SECONDS
        self.next_macro_event_wall = now_mono + MIN_EVENT_WALL_SECONDS
        self.dialogue_line = spec.intro_line
        self.news_feed.clear()
        for marks in self.chart_marks.values():
            marks.clear()
        self.fictional_market.reset_news()
        self.institution = InstitutionDesk()
        self.pending_sweeps.clear()
        self.event_trade = None
        self.event_pulse = None
        self.event_result = None

        # Configure chapter-specific market microstructure ecology
        self.arena.flow_scheduler.clear_forced_regime()
        if chapter_id == 1:
            self.stop_hunter.enabled = False
            self.arena.configure_bots(BotSettings(quote_levels=8, quote_qty=600, shock_qty=0), ts_ns=self.market_time_ns)
            self.push_news("新手引导", "盘口深度充沛！建议使用 Post-Only 挂单赚取买卖价差并解锁 10x/20x 杠杆。", "GOOD")
        elif chapter_id == 2:
            self.stop_hunter.enabled = False
            self.arena.configure_bots(BotSettings(quote_levels=5, quote_qty=100, shock_qty=2_200), ts_ns=self.market_time_ns)
            self._ch2_drought_triggered = False
            self._ch2_leg1_fired = False
            self._ch2_leg2_fired = False
            self._ch2_whipsaw_start_mono = now_mono
            self.push_news("议息前夜", "距利率决议公布仅剩数秒，做市商报价正在急剧萎缩！", "WARN")
        elif chapter_id == 3:
            self.stop_hunter.enabled = True
            self.arena.configure_bots(BotSettings(quote_levels=5, quote_qty=200, shock_qty=1_500), ts_ns=self.market_time_ns)
            self.push_news("对手盘预警", "银座操盘手佐藤已上线！高倍杠杆（>=10x）贴近强平价 <3% 将遭五档突袭！", "DANGER")
        else:
            self.stop_hunter.enabled = True
            self.arena.configure_bots(BotSettings(quote_levels=6, quote_qty=250, shock_qty=1_800), ts_ns=self.market_time_ns)
            self.push_news("终极挑战", "5x 倍速非齐次泊松流已激活，盘中会出现宏观突发事件。", "WARN")

        # Refresh order books cleanly and save initial Fate SL checkpoint
        references = self.fictional_market.prepare_quotes()
        self.resting_liquidity.refresh(self.arena, references, self.market_time_ns, force=True)
        self.arena.step_simulation(ts_ns=self.market_time_ns, emit_snapshots=True,
                                   reference_prices=references)
        self._staged_trade_tuples.clear()
        self.save_fate_checkpoint(f"第 {chapter_id} 章初始命运存档点")
        self.market_epoch += 1
        return self.get_state()

    # ------------------------------------------------------------------
    # Fate Checkpoint Save / Load (SL "后悔药")
    # ------------------------------------------------------------------
    def save_fate_checkpoint(self, label: str) -> str:
        sid = f"kurumi_ch{self.chapter_id}_{int(time.time() * 1000)}_{self.step_counter}"
        meta = self.snapshot_store.save_arena_snapshot(
            self.arena,
            label=label,
            snapshot_id=sid,
        )
        self.latest_checkpoint = FateCheckpointRecord(
            snapshot_id=meta["snapshot_id"],
            chapter_id=self.chapter_id,
            label=label,
            created_at_mono=time.monotonic(),
            margin_state=self.margin.export_state(),
            psych_state=self.psych.export_state(),
            director_meta={
                "step_counter": self.step_counter,
                "active_symbol": self.active_symbol,
                "sim_speed": self.sim_speed,
                "poisson_mode": self.poisson_mode,
                "market_time_ns": self.market_time_ns,
                "market_mono": self.market_mono,
                "fictional_quotes": deepcopy(self.fictional_market.quotes),
                "fictional_rng": self.fictional_market.rng.getstate(),
                "fictional_news": self.fictional_market.export_news(),
                "resting_liquidity": self.resting_liquidity.snapshot(),
                "institution": deepcopy(self.institution),
                "pending_sweeps": self.pending_sweeps[:],
                "event_trade": deepcopy(self.event_trade),
                "event_pulse": self.event_pulse,
                "event_result": deepcopy(self.event_result),
                "chart_marks": deepcopy(self.chart_marks),
                "news_feed": deepcopy(self.news_feed),
            },
        )
        self.push_news("命运存档", f"已自动凝结时间锚点：「{label}」", "INFO")
        return meta["snapshot_id"]

    def use_sl_restore(self) -> dict[str, Any]:
        if self.sl_charges_remaining <= 0:
            raise ValueError("本章节「后悔药」次数已耗尽，无法逆转时间线！")
        if self.latest_checkpoint is None:
            raise ValueError("当前没有可读取的命运存档点")

        ckpt = self.latest_checkpoint
        self.snapshot_store.load_into_arena(self.arena, ckpt.snapshot_id)
        self._install_hub_hook()
        self.margin.restore_state(ckpt.margin_state)
        self.psych.restore_state(ckpt.psych_state)
        # Restore calm focus bonus on rollback
        self.psych.san = max(60, self.psych.san)
        self.psych.bpm = min(95, self.psych.bpm)

        self.step_counter = int(ckpt.director_meta["step_counter"])
        self.active_symbol = str(ckpt.director_meta["active_symbol"])
        self.sim_speed = float(ckpt.director_meta["sim_speed"])
        self.poisson_mode = bool(ckpt.director_meta["poisson_mode"])
        self.market_time_ns = ckpt.director_meta["market_time_ns"]
        self.market_mono = ckpt.director_meta["market_mono"]
        self.fictional_market.quotes = deepcopy(ckpt.director_meta["fictional_quotes"])
        self.fictional_market.rng.setstate(ckpt.director_meta["fictional_rng"])
        self.fictional_market.restore_news(ckpt.director_meta["fictional_news"])
        self.resting_liquidity.restore(ckpt.director_meta["resting_liquidity"])
        self.institution = deepcopy(ckpt.director_meta["institution"])
        self.pending_sweeps = ckpt.director_meta["pending_sweeps"][:]
        self.event_trade = deepcopy(ckpt.director_meta["event_trade"])
        self.event_pulse = ckpt.director_meta["event_pulse"]
        self.event_result = deepcopy(ckpt.director_meta["event_result"])
        self.chart_marks = deepcopy(ckpt.director_meta["chart_marks"])
        self.news_feed = deepcopy(ckpt.director_meta["news_feed"])
        self.game_status = "PLAYING"
        self.paused_for_event = False
        self.pending_event_card = None
        self.sl_charges_remaining -= 1
        self.market_epoch += 1

        # Prevent immediate re-fire of Chapter 2 whipsaw right on restore tick
        self._ch2_whipsaw_start_mono = self.market_mono + 4.0
        self._schedule_next_macro_event()
        self.dialogue_line = f"「呼……刚才那是噩梦吗？！成功消耗 1 颗后悔药回到【{ckpt.label}】，这次一定要先撤单控杠杆！」"
        self.push_news("命运回溯", f"已无损读档恢复至「{ckpt.label}」，全市场账本守恒校验通过！", "GOOD")
        return self.get_state()

    # ------------------------------------------------------------------
    # Simulation Step & Scripted Chapter Events
    # ------------------------------------------------------------------
    def step(self, ts_ns: int | None = None, now_mono: float | None = None) -> dict[str, Any]:
        """Advance one simulation tick of the Kurumi arena, scripted events, and margin/SAN engines."""
        if not self.active or not self.sim_running or self.paused_for_event:
            return self.get_state()
        ended = self.game_status in ("VICTORY", "LIQUIDATED", "BANKRUPT")
        if ended and not self.institution.follow and not self.has_open_event_trade:
            return self.get_state()

        now_ns = self.market_time_ns = max(self.market_time_ns, ts_ns or time.time_ns())
        mono = self.market_mono = max(self.market_mono, time.monotonic() if now_mono is None else now_mono)
        if ended:
            self._staged_trade_tuples.clear()
            self.arena.step_simulation(ts_ns=now_ns, reference_prices=self.fictional_market.prepare_quotes())
            if self.institution.follow:
                self._close_follow()
            self._advance_event_trade(exit_now=True)
            self._ingest_player_fills(self._staged_trade_tuples)
            self._staged_trade_tuples.clear()
            return self.get_state()
        self.step_counter += 1
        self.stop_hunter.active_symbol = self.active_symbol  # type: ignore[attr-defined]

        # Chapter 2 scripted sequence: force LIQUIDITY_DROUGHT (20% depth) + 2-sided 5-level whipsaw within 10s
        if self.chapter_id == 2:
            self._run_chapter2_whipsaw_script(now_ns, mono)

        # Chapter 4 uses both a market-time interval and a wall-clock cooldown for the modal.
        if (self.chapter_id == 4 and mono >= self.next_macro_event_mono
                and time.monotonic() >= self.next_macro_event_wall and not self.has_open_event_trade):
            self.trigger_macro_event_card()
            return self.get_state()

        reg = self.arena.flow_scheduler.current_regime if self.poisson_mode else None
        self._staged_trade_tuples.clear()
        prev_ambush_cnt = self.stop_hunter.ambush_count

        # Step bots & market data hub
        elapsed = mono - self.chapter_started_mono
        self.fictional_market.advance_news(elapsed, self.push_news)
        self.institution.sync_verification(self.fictional_market.verified)
        references = self.fictional_market.prepare_quotes(elapsed)
        pulse = self.event_pulse
        if pulse and mono >= pulse.starts_at:
            if pulse.drought and mono < pulse.turns_at + 5:
                reg = EVENT_DROUGHT
            if mono >= pulse.ends_at:
                self.event_pulse = None
            else:
                sid = self.arena.exchange.sym_to_id[pulse.symbol]
                references[sid] = round(references.get(sid, pulse.anchor_tick) * pulse.price_factor(mono))
        self.resting_liquidity.refresh(self.arena, references, now_ns, depth_scale=reg.depth_scale if reg else 1)
        self.arena.step_simulation(ts_ns=now_ns, emit_snapshots=True, poisson_regime=reg,
                                   reference_prices=references)
        for scheduled in self.pending_sweeps[:]:
            due, symbol, side, rounds, qty = scheduled
            if mono < due:
                continue
            self.pending_sweeps.remove(scheduled)
            self.arena.shock_bot.trigger_shock_wave(
                self.arena.exchange, self.arena.exchange.sym_to_id[symbol], side, self.arena.next_order_id,
                burst_orders=rounds, order_qty=qty, ts_ns=now_ns,
            )
            self.arena.hub.ingest_from_exchange()
        position = self.institution.follow
        if position and (position.closing or elapsed >= position.exit_at):
            self._close_follow()
        self._advance_event_trade()
        passive_events = list(self._staged_trade_tuples)
        self._staged_trade_tuples.clear()

        # Attribute any passive Maker fills of Player (#1)
        prev_maker_fills = self.margin.maker_fill_count
        self._ingest_player_fills(passive_events)
        if self.chapter_id == 1 and self.margin.maker_fill_count > prev_maker_fills:
            if 10 not in self.margin.unlocked_leverages or 20 not in self.margin.unlocked_leverages:
                self.margin.unlock_leverage(10)
                self.margin.unlock_leverage(20)
                self.dialogue_line = "「漂亮！Post-Only 被动成交吃到了 Maker 价差，成功解锁 10x 与 20x 高倍杠杆！」"
                self.push_news("能力解锁", "完成 Post-Only 被动做市成交，10x / 20x 高倍杠杆现已解锁！", "GOOD")

        # Check if StopHunterAgent fired an ambush during this step
        if self.stop_hunter.ambush_count > prev_ambush_cnt and self.stop_hunter.last_ambush_info:
            info = self.stop_hunter.last_ambush_info
            self.psych.apply_san_delta(-14, bpm_spike=32)
            self.dialogue_line = (
                f"「糟了！！银座操盘手向盘口倾泻五档{ '卖' if info['attack_side']=='SELL' else '买' }单"
                f"（扫穿 {info['swept_qty']} 股），正在狙击我的强平价！！」"
            )
            self.push_news(
                "猎杀突袭",
                f"StopHunter 侦测到高倍薄盘口，发动 {info['attack_side']} 五档市价突袭扫单 {info['swept_qty']} 股！",
                "DANGER",
            )

        # Accrue financing interest & enforce `< 130%` Margin Call / `< 110%` Forced Liquidation
        self.margin.accrue_step_interest(self.arena.exchange)
        snap, liq_ev = self.margin.check_and_enforce_risk(
            self.arena.exchange,
            self.arena.next_order_id,
            now_ns,
            active_symbol=self.active_symbol,
            drain_events_cb=self._drain_and_ingest_trades,
        )

        self._handle_post_risk_transitions(snap, liq_ev)
        return self.get_state()

    def _run_chapter2_whipsaw_script(self, now_ns: int, mono: float) -> None:
        elapsed = mono - self._ch2_whipsaw_start_mono
        sid = self.arena.exchange.sym_to_id[self.active_symbol]
        if not self._ch2_drought_triggered and elapsed >= 1.0:
            self._ch2_drought_triggered = True
            self.save_fate_checkpoint("决议公布前夕 · 流动性枯竭临界点")
            self.arena.flow_scheduler.force_regime(
                "LIQUIDITY_DROUGHT",
                duration_steps=80,
                depth_scale_override=0.20,
                spread_pad_override=2,
            )
            self.arena.configure_bots(BotSettings(quote_levels=5, quote_qty=100, shock_qty=2_500), ts_ns=now_ns)
            self.dialogue_line = "「警报！NHPP 订单流已切入【流动性枯竭】，做市商挂单厚度暴跌至 20%！！」"
            self.push_news("流动性枯竭", "决议公布倒计时：做市商挂单量骤降至 20%，点差急剧拉宽！", "DANGER")
            self.push_news("决议信号", f"{self.active_symbol} 利好预期升温，买盘延后到场。", "GOOD")

        if self._ch2_drought_triggered and not self._ch2_leg1_fired and elapsed >= 3.0:
            self._ch2_leg1_fired = True
            self.arena.shock_bot.trigger_shock_wave(
                self.arena.exchange,
                sid,
                Side.BUY,
                self.arena.next_order_id,
                burst_orders=6,
                order_qty=1_800,
                ts_ns=now_ns,
            )
            self._drain_and_ingest_trades()
            self.psych.apply_san_delta(-8, bpm_spike=22)
            self.dialogue_line = "「第一波向上插针！！高频买单瞬间扫穿五档卖盘，空头止损盘全炸了！」"
            self.push_news("双向插针 · 上针", "决议瞬间触发高强度五档市价买盘扫货，价格剧烈上窜！", "DANGER")
            self.push_news("资金流向", f"{self.active_symbol} 上方抛压累积，稍后可能集中释放。", "WARN")

        if self._ch2_leg1_fired and not self._ch2_leg2_fired and elapsed >= 7.5:
            self._ch2_leg2_fired = True
            # Replenish thin MM quotes then immediately slam downward within the 10s window!
            for mm in self.arena.mm_bots:
                if mm.sym_id == sid:
                    mm.step(self.arena.exchange, self.arena.next_order_id, self.arena.rng, now_ns, depth_scale=0.20)
            self.arena.shock_bot.trigger_shock_wave(
                self.arena.exchange,
                sid,
                Side.SELL,
                self.arena.next_order_id,
                burst_orders=8,
                order_qty=2_000,
                ts_ns=now_ns + 1_000,
            )
            self._drain_and_ingest_trades()
            self.psych.apply_san_delta(-12, bpm_spike=28)
            self.dialogue_line = "「紧接着反手向下瀑布插针！！10 秒内天地双针，高杠杆追涨的人全被埋了！！」"
            self.push_news("双向插针 · 下针", "利好反转！巨量五档市价卖单10秒内反向砸穿买盘！", "DANGER")

    def _schedule_next_macro_event(self) -> None:
        self.next_macro_event_mono = self.market_mono + MACRO_EVENT_INTERVAL_SECONDS
        self.next_macro_event_wall = time.monotonic() + MIN_EVENT_WALL_SECONDS

    def trigger_macro_event_card(self, template_idx: int | None = None) -> dict[str, Any]:
        """Save SL checkpoint, pause simulation, and pop up a Macro Event Choice Card."""
        if self.game_status != "PLAYING" or self.pending_event_card or self.has_open_event_trade:
            raise ValueError("当前无法开启新的突发事件")
        tpl = (
            MACRO_EVENT_TEMPLATES[template_idx % len(MACRO_EVENT_TEMPLATES)]
            if template_idx is not None
            else self.rng.choice(MACRO_EVENT_TEMPLATES)
        )
        self.save_fate_checkpoint(f"黑天鹅前夕 · {tpl['title']}")
        self.paused_for_event = True
        self.pending_event_card = {
            "event_id": tpl["event_id"],
            "title": tpl["title"],
            "speaker": tpl["speaker"],
            "dialogue": tpl["dialogue"],
            "choices": list(tpl["choices"]),
            "symbol": self.active_symbol,
        }
        self.dialogue_line = f"「【事件暂停】{tpl['title']}——快做出决断，仿真已自动冻结等待指令！」"
        self.push_news("宏观抉择", f"{tpl['title']}（仿真已自动暂停，请选择应对策略）", "WARN")
        return self.pending_event_card

    def resolve_event_choice(self, choice_id: str) -> dict[str, Any]:
        if self.pending_event_card is None:
            raise ValueError("当前没有待处理的宏观事件抉择弹窗")

        card = self.pending_event_card
        chosen = next((c for c in card["choices"] if c["choice_id"] == choice_id), None)
        if chosen is None:
            raise ValueError("请选择当前事件中的有效选项")

        self.psych.apply_san_delta(int(chosen.get("san_delta", 0)))
        eff = chosen["effect"]
        symbol = card["symbol"]
        now_ns = self.market_time_ns
        self.event_trade = None
        self.event_result = {"symbol": symbol, "choice": chosen["label"], "cancelled": 0, "reduced_qty": 0,
                             "reduce_avg_price": None, "reduce_fee_cny": 0.0, "note": ""}
        self._staged_trade_tuples.clear()

        if eff in ("BULL_SWEEP", "CALM_BOOK"):
            pulse = self._schedule_event_pulse(symbol, Side.BUY, 5, 1_500)
            self._open_event_trade(pulse, "market" if eff == "BULL_SWEEP" else "maker", entry_at=self.market_mono)
            self.push_news("利好待传导", f"{symbol} 降准消息已公布，资金仍在调整报价。", "GOOD")
        elif eff in ("CANCEL_PLAYER_BUYS_BEAR_SWEEP", "BEAR_SWEEP"):
            pulse = self._schedule_event_pulse(symbol, Side.SELL, 5, 1_600)
            if eff == "CANCEL_PLAYER_BUYS_BEAR_SWEEP":
                self._defensive_event(symbol, reduce=True)
            else:
                self._open_event_trade(pulse, "market", entry_at=pulse.starts_at + 6)
            self.push_news("利空待传导", f"{symbol} 大宗减持传闻已曝出，卖盘仍在积累。", "WARN")
        elif eff in ("DROUGHT_FOCUS", "DROUGHT_VOLATILITY"):
            direction = Side.BUY if self.rng.random() < 0.5 else Side.SELL
            pulse = self._schedule_event_pulse(symbol, direction, 3, 1_200, drought=True)
            if eff == "DROUGHT_FOCUS":
                self._defensive_event(symbol, reduce=False)
            else:
                self._open_event_trade(pulse, "market", entry_at=pulse.starts_at + 2)
            self.push_news("流动性预警", "跨市场做市商触发风控，盘口深度可能逐步下降。", "WARN")

        self.arena.hub.ingest_from_exchange()
        self._ingest_player_fills(self._staged_trade_tuples)
        self._staged_trade_tuples.clear()
        self.pending_event_card = None
        self.paused_for_event = False
        self._schedule_next_macro_event()
        self.dialogue_line = f"「已执行抉择【{chosen['label']}】，实时撮合流恢复运行！」"

        snap, liq_ev = self.margin.check_and_enforce_risk(
            self.arena.exchange,
            self.arena.next_order_id,
            now_ns,
            active_symbol=self.active_symbol,
            drain_events_cb=self._drain_and_ingest_trades,
        )
        self._handle_post_risk_transitions(snap, liq_ev)
        return self.get_state()

    def _schedule_event_pulse(self, symbol: str, side: Side, rounds: int, qty: int, *, drought: bool = False) -> EventPulse:
        """The headline's first wave can be followed by continuation or a reversal."""
        followup_delay = self.rng.uniform(10, 16)
        opposite = Side.SELL if side == Side.BUY else Side.BUY
        later = side if self.rng.random() < 0.55 else opposite
        starts = self.market_mono + self.rng.uniform(12, 18)
        turns = starts + followup_delay
        self.pending_sweeps.extend(((starts, symbol, side, rounds, qty), (turns, symbol, later, rounds, qty)))
        ex = self.arena.exchange
        sid = ex.sym_to_id[symbol]
        spec = self.arena.specs[symbol]
        anchor = ex.snapshot_l2(sid, 1)["last_price_tick"] or spec.ref_px_tick
        self.event_pulse = EventPulse(symbol, anchor, starts, turns,
                                      0.012 if side == Side.BUY else -0.012,
                                      0.026 if later == Side.BUY else -0.026, drought)
        return self.event_pulse

    def _handle_post_risk_transitions(self, snap: MarginSnapshot, liq_ev: LiquidationEvent | None) -> None:
        spec = CHAPTER_SPECS[self.chapter_id]
        if liq_ev is not None:
            if self.institution.follow:
                self.institution.follow.closing = True
            self.game_status = "BANKRUPT" if snap.risk_state == MarginRiskState.BANKRUPT else "LIQUIDATED"
            self.psych.update_from_margin(snap, is_bankrupt_or_liquidated=True)
            self.dialogue_line = (
                f"「呜啊啊啊——维持担保比例跌破 110% 触发强平了！！"
                f"五档市价单扫穿盘口被吞噬了 {cash_to_str(liq_ev.slippage_loss_micro)} 元滑点……快用后悔药读档或者看复盘日报吧！」"
            )
            self.push_news(
                "强制平仓",
                f"维持担保比例 {round(liq_ev.trigger_maint_ratio_ppm / 10_000, 2)}% < 110%！强平 {liq_ev.liquidated_qty} 股，滑点损失 {cash_to_str(liq_ev.slippage_loss_micro)} 元！",
                "DANGER",
            )
            return

        self.psych.update_from_margin(snap, is_bankrupt_or_liquidated=False)

        if snap.risk_state == MarginRiskState.MARGIN_CALL:
            self.dialogue_line = "「警报闪烁！维持担保比例跌破 130% 进入追保警戒，再跌破 110% 就会被系统五档市价强平！！」"

        # Check chapter victory condition
        ch1_ok = (self.chapter_id != 1) or (self.margin.maker_fill_count >= 1)
        if (not self.institution.follow and not self.has_open_event_trade
                and snap.net_equity_micro >= spec.target_equity_micro and ch1_ok and self.game_status == "PLAYING"):
            self.game_status = "VICTORY"
            self.dialogue_line = (
                f"「太棒啦！！净资产突破 {cash_to_str(snap.net_equity_micro)} 元，达成{spec.title}目标！快打开《久留美交易日报》查看战绩归因吧♪」"
            )
            self.push_news("章节通关", f"恭喜达成 {spec.title} 净资产目标！", "GOOD")

    # ------------------------------------------------------------------
    # Player Actions: Order Placement (with SAN Debuffs), Leverage, Close
    # ------------------------------------------------------------------
    def place_player_order(
        self,
        *,
        symbol: str,
        side: str,
        order_type: str,
        tif: str = "GTC",
        price: float | None = None,
        qty: int,
        double_leverage_inducement: bool = False,
    ) -> dict[str, Any]:
        if symbol not in self.arena.specs:
            raise ValueError(f"未知交易标的 {symbol!r}")
        self.active_symbol = symbol
        spec_sym = self.arena.specs[symbol]
        now_ns = self.market_time_ns

        # Optional Tilt temptation ("加倍杠杆补仓回本"): bump to next unlocked leverage tier!
        if double_leverage_inducement:
            higher = [lv for lv in sorted(self.margin.unlocked_leverages) if lv > self.margin.leverage]
            if higher:
                self.margin.set_leverage(self.arena.exchange, higher[0])
                self.push_news("上头补仓", f"久留美在 SAN<25 上头状态下将杠杆推高至 {higher[0]}x 试图翻本！", "DANGER")

        side_enum = Side.BUY if side.upper() == "BUY" else Side.SELL
        otype_map = {
            "LIMIT": OrderType.LIMIT,
            "POST_ONLY": OrderType.POST_ONLY,
            "MARKET_5LVL_IOC": OrderType.MARKET_5LVL_IOC,
        }
        if order_type.upper() not in otype_map:
            raise ValueError(f"不支持的订单类型 {order_type!r}")
        otype_enum = otype_map[order_type.upper()]
        tif_map = {"GTC": TimeInForce.GTC, "IOC": TimeInForce.IOC, "FOK": TimeInForce.FOK}
        tif_enum = tif_map.get(tif.upper(), TimeInForce.GTC)

        raw_px_tick = 0
        tremor_offset_ticks = 0
        if otype_enum != OrderType.MARKET_5LVL_IOC:
            if price is None or price <= 0:
                raise ValueError("限价单 / Post-Only 必须提供有效委托价格")
            raw_px_tick = int(round(price * PRICE_SCALE))
            # Align to symbol tick_step
            raw_px_tick = (raw_px_tick // spec_sym.tick_step) * spec_sym.tick_step
            eff_px_tick, tremor_offset_ticks = self.psych.maybe_apply_hand_tremor(
                raw_px_tick,
                spec_sym.lower_px_tick,
                spec_sym.upper_px_tick,
                spec_sym.tick_step,
            )
            if tremor_offset_ticks != 0:
                self.push_news(
                    "手抖偏移",
                    f"SAN={self.psych.san}<50 手抖发作！委托价自动偏移 {tremor_offset_ticks:+d} Tick 至 {price_to_str(eff_px_tick)}",
                    "WARN",
                )
        else:
            eff_px_tick = 0

        # Auto-save SL checkpoint when entering >=10x high-leverage position in Chapter 3
        if self.chapter_id == 3 and self.margin.leverage >= 10 and self.sl_charges_remaining > 0:
            cur_snap = self.margin.snapshot(self.arena.exchange, active_symbol=symbol)
            if cur_snap.net_position_qty == 0:
                self.save_fate_checkpoint("第 3 章高倍开仓前夕 · 银座猎杀警戒线")

        outcome = self.margin.submit_leveraged_order(
            self.arena.exchange,
            self.arena.next_order_id,
            symbol=symbol,
            side=side_enum,
            order_type=otype_enum,
            tif=tif_enum,
            price_tick=eff_px_tick,
            qty=qty,
            ts_ns=now_ns,
            drain_events_cb=self._drain_and_ingest_trades,
        )

        # Unlock high leverage in Chapter 1 if player completed a Post-Only / Maker fill
        if self.chapter_id == 1 and outcome.accepted and (otype_enum == OrderType.POST_ONLY or outcome.is_maker_fill):
            if 10 not in self.margin.unlocked_leverages and outcome.filled_qty > 0:
                self.margin.unlock_leverage(10)
                self.margin.unlock_leverage(20)
                self.push_news("能力解锁", "达成 Maker 价差成交，10x / 20x 高倍杠杆已解锁！", "GOOD")

        if outcome.filled_qty > 0:
            notional_est = outcome.avg_fill_px_tick * outcome.filled_qty * 100
            self.psych.on_order_slippage(outcome.slippage_micro, notional_est)

        snap, liq_ev = self.margin.check_and_enforce_risk(
            self.arena.exchange,
            self.arena.next_order_id,
            now_ns,
            active_symbol=symbol,
            drain_events_cb=self._drain_and_ingest_trades,
        )
        self._handle_post_risk_transitions(snap, liq_ev)

        return {
            "accepted": outcome.accepted,
            "order_id": outcome.order_id,
            "return_code": outcome.return_code,
            "reject_reason": outcome.reject_reason,
            "effective_price": round(eff_px_tick / PRICE_SCALE, 4) if eff_px_tick > 0 else None,
            "tremor_offset_ticks": tremor_offset_ticks,
            "filled_qty": outcome.filled_qty,
            "avg_fill_price": round(outcome.avg_fill_px_tick / PRICE_SCALE, 4) if outcome.avg_fill_px_tick > 0 else None,
            "borrowed_cash_cny": round(outcome.borrowed_cash_micro / CASH_SCALE, 2),
            "repaid_cash_cny": round(outcome.repaid_cash_micro / CASH_SCALE, 2),
            "slippage_cny": round(outcome.slippage_micro / CASH_SCALE, 4),
            "fee_cny": round(outcome.fee_micro / CASH_SCALE, 4),
            "state": self.get_state(),
        }

    def close_active_position(self, symbol: str | None = None) -> dict[str, Any]:
        sym = symbol or self.active_symbol
        sid = self.arena.exchange.sym_to_id[sym]
        now_ns = self.market_time_ns
        # Cancel resting orders on this symbol first so frozen shares/cash are freed
        for o in self.arena.exchange.list_open_orders(account_id=self.margin.player_account_id, sym_id=sid, limit=200):
            self.margin.cancel_player_order(self.arena.exchange, int(o["order_id"]), now_ns)
        self._drain_and_ingest_trades()

        snap = self.margin.snapshot(self.arena.exchange, active_symbol=sym)
        if snap.net_position_qty == 0:
            raise ValueError("当前标的没有待平仓头寸")

        close_side = "SELL" if snap.net_position_qty > 0 else "BUY"
        close_qty = abs(snap.net_position_qty)
        return self.place_player_order(
            symbol=sym,
            side=close_side,
            order_type="MARKET_5LVL_IOC",
            tif="IOC",
            qty=close_qty,
        )

    # ------------------------------------------------------------------
    # State Snapshot & Attribution Settlement Newspaper (`《久留美交易日报》`)
    # ------------------------------------------------------------------
    def get_state(self, *, symbol: str | None = None) -> dict[str, Any]:
        spec = CHAPTER_SPECS[self.chapter_id]
        active_symbol = symbol or self.active_symbol
        snap = self.margin.snapshot(self.arena.exchange, active_symbol=active_symbol)
        audit = run_independent_reconciliation(self.arena.exchange)

        gain_needed = max(1, spec.target_equity_micro - spec.initial_cash_micro)
        gain_actual = snap.net_equity_micro - spec.initial_cash_micro
        if snap.net_equity_micro >= spec.target_equity_micro:
            progress_pct = 100.0
        elif gain_actual <= 0:
            progress_pct = round(max(0.0, (snap.net_equity_micro / max(1, spec.target_equity_micro)) * 50.0), 2)
        else:
            progress_pct = round(min(99.9, 50.0 + 50.0 * (gain_actual / gain_needed)), 2)

        ex = self.arena.exchange
        elapsed = self.market_mono - self.chapter_started_mono
        chapter_time = self.market_time_ns / SECOND_NS - elapsed
        news_marks = [
            {"time": int(chapter_time + point), "phase": phase, "direction": story.direction}
            for story in self.fictional_market.published if story.symbol == active_symbol
            for point, phase in ((story.release_at, "讯"), (story.reaction_at, "传")) if point <= elapsed
        ]
        open_orders = ex.list_open_orders(account_id=self.margin.player_account_id, limit=50)
        for o in open_orders:
            o["price"] = round(int(o["price_tick"]) / PRICE_SCALE, 4)
            o["frozen_cash_cny"] = round(int(o["frozen_cash_micro"]) / CASH_SCALE, 2)

        positions = []
        for sid, sym in enumerate(ex.id_to_sym):
            avail_q = ex.get_sec_available(self.margin.player_account_id, sid)
            froz_q = ex.get_sec_frozen(self.margin.player_account_id, sid)
            short_q = self.margin.sec_debt_shares.get(sym, 0)
            net_q = (avail_q + froz_q) - short_q
            lpx = int(ex.snapshot_l2(sid, 1)["last_price_tick"])
            entry_tk = self.margin.avg_entry_px_tick.get(sym, 0)
            unreal_micro = 0
            if net_q > 0 and entry_tk > 0:
                unreal_micro = net_q * (lpx - entry_tk) * 100
            elif net_q < 0 and entry_tk > 0:
                unreal_micro = (-net_q) * (entry_tk - lpx) * 100
            positions.append(
                {
                    "symbol": sym,
                    "name": self.arena.specs[sym].name,
                    "available_qty": avail_q,
                    "frozen_qty": froz_q,
                    "short_debt_qty": short_q,
                    "net_qty": net_q,
                    "entry_price": round(entry_tk / PRICE_SCALE, 4) if entry_tk > 0 else 0.0,
                    "last_price": round(lpx / PRICE_SCALE, 4),
                    "unrealized_pnl_cny": round(unreal_micro / CASH_SCALE, 2),
                }
            )

        return {
            "active": self.active,
            "market_epoch": self.market_epoch,
            "game_status": self.game_status,
            "is_liquidated": self.game_status in ("LIQUIDATED", "BANKRUPT"),
            "is_victory": self.game_status == "VICTORY",
            "sim_running": self.sim_running and not self.paused_for_event,
            "paused_for_event": self.paused_for_event,
            "sim_speed": self.sim_speed,
            "market_time": self.market_time_ns // SECOND_NS,
            "chart_marks": list(self.chart_marks[active_symbol]),
            "news_marks": news_marks,
            "poisson_telemetry": self.arena.flow_scheduler.telemetry(self.sim_speed, self.poisson_mode),
            "chapter": {
                "chapter_id": spec.chapter_id,
                "title": spec.title,
                "subtitle": spec.subtitle,
                "initial_cash_cny": round(self.margin.initial_cash_micro / CASH_SCALE, 2),
                "target_equity_cny": round(spec.target_equity_micro / CASH_SCALE, 2),
                "progress_pct": progress_pct,
                "objective_hint": spec.objective_hint,
                "maker_fills_completed": self.margin.maker_fill_count,
            },
            "margin": snap.to_dict(),
            "psychology": self.psych.to_dict(snap, self.game_status),
            "dialogue_line": self.dialogue_line,
            "sl_checkpoint": {
                "charges_remaining": self.sl_charges_remaining,
                "has_checkpoint": self.latest_checkpoint is not None,
                "checkpoint_label": self.latest_checkpoint.label if self.latest_checkpoint else None,
                "snapshot_id": self.latest_checkpoint.snapshot_id if self.latest_checkpoint else None,
            },
            "stop_hunter": {
                "enabled": self.stop_hunter.enabled,
                "ambush_count": self.stop_hunter.ambush_count,
                "last_ambush": self.stop_hunter.last_ambush_info,
            },
            "pending_event_card": self.pending_event_card,
            "event_result": None if self.event_result is None else {
                **self.event_result, "trade": self.event_trade.state(self.arena, self.market_mono) if self.event_trade else None,
            },
            "last_liquidation": self.margin.liquidation_events[-1].to_dict() if self.margin.liquidation_events else None,
            "news_feed": list(self.news_feed)[:16],
            "institution": self.institution.state(self.arena, self.fictional_market, elapsed),
            "open_orders": open_orders,
            "positions": positions,
            "symbols": [
                {
                    "symbol": sp.symbol,
                    "name": sp.name,
                    "lower_limit": round(sp.lower_px_tick / PRICE_SCALE, 4),
                    "upper_limit": round(sp.upper_px_tick / PRICE_SCALE, 4),
                    "tick_step": round(sp.tick_step / PRICE_SCALE, 4),
                    "fictional": sp.symbol in self.fictional_market.quotes,
                }
                for sp in self.arena.specs.values()
            ],
            "reconciliation": {
                "passed": audit.passed,
                "cash_net_drift_micro": audit.cash_net_drift_micro,
                "security_net_drift": sum(abs(v) for v in audit.security_net_drift_shares.values()),
            },
        }

    def build_settlement_report(self) -> dict[str, Any]:
        """Call `src/analytics/attribution.py` to generate `《久留美交易日报》` settlement report."""
        snap = self.margin.snapshot(self.arena.exchange, active_symbol=self.active_symbol)
        eq_curve = list(self.margin.equity_curve_micro)
        if not eq_curve:
            eq_curve = [self.margin.initial_cash_micro, max(0, snap.net_equity_micro)]
        else:
            eq_curve[-1] = max(0, snap.net_equity_micro)
            if len(eq_curve) == 1:
                eq_curve.append(max(0, snap.net_equity_micro))

        net_pnl_micro = eq_curve[-1] - eq_curve[0]
        fee_drag_micro = (self.margin.total_exchange_fee_micro + self.margin.total_interest_paid_micro
                          + self.institution.research_spent_micro + self.institution.follow_fees_micro)
        slippage_drag_micro = self.margin.total_adverse_slippage_micro
        gross_alpha_micro = net_pnl_micro + fee_drag_micro + slippage_drag_micro

        turnover_micro = sum(
            rec.avg_fill_px_tick * rec.qty * 100 for rec in self.margin.fill_records
        )
        trade_pnls = [
            -rec.fee_micro - max(0, rec.slippage_micro) for rec in self.margin.fill_records
        ]
        if net_pnl_micro != 0:
            trade_pnls.append(net_pnl_micro)

        attr = compute_attribution_from_equity(
            strategy_name=f"Kurumi Chapter {self.chapter_id}",
            params={"chapter_id": self.chapter_id, "leverage": self.margin.leverage},
            equity_micro_arr=np.asarray(eq_curve, dtype=np.int64),
            trade_pnls_micro=np.asarray(trade_pnls, dtype=np.int64),
            total_trades=len(self.margin.fill_records),
            turnover_micro=turnover_micro,
            commission_micro=fee_drag_micro,
            slippage_micro=slippage_drag_micro,
            periods_per_year=252.0 * 240.0,
        )
        attr_dict = attr.to_dict()
        residual_micro = gross_alpha_micro - fee_drag_micro - slippage_drag_micro - net_pnl_micro
        attr_dict["residual_unexplained_cny"] = round(residual_micro / CASH_SCALE, 6)

        # Assign Kurumi Rank Title based on performance & microstructure discipline
        if self.game_status in ("LIQUIDATED", "BANKRUPT"):
            if slippage_drag_micro > abs(gross_alpha_micro) // 2 and slippage_drag_micro > 0:
                rank_title = "五档强平滑点祭品 · 天台吹风见习生"
                verdict = "方向判断未必全错，但高倍杠杆叠加薄盘口五档市价强平，真实滑点瞬间吞噬了全部安全垫！"
            else:
                rank_title = "银座猎物 · 爆仓除籍大学生"
                verdict = "维持担保比例跌穿 110% 强平红线，体验了杠杆反噬的残酷微结构铁律。"
        elif self.chapter_id == 4 and self.game_status == "VICTORY":
            rank_title = "两千万传说 · 东证微结构女王"
            verdict = "在非齐次泊松流与黑天鹅风暴中精准驾驭杠杆与流动性，完成不可能的偿债神话！"
        elif net_pnl_micro > 0 and self.margin.maker_fill_count > self.margin.taker_fill_count:
            rank_title = "精密做市猎手 · Post-Only 炼金术士"
            verdict = "善用被动限价单提供流动性，将滑点损耗压至极低，深谙限价订单簿生存之道。"
        elif net_pnl_micro > 0:
            rank_title = "幸存的杠杆冲浪者"
            verdict = "在剧烈盘口冲击下录得正收益，但请注意 Taker 扫单手续费与冲击滑点对毛利的侵蚀。"
        else:
            rank_title = "交学费的微结构学徒"
            verdict = "本局净资产回撤，复盘对比毛利与滑点/费用吞噬比例后再战一局吧！"

        return {
            "newspaper_title": "久留美交易日报 · KURUMI MICROSTRUCTURE TIMES",
            "chapter_id": self.chapter_id,
            "chapter_title": CHAPTER_SPECS[self.chapter_id].title,
            "game_status": self.game_status,
            "rank_title": rank_title,
            "editorial_verdict": verdict,
            "initial_equity_cny": round(eq_curve[0] / CASH_SCALE, 2),
            "final_equity_cny": round(eq_curve[-1] / CASH_SCALE, 2),
            "directional_gross_pnl_cny": round(gross_alpha_micro / CASH_SCALE, 2),
            "commission_and_interest_cny": round(fee_drag_micro / CASH_SCALE, 2),
            "exchange_fee_cny": round(self.margin.total_exchange_fee_micro / CASH_SCALE, 2),
            "margin_interest_cny": round(self.margin.total_interest_paid_micro / CASH_SCALE, 2),
            "intel_spent_cny": round(self.institution.research_spent_micro / CASH_SCALE, 2),
            "follow_share_cny": round(self.institution.follow_fees_micro / CASH_SCALE, 2),
            "follow_net_pnl_cny": round(self.institution.follow_pnl_micro / CASH_SCALE, 2),
            "five_level_slippage_cny": round(slippage_drag_micro / CASH_SCALE, 2),
            "net_pnl_cny": round(net_pnl_micro / CASH_SCALE, 2),
            "maker_fills": self.margin.maker_fill_count,
            "taker_fills": self.margin.taker_fill_count,
            "liquidation_count": len(self.margin.liquidation_events),
            "ambush_count": self.stop_hunter.ambush_count,
            "attribution": attr_dict,
        }
