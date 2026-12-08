"""Module 3: FastAPI Router & Async Runtime Bridge for Kurumi Trading Simulator."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import time
from typing import Any, Literal

from fastapi import APIRouter, Header, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.game.scenario_director import KurumiScenarioDirector
from src.game.fictional_market import SECOND_NS
from src.game.institution import FOLLOW_MAX_BUDGET, FOLLOW_MIN_BUDGET
from src.market_data.hub import KLINE_SECONDS
from src.storage.data_paths import data_directory

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = data_directory()
STATIC_DIR = PROJECT_ROOT / "src" / "terminal" / "static"
logger = logging.getLogger(__name__)


class GameStartRequestModel(BaseModel):
    chapter_id: int = Field(default=1, ge=1, le=4)
    symbol: str = "000001.SZ"
    initial_cash_micro: int | None = Field(default=None, gt=0)


class GameActionRequestModel(BaseModel):
    action: Literal[
        "set_leverage",
        "drink_coffee",
        "use_sl_restore",
        "event_choice",
        "place_order",
        "cancel_order",
        "close_position",
        "set_symbol",
        "set_speed",
        "toggle_pause",
        "trigger_event_card",
        "buy_intel",
        "start_follow",
        "close_follow",
    ]
    leverage: int | None = None
    choice_id: str | None = None
    symbol: str | None = None
    side: Literal["BUY", "SELL"] | None = None
    order_type: Literal["LIMIT", "POST_ONLY", "MARKET_5LVL_IOC"] = "LIMIT"
    tif: Literal["GTC", "IOC", "FOK"] = "GTC"
    price: float | None = None
    qty: int | None = None
    order_id: int | None = None
    double_leverage_inducement: bool = False
    running: bool | None = None
    speed: float | None = Field(default=None, ge=0.25, le=20, allow_inf_nan=False)
    intel_kind: Literal["announcement", "maker_prices"] | None = None
    budget_cny: int | None = Field(default=None, ge=FOLLOW_MIN_BUDGET, le=FOLLOW_MAX_BUDGET)


class GameOrderRequestModel(BaseModel):
    symbol: str = "000001.SZ"
    side: Literal["BUY", "SELL"]
    order_type: Literal["LIMIT", "POST_ONLY", "MARKET_5LVL_IOC"] = "LIMIT"
    tif: Literal["GTC", "IOC", "FOK"] = "GTC"
    price: float | None = None
    qty: int = Field(gt=0, le=5_000_000)
    double_leverage_inducement: bool = False


class KurumiGameRuntime:
    """Singleton lazy runtime container for the Kurumi game arena & WS epoch signaling."""

    def __init__(self) -> None:
        self._director: KurumiScenarioDirector | None = None
        self.market_changed: asyncio.Event = asyncio.Event()
        self.next_step_mono: float = 0.0

    @property
    def director(self) -> KurumiScenarioDirector:
        if self._director is None:
            db_path = DATA_DIR / "snapshots" / "kurumi_fate_snapshots.sqlite3"
            self._director = KurumiScenarioDirector(snapshot_db_path=db_path)
        return self._director

    def notify_market_epoch(self) -> None:
        self.market_changed.set()
        self.market_changed = asyncio.Event()

    def step_if_due(self) -> float:
        if self._director is None:
            return 0.1
        d = self._director
        if not d.active or not d.sim_running or d.paused_for_event:
            return 0.1
        if (d.game_status in ("VICTORY", "LIQUIDATED", "BANKRUPT")
                and not d.institution.follow and not d.has_open_event_trade):
            return 0.1
        now_m = time.monotonic()
        if now_m < self.next_step_mono:
            return min(0.1, self.next_step_mono - now_m)
        delay = d.arena.flow_scheduler.advance_and_sample_delay(
            speed_multiplier=d.sim_speed,
            poisson_enabled=d.poisson_mode,
        )
        # Carry small timer delays forward without trying to replay a long suspension.
        previous_deadline = self.next_step_mono
        start = previous_deadline if 0 < previous_deadline and now_m - previous_deadline <= 0.25 else now_m
        self.next_step_mono = start + delay
        elapsed = delay * d.sim_speed
        d.step(ts_ns=d.market_time_ns + round(elapsed * SECOND_NS), now_mono=d.market_mono + elapsed)
        return max(0.0, min(0.1, self.next_step_mono - time.monotonic()))

    async def run(self) -> None:
        while True:
            try:
                sleep_sec = self.step_if_due()
            except Exception:
                logger.exception("Kurumi simulation step failed")
                if self._director is not None:
                    self._director.sim_running = False
                sleep_sec = 0.1
            await asyncio.sleep(sleep_sec)


game_runtime = KurumiGameRuntime()
router = APIRouter(tags=["kurumi-game"])


@router.get("/game")
async def kurumi_game_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "game.html")


@router.get("/game/portrait.png", include_in_schema=False)
async def kurumi_portrait() -> FileResponse:
    return FileResponse(STATIC_DIR / "kurumi-portrait.png", media_type="image/png")


@router.get("/api/game/features")
async def get_game_features(response: Response, origin: str | None = Header(default=None)) -> dict:
    if origin in ("http://127.0.0.1:8765", "http://localhost:8765",
                  "http://127.0.0.1:8770", "http://localhost:8770"):
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Vary"] = "Origin"
    return {"custom_speed": True, "warmup_history": True, "event_orders": True}


@router.post("/api/game/start")
async def start_game_chapter(req: GameStartRequestModel | None = None) -> dict[str, Any]:
    payload = req or GameStartRequestModel()
    try:
        st = game_runtime.director.start_chapter(
            chapter_id=payload.chapter_id,
            initial_cash_micro=payload.initial_cash_micro,
            symbol=payload.symbol,
        )
        game_runtime.notify_market_epoch()
        game_runtime.next_step_mono = 0
        return st
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/api/game/state")
async def get_game_state(symbol: str | None = None) -> dict[str, Any]:
    d = game_runtime.director
    if symbol is not None and symbol not in d.arena.specs:
        raise HTTPException(status_code=404, detail="未知游戏标的")
    return d.get_state(symbol=symbol)


@router.post("/api/game/action")
async def execute_game_action(req: GameActionRequestModel) -> dict[str, Any]:
    d = game_runtime.director
    try:
        if req.action == "buy_intel":
            if req.intel_kind is None:
                raise ValueError("请选择情报类型")
            d.buy_intel(req.intel_kind)
            return {"ok": True, "state": d.get_state()}

        if req.action == "start_follow":
            if req.budget_cny is None or req.symbol is None:
                raise ValueError("请选择标的和跟单预算")
            d.start_follow(req.symbol, req.budget_cny)
            return {"ok": True, "state": d.get_state()}

        if req.action == "close_follow":
            receipt = d.close_follow()
            return {"ok": True, "settlement": receipt, "state": d.get_state()}

        if req.action == "set_leverage":
            if req.leverage is None:
                raise ValueError("缺少 leverage 参数")
            new_lev = d.margin.set_leverage(d.arena.exchange, req.leverage)
            d.push_news("杠杆切换", f"久留美已将账户杠杆档位调整为 {new_lev}x。", "INFO")
            return {"ok": True, "action": req.action, "leverage": new_lev, "state": d.get_state()}

        if req.action == "drink_coffee":
            res = d.psych.drink_coffee()
            d.dialogue_line = f"「吨吨吨……冰美式入魂！SAN 恢复 +{res['restored']}，手好像没那么抖了！」"
            d.push_news("技能释放", f"饮用冰美式：SAN 恢复至 {res['new_san']}，冷却 30s。", "GOOD")
            return {"ok": True, "action": req.action, "coffee": res, "state": d.get_state()}

        if req.action == "use_sl_restore":
            st = d.use_sl_restore()
            game_runtime.notify_market_epoch()
            game_runtime.next_step_mono = 0
            return {"ok": True, "action": req.action, "state": st}

        if req.action == "event_choice":
            if not req.choice_id:
                raise ValueError("缺少 choice_id 参数")
            st = d.resolve_event_choice(req.choice_id)
            return {"ok": True, "action": req.action, "state": st}

        if req.action == "place_order":
            if req.side is None or req.qty is None:
                raise ValueError("下单动作缺少 side 或 qty 参数")
            out = d.place_player_order(
                symbol=req.symbol or d.active_symbol,
                side=req.side,
                order_type=req.order_type,
                tif=req.tif,
                price=req.price,
                qty=req.qty,
                double_leverage_inducement=req.double_leverage_inducement,
            )
            return {"ok": out["accepted"], "action": req.action, "order": out, "state": out["state"]}

        if req.action == "cancel_order":
            if req.order_id is None:
                raise ValueError("撤单动作缺少 order_id 参数")
            cancelled = d.margin.cancel_player_order(d.arena.exchange, req.order_id, d.market_time_ns)
            d._drain_and_ingest_trades()
            return {"ok": cancelled, "action": req.action, "state": d.get_state()}

        if req.action == "close_position":
            out = d.close_active_position(symbol=req.symbol)
            return {"ok": out["accepted"], "action": req.action, "order": out, "state": out["state"]}

        if req.action == "set_symbol":
            if not req.symbol or req.symbol not in d.arena.specs:
                raise ValueError(f"未知标的 {req.symbol!r}")
            d.active_symbol = req.symbol
            return {"ok": True, "action": req.action, "state": d.get_state()}

        if req.action == "set_speed":
            if req.speed is None:
                raise ValueError("请填写 0.25 至 20 之间的时间倍率")
            d.sim_speed = req.speed
            game_runtime.next_step_mono = 0
            return {"ok": True, "action": req.action, "state": d.get_state()}

        if req.action == "toggle_pause":
            d.sim_running = (not d.sim_running) if req.running is None else bool(req.running)
            game_runtime.next_step_mono = 0
            return {"ok": True, "action": req.action, "sim_running": d.sim_running, "state": d.get_state()}

        if req.action == "trigger_event_card":
            card = d.trigger_macro_event_card()
            return {"ok": True, "action": req.action, "event_card": card, "state": d.get_state()}

        raise ValueError(f"未知游戏动作 {req.action!r}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/game/order")
async def place_game_order(req: GameOrderRequestModel) -> dict[str, Any]:
    try:
        return game_runtime.director.place_player_order(
            symbol=req.symbol,
            side=req.side,
            order_type=req.order_type,
            tif=req.tif,
            price=req.price,
            qty=req.qty,
            double_leverage_inducement=req.double_leverage_inducement,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/game/klines/{symbol}")
async def get_game_klines(symbol: str, interval: str = "1s", limit: int = 120) -> dict[str, Any]:
    d = game_runtime.director
    if symbol not in d.arena.exchange.sym_to_id:
        raise HTTPException(status_code=404, detail=f"Unknown symbol {symbol}")
    hub = d.arena.hub
    actual_interval = hub.kline_interval(interval)
    return {
        "symbol": symbol,
        "interval": actual_interval,
        "interval_seconds": KLINE_SECONDS["1h" if actual_interval == "60m" else actual_interval],
        "bars": hub.get_klines(symbol, interval=interval, limit=limit),
    }


@router.get("/api/game/snapshot/{symbol}")
async def get_game_snapshot(symbol: str) -> dict[str, Any]:
    d = game_runtime.director
    if symbol not in d.arena.exchange.sym_to_id:
        raise HTTPException(status_code=404, detail=f"Unknown symbol {symbol}")
    return d.arena.hub.build_l2_snapshot(symbol)


@router.get("/api/game/report")
async def get_game_report() -> dict[str, Any]:
    return game_runtime.director.build_settlement_report()
