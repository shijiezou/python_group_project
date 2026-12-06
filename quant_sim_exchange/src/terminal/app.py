"""Module 8: FastAPI + WebSocket Live Exchange Terminal & Distributed Backtest Dashboard."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import date
import logging
from pathlib import Path
import time
from typing import Annotated, Any, Literal

from anyio import CancelScope
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.backtest.historical_comparison import available_strategies, compare_history, compare_shock_history
from src.bots.historical_replay import HistoricalReplayArena, load_local_strategy
from src.bots.simulation_agents import BotSettings, MAX_BOT_ORDER_QTY, MAX_QUOTE_LEVELS, MultiAgentExchangeArena
from src.core.fixed_point import CASH_SCALE, PRICE_SCALE, price_from_str
from src.core.models import OrderType, Side, STPMode, TimeInForce
from src.distributed.grid_scheduler import GridSearchScheduler, expand_param_grid
from src.market_data.history import MAX_SYMBOLS, SOURCE, HistoryStore
from src.storage.parquet_store import ParquetTickStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
STATIC_DIR = Path(__file__).resolve().parent / "static"
logger = logging.getLogger(__name__)


class OrderRequestModel(BaseModel):
    market_id: int | None = Field(default=None, ge=0)
    account_id: int = Field(default=1, ge=1)
    symbol: str = Field(default="000001.SZ")
    side: str = Field(pattern="^(BUY|SELL)$")
    order_type: str = Field(default="LIMIT", pattern="^(LIMIT|MARKET_5LVL_IOC|POST_ONLY)$")
    tif: str = Field(default="GTC", pattern="^(GTC|IOC|FOK)$")
    price: float = Field(default=11.50, ge=0.0)
    qty: int = Field(default=100, gt=0)
    stp_mode: str = Field(default="CANCEL_OLDEST", pattern="^(NONE|CANCEL_OLDEST|CANCEL_NEWEST|CANCEL_BOTH)$")


class CancelRequestModel(BaseModel):
    market_id: int | None = Field(default=None, ge=0)
    order_id: int = Field(gt=0)


class ShockRequestModel(BaseModel):
    market_id: int | None = Field(default=None, ge=0)
    symbol: str = Field(default="000001.SZ")
    side: str = Field(default="BUY", pattern="^(BUY|SELL)$")


QuoteLevels = Annotated[int, Field(strict=True, ge=1, le=MAX_QUOTE_LEVELS)]
QuoteQty = Annotated[int, Field(strict=True, ge=1, le=MAX_BOT_ORDER_QTY)]
ShockQty = Annotated[int, Field(strict=True, ge=0, le=MAX_BOT_ORDER_QTY)]


class BotSettingsModel(BaseModel):
    market_id: int = Field(ge=0)
    quote_levels: QuoteLevels
    quote_qty: QuoteQty
    shock_qty: ShockQty
    fixed_quote_qty: bool = True


class GridRunRequestModel(BaseModel):
    symbol: str = Field(default="000001.SZ")
    strategy_family: str = Field(default="njit_dual_ma_maker")
    max_workers: int = Field(default=8, ge=1, le=16)


class HistoryRequestModel(BaseModel):
    symbols: list[str] = Field(min_length=1, max_length=MAX_SYMBOLS)
    period: str
    start: date
    end: date


class ReplayStartModel(HistoryRequestModel):
    seconds_per_bar: float = Field(default=2, ge=0.25, le=60)


class BacktestWindowModel(BaseModel):
    start: date
    end: date


class BacktestUniverseModel(BaseModel):
    symbols: list[str] = Field(min_length=1, max_length=MAX_SYMBOLS)
    period: Literal["5m", "15m", "30m", "60m", "1d"]
    strategy: Literal["dual_ma", "local"] = "dual_ma"


class HistoricalComparisonModel(BacktestUniverseModel):
    windows: list[BacktestWindowModel] = Field(min_length=2, max_length=4)


class ShockComparisonModel(BacktestUniverseModel):
    window: BacktestWindowModel
    quote_levels: QuoteLevels
    quote_qty: QuoteQty
    shock_every: int = Field(strict=True, ge=1, le=20_000)
    strengths: list[ShockQty] = Field(min_length=2, max_length=4)


class ExchangeAppState:
    def __init__(self) -> None:
        self.demo_arena = MultiAgentExchangeArena(seed=20261206)
        self.replay: HistoricalReplayArena | None = None
        self.replay_running = False
        self.replay_rate = 2.0
        self.next_replay_time = 0.0
        self.market_id = 0
        self.market_changed = asyncio.Event()
        self.sim_running: bool = True
        self.sim_task: asyncio.Task[None] | None = None
        self.cached_grid_report: dict[str, Any] | None = None
        self._arrow_slice_path: Path | None = None

    @property
    def arena(self) -> MultiAgentExchangeArena | HistoricalReplayArena:
        return self.replay if self.replay is not None else self.demo_arena

    def switch_replay(self, arena: HistoricalReplayArena | None) -> None:
        self.replay = arena
        self.replay_running = False
        self.market_id += 1
        self.market_changed.set()
        self.market_changed = asyncio.Event()

    def order_time_ns(self) -> int:
        return self.replay.ts_ns if self.replay is not None else time.time_ns()

    def status(self) -> dict:
        replay = self.replay.status() if self.replay is not None else None
        if replay is not None:
            replay["running"] = self.replay_running and not replay["finished"]
            replay["seconds_per_bar"] = self.replay_rate
        return {
            "market_id": self.market_id, "sim_running": replay["running"] if replay else self.sim_running,
            "replay": replay, "bot_settings": asdict(self.arena.bot_settings),
        }

    def ensure_demo_backtest_data(self) -> Path:
        if self._arrow_slice_path is not None and self._arrow_slice_path.exists():
            return self._arrow_slice_path
        pq_dir = DATA_DIR / "terminal_parquet"
        arrow_path = DATA_DIR / "cache" / "terminal_000001_SZ.arrow"
        store = ParquetTickStore(pq_dir)
        if not arrow_path.exists():
            store.generate_and_store_synthetic(
                trade_date="2026-12-04",
                symbol="000001.SZ",
                n_rows=120_000,
                init_mid_tick=115_000,
                tick_step=100,
                seed=2026,
            )
            store.materialize_arrow_mmap_slice(arrow_path, symbol="000001.SZ")
        self._arrow_slice_path = arrow_path
        return arrow_path

    def compute_or_get_leaderboard(
        self,
        force_rerun: bool = False,
        strategy_family: str = "njit_dual_ma_maker",
        max_workers: int = 4,
    ) -> dict[str, Any]:
        if self.cached_grid_report is not None and not force_rerun:
            return self.cached_grid_report

        arrow_path = self.ensure_demo_backtest_data()
        db_path = DATA_DIR / "checkpoints" / f"terminal_{strategy_family}.sqlite3"
        if force_rerun and db_path.exists():
            db_path.unlink(missing_ok=True)

        grid = expand_param_grid(
            {
                "fast_win": [8, 12, 20, 30],
                "slow_win": [40, 60, 90, 120],
                "threshold_ticks": [100, 200],
                "order_qty": [200, 400],
            }
        )
        sched = GridSearchScheduler(
            checkpoint_db_path=db_path,
            max_workers=max_workers,
            backend="process_mmap",
        )
        summary = sched.run_grid_search(
            arrow_path=arrow_path,
            symbol="000001.SZ",
            strategy_family=strategy_family,
            param_grid=grid,
            top_k_stress_gate=10,
        )
        self.cached_grid_report = {
            "symbol": "000001.SZ",
            "strategy_family": strategy_family,
            "total_tasks": summary.total_tasks,
            "resumed_from_checkpoint": summary.resumed_from_checkpoint,
            "newly_executed": summary.newly_executed,
            "workers_used": summary.workers_used,
            "elapsed_sec": round(summary.elapsed_sec, 3),
            "leaderboard": summary.leaderboard[:20],
        }
        return self.cached_grid_report


state = ExchangeAppState()


async def _background_market_loop() -> None:
    while True:
        try:
            replay = state.replay
            if replay is None:
                if state.sim_running:
                    state.demo_arena.step_simulation(ts_ns=time.time_ns(), emit_snapshots=True)
            elif state.replay_running and time.monotonic() >= state.next_replay_time:
                replay.advance()
                state.replay_running = not replay.finished
                state.next_replay_time = time.monotonic() + state.replay_rate
        except Exception:
            logger.exception("Market simulation step failed")
            if state.replay is not None:
                state.replay.error = "回放推进失败，已暂停"
                state.replay_running = False
        await asyncio.sleep(0.25 if state.replay is not None else 0.30)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.market_changed = asyncio.Event()
    state.sim_task = asyncio.create_task(_background_market_loop())
    try:
        yield
    finally:
        if state.sim_task is not None:
            state.sim_task.cancel()


app = FastAPI(
    title="Low-Latency Simulated Stock Exchange & Distributed Backtest Terminal",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
async def index_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


def history_store() -> HistoryStore:
    return HistoryStore(DATA_DIR / "replay" / "sina.sqlite3")


def validate_market(market_id: int | None, symbol: str | None = None) -> None:
    if market_id is not None and market_id != state.market_id:
        raise HTTPException(status_code=409, detail="市场已切换，请刷新行情后重试")
    if symbol is not None and state.replay is not None and symbol not in state.replay.tradable:
        raise HTTPException(status_code=409, detail="该标的在当前回放时刻没有新行情")


@app.get("/api/history")
async def get_history() -> dict:
    return {"source": SOURCE, "series": await asyncio.to_thread(history_store().catalog)}


@app.post("/api/history/download")
async def download_history(req: HistoryRequestModel) -> dict:
    try:
        series = await asyncio.to_thread(history_store().download, req.symbols, req.period, req.start, req.end)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    return {"source": SOURCE, "series": series}


@app.post("/api/replay/start")
async def start_replay(req: ReplayStartModel) -> dict:
    try:
        names, bars = await asyncio.to_thread(history_store().load, req.symbols, req.period, req.start, req.end)
        arena = HistoricalReplayArena(names, bars, req.period, load_local_strategy())
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    state.replay_rate = req.seconds_per_bar
    state.switch_replay(arena)
    return state.status()


@app.get("/api/replay/status")
async def replay_status() -> dict:
    return state.status()


@app.post("/api/replay/step")
async def step_replay() -> dict:
    if state.replay is None:
        raise HTTPException(status_code=409, detail="请先加载历史回放")
    if state.replay_running:
        raise HTTPException(status_code=409, detail="请先暂停回放")
    state.replay.advance()
    return state.status()


@app.post("/api/replay/stop")
async def stop_replay() -> dict:
    if state.replay is not None:
        state.switch_replay(None)
    return state.status()


@app.get("/api/symbols")
async def get_symbols() -> dict[str, Any]:
    items = []
    for sp in state.arena.specs.values():
        snap = state.arena.hub.build_l2_snapshot(sp.symbol, depth=1)
        items.append(
            {
                "symbol": sp.symbol,
                "name": sp.name,
                "ref_price": round(sp.ref_px_tick / PRICE_SCALE, 4),
                "lower_limit": round(sp.lower_px_tick / PRICE_SCALE, 4),
                "upper_limit": round(sp.upper_px_tick / PRICE_SCALE, 4),
                "tick_step": round(sp.tick_step / PRICE_SCALE, 4),
                "last_price": snap["historical_bar"]["close"] if state.replay else snap["last_price"],
                "replay_tradable": snap.get("replay_tradable", True),
                "cum_volume": snap["cum_volume"],
            }
        )
    return {"symbols": items, **state.status()}


@app.get("/api/snapshot/{symbol}")
async def get_snapshot(symbol: str) -> dict[str, Any]:
    if symbol not in state.arena.exchange.sym_to_id:
        raise HTTPException(status_code=404, detail=f"Unknown symbol {symbol}")
    return state.arena.hub.build_l2_snapshot(symbol, depth=10)


@app.get("/api/klines/{symbol}")
async def get_klines(symbol: str, interval: str = "1s", limit: int = 120) -> dict[str, Any]:
    if symbol not in state.arena.exchange.sym_to_id:
        raise HTTPException(status_code=404, detail=f"Unknown symbol {symbol}")
    return {
        "symbol": symbol,
        "interval": state.replay.period if state.replay else interval,
        "bars": state.arena.hub.get_klines(symbol, interval=interval, limit=limit),
    }


@app.get("/api/account/{account_id}")
async def get_account(account_id: int) -> dict[str, Any]:
    ex = state.arena.exchange
    cash_avail = ex.get_cash_available(account_id)
    cash_frozen = ex.get_cash_frozen(account_id)
    positions = []
    total_mkt_val_micro = 0
    for sid, sym in enumerate(ex.id_to_sym):
        avail_q = ex.get_sec_available(account_id, sid)
        froz_q = ex.get_sec_frozen(account_id, sid)
        snap = ex.snapshot_l2(sid, 1)
        lpx = state.replay.mark_price_tick(sym) if state.replay else snap["last_price_tick"]
        mkt_micro = (avail_q + froz_q) * lpx * 100
        total_mkt_val_micro += mkt_micro
        positions.append(
            {
                "symbol": sym,
                "name": state.arena.specs[sym].name,
                "available_qty": avail_q,
                "frozen_qty": froz_q,
                "total_qty": avail_q + froz_q,
                "last_price": round(lpx / PRICE_SCALE, 4),
                "market_value_cny": round(mkt_micro / CASH_SCALE, 2),
            }
        )

    open_orders = ex.list_open_orders(account_id=account_id, limit=100)
    for o in open_orders:
        o["price"] = round(o["price_tick"] / PRICE_SCALE, 4)
        o["frozen_cash_cny"] = round(o["frozen_cash_micro"] / CASH_SCALE, 2)

    return {
        "account_id": account_id,
        "cash_available_cny": round(cash_avail / CASH_SCALE, 2),
        "cash_available_micro": str(cash_avail),
        "max_fee_ppm": ex.max_fee_ppm,
        "cash_frozen_cny": round(cash_frozen / CASH_SCALE, 2),
        "securities_value_cny": round(total_mkt_val_micro / CASH_SCALE, 2),
        "total_equity_cny": round((cash_avail + cash_frozen + total_mkt_val_micro) / CASH_SCALE, 2),
        "positions": positions,
        "open_orders": open_orders,
    }


@app.post("/api/order")
async def post_order(req: OrderRequestModel) -> dict[str, Any]:
    ex = state.arena.exchange
    if req.symbol not in ex.sym_to_id:
        raise HTTPException(status_code=404, detail=f"Unknown symbol {req.symbol}")
    validate_market(req.market_id, req.symbol)
    sid = ex.sym_to_id[req.symbol]
    spec = state.arena.specs[req.symbol]

    side_i = int(Side.BUY if req.side == "BUY" else Side.SELL)
    otype_map = {
        "LIMIT": int(OrderType.LIMIT),
        "MARKET_5LVL_IOC": int(OrderType.MARKET_5LVL_IOC),
        "POST_ONLY": int(OrderType.POST_ONLY),
    }
    tif_map = {
        "GTC": int(TimeInForce.GTC),
        "IOC": int(TimeInForce.IOC),
        "FOK": int(TimeInForce.FOK),
    }
    stp_map = {
        "NONE": int(STPMode.NONE),
        "CANCEL_OLDEST": int(STPMode.CANCEL_OLDEST),
        "CANCEL_NEWEST": int(STPMode.CANCEL_NEWEST),
        "CANCEL_BOTH": int(STPMode.CANCEL_BOTH),
    }

    if req.order_type == "MARKET_5LVL_IOC":
        px_tick = 0
    else:
        raw_tick = price_from_str(f"{req.price:.4f}")
        px_tick = (raw_tick // spec.tick_step) * spec.tick_step

    oid = state.arena.next_order_id()
    rc = ex.submit_order(
        oid,
        req.account_id,
        sid,
        side_i,
        otype_map[req.order_type],
        tif_map[req.tif],
        px_tick,
        req.qty,
        stp_map[req.stp_mode],
        state.order_time_ns(),
    )
    state.arena.hub.ingest_from_exchange(emit_snapshots=True)

    status_labels = {
        1: "ACCEPTED",
        2: "PARTIALLY_FILLED",
        3: "FILLED",
        4: "CANCELED",
        10: "REJECTED_PRICE_BAND",
        11: "REJECTED_INSUFFICIENT_MAX_FREEZE_CASH",
        12: "REJECTED_INSUFFICIENT_POSITION",
        13: "REJECTED_INVALID_PARAM",
        14: "REJECTED_DUPLICATE_OID",
    }
    return {
        "order_id": oid,
        "accepted": rc in (1, 2, 3, 4),
        "status_code": rc,
        "status": status_labels.get(rc, f"CODE_{rc}"),
        "snapshot": state.arena.hub.build_l2_snapshot(req.symbol, depth=10),
    }


@app.post("/api/cancel")
async def post_cancel(req: CancelRequestModel) -> dict[str, Any]:
    validate_market(req.market_id)
    ok = state.arena.exchange.cancel_order(req.order_id, state.order_time_ns())
    state.arena.hub.ingest_from_exchange(emit_snapshots=True)
    return {"order_id": req.order_id, "canceled": ok}


@app.post("/api/shock")
async def post_shock(req: ShockRequestModel) -> dict[str, Any]:
    if req.symbol not in state.arena.exchange.sym_to_id:
        raise HTTPException(status_code=404, detail=f"Unknown symbol {req.symbol}")
    validate_market(req.market_id, req.symbol)
    if not state.arena.bot_settings.shock_qty:
        raise HTTPException(status_code=409, detail="扫盘强度为 0，冲击已关闭")
    return state.arena.inject_manual_shock(req.symbol, req.side)


@app.get("/api/bots/settings")
async def get_bot_settings() -> dict:
    return state.status()


@app.post("/api/bots/settings")
async def update_bot_settings(req: BotSettingsModel) -> dict:
    validate_market(req.market_id)
    state.arena.configure_bots(BotSettings(
        req.quote_levels, req.quote_qty, req.shock_qty, req.fixed_quote_qty,
    ))
    return state.status()


@app.post("/api/sim/toggle")
async def toggle_sim() -> dict[str, Any]:
    if state.replay is None:
        state.sim_running = not state.sim_running
    elif not state.replay.finished:
        state.replay_running = not state.replay_running
        state.next_replay_time = time.monotonic() + state.replay_rate
    return state.status()


@app.get("/api/reconcile")
async def get_reconcile() -> dict[str, Any]:
    return state.arena.reconcile().to_dict()


@app.get("/api/backtest/leaderboard")
async def get_backtest_leaderboard() -> dict[str, Any]:
    return await asyncio.to_thread(state.compute_or_get_leaderboard, False)


@app.get("/api/backtest/history/options")
async def get_historical_backtest_options() -> dict:
    return {
        "source": SOURCE,
        "strategies": available_strategies(),
        "series": await asyncio.to_thread(history_store().catalog),
    }


@app.post("/api/backtest/history/compare")
async def compare_historical_backtest(req: HistoricalComparisonModel) -> dict:
    try:
        return await asyncio.to_thread(
            compare_history, history_store(), req.symbols, req.period, req.strategy,
            [(window.start, window.end) for window in req.windows],
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/backtest/history/shock-compare")
async def compare_historical_shocks(req: ShockComparisonModel) -> dict:
    try:
        return await asyncio.to_thread(
            compare_shock_history, history_store(), req.symbols, req.period, req.strategy,
            req.window.start, req.window.end, quote_levels=req.quote_levels, quote_qty=req.quote_qty,
            shock_every=req.shock_every, strengths=req.strengths,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/backtest/run_grid")
async def post_run_grid(req: GridRunRequestModel) -> dict[str, Any]:
    return await asyncio.to_thread(
        state.compute_or_get_leaderboard,
        True,
        req.strategy_family,
        req.max_workers,
    )


@app.websocket("/ws/market")
async def ws_market_endpoint(ws: WebSocket, symbol: str = "000001.SZ") -> None:
    arena = state.arena
    market_id = state.market_id
    market_changed = state.market_changed
    hub = arena.hub
    await ws.accept()
    if symbol not in arena.specs:
        symbol = next(iter(arena.specs))

    sub = hub.subscribe(symbols={symbol}, max_queue_size=256)
    tasks: set[asyncio.Task] = set()
    try:
        async def send(frame: dict) -> None:
            await ws.send_json({**frame, "market_id": market_id})

        await send(hub.build_l2_snapshot(symbol, depth=10))

        async def reader() -> None:
            while True:
                msg = await ws.receive_json()
                requested = msg.get("symbol", next(iter(sub.symbols)))
                if requested not in arena.specs:
                    continue
                if msg.get("op") == "subscribe":
                    sub.symbols = {requested}
                    await send(hub.build_l2_snapshot(requested, depth=10))
                elif msg.get("op") == "resync":
                    from_seq = int(msg.get("from_seq", 1))
                    await send(hub.resync_client(requested, from_seq))

        async def writer() -> None:
            while True:
                await send(await sub.queue.get())

        change_task = asyncio.create_task(market_changed.wait())
        tasks = {asyncio.create_task(reader()), asyncio.create_task(writer()), change_task}
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        if change_task in done:
            await ws.close(code=1012)
    except (WebSocketDisconnect, asyncio.CancelledError):
        pass
    finally:
        for task in tasks:
            task.cancel()
        if tasks:
            with CancelScope(shield=True):
                await asyncio.gather(*tasks, return_exceptions=True)
        hub.unsubscribe(sub)
