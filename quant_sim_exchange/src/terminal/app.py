"""Module 8: FastAPI + WebSocket Live Exchange Terminal & Distributed Backtest Dashboard."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import date
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from typing import Annotated, Any, Literal
from urllib.parse import quote

from anyio import CancelScope
from fastapi import Body, Depends, FastAPI, HTTPException, WebSocket, WebSocketDisconnect, WebSocketException
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from starlette.requests import HTTPConnection, Request
from fastapi.staticfiles import StaticFiles
import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
from pydantic import BaseModel, Field

from src.analytics.latency_tracker import EndToEndLatencyTracker
from src.analytics.trade_statement import statement_csv, statement_html
from src.backtest.corporate_actions import CorporateActionEvent
from src.backtest.historical_comparison import available_strategies, compare_history, compare_shock_history
from src.backtest.portfolio_engine import (
    AlignedMultiSymbolSeries,
    generate_demo_multisymbol_series,
    run_shared_pool_portfolio_backtest,
)
from src.bots.historical_replay import HistoricalReplayArena, load_local_strategy
from src.bots.market_universe import market_universe
from src.bots.simulation_agents import (
    DEFAULT_SYMBOLS,
    MAX_BOT_ORDER_QTY,
    MAX_QUOTE_LEVELS,
    BotSettings,
    MultiAgentExchangeArena,
)
from src.core.fixed_point import CASH_SCALE, PRICE_SCALE, price_from_str
from src.core.models import OrderType, Side, STPMode, TimeInForce
from src.distributed.grid_scheduler import GridSearchScheduler, expand_param_grid
from src.market_data.catalog import STOCK_SECTORS
from src.market_data.history import MAX_SYMBOLS, SOURCE, HistoryStore, bundled_history_path
from src.market_data.hub import KLINE_SECONDS
from src.storage.data_paths import data_directory
from src.storage.parquet_store import ParquetTickStore
from src.storage.snapshot_store import ExchangeSnapshotStore
from src.storage.terminal_state import capture_terminal_state, restore_terminal_state
from src.storage.users import COOKIE_NAME, SESSION_SECONDS, UserStore
from src.storage.trade_journal import JournalSession, TradeJournalStore, arena_configuration, event_csv, report_html
from src.strategies.live_manager import STRATEGY_TEMPLATES
from src.game.router import game_runtime, router as kurumi_game_router
from src.terminal.history_chart import chart_history_store, router as history_chart_router

DATA_DIR = data_directory()
AUTH_ROOT = DATA_DIR
AUTOSAVE_INTERVAL_SECONDS = 30
STATIC_DIR = Path(__file__).resolve().parent / "static"
logger = logging.getLogger(__name__)

SYMBOL_SPEC_MAP = {sp.symbol: sp for sp in DEFAULT_SYMBOLS}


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
    take_profit_price: float | None = Field(default=None, gt=0.0)
    stop_loss_price: float | None = Field(default=None, gt=0.0)


class AmendOrderRequestModel(BaseModel):
    market_id: int = Field(ge=0)
    account_id: int = Field(default=1, ge=1)
    order_id: int = Field(gt=0)
    expected_open_qty: int = Field(strict=True, gt=0, lt=2**63)
    qty: int = Field(strict=True, gt=0, lt=2**63)
    price: float = Field(gt=0, lt=2**63 / PRICE_SCALE, allow_inf_nan=False)


class CredentialsModel(BaseModel):
    username: str = Field(min_length=3, max_length=32, pattern=r"^[\w.-]+$")
    password: str = Field(min_length=8, max_length=128)


class JournalStartModel(BaseModel):
    label: str = Field(min_length=1, max_length=80, pattern=r"\S")


class JournalFilters(BaseModel):
    symbol: str | None = None
    source_type: Literal["MANUAL", "STRATEGY", "UNKNOWN"] | None = None
    strategy_id: str | None = None
    account_id: int | None = Field(default=None, ge=1)
    event_type: Literal["ORDER", "CARRY", "FILL", "CANCEL", "STRATEGY", "CONFIG"] | None = None
    start_ns: int | None = Field(default=None, ge=0, le=2**63 - 1)
    end_ns: int | None = Field(default=None, ge=0, le=2**63 - 1)


class JournalPage(JournalFilters):
    limit: int = Field(default=100, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class CancelAllRequestModel(BaseModel):
    market_id: int | None = Field(default=None, ge=0)
    account_id: int = Field(default=1, ge=1)
    symbol: str | None = None
    source_filter: Literal["ALL", "MANUAL", "STRATEGY"] = "ALL"


class LiveStrategyCreateModel(BaseModel):
    market_id: int | None = Field(default=None, ge=0)
    template: Literal["dual_ma", "grid_maker", "rsi_reversion", "twap_exec", "tp_sl_guard"]
    symbol: str = Field(default="000001.SZ")
    account_id: int = Field(default=1, ge=1, le=9)
    name: str | None = Field(default=None, max_length=48)
    params: dict[str, Any] = Field(default_factory=dict)


class LiveStrategyActionModel(BaseModel):
    market_id: int | None = Field(default=None, ge=0)
    action: Literal["pause", "resume", "cancel_orders", "close_and_stop", "delete"]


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


class SimSpeedRequestModel(BaseModel):
    speed_multiplier: float = Field(default=1.0, ge=0.5, le=20.0)
    poisson_mode: bool = True


class SnapshotSaveModel(BaseModel):
    label: str = Field(default="手动盘口快照", min_length=1, max_length=64)


class SnapshotLoadModel(BaseModel):
    snapshot_id: str = Field(min_length=1, max_length=128)


class LatencyReportModel(BaseModel):
    e2e_duration_ns: int = Field(gt=0)


class LatencyBenchmarkModel(BaseModel):
    symbol: str = Field(default="000001.SZ")
    n_orders: int = Field(default=40, ge=5, le=500)


class L2DatasetGenerateModel(BaseModel):
    symbol: str = Field(default="000001.SZ")
    n_rows: int = Field(default=120_000, ge=10_000, le=2_500_000)
    trade_date: str = Field(default="2026-12-05")
    seed: int = Field(default=2026)


class GridRunRequestModel(BaseModel):
    dataset_id: str | None = None
    symbol: str = Field(default="000001.SZ")
    strategy_family: str = Field(default="njit_dual_ma_maker")
    max_workers: int = Field(default=8, ge=1, le=16)
    backend: Literal["process_mmap", "ray", "serial"] = "process_mmap"
    fast_min: int | None = Field(default=None, ge=2, le=200)
    fast_max: int | None = Field(default=None, ge=3, le=300)
    fast_step: int | None = Field(default=None, ge=1, le=100)
    slow_min: int | None = Field(default=None, ge=5, le=500)
    slow_max: int | None = Field(default=None, ge=10, le=800)
    slow_step: int | None = Field(default=None, ge=1, le=200)
    thresholds: list[int] | None = None
    order_qtys: list[int] | None = None


class PortfolioRunRequestModel(BaseModel):
    source_mode: Literal["demo_ex_dividend", "cached_history"] = "demo_ex_dividend"
    symbols: list[str] = Field(
        default_factory=lambda: ["000001.SZ", "300750.SZ", "600519.SH", "510300.SH"],
        min_length=2,
        max_length=MAX_SYMBOLS,
    )
    period: Literal["5m", "15m", "30m", "60m", "1d"] = "1d"
    start: date | None = None
    end: date | None = None
    n_steps: int = Field(default=240, ge=40, le=2000)
    initial_cash_cny: float = Field(default=1_000_000.0, ge=50_000.0, le=1_000_000_000.0)
    lookback_bars: int = Field(default=20, ge=3, le=240)
    rebalance_every_bars: int = Field(default=5, ge=1, le=120)
    top_k: int = Field(default=2, ge=1, le=8)
    use_adj_factor: bool = True
    compare_unadjusted: bool = True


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


def _arrow_row_count(arrow_path: Path) -> int:
    with pa.memory_map(str(arrow_path), "r") as mmap:
        reader = pa_ipc.open_file(mmap)
        return sum(reader.get_batch(i).num_rows for i in range(reader.num_record_batches))


class ExchangeAppState:
    def __init__(self, *, warmup_steps: int | None = None) -> None:
        symbols = market_universe(bundled_history_path())
        expanded = len(symbols) > len(DEFAULT_SYMBOLS)
        self.demo_arena = MultiAgentExchangeArena(
            seed=20261206, symbols=symbols, broad_market=expanded,
            warmup_steps=warmup_steps if warmup_steps is not None else (12 if expanded else 60),
        )
        self.replay: HistoricalReplayArena | None = None
        self.replay_running = False
        self.replay_rate = 2.0
        self.next_replay_time = 0.0
        self.market_id = 0
        self.market_changed = asyncio.Event()
        self.sim_running: bool = True
        self.sim_speed: float = 1.0
        self.poisson_mode: bool = True
        self.sim_task: asyncio.Task[None] | None = None
        self.cached_grid_report: dict[str, Any] | None = None
        self.latency_tracker = EndToEndLatencyTracker(window_size=4096)
        self.journal: JournalSession | None = None
        self.user: dict | None = None
        self.autosaved_at: float | None = None

    @property
    def arena(self) -> MultiAgentExchangeArena | HistoricalReplayArena:
        return self.replay if self.replay is not None else self.demo_arena

    def switch_replay(self, arena: HistoricalReplayArena | None) -> None:
        self.replay = arena
        self.replay_running = False
        self.market_id += 1
        self.market_changed.set()
        self.market_changed = asyncio.Event()

    def bump_market_epoch(self) -> None:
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
        market_flow = self.demo_arena.market_flow if replay is None else None
        return {
            "market_model": market_flow.status() if market_flow is not None else None,
            "market_id": self.market_id,
            "sim_running": replay["running"] if replay else self.sim_running,
            "replay": replay,
            "bot_settings": asdict(self.arena.bot_settings),
        }

    def cache_dir(self) -> Path:
        d = DATA_DIR / "cache"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def ensure_demo_backtest_data(self) -> Path:
        pq_dir = DATA_DIR / "terminal_parquet"
        arrow_path = self.cache_dir() / "terminal_000001_SZ.arrow"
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
        return arrow_path

    def list_l2_datasets(self) -> list[dict[str, Any]]:
        self.ensure_demo_backtest_data()
        items: list[dict[str, Any]] = []
        for p in sorted(self.cache_dir().glob("*.arrow")):
            stem = p.stem
            # Infer symbol from filename convention (`terminal_000001_SZ` or `l2_300750_SZ_200000`)
            inferred_sym = "000001.SZ"
            for sym in SYMBOL_SPEC_MAP:
                safe_sym = sym.replace(".", "_")
                if safe_sym in stem:
                    inferred_sym = sym
                    break
            spec = SYMBOL_SPEC_MAP.get(inferred_sym)
            try:
                rows = _arrow_row_count(p)
            except Exception:
                continue
            items.append(
                {
                    "dataset_id": p.name,
                    "symbol": inferred_sym,
                    "name": spec.name if spec else inferred_sym,
                    "rows": rows,
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                }
            )
        return items

    def generate_l2_dataset(
        self,
        symbol: str = "000001.SZ",
        n_rows: int = 120_000,
        trade_date: str = "2026-12-05",
        seed: int = 2026,
    ) -> dict[str, Any]:
        spec = SYMBOL_SPEC_MAP.get(symbol, DEFAULT_SYMBOLS[0])
        safe_sym = symbol.replace(".", "_")
        pq_dir = DATA_DIR / "l2_generated_pq" / f"{safe_sym}_{n_rows}_{seed}"
        store = ParquetTickStore(pq_dir)
        store.generate_and_store_synthetic(
            trade_date=trade_date,
            symbol=symbol,
            n_rows=n_rows,
            init_mid_tick=spec.ref_px_tick,
            tick_step=spec.tick_step,
            seed=seed,
        )
        arrow_name = f"l2_{safe_sym}_{n_rows}.arrow"
        arrow_path = self.cache_dir() / arrow_name
        _, total_rows = store.materialize_arrow_mmap_slice(
            arrow_path, symbol=symbol, start_date=trade_date, end_date=trade_date
        )
        return {
            "dataset_id": arrow_name,
            "symbol": symbol,
            "name": spec.name,
            "rows": total_rows,
            "size_mb": round(arrow_path.stat().st_size / (1024 * 1024), 2),
        }

    def compute_or_get_leaderboard(
        self,
        force_rerun: bool = False,
        strategy_family: str = "njit_dual_ma_maker",
        max_workers: int = 4,
        *,
        dataset_id: str | None = None,
        symbol: str = "000001.SZ",
        backend: str = "process_mmap",
        param_spec: dict[str, list[Any]] | None = None,
    ) -> dict[str, Any]:
        if (
            self.cached_grid_report is not None
            and not force_rerun
            and dataset_id is None
            and param_spec is None
        ):
            return self.cached_grid_report

        if dataset_id:
            candidate = (self.cache_dir() / Path(dataset_id).name).resolve()
            if not candidate.exists():
                raise ValueError(f"L2 数据集不存在：{dataset_id}")
            arrow_path = candidate
            for sym in SYMBOL_SPEC_MAP:
                if sym.replace(".", "_") in candidate.stem:
                    symbol = sym
                    break
        else:
            arrow_path = self.ensure_demo_backtest_data()

        spec_dict = param_spec or {
            "fast_win": [8, 12, 20, 30],
            "slow_win": [40, 60, 90, 120],
            "threshold_ticks": [100, 200],
            "order_qty": [200, 400],
        }
        grid = expand_param_grid(spec_dict)
        if not grid:
            raise ValueError("有效参数组合为空（请确保快线窗口严格小于慢线窗口）")
        if len(grid) > 600:
            raise ValueError(f"单次网页寻优参数网格过大（{len(grid)} 组 > 600 组上限），请增大步长")

        db_path = DATA_DIR / "checkpoints" / f"terminal_{strategy_family}_{arrow_path.stem}.sqlite3"
        if force_rerun and db_path.exists():
            db_path.unlink(missing_ok=True)

        mb_size = 4 if len(grid) >= 32 else 1
        sched = GridSearchScheduler(
            checkpoint_db_path=db_path,
            max_workers=max_workers,
            backend=backend,
        )
        summary = sched.run_grid_search(
            arrow_path=arrow_path,
            symbol=symbol,
            strategy_family=strategy_family,
            param_grid=grid,
            top_k_stress_gate=min(10, len(grid)),
            microbatch_size=mb_size,
        )
        rows_cnt = _arrow_row_count(arrow_path)
        report = {
            "dataset_id": arrow_path.name,
            "dataset_rows": rows_cnt,
            "symbol": symbol,
            "strategy_family": strategy_family,
            "backend": summary.backend,
            "total_tasks": summary.total_tasks,
            "resumed_from_checkpoint": summary.resumed_from_checkpoint,
            "newly_executed": summary.newly_executed,
            "workers_used": summary.workers_used,
            "elapsed_sec": round(summary.elapsed_sec, 3),
            "throughput_tasks_per_sec": round(summary.total_tasks / max(0.001, summary.elapsed_sec), 2),
            "leaderboard": summary.leaderboard[:30],
            "heatmap_2d": summary.heatmap_2d,
        }
        self.cached_grid_report = report
        return report


state = ExchangeAppState()


def user_store() -> UserStore:
    return UserStore(AUTH_ROOT / "accounts.sqlite3")


def require_user(connection: HTTPConnection) -> dict | None:
    path = connection.url.path
    if path in {"/", "/login", "/api/auth/login", "/api/auth/register"}:
        return None
    user = user_store().session(connection.cookies.get(COOKIE_NAME))
    if user is None or state.user is None or user["user_id"] != state.user["user_id"]:
        if connection.scope["type"] == "websocket":
            raise WebSocketException(code=1008, reason="请先登录")
        if path in {"/terminal", "/journal", "/game"}:
            raise HTTPException(status_code=303, headers={"Location": f"/login?next={quote(path, safe='')}"})
        raise HTTPException(status_code=401, detail="请先登录")
    return user


def autosave() -> None:
    if state.user is None:
        return
    state.demo_arena.hub.ingest_from_exchange(emit_snapshots=False)
    snapshot_store().save_arena_snapshot(state.demo_arena, "自动存档", snapshot_id="__autosave__",
                                         runtime_state=capture_terminal_state(state))
    state.autosaved_at = time.time()


def activate_profile(user: dict) -> None:
    global state, DATA_DIR
    if state.user is not None and state.user["user_id"] == user["user_id"]:
        return
    autosave()
    finish_journal("切换账号")
    state.bump_market_epoch()
    game_runtime.notify_market_epoch()
    game_runtime._director = None
    DATA_DIR = AUTH_ROOT / "profiles" / user["user_id"]
    saved = DATA_DIR / "snapshots" / "arena_snapshots.sqlite3"
    store = ExchangeSnapshotStore(saved)
    try:
        store._read("__autosave__")
        has_save = True
    except KeyError:
        has_save = False
    state = ExchangeAppState(warmup_steps=0 if has_save else None)
    state.user = user
    state.sim_running = False
    if has_save:
        state.demo_arena, restored = store.restore_terminal(state.demo_arena, "__autosave__")
        restore_terminal_state(state, restored["runtime_state"])
    from src.game import router as game_router_module
    game_router_module.DATA_DIR = DATA_DIR
    start_journal("恢复实验" if has_save else "首次实验")
    autosave()


async def _autosave_loop() -> None:
    while True:
        await asyncio.sleep(AUTOSAVE_INTERVAL_SECONDS)
        try:
            autosave()
        except Exception:
            logger.exception("Automatic checkpoint failed")


async def _background_market_loop() -> None:
    while True:
        sleep_sec = 0.25
        try:
            replay = state.replay
            if replay is None:
                sleep_sec = state.demo_arena.flow_scheduler.advance_and_sample_delay(
                    speed_multiplier=state.sim_speed,
                    poisson_enabled=state.poisson_mode,
                )
                if state.sim_running:
                    reg = state.demo_arena.flow_scheduler.current_regime if state.poisson_mode else None
                    state.demo_arena.step_simulation(
                        ts_ns=time.time_ns(),
                        emit_snapshots=True,
                        poisson_regime=reg,
                    )
            else:
                eff_rate = max(0.05, state.replay_rate / max(0.5, state.sim_speed))
                sleep_sec = min(0.25, eff_rate)
                if state.replay_running and time.monotonic() >= state.next_replay_time:
                    replay.advance()
                    state.replay_running = not replay.finished
                    state.next_replay_time = time.monotonic() + eff_rate

        except Exception:
            logger.exception("Market simulation step failed")
            if state.replay is not None:
                state.replay.error = "回放推进失败，已暂停"
                state.replay_running = False
        await asyncio.sleep(sleep_sec)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.market_changed = asyncio.Event()
    user = user_store().active_user()
    if user is not None:
        # Startup always loads the committed checkpoint rather than reusing in-memory state.
        state.user = None
        activate_profile(user)
    else:
        start_journal("启动实验")
    market_task = asyncio.create_task(_background_market_loop())
    state.sim_task = market_task
    game_task = asyncio.create_task(game_runtime.run())
    save_task = asyncio.create_task(_autosave_loop())
    try:
        yield
    finally:
        market_task.cancel()
        game_task.cancel()
        save_task.cancel()
        await asyncio.gather(market_task, game_task, save_task, return_exceptions=True)
        autosave()
        finish_journal("程序正常关闭")


app = FastAPI(
    title="Low-Latency Simulated Stock Exchange & Distributed Backtest Terminal",
    version="2.0.0",
    lifespan=lifespan,
    dependencies=[Depends(require_user)],
)


@app.middleware("http")
async def checkpoint_after_write(request: Request, call_next):
    response = await call_next(request)
    trading_paths = ("/api/order/cancel_all", "/api/order/amend", "/api/cancel", "/api/live_strategies", "/api/bots/settings",
                     "/api/shock", "/api/sim/", "/api/snapshots/load")
    changes_market = request.url.path == "/api/order" or request.url.path.startswith(trading_paths)
    if request.method in {"POST", "PUT", "DELETE"} and response.status_code < 400 and changes_market:
        autosave()
    return response


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "home.html")


@app.get("/terminal")
async def terminal_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/login")
async def login_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "login.html")


def login_response(user: dict) -> Response:
    from fastapi.responses import JSONResponse
    activate_profile(user)
    token = user_store().login(user)
    response = JSONResponse({"user": user})
    response.set_cookie(COOKIE_NAME, token, max_age=SESSION_SECONDS, httponly=True, samesite="strict")
    return response


@app.post("/api/auth/register")
async def register_user(req: CredentialsModel) -> Response:
    try:
        user = user_store().register(req.username, req.password)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return login_response(user)


@app.post("/api/auth/login")
async def login_user(req: CredentialsModel) -> Response:
    try:
        user = user_store().authenticate(req.username, req.password)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    return login_response(user)


@app.get("/api/auth/me")
async def current_user() -> dict:
    return {"user": state.user, "autosaved_at": state.autosaved_at}


@app.post("/api/auth/logout")
async def logout_user() -> Response:
    autosave()
    finish_journal("退出登录")
    state.sim_running = False
    state.replay_running = False
    state.bump_market_epoch()
    game_runtime.notify_market_epoch()
    if game_runtime._director is not None:
        game_runtime._director.sim_running = False
    user_store().logout()
    state.user = None
    response = Response(status_code=204)
    response.delete_cookie(COOKIE_NAME)
    return response


def journal_store() -> TradeJournalStore:
    return TradeJournalStore(DATA_DIR / "journal" / "trade_journal.sqlite3")


def finish_journal(reason: str, final: dict | None = None) -> None:
    if state.journal is None:
        return
    arena = state.demo_arena
    arena.hub.ingest_from_exchange(emit_snapshots=False)
    state.journal.store.finish(state.journal.session_id, reason, final or arena_configuration(arena))
    arena.hub.journal = arena.live_manager.journal = arena.live_iso_adapter.journal = None
    state.journal = None


def start_journal(label: str) -> None:
    arena = state.demo_arena
    arena.hub.ingest_from_exchange(emit_snapshots=False)
    store = journal_store()
    initial = arena_configuration(arena)
    initial.update(sim_speed=state.sim_speed, poisson_mode=state.poisson_mode)
    sid = store.start(label, initial)
    journal = JournalSession(store, sid, arena.exchange)
    # Orders that predate this experiment contribute only their remaining quantity.
    for account in initial["accounts"]:
        for order in arena.exchange.list_open_orders(account_id=account["account_id"], limit=1_000_000):
            rec = arena.live_manager.order_records.get(order["order_id"])
            inherited = {
                "order_id": order["order_id"], "account_id": order["account_id"], "symbol": order["symbol"],
                "side": order["side"], "order_type": rec.order_type if rec else "UNKNOWN",
                "tif": rec.tif if rec else "UNKNOWN", "price_tick": order["price_tick"], "qty": order["open_qty"],
                "source_type": rec.source_type if rec else "UNKNOWN",
                "source_label": rec.source_label if rec else "接续订单（原来源信息不可用）",
                "strategy_id": rec.strategy_id if rec else None,
            }
            journal.record_order(inherited, 1, time.time_ns(), carried=True)
    arena.hub.journal = arena.live_manager.journal = arena.live_iso_adapter.journal = journal
    state.journal = journal


@app.get("/journal")
async def journal_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "journal.html")


@app.get("/api/journal/sessions")
async def journal_sessions() -> dict:
    return {"sessions": journal_store().list_sessions(),
            "current_session_id": state.journal.session_id if state.journal else None,
            "recording": state.replay is None and state.journal is not None}


@app.post("/api/journal/sessions")
async def new_journal_session(req: JournalStartModel) -> dict:
    if state.replay is not None:
        raise HTTPException(status_code=409, detail="请先返回合成盘，再开始新的记录实验")
    finish_journal("用户开始下一次实验")
    start_journal(req.label.strip())
    return {"session_id": state.journal.session_id}


def journal_review(session_id: str, query: JournalFilters, *, limit: int | None = None, offset: int = 0) -> dict:
    filters = query.model_dump(exclude_none=True, exclude={"limit", "offset"})
    if filters.get("start_ns", 0) > filters.get("end_ns", 2**63 - 1):
        raise HTTPException(status_code=422, detail="开始时间不能晚于结束时间")
    try:
        return journal_store().review(session_id, filters, limit=limit, offset=offset)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/journal/sessions/{session_id}")
async def get_journal_review(session_id: str, query: Annotated[JournalPage, Depends()]) -> dict:
    return journal_review(session_id, query, limit=query.limit, offset=query.offset)


@app.get("/api/journal/sessions/{session_id}/events.csv")
async def export_journal_csv(session_id: str, query: Annotated[JournalFilters, Depends()]) -> Response:
    report = journal_review(session_id, query)
    return Response(event_csv(report), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="simex-trades.csv"'})


@app.get("/api/journal/sessions/{session_id}/report.html")
async def export_journal_report(session_id: str, query: Annotated[JournalFilters, Depends()]) -> HTMLResponse:
    report = journal_review(session_id, query)
    return HTMLResponse(report_html(report),
                        headers={"Content-Disposition": 'attachment; filename="simex-review.html"'})


@app.get("/api/journal/sessions/{session_id}/bill.html")
async def journal_bill_html(session_id: str, query: Annotated[JournalFilters, Depends()], download: bool = False) -> HTMLResponse:
    report = journal_review(session_id, query.model_copy(update={"event_type": "FILL"}))
    headers = {"Content-Disposition": 'attachment; filename="simex-statement.html"'} if download else {}
    return HTMLResponse(statement_html(report), headers=headers)


@app.get("/api/journal/sessions/{session_id}/bill.csv")
async def journal_bill_csv(session_id: str, query: Annotated[JournalFilters, Depends()]) -> Response:
    report = journal_review(session_id, query.model_copy(update={"event_type": "FILL"}))
    return Response(statement_csv(report), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="simex-statement.csv"'})


@app.get("/api/preferences/theme")
def read_theme() -> dict:
    try:
        value = (DATA_DIR / "theme.txt").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        value = None
    return {"theme": value if value in {"light", "dark", "system"} else None}


@app.put("/api/preferences/theme")
def save_theme(theme: Annotated[Literal["dark", "light", "system"], Body()]) -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=DATA_DIR, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(theme)
    try:
        os.replace(temporary, DATA_DIR / "theme.txt")
    finally:
        temporary.unlink(missing_ok=True)
    return {"theme": theme}


def history_store() -> HistoryStore:
    return HistoryStore(DATA_DIR / "replay" / "sina.sqlite3", seed_path=bundled_history_path())


app.include_router(history_chart_router)
app.include_router(kurumi_game_router)
app.dependency_overrides[chart_history_store] = history_store


def snapshot_store() -> ExchangeSnapshotStore:
    return ExchangeSnapshotStore(DATA_DIR / "snapshots" / "arena_snapshots.sqlite3")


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
        arena = await asyncio.to_thread(HistoricalReplayArena, names, bars, req.period, load_local_strategy())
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
                "sector": STOCK_SECTORS.get(sp.symbol),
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
    hub = state.arena.hub
    actual_interval = hub.kline_interval(interval)
    return {
        "symbol": symbol,
        "interval": actual_interval,
        "interval_seconds": KLINE_SECONDS["1h" if actual_interval == "60m" else actual_interval],
        "bars": hub.get_klines(symbol, interval=interval, limit=limit),
    }


@app.get("/api/account/{account_id}")
async def get_account(account_id: int, symbol: str | None = None) -> dict[str, Any]:
    ex = state.arena.exchange
    lm = state.arena.live_manager
    lm.ingest_hub_trades(state.arena)

    cash_avail = ex.get_cash_available(account_id)
    cash_frozen = ex.get_cash_frozen(account_id)
    positions = []
    total_mkt_val_micro = 0
    total_unrealized_pnl_cny = 0.0
    for sid, sym in enumerate(ex.id_to_sym):
        avail_q = ex.get_sec_available(account_id, sid)
        froz_q = ex.get_sec_frozen(account_id, sid)
        tot_q = avail_q + froz_q
        snap = ex.snapshot_l2(sid, 1)
        lpx = state.replay.mark_price_tick(sym) if state.replay else snap["last_price_tick"]
        mkt_micro = tot_q * lpx * 100
        total_mkt_val_micro += mkt_micro

        tracker = lm.account_cost_trackers.get((account_id, sym))
        avg_cost_tick = tracker.avg_cost_tick if (tracker and tracker.avg_cost_tick > 0) else state.arena.specs[sym].ref_px_tick
        unreal_cny = round((tot_q * (lpx - avg_cost_tick) * 100) / CASH_SCALE, 2) if tot_q > 0 else 0.0
        unreal_pct = round(100.0 * (lpx - avg_cost_tick) / max(1, avg_cost_tick), 2) if tot_q > 0 else 0.0
        total_unrealized_pnl_cny += unreal_cny

        positions.append(
            {
                "symbol": sym,
                "name": state.arena.specs[sym].name,
                "available_qty": avail_q,
                "frozen_qty": froz_q,
                "total_qty": tot_q,
                "avg_cost_price": round(avg_cost_tick / PRICE_SCALE, 4),
                "last_price": round(lpx / PRICE_SCALE, 4),
                "market_value_cny": round(mkt_micro / CASH_SCALE, 2),
                "unrealized_pnl_cny": unreal_cny,
                "unrealized_pnl_pct": unreal_pct,
                "realized_pnl_cny": round(tracker.realized_pnl_micro / CASH_SCALE, 2) if tracker else 0.0,
            }
        )

    open_orders = ex.list_open_orders(account_id=account_id, limit=100)
    for o in open_orders:
        o["price"] = round(o["price_tick"] / PRICE_SCALE, 4)
        o["frozen_cash_cny"] = round(o["frozen_cash_micro"] / CASH_SCALE, 2)
        rec = lm.order_records.get(int(o["order_id"]))
        o["ahead_qty"] = ex.queue_ahead_qty(o["order_id"])
        o["can_amend"] = bool(rec and rec.can_amend)
        o["orig_qty"] = rec.qty if rec else o["open_qty"]
        o["filled_qty"] = max(0, o["orig_qty"] - o["open_qty"])
        o["order_type"] = rec.order_type if rec else "LIMIT"
        o["tif"] = rec.tif if rec else "GTC"
        o["source_type"] = rec.source_type if rec else "MANUAL"
        o["source_label"] = rec.source_label if rec else "手动委托"
        o["strategy_id"] = rec.strategy_id if rec else None
        o["created_ts_sec"] = rec.created_ts_sec if rec else 0

    recent_orders = []
    for oid_h in list(lm.order_history_ids)[:60]:
        rec = lm.order_records.get(oid_h)
        if rec and rec.account_id in (account_id, 2):
            recent_orders.append(
                {
                    "order_id": rec.order_id,
                    "account_id": rec.account_id,
                    "symbol": rec.symbol,
                    "side": rec.side,
                    "order_type": rec.order_type,
                    "tif": rec.tif,
                    "price": round(rec.price_tick / PRICE_SCALE, 4) if rec.price_tick > 0 else None,
                    "qty": rec.qty,
                    "filled_qty": rec.filled_qty,
                    "status": rec.status,
                    "source_type": rec.source_type,
                    "source_label": rec.source_label,
                    "strategy_id": rec.strategy_id,
                    "time": rec.created_ts_sec,
                }
            )

    recent_fills = [
        f for f in list(lm.trade_blotter)[:60] if f["account_id"] in (account_id, 2)
    ]

    return {
        "account_id": account_id,
        "cash_available_cny": round(cash_avail / CASH_SCALE, 2),
        "cash_available_micro": str(cash_avail),
        "max_fee_ppm": ex.max_fee_ppm,
        "cash_frozen_cny": round(cash_frozen / CASH_SCALE, 2),
        "securities_value_cny": round(total_mkt_val_micro / CASH_SCALE, 2),
        "total_unrealized_pnl_cny": round(total_unrealized_pnl_cny, 2),
        "total_equity_cny": round((cash_avail + cash_frozen + total_mkt_val_micro) / CASH_SCALE, 2),
        "positions": positions,
        "open_orders": open_orders,
        "recent_orders": recent_orders,
        "recent_fills": recent_fills,
        "kline_marks": list(lm.kline_marks.get(symbol, ()))[-50:] if symbol else [],
    }


def order_parameters(req: OrderRequestModel) -> dict[str, int]:
    ex = state.arena.exchange
    if req.symbol not in ex.sym_to_id:
        raise HTTPException(status_code=404, detail=f"Unknown symbol {req.symbol}")
    validate_market(req.market_id, req.symbol)
    spec = state.arena.specs[req.symbol]
    if req.order_type == "MARKET_5LVL_IOC":
        px_tick = 0
    else:
        raw_tick = price_from_str(f"{req.price:.4f}")
        px_tick = (raw_tick // spec.tick_step) * spec.tick_step

    return {
        "account_id": req.account_id,
        "sym_id": ex.sym_to_id[req.symbol],
        "side": Side[req.side],
        "order_type": OrderType[req.order_type],
        "tif": TimeInForce[req.tif],
        "price_tick": px_tick,
        "qty": req.qty,
        "stp_mode": STPMode[req.stp_mode],
    }


@app.post("/api/order/preview")
async def preview_order(req: OrderRequestModel) -> dict[str, Any]:
    parameters = order_parameters(req)
    status, filled, price_times_qty, cancel_reason = state.arena.exchange.preview_order(**parameters)
    reason = {
        10: "价格超出涨跌停范围或不符合最小报价单位",
        11: "可用资金不足",
        12: "可卖持仓不足",
        13: "委托参数无效",
    }.get(status)
    if cancel_reason:
        reason = {
            2: "立即成交后撤销余量",
            3: "五档内未能全部成交",
            4: "对手盘深度不足",
            5: "全部成交委托触发自成交保护",
            6: "仅挂单委托会立即成交",
            7: "自成交保护",
        }[cancel_reason]
    return {
        "status_code": status,
        "filled_qty": filled,
        "avg_price": price_times_qty / (filled * PRICE_SCALE) if filled else None,
        "resting_qty": req.qty - filled if status in (1, 2) else 0,
        "canceled_qty": req.qty - filled if status == 4 else 0,
        "reason": reason,
    }


@app.post("/api/order")
async def post_order(req: OrderRequestModel) -> dict[str, Any]:
    return submit_manual_order(req)


@app.post("/api/order/amend")
async def amend_order(req: AmendOrderRequestModel) -> dict[str, Any]:
    validate_market(req.market_id)
    lm = state.arena.live_manager
    lm.ingest_hub_trades(state.arena)
    old = lm.order_records.get(req.order_id)
    if not old or old.account_id != req.account_id or not old.can_amend:
        raise HTTPException(status_code=409, detail="原委托已结束或不支持改单")
    ticket = OrderRequestModel(
        market_id=req.market_id, account_id=old.account_id, symbol=old.symbol, side=old.side,
        order_type=old.order_type, tif=old.tif, stp_mode=old.stp_mode, price=req.price, qty=req.qty,
    )
    return submit_manual_order(ticket, req)


def submit_manual_order(req: OrderRequestModel, amendment: AmendOrderRequestModel | None = None) -> dict[str, Any]:
    parameters = order_parameters(req)
    lm = state.arena.live_manager
    ex = state.arena.exchange
    oid = state.arena.next_order_id()
    ts_ord = state.order_time_ns()
    t_in_ns = time.perf_counter_ns()
    if amendment is None:
        rc = ex.submit_order(order_id=oid, ts_ns=ts_ord, **parameters)
    else:
        if parameters["price_tick"] / PRICE_SCALE != req.price:
            raise HTTPException(status_code=422, detail="价格不符合最小报价单位")
        try:
            rc = ex.replace_order(old_id=amendment.order_id, expected_open_qty=amendment.expected_open_qty,
                                  order_id=oid, ts_ns=ts_ord, **parameters)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    t_core_ns = time.perf_counter_ns()
    lm.register_order(
        order_id=oid,
        account_id=req.account_id,
        symbol=req.symbol,
        side=req.side,
        order_type=req.order_type,
        tif=req.tif,
        price_tick=parameters["price_tick"],
        qty=req.qty,
        status_code=rc,
        ts_ns=ts_ord,
        stp_mode=req.stp_mode,
    )
    attached_guard_id = None
    if amendment is not None:
        # Transfer before consuming the old order's cancellation event.
        for guard in lm.strategies.values():
            if guard.entry_order_id == amendment.order_id and guard.status in ("RUNNING", "PAUSED"):
                guard.prior_filled_qty += lm.order_records[amendment.order_id].filled_qty
                guard.entry_order_id = oid
                guard.name = f"止盈止损盯盘 · #{oid}"
                attached_guard_id = guard.strategy_id
                break
    state.arena.hub.ingest_from_exchange(emit_snapshots=True)
    t_hub_ns = time.perf_counter_ns()
    state.latency_tracker.record_order_ingress(oid, t_in_ns, t_core_ns, t_hub_ns)
    lm.ingest_hub_trades(state.arena)

    guard_qty = lm.order_records[oid].filled_qty
    if (rc in (1, 2, 3) or guard_qty > 0) and (req.take_profit_price is not None or req.stop_loss_price is not None):
        guard = lm.create_strategy(
            template="tp_sl_guard",
            symbol=req.symbol,
            account_id=req.account_id,
            custom_name=f"止盈止损盯盘 · #{oid}",
            params={
                "close_side": "SELL" if req.side == "BUY" else "BUY",
                "qty": guard_qty,
                "take_profit_price": req.take_profit_price,
                "stop_loss_price": req.stop_loss_price,
            },
        )
        guard.entry_order_id = oid
        lm.sync_attached_guards()
        attached_guard_id = guard.strategy_id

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
        "engine_core_us": round((t_core_ns - t_in_ns) / 1000.0, 2),
        "gateway_to_hub_us": round((t_hub_ns - t_in_ns) / 1000.0, 2),
        "tp_sl_strategy_id": attached_guard_id,
        "snapshot": state.arena.hub.build_l2_snapshot(req.symbol, depth=10),
    }


@app.post("/api/cancel")
async def post_cancel(req: CancelRequestModel) -> dict[str, Any]:
    validate_market(req.market_id)
    ok = state.arena.exchange.cancel_order(req.order_id, state.order_time_ns())
    state.arena.hub.ingest_from_exchange(emit_snapshots=True)
    state.arena.live_manager.ingest_hub_trades(state.arena)
    return {"order_id": req.order_id, "canceled": ok}


@app.post("/api/order/cancel_all")
async def post_cancel_all(req: CancelAllRequestModel) -> dict[str, Any]:
    validate_market(req.market_id)
    ex = state.arena.exchange
    lm = state.arena.live_manager
    open_list = ex.list_open_orders(account_id=req.account_id, limit=500)
    canceled = 0
    now_ns = state.order_time_ns()
    for o in open_list:
        oid = int(o["order_id"])
        if req.symbol and o["symbol"] != req.symbol:
            continue
        rec = lm.order_records.get(oid)
        src = rec.source_type if rec else "MANUAL"
        if req.source_filter != "ALL" and src != req.source_filter:
            continue
        if ex.cancel_order(oid, now_ns):
            canceled += 1
    state.arena.hub.ingest_from_exchange(emit_snapshots=True)
    lm.ingest_hub_trades(state.arena)
    return {"canceled_count": canceled}


@app.get("/api/live_strategies")
async def get_live_strategies(symbol: str | None = None) -> dict[str, Any]:
    return state.arena.live_manager.dashboard_payload(state.arena, symbol_filter=symbol)


@app.post("/api/live_strategies/create")
async def create_live_strategy(req: LiveStrategyCreateModel) -> dict[str, Any]:
    validate_market(req.market_id)
    if req.symbol not in state.arena.exchange.sym_to_id:
        raise HTTPException(status_code=404, detail=f"未知标的：{req.symbol}")
    try:
        inst = state.arena.live_manager.create_strategy(
            template=req.template,
            symbol=req.symbol,
            account_id=req.account_id,
            params=req.params,
            custom_name=req.name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Run an immediate step so grid/TWAP orders appear on book instantaneously!
    state.arena.live_manager.step_all(state.arena, state.order_time_ns())
    state.arena.hub.ingest_from_exchange(emit_snapshots=False)
    state.arena.live_manager.ingest_hub_trades(state.arena)
    state.arena.hub.publish_snapshots([req.symbol])
    return {
        "created": inst.strategy_id,
        "dashboard": state.arena.live_manager.dashboard_payload(state.arena, symbol_filter=req.symbol),
    }


@app.post("/api/live_strategies/{strategy_id}/action")
async def control_live_strategy(strategy_id: str, req: LiveStrategyActionModel) -> dict[str, Any]:
    validate_market(req.market_id)
    lm = state.arena.live_manager
    inst = lm.strategies.get(strategy_id)
    if inst is None:
        raise HTTPException(status_code=404, detail=f"策略实例不存在：{strategy_id}")
    if (inst.entry_order_id is not None and inst.status in ("TRIGGERED", "STOPPED")
            and req.action in ("pause", "resume")):
        raise HTTPException(status_code=409, detail="这笔委托的止盈止损已结束")

    now_ns = state.order_time_ns()
    sym = inst.symbol
    if req.action == "pause":
        lm.cancel_strategy_orders(state.arena, inst, now_ns)
        inst.status = "PAUSED"
        inst.last_action_text = "已手动暂停并撤销挂单"
    elif req.action == "resume":
        inst.status = "RUNNING"
        inst.last_action_text = "策略已恢复运行"
        lm.step_all(state.arena, now_ns)
    elif req.action == "cancel_orders":
        cnt = lm.cancel_strategy_orders(state.arena, inst, now_ns)
        inst.last_action_text = f"已撤销该策略 {cnt} 笔活跃挂单"
    elif req.action == "close_and_stop":
        lm.cancel_strategy_orders(state.arena, inst, now_ns)
        net_q = inst.cost_tracker.net_qty
        if net_q != 0 and sym in state.arena.exchange.sym_to_id:
            close_side = Side.SELL if net_q > 0 else Side.BUY
            lm._submit_bot_order(
                state.arena, inst, close_side, OrderType.MARKET_5LVL_IOC, TimeInForce.IOC, 0, abs(net_q), now_ns
            )
        inst.status = "STOPPED"
        inst.last_action_text = "已终止策略并执行市价平仓"
    elif req.action == "delete":
        lm.cancel_strategy_orders(state.arena, inst, now_ns)
        lm.strategies.pop(strategy_id, None)

    if lm.journal is not None:
        lm.journal.record_strategy(inst, req.action)
    state.arena.hub.ingest_from_exchange(emit_snapshots=True)
    lm.ingest_hub_trades(state.arena)
    return lm.dashboard_payload(state.arena, symbol_filter=sym)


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
    if state.replay is None and state.journal is not None:
        state.journal.store.note(state.journal.session_id, "CONFIG", req.model_dump())
    return state.status()


@app.post("/api/sim/toggle")
async def toggle_sim() -> dict[str, Any]:
    if state.replay is None:
        state.sim_running = not state.sim_running
    elif not state.replay.finished:
        state.replay_running = not state.replay_running
        state.next_replay_time = time.monotonic() + max(0.05, state.replay_rate / max(0.5, state.sim_speed))
    return state.status()


@app.get("/api/sim/speed")
async def get_sim_speed() -> dict[str, Any]:
    telemetry = state.demo_arena.flow_scheduler.telemetry(state.sim_speed, state.poisson_mode)
    flow = state.demo_arena.market_flow if state.replay is None else None
    return {**telemetry, "market_model": flow.status() if flow is not None else None}


@app.post("/api/sim/speed")
async def set_sim_speed(req: SimSpeedRequestModel) -> dict[str, Any]:
    state.sim_speed = float(req.speed_multiplier)
    state.poisson_mode = bool(req.poisson_mode)
    if state.replay is None and state.journal is not None:
        state.journal.store.note(state.journal.session_id, "CONFIG", req.model_dump())
    return state.demo_arena.flow_scheduler.telemetry(state.sim_speed, state.poisson_mode)


@app.get("/api/reconcile")
async def get_reconcile() -> dict[str, Any]:
    return state.arena.reconcile().to_dict()


@app.get("/api/audit/dashboard")
async def get_audit_dashboard() -> dict[str, Any]:
    ex_audit = state.arena.exchange.get_audit_dashboard()
    rec = state.arena.reconcile().to_dict()
    cl = ex_audit["cash_ledger"]
    rc_raw = ex_audit["risk_counters"]
    sec_list = ex_audit["securities_ledger"]
    all_sec_ok = all(item["bijection_ok"] for item in sec_list)
    frozen_fmt = [
        {
            "account_id": item["account_id"],
            "role": (
                "终端交易员 (#1)"
                if item["account_id"] == 1
                else ("同构实盘策略 (#2)" if item["account_id"] == 2 else f"仿真对手盘 (#{item['account_id']})")
            ),
            "cash_available_cny": round(item["cash_avail_micro"] / CASH_SCALE, 2),
            "cash_frozen_cny": round(item["cash_frozen_micro"] / CASH_SCALE, 2),
        }
        for item in ex_audit["frozen_accounts"]
    ]
    return {
        "passed": bool(ex_audit["passed"] and rec["passed"]),
        "cash_drift_micro": int(cl["cash_drift_micro"]),
        "all_securities_conserved": bool(all_sec_ok),
        "total_cash_available_cny": round(cl["sum_user_avail_micro"] / CASH_SCALE, 2),
        "total_cash_frozen_cny": round(cl["sum_user_frozen_micro"] / CASH_SCALE, 2),
        "exchange_fee_revenue_cny": round(cl["exchange_fee_micro"] / CASH_SCALE, 2),
        "risk_counters": {
            "stp_intercepts": int(rc_raw["stp_intercept_count"]),
            "fok_rollbacks": int(rc_raw["fok_rollback_count"]),
            "fok_stp_rollbacks": int(rc_raw["fok_stp_rollback_count"]),
            "five_lvl_ioc_cancels": int(rc_raw["five_lvl_ioc_cancel_count"]),
            "post_only_cancels": int(rc_raw["post_only_cancel_count"]),
            "rejected_insufficient_cash": int(rc_raw["rejected_cash_count"]),
            "rejected_insufficient_pos": int(rc_raw["rejected_pos_count"]),
            "rejected_price_band": int(rc_raw["rejected_band_count"]),
            "total_trades": int(rc_raw["total_trades"]),
            "total_cancels": int(rc_raw["total_cancels"]),
            "active_resting_orders": int(rc_raw["active_resting_orders"]),
        },
        "symbols_custody": sec_list,
        "frozen_accounts": frozen_fmt,
        "flow_telemetry": state.demo_arena.flow_scheduler.telemetry(state.sim_speed, state.poisson_mode),
        "latency": state.latency_tracker.summary(),
    }


@app.get("/api/latency/stats")
async def get_latency_stats() -> dict[str, Any]:
    return state.latency_tracker.summary()


@app.post("/api/latency/report")
async def post_latency_report(req: LatencyReportModel) -> dict[str, Any]:
    state.latency_tracker.record_client_measured_e2e_ns(req.e2e_duration_ns)
    return state.latency_tracker.summary()


@app.post("/api/latency/benchmark")
async def post_latency_benchmark(req: LatencyBenchmarkModel) -> dict[str, Any]:
    """Run an automated multi-order E2E pipeline latency benchmark (`Ingress -> Risk & Match -> WS Queue Frame`)."""
    ex = state.arena.exchange
    sym = req.symbol if req.symbol in ex.sym_to_id else next(iter(ex.sym_to_id))
    sid = ex.sym_to_id[sym]
    spec = state.arena.specs[sym]
    snap = state.arena.hub.build_l2_snapshot(sym, depth=5)
    base_bid_tick = snap["bids"][0]["price_tick"] if snap["bids"] else spec.ref_px_tick
    passive_px_tick = max(spec.lower_px_tick + spec.tick_step, base_bid_tick - 2 * spec.tick_step)

    sub = state.arena.hub.subscribe(symbols={sym}, max_queue_size=1024)
    created_oids: list[int] = []
    measured_e2e_us: list[float] = []
    try:
        for _ in range(req.n_orders):
            oid = state.arena.next_order_id()
            ts_ord = state.order_time_ns()
            t0 = time.perf_counter_ns()
            rc = ex.submit_order(
                oid,
                1,
                sid,
                int(Side.BUY),
                int(OrderType.POST_ONLY),
                int(TimeInForce.GTC),
                passive_px_tick,
                100,
                int(STPMode.CANCEL_OLDEST),
                ts_ord,
            )
            t_core = time.perf_counter_ns()
            state.arena.hub.ingest_from_exchange(emit_snapshots=True)
            t_hub = time.perf_counter_ns()
            state.latency_tracker.record_order_ingress(oid, t0, t_core, t_hub)
            if rc == 1:
                created_oids.append(oid)

            # Drain subscriber queue + serialize JSON frame just like WebSocket writer
            while not sub.queue.empty():
                frm = await sub.queue.get()
                _ = json.dumps(frm)
                if frm.get("order_id") == oid:
                    t_ws = time.perf_counter_ns()
                    state.latency_tracker.record_ws_frame_sent(frm, t_ws)
                    measured_e2e_us.append((t_ws - t0) / 1000.0)
    finally:
        state.arena.hub.unsubscribe(sub)
        for oid in created_oids:
            ex.cancel_order(oid, state.order_time_ns())
        state.arena.hub.ingest_from_exchange(emit_snapshots=True)

    return {
        "benchmark_orders": req.n_orders,
        "symbol": sym,
        "summary": state.latency_tracker.summary(),
    }


@app.get("/api/snapshots")
async def list_snapshots() -> dict[str, Any]:
    items = await asyncio.to_thread(snapshot_store().list_snapshots)
    return {"snapshots": items}


@app.post("/api/snapshots/save")
async def save_snapshot(req: SnapshotSaveModel) -> dict[str, Any]:
    if state.replay is not None:
        raise HTTPException(status_code=409, detail="历史回放模式下不支持保存主仿真场快照，请先退出回放")
    meta = snapshot_store().save_arena_snapshot(state.demo_arena, req.label, runtime_state=capture_terminal_state(state))
    return {"saved": meta, "snapshots": await asyncio.to_thread(snapshot_store().list_snapshots)}


@app.post("/api/snapshots/load")
async def load_snapshot(req: SnapshotLoadModel) -> dict[str, Any]:
    state.demo_arena.hub.ingest_from_exchange(emit_snapshots=False)
    previous_configuration = arena_configuration(state.demo_arena)
    try:
        arena, restored = snapshot_store().restore_terminal(state.demo_arena, req.snapshot_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finish_journal("恢复盘口快照", previous_configuration)
    state.demo_arena = arena
    if restored["runtime_state"] is not None:
        restore_terminal_state(state, restored.pop("runtime_state"))
    else:
        arena.live_manager.reset_for_new_arena()
        state.sim_running = False
    start_journal("快照恢复后的实验")
    arena.live_manager._hub_frame_cursors.clear()
    state.switch_replay(None)
    return {
        "restored": restored,
        "status": state.status(),
    }


@app.delete("/api/snapshots/{snapshot_id}")
async def delete_snapshot(snapshot_id: str) -> dict[str, Any]:
    deleted = await asyncio.to_thread(snapshot_store().delete_snapshot, snapshot_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"快照不存在：{snapshot_id}")
    return {"deleted": snapshot_id, "snapshots": await asyncio.to_thread(snapshot_store().list_snapshots)}


@app.get("/api/datasets/l2")
async def get_l2_datasets() -> dict[str, Any]:
    datasets = await asyncio.to_thread(state.list_l2_datasets)
    presets = [
        {"symbol": sp.symbol, "name": sp.name, "ref_price": round(sp.ref_px_tick / PRICE_SCALE, 2)}
        for sp in DEFAULT_SYMBOLS
    ]
    return {"datasets": datasets, "presets": presets}


@app.post("/api/datasets/l2/generate")
async def generate_l2_dataset_endpoint(req: L2DatasetGenerateModel) -> dict[str, Any]:
    if req.symbol not in SYMBOL_SPEC_MAP:
        raise HTTPException(status_code=422, detail=f"不支持的标的：{req.symbol}")
    created = await asyncio.to_thread(
        state.generate_l2_dataset, req.symbol, req.n_rows, req.trade_date, req.seed
    )
    return {"created": created, "datasets": await asyncio.to_thread(state.list_l2_datasets)}


@app.get("/api/backtest/leaderboard")
async def get_backtest_leaderboard() -> dict[str, Any]:
    return await asyncio.to_thread(state.compute_or_get_leaderboard, False)


@app.post("/api/backtest/run_grid")
async def post_run_grid(req: GridRunRequestModel) -> dict[str, Any]:
    param_spec: dict[str, list[Any]] | None = None
    if req.fast_min is not None and req.fast_max is not None and req.slow_min is not None and req.slow_max is not None:
        f_step = max(1, req.fast_step or 5)
        s_step = max(1, req.slow_step or 20)
        fast_list = list(range(req.fast_min, req.fast_max + 1, f_step))
        slow_list = list(range(req.slow_min, req.slow_max + 1, s_step))
        param_spec = {
            "fast_win": fast_list,
            "slow_win": slow_list,
            "threshold_ticks": req.thresholds or [100, 200],
            "order_qty": req.order_qtys or [200],
        }
    try:
        return await asyncio.to_thread(
            state.compute_or_get_leaderboard,
            True,
            req.strategy_family,
            req.max_workers,
            dataset_id=req.dataset_id,
            symbol=req.symbol,
            backend=req.backend,
            param_spec=param_spec,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _build_cached_aligned_series(
    symbols: list[str], period: str, start: date, end: date
) -> AlignedMultiSymbolSeries:
    names, bars = history_store().load(symbols, period, start, end)
    by_ts: dict[int, dict[str, Any]] = {}
    for b in bars:
        by_ts.setdefault(b.ts, {})[b.symbol] = b
    common_ts = sorted(ts for ts, grp in by_ts.items() if len(grp) == len(symbols))
    if len(common_ts) < 15:
        raise ValueError(f"所选标共同交易时间点不足（仅 {len(common_ts)} 根 K 线）")

    ts_ns = np.array([t * 1_000_000_000 for t in common_ts], dtype=np.int64)
    raw_close: dict[str, np.ndarray] = {}
    raw_bid: dict[str, np.ndarray] = {}
    raw_ask: dict[str, np.ndarray] = {}
    actions: dict[str, list[CorporateActionEvent]] = {s: [] for s in symbols}

    for s in symbols:
        c_arr = np.array([by_ts[t][s].close for t in common_ts], dtype=np.int64)
        step = 10 if s.startswith("51") else 100
        raw_close[s] = c_arr
        raw_bid[s] = np.maximum(step, c_arr - step)
        raw_ask[s] = c_arr + step
        # Automatically detect large overnight ex-dividend / split drops (>12% gap outside 10% limit)
        for idx in range(1, len(c_arr)):
            ratio = float(c_arr[idx]) / max(1.0, float(c_arr[idx - 1]))
            if ratio < 0.85:
                approx_num = max(11, int(round(10.0 / ratio)))
                actions[s].append(
                    CorporateActionEvent(
                        symbol=s,
                        ex_ts_ns=int(ts_ns[idx]),
                        cash_div_micro_per_share=0,
                        split_num=approx_num,
                        split_den=10,
                    )
                )

    return AlignedMultiSymbolSeries(
        symbols=symbols,
        names=names,
        timestamps_ns=ts_ns,
        raw_close_ticks=raw_close,
        raw_bid_ticks=raw_bid,
        raw_ask_ticks=raw_ask,
        corporate_actions=actions,
    )


@app.post("/api/backtest/portfolio/run")
async def run_portfolio_backtest_endpoint(req: PortfolioRunRequestModel) -> dict[str, Any]:
    def _exec() -> dict[str, Any]:
        if req.source_mode == "cached_history":
            if req.start is None or req.end is None:
                raise ValueError("使用缓存历史行情时必须指定起止日期")
            series = _build_cached_aligned_series(req.symbols, req.period, req.start, req.end)
        else:
            series = generate_demo_multisymbol_series(
                n_steps=req.n_steps, include_ex_dividend_event=True, seed=20261206
            )

        primary = run_shared_pool_portfolio_backtest(
            series=series,
            initial_cash_cny=req.initial_cash_cny,
            lookback_bars=req.lookback_bars,
            rebalance_every_bars=req.rebalance_every_bars,
            top_k=req.top_k,
            use_adj_factor=req.use_adj_factor,
        )
        if req.compare_unadjusted:
            counterpart = run_shared_pool_portfolio_backtest(
                series=series,
                initial_cash_cny=req.initial_cash_cny,
                lookback_bars=req.lookback_bars,
                rebalance_every_bars=req.rebalance_every_bars,
                top_k=req.top_k,
                use_adj_factor=not req.use_adj_factor,
            )
            primary["dual_track_comparison"] = {
                "counterpart_use_adj_factor": not req.use_adj_factor,
                "counterpart_total_return_pct": counterpart["attribution"]["total_return_pct"],
                "counterpart_sharpe": counterpart["attribution"]["sharpe_ratio"],
                "counterpart_equity_curve": counterpart["attribution"]["equity_curve"],
                "counterpart_rebalance_count": counterpart["rebalance_count"],
                "counterpart_cash_drift_micro": counterpart["cash_drift_micro"],
            }
        return primary

    try:
        return await asyncio.to_thread(_exec)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/backtest/history/options")
async def get_historical_backtest_options() -> dict:
    return {
        "source": SOURCE,
        "max_symbols": MAX_SYMBOLS,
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


@app.websocket("/ws/market")
async def ws_market_endpoint(ws: WebSocket, symbol: str = "000001.SZ", mode: str = "live") -> None:
    if mode == "game":
        arena = game_runtime.director.arena
        market_id = game_runtime.director.market_epoch
        market_changed = game_runtime.market_changed
    else:
        arena = state.arena
        market_id = state.market_id
        market_changed = state.market_changed
    hub = arena.hub
    snapshot_depth = hub.snapshot_depth if mode == "game" else 10
    await ws.accept()
    if symbol not in arena.specs:
        symbol = next(iter(arena.specs))

    sub = hub.subscribe(symbols={symbol}, max_queue_size=256)
    tasks: set[asyncio.Task] = set()
    try:
        async def send(frame: dict) -> None:
            await ws.send_json({**frame, "market_id": market_id})
            state.latency_tracker.record_ws_frame_sent(frame, time.perf_counter_ns())

        await send(hub.build_l2_snapshot(symbol, depth=snapshot_depth))

        async def reader() -> None:
            while True:
                msg = await ws.receive_json()
                requested = msg.get("symbol", next(iter(sub.symbols)))
                if requested not in arena.specs:
                    continue
                if msg.get("op") == "subscribe":
                    sub.symbols = {requested}
                    await send(hub.build_l2_snapshot(requested, depth=snapshot_depth))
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
