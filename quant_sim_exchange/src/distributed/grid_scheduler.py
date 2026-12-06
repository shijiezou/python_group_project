"""Module 6: Parallel Hyperparameter Grid Search Scheduler with Arrow `mmap` & Checkpoint Resume.

Optimizations:
1. Zero-Copy Shared Market Data (`pa.memory_map`) with per-worker handle caching (< 300B payload).
2. Persistent SQLite WAL Connection + Batched Checkpoint Commits (eliminates per-task fsync bottleneck).
3. Micro-Batched Dynamic Work-Stealing Queue + Optional Warm Worker Pool reuse.
4. Automated Two-Stage Admission Gate (`0.7` Daily Screening -> `1.0` Pre-Live Stress Gate).
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import sqlite3
import time
from typing import Any

import psutil

from src.analytics.attribution import compute_attribution_from_equity
from src.backtest.engine import FullEventBacktestEngine, run_parametric_grid_backtest_njit
from src.backtest.sandbox import QueueModelConfig
from src.storage.parquet_store import close_all_arrow_mmaps, load_arrow_mmap_columns
from src.strategies.builtin_strategies import DualMATrendStrategy, PassiveSpreadMakerStrategy


def _canonical_task_key(strategy_family: str, data_fingerprint: str, params: dict[str, Any]) -> str:
    payload = json.dumps(
        {"family": strategy_family, "data": data_fingerprint, "params": params},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


class SQLiteCheckpointStore:
    """High-throughput ACID checkpoint store using a persistent SQLite WAL connection."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(str(self.db_path), timeout=30.0)
        self._con.execute("PRAGMA journal_mode=WAL;")
        self._con.execute("PRAGMA synchronous=NORMAL;")
        self._con.execute(
            """
            CREATE TABLE IF NOT EXISTS grid_tasks (
                task_key TEXT PRIMARY KEY,
                strategy_family TEXT NOT NULL,
                params_json TEXT NOT NULL,
                status TEXT NOT NULL,
                updated_at REAL NOT NULL,
                result_json TEXT
            )
            """
        )
        self._con.commit()

    def close(self) -> None:
        try:
            self._con.close()
        except Exception:
            pass

    def register_tasks_and_recover(
        self,
        strategy_family: str,
        data_fingerprint: str,
        param_grid: list[dict[str, Any]],
    ) -> tuple[list[tuple[str, dict[str, Any]]], dict[str, dict[str, Any]]]:
        now = time.time()
        all_keys: list[tuple[str, dict[str, Any]]] = [
            (_canonical_task_key(strategy_family, data_fingerprint, p), p) for p in param_grid
        ]

        self._con.execute(
            "UPDATE grid_tasks SET status = 'PENDING', updated_at = ? WHERE status = 'RUNNING'",
            (now,),
        )
        self._con.executemany(
            """
            INSERT OR IGNORE INTO grid_tasks (task_key, strategy_family, params_json, status, updated_at, result_json)
            VALUES (?, ?, ?, 'PENDING', ?, NULL)
            """,
            [(k, strategy_family, json.dumps(p, sort_keys=True), now) for k, p in all_keys],
        )
        self._con.commit()

        key_set = {k for k, _ in all_keys}
        rows = self._con.execute(
            "SELECT task_key, status, result_json FROM grid_tasks WHERE strategy_family = ?",
            (strategy_family,),
        ).fetchall()

        completed: dict[str, dict[str, Any]] = {}
        done_keys: set[str] = set()
        for k, st, res_json in rows:
            if k in key_set and st == "COMPLETED" and res_json:
                completed[k] = json.loads(res_json)
                done_keys.add(k)

        pending = [(k, p) for k, p in all_keys if k not in done_keys]
        return pending, completed

    def mark_running(self, task_keys: list[str]) -> None:
        now = time.time()
        self._con.executemany(
            "UPDATE grid_tasks SET status = 'RUNNING', updated_at = ? WHERE task_key = ?",
            [(now, k) for k in task_keys],
        )
        self._con.commit()

    def mark_completed_batch(self, pairs: list[tuple[str, dict[str, Any]]]) -> None:
        now = time.time()
        self._con.executemany(
            "UPDATE grid_tasks SET status = 'COMPLETED', updated_at = ?, result_json = ? WHERE task_key = ?",
            [(now, json.dumps(res), tk) for tk, res in pairs],
        )
        self._con.commit()


def _worker_init_pin_pcore(arrow_path_str: str) -> None:
    """Warm up OS memory-map & Numba JIT cache once per worker process."""
    cols = load_arrow_mmap_columns(arrow_path_str)
    n_warm = min(128, int(cols["ts_ns"].shape[0]))
    if n_warm >= 16:
        run_parametric_grid_backtest_njit(
            cols["ts_ns"][:n_warm],
            cols["bid_px_1"][:n_warm],
            cols["bid_qty_1"][:n_warm],
            cols["ask_px_1"][:n_warm],
            cols["ask_qty_1"][:n_warm],
            cols["last_px_tick"][:n_warm],
            cols["interval_volume"][:n_warm],
            4,
            12,
            5,
            100,
            0,
            700_000,
            1_000_000_000_000,
            10,
        )


def execute_single_grid_task(
    task_key: str,
    arrow_path_str: str,
    symbol: str,
    strategy_family: str,
    params: dict[str, Any],
    pessimism_ppm: int = 700_000,
    initial_cash_micro: int = 1_000_000 * 1_000_000,
    include_curves: bool = False,
) -> tuple[str, dict[str, Any]]:
    cols = load_arrow_mmap_columns(arrow_path_str)
    n_rows = int(cols["ts_ns"].shape[0])
    stride = max(1, n_rows // 240)

    if strategy_family in ("njit_dual_ma_taker", "njit_dual_ma_maker"):
        passive_flag = 1 if strategy_family == "njit_dual_ma_maker" else 0
        eq_arr, pnls_arr, n_tr, turn_m, fee_m, slip_m, drift = run_parametric_grid_backtest_njit(
            cols["ts_ns"],
            cols["bid_px_1"],
            cols["bid_qty_1"],
            cols["ask_px_1"],
            cols["ask_qty_1"],
            cols["last_px_tick"],
            cols["interval_volume"],
            int(params["fast_win"]),
            int(params["slow_win"]),
            int(params["threshold_ticks"]),
            int(params["order_qty"]),
            passive_flag,
            int(pessimism_ppm),
            int(initial_cash_micro),
            stride,
        )
        assert drift == 0, f"NJIT ledger conservation drift={drift}"
        attr = compute_attribution_from_equity(
            strategy_name=f"{strategy_family}({params['fast_win']},{params['slow_win']})",
            params=params,
            equity_micro_arr=eq_arr,
            trade_pnls_micro=pnls_arr,
            total_trades=int(n_tr),
            turnover_micro=int(turn_m),
            commission_micro=int(fee_m),
            slippage_micro=int(slip_m),
        )
        out = attr.to_dict(include_curves=include_curves)
        out["task_key"] = task_key
        out["cash_drift_micro"] = int(drift)
        return task_key, out

    q_cfg = QueueModelConfig(tail_cancel_pessimism_ppm=pessimism_ppm)
    bt = FullEventBacktestEngine(initial_cash_micro=initial_cash_micro, queue_config=q_cfg)
    if strategy_family == "py_passive_maker":
        strat = PassiveSpreadMakerStrategy(
            symbol=symbol,
            quote_qty=int(params.get("order_qty", 100)),
            requote_interval_ticks=int(params.get("requote_ticks", 8)),
        )
    else:
        strat = DualMATrendStrategy(
            symbol=symbol,
            fast_window=int(params["fast_win"]),
            slow_window=int(params["slow_win"]),
            order_qty=int(params["order_qty"]),
            threshold_ticks=int(params["threshold_ticks"]),
        )
    attr, ledger_meta = bt.run_columnar(symbol, cols, strat, sample_stride=stride)
    out = attr.to_dict(include_curves=include_curves)
    out["params"] = params
    out["task_key"] = task_key
    out["cash_drift_micro"] = ledger_meta["cash_net_drift_micro"]
    return task_key, out


def execute_grid_microbatch(
    batch_items: list[tuple[str, dict[str, Any]]],
    arrow_path_str: str,
    symbol: str,
    strategy_family: str,
    pessimism_ppm: int = 700_000,
) -> list[tuple[str, dict[str, Any]]]:
    """Execute a small micro-batch of tasks per IPC roundtrip to amortize Windows pipe overhead."""
    return [
        execute_single_grid_task(tk, arrow_path_str, symbol, strategy_family, prm, pessimism_ppm)
        for tk, prm in batch_items
    ]


@dataclass(slots=True)
class GridSearchSummary:
    total_tasks: int
    resumed_from_checkpoint: int
    newly_executed: int
    workers_used: int
    backend: str
    elapsed_sec: float
    leaderboard: list[dict[str, Any]]
    heatmap_2d: dict[str, Any]


def build_parameter_heatmap_2d(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate completed grid results into a 2D `(fast_win × slow_win)` Parameter Heatmap
    and compute Parameter Plateau Stability metrics to diagnose overfitting risk."""
    if not results:
        return {"fast_axis": [], "slow_axis": [], "sharpe_matrix": [], "return_matrix": [], "plateau_score_pct": 0.0}

    fast_vals = sorted({int(r["params"]["fast_win"]) for r in results if "fast_win" in r.get("params", {})})
    slow_vals = sorted({int(r["params"]["slow_win"]) for r in results if "slow_win" in r.get("params", {})})
    if not fast_vals or not slow_vals:
        return {"fast_axis": [], "slow_axis": [], "sharpe_matrix": [], "return_matrix": [], "plateau_score_pct": 0.0}

    buckets_sh: dict[tuple[int, int], list[float]] = {}
    buckets_ret: dict[tuple[int, int], list[float]] = {}
    for r in results:
        p = r.get("params", {})
        if "fast_win" in p and "slow_win" in p:
            key = (int(p["fast_win"]), int(p["slow_win"]))
            buckets_sh.setdefault(key, []).append(float(r.get("sharpe_ratio", 0.0)))
            buckets_ret.setdefault(key, []).append(float(r.get("total_return_pct", 0.0)))

    sharpe_mat: list[list[float | None]] = []
    return_mat: list[list[float | None]] = []
    valid_cells: list[float] = []

    for fv in fast_vals:
        row_sh: list[float | None] = []
        row_rt: list[float | None] = []
        for sv in slow_vals:
            if (fv, sv) in buckets_sh:
                # Mean Sharpe across secondary params (threshold/qty) reveals true structural plateau
                mean_s = round(sum(buckets_sh[(fv, sv)]) / len(buckets_sh[(fv, sv)]), 3)
                mean_r = round(sum(buckets_ret[(fv, sv)]) / len(buckets_ret[(fv, sv)]), 4)
                row_sh.append(mean_s)
                row_rt.append(mean_r)
                valid_cells.append(mean_s)
            else:
                row_sh.append(None)
                row_rt.append(None)
        sharpe_mat.append(row_sh)
        return_mat.append(row_rt)

    if valid_cells:
        max_sh = max(valid_cells)
        threshold = max_sh * 0.60 if max_sh > 0 else max_sh - abs(max_sh) * 0.25
        near_peak = sum(1 for v in valid_cells if v >= threshold and v > 0)
        plateau_pct = round(100.0 * near_peak / len(valid_cells), 1)
    else:
        plateau_pct = 0.0

    return {
        "fast_axis": fast_vals,
        "slow_axis": slow_vals,
        "sharpe_matrix": sharpe_mat,
        "return_matrix": return_mat,
        "plateau_score_pct": plateau_pct,
        "diagnosis": (
            "宽阔参数高原（低过拟合风险）"
            if plateau_pct >= 35.0
            else ("中等局部稳健区" if plateau_pct >= 15.0 else "孤立尖峰或弱信号区（警惕过拟合）")
        ),
    }


def expand_param_grid(grid_spec: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(grid_spec.keys())
    combos: list[dict[str, Any]] = []
    for vals in itertools.product(*(grid_spec[k] for k in keys)):
        d = dict(zip(keys, vals))
        if "fast_win" in d and "slow_win" in d and int(d["fast_win"]) >= int(d["slow_win"]):
            continue
        combos.append(d)
    return combos


class GridSearchScheduler:
    """Parallel parameter sweep engine with dynamic load balancing, checkpointing & 1.0 stress gate."""

    def __init__(
        self,
        checkpoint_db_path: str | Path,
        max_workers: int = 8,
        backend: str = "process_mmap",
        external_pool: ProcessPoolExecutor | None = None,
    ) -> None:
        self.db_path = Path(checkpoint_db_path)
        phys = psutil.cpu_count(logical=False) or 4
        self.max_workers = max(1, min(max_workers, phys))
        self.backend = backend
        self.external_pool = external_pool

    def run_grid_search(
        self,
        arrow_path: str | Path,
        symbol: str,
        strategy_family: str,
        param_grid: list[dict[str, Any]],
        top_k_stress_gate: int = 5,
        stop_after_n_new_tasks: int | None = None,
        microbatch_size: int = 1,
    ) -> GridSearchSummary:
        arrow_str = str(Path(arrow_path).resolve())
        stat = Path(arrow_str).stat()
        data_fp = f"{Path(arrow_str).name}:{stat.st_size}"

        store = SQLiteCheckpointStore(self.db_path)
        try:
            pending, completed = store.register_tasks_and_recover(
                strategy_family, data_fp, param_grid
            )
            resumed_cnt = len(completed)
            newly_done = 0
            t0 = time.perf_counter()

            tasks_to_run = (
                pending[:stop_after_n_new_tasks]
                if stop_after_n_new_tasks is not None
                else pending
            )

            if tasks_to_run:
                if self.backend == "serial" or (self.max_workers == 1 and self.backend != "ray"):
                    _worker_init_pin_pcore(arrow_str)
                    batch_buf: list[tuple[str, dict[str, Any]]] = []
                    for t_key, p in tasks_to_run:
                        _, res = execute_single_grid_task(
                            t_key, arrow_str, symbol, strategy_family, p, 700_000
                        )
                        completed[t_key] = res
                        batch_buf.append((t_key, res))
                        newly_done += 1
                        if len(batch_buf) >= 16:
                            store.mark_completed_batch(batch_buf)
                            batch_buf.clear()
                    if batch_buf:
                        store.mark_completed_batch(batch_buf)
                elif self.backend == "ray":
                    import ray  # type: ignore

                    if not ray.is_initialized():
                        ray.init(
                            num_cpus=max(8, self.max_workers),
                            object_store_memory=256 * 1024 * 1024,
                            ignore_reinit_error=True,
                            include_dashboard=False,
                            log_to_driver=False,
                        )

                    @ray.remote(num_cpus=1)
                    class _RayGridActor:
                        def __init__(self, ap: str) -> None:
                            _worker_init_pin_pcore(ap)
                            self._ap = ap

                        def run_chunk(
                            self,
                            ch: list[tuple[str, dict[str, Any]]],
                            sym: str,
                            fam: str,
                        ) -> list[tuple[str, dict[str, Any]]]:
                            return execute_grid_microbatch(ch, self._ap, sym, fam, 700_000)

                    actors = [_RayGridActor.remote(arrow_str) for _ in range(self.max_workers)]
                    try:
                        # Wait for actors to finish JIT + mmap warmup before timing steady-state compute
                        ray.get([a.run_chunk.remote([], symbol, strategy_family) for a in actors])
                        t0 = time.perf_counter()

                        mb = max(1, microbatch_size)
                        chunks = [
                            tasks_to_run[i : i + mb] for i in range(0, len(tasks_to_run), mb)
                        ]
                        it = iter(chunks)
                        inflight: dict[Any, Any] = {}
                        for actor in actors:
                            ch = next(it, None)
                            if ch is None:
                                break
                            store.mark_running([x[0] for x in ch])
                            ref = actor.run_chunk.remote(ch, symbol, strategy_family)
                            inflight[ref] = actor

                        while inflight:
                            done_refs, _ = ray.wait(list(inflight.keys()), num_returns=1)
                            finished_pairs: list[tuple[str, dict[str, Any]]] = []
                            for ref in done_refs:
                                actor = inflight.pop(ref)
                                pairs = ray.get(ref)
                                for tk, res in pairs:
                                    completed[tk] = res
                                    finished_pairs.append((tk, res))
                                    newly_done += 1
                                nxt = next(it, None)
                                if nxt is not None:
                                    store.mark_running([x[0] for x in nxt])
                                    nref = actor.run_chunk.remote(nxt, symbol, strategy_family)
                                    inflight[nref] = actor
                            if finished_pairs:
                                store.mark_completed_batch(finished_pairs)
                    finally:
                        for actor in actors:
                            try:
                                ray.kill(actor)
                            except Exception:
                                pass
                else:
                    mb = max(1, microbatch_size)
                    chunks = [
                        tasks_to_run[i : i + mb] for i in range(0, len(tasks_to_run), mb)
                    ]

                    def _drive_pool(pool: ProcessPoolExecutor) -> int:
                        done_count = 0
                        active: dict[Future[list[tuple[str, dict[str, Any]]]], list[str]] = {}
                        it = iter(chunks)
                        window = self.max_workers * 2

                        for _ in range(min(len(chunks), window)):
                            ch = next(it)
                            tks = [x[0] for x in ch]
                            store.mark_running(tks)
                            fut = pool.submit(
                                execute_grid_microbatch,
                                ch,
                                arrow_str,
                                symbol,
                                strategy_family,
                                700_000,
                            )
                            active[fut] = tks

                        while active:
                            done_futs, _ = wait(active.keys(), return_when=FIRST_COMPLETED)
                            finished_pairs: list[tuple[str, dict[str, Any]]] = []
                            for fut in done_futs:
                                active.pop(fut)
                                pairs = fut.result()
                                for tk, res in pairs:
                                    completed[tk] = res
                                    finished_pairs.append((tk, res))
                                    done_count += 1
                                nxt = next(it, None)
                                if nxt is not None:
                                    ntks = [x[0] for x in nxt]
                                    store.mark_running(ntks)
                                    nfut = pool.submit(
                                        execute_grid_microbatch,
                                        nxt,
                                        arrow_str,
                                        symbol,
                                        strategy_family,
                                        700_000,
                                    )
                                    active[nfut] = ntks
                            if finished_pairs:
                                store.mark_completed_batch(finished_pairs)
                        return done_count

                    if self.external_pool is not None:
                        newly_done = _drive_pool(self.external_pool)
                    else:
                        with ProcessPoolExecutor(
                            max_workers=self.max_workers,
                            initializer=_worker_init_pin_pcore,
                            initargs=(arrow_str,),
                        ) as pool:
                            newly_done = _drive_pool(pool)

            elapsed = time.perf_counter() - t0

            ranked = sorted(
                completed.values(),
                key=lambda x: (x.get("sharpe_ratio", -999.0), x.get("total_return_pct", -999.0)),
                reverse=True,
            )

            if stop_after_n_new_tasks is None and ranked and top_k_stress_gate > 0:
                for item in ranked[:top_k_stress_gate]:
                    _, stress_res = execute_single_grid_task(
                        item["task_key"],
                        arrow_str,
                        symbol,
                        strategy_family,
                        item["params"],
                        pessimism_ppm=1_000_000,
                        include_curves=True,
                    )
                    _, curve_07 = execute_single_grid_task(
                        item["task_key"],
                        arrow_str,
                        symbol,
                        strategy_family,
                        item["params"],
                        pessimism_ppm=700_000,
                        include_curves=True,
                    )
                    item["equity_curve"] = curve_07["equity_curve"]
                    item["drawdown_curve_pct"] = curve_07["drawdown_curve_pct"]
                    item["stress_1_0_return_pct"] = stress_res["total_return_pct"]
                    item["stress_1_0_sharpe"] = stress_res["sharpe_ratio"]
                    item["stress_1_0_max_dd_pct"] = stress_res["max_drawdown_pct"]
                    item["stress_gate_passed"] = bool(
                        stress_res["cash_drift_micro"] == 0
                        and stress_res["total_return_pct"] > 0.0
                        and stress_res["sharpe_ratio"] > 0.5
                        and stress_res["max_drawdown_pct"] < 15.0
                    )

            return GridSearchSummary(
                total_tasks=len(param_grid),
                resumed_from_checkpoint=resumed_cnt,
                newly_executed=newly_done,
                workers_used=1 if self.backend == "serial" else self.max_workers,
                backend=self.backend,
                elapsed_sec=elapsed,
                leaderboard=ranked,
                heatmap_2d=build_parameter_heatmap_2d(ranked),
            )
        finally:
            store.close()
