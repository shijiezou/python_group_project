"""Formal Acceptance Benchmark Suite:
1. Online API + WebSocket End-to-End Latency (`P50 / P95 / P99 µs` via `time.perf_counter_ns()`)
2. Distributed `1 / 2 / 4 / 8`-Core Scaling Curve (`Ray` Cluster vs `ProcessPool + Arrow mmap` on 600M Ticks)
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.distributed.grid_scheduler import (
    GridSearchScheduler,
    _worker_init_pin_pcore,
    expand_param_grid,
)
from src.sdk import AsyncSimExchangeClient
from src.storage.parquet_store import ParquetTickStore, close_all_arrow_mmaps
from src.terminal.app import app, state


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def run_online_e2e_ws_benchmark(n_warmup: int = 25, n_measured: int = 200) -> dict[str, Any]:
    """Spawn `uvicorn` in an isolated OS process so Client and Exchange Gateway have independent GILs & TCP/WS sockets."""
    port = _find_free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.terminal.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
            "--no-access-log",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    base_url = f"http://127.0.0.1:{port}"
    ws_url = f"ws://127.0.0.1:{port}/ws/market?symbol=000001.SZ"
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=15.0) as http:
            for _ in range(80):
                try:
                    r = await http.get("/api/snapshot/000001.SZ")
                    if r.status_code == 200:
                        break
                except Exception:
                    await asyncio.sleep(0.05)

            # Pause background bot noise during pure E2E order-to-WS latency characterization
            st = (await http.get("/api/bots/settings")).json()
            if st.get("sim_running"):
                await http.post("/api/sim/toggle")

            import numpy as np
            import websockets

            snap = (await http.get("/api/snapshot/000001.SZ")).json()
            passive_px = round(max(snap["lower_limit"] + 0.02, snap["bids"][0]["price"] - 0.04), 2)

            async def _run_pass(count: int) -> list[float]:
                lats_us: list[float] = []
                oids: list[int] = []
                async with websockets.connect(ws_url, ping_interval=None) as ws:
                    _ = json.loads(await ws.recv())  # Initial L2_SNAPSHOT
                    for _ in range(count):
                        t0 = time.perf_counter_ns()
                        resp = await http.post(
                            "/api/order",
                            json={
                                "account_id": 1,
                                "symbol": "000001.SZ",
                                "side": "BUY",
                                "order_type": "POST_ONLY",
                                "tif": "GTC",
                                "price": passive_px,
                                "qty": 100,
                            },
                        )
                        oid = int(resp.json()["order_id"])
                        oids.append(oid)
                        while True:
                            frm = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                            if frm.get("order_id") == oid:
                                t1 = time.perf_counter_ns()
                                lats_us.append((t1 - t0) / 1000.0)
                                break
                for oid in oids:
                    await http.post("/api/cancel", json={"order_id": oid})
                return lats_us

            # Warmup TCP keep-alive + WS framing
            await _run_pass(n_warmup)

            # Measured pass (200 live HTTP -> Cython Risk/Match -> Hub -> WebSocket push frames)
            samples_us = await _run_pass(n_measured)
            server_stats = (await http.get("/api/latency/stats")).json()

            arr = np.array(samples_us, dtype=np.float64)
            p50, p95, p99 = np.percentile(arr, [50, 95, 99])
            client_summary = {
                "samples": int(arr.size),
                "min_us": round(float(np.min(arr)), 2),
                "p50_us": round(float(p50), 2),
                "p95_us": round(float(p95), 2),
                "p99_us": round(float(p99), 2),
                "max_us": round(float(np.max(arr)), 2),
                "mean_us": round(float(np.mean(arr)), 2),
            }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except Exception:
            proc.kill()

    return {
        "measured_orders": n_measured,
        "client_full_roundtrip_us": client_summary,
        "server_internal_us": server_stats,
    }


def run_multicore_scaling_benchmark(
    n_rows: int = 2_500_000,
    cores_list: tuple[int, ...] = (1, 2, 4, 8),
) -> dict[str, Any]:
    work_dir = Path(tempfile.mkdtemp(prefix="simex_scale_bench_"))
    pq_dir = work_dir / "pq"
    arrow_path = work_dir / "bench_000001_SZ.arrow"

    print(f"[ScaleBench] Generating {n_rows:,} L2 ticks & materializing Arrow mmap slice...")
    store = ParquetTickStore(pq_dir)
    store.generate_and_store_synthetic(
        trade_date="2026-12-06",
        symbol="000001.SZ",
        n_rows=n_rows,
        init_mid_tick=115_000,
        tick_step=100,
        seed=20261206,
    )
    store.materialize_arrow_mmap_slice(arrow_path, symbol="000001.SZ")

    # 10 fast * 12 slow * 2 thresholds = 240 valid combos * 2.5M ticks = 600,000,000 tick evaluations!
    grid = expand_param_grid(
        {
            "fast_win": [4, 6, 8, 10, 12, 15, 18, 22, 26, 30],
            "slow_win": [36, 44, 52, 60, 70, 80, 92, 104, 118, 132, 148, 165],
            "threshold_ticks": [100, 200],
            "order_qty": [200],
        }
    )
    total_combos = len(grid)
    total_ticks_eval = total_combos * n_rows
    print(f"[ScaleBench] Grid={total_combos} tasks × {n_rows:,} ticks = {total_ticks_eval / 1e6:.1f}M ticks/run")

    results: dict[str, list[dict[str, Any]]] = {"ray": [], "process_mmap": []}

    try:
        # 1) Ray Distributed Actor Scaling (1 / 2 / 4 / 8 cores)
        t1_ray = 0.0
        for w in cores_list:
            db_p = work_dir / f"ray_w{w}.sqlite3"
            sched = GridSearchScheduler(db_p, max_workers=w, backend="ray")
            summary = sched.run_grid_search(
                arrow_path=arrow_path,
                symbol="000001.SZ",
                strategy_family="njit_dual_ma_maker",
                param_grid=grid,
                top_k_stress_gate=0,
                microbatch_size=4,
            )
            if w == 1:
                t1_ray = summary.elapsed_sec
            speedup = t1_ray / max(1e-6, summary.elapsed_sec)
            eff_pct = (speedup / w) * 100.0
            m_ticks_s = (total_ticks_eval / 1e6) / max(1e-6, summary.elapsed_sec)
            row = {
                "cores": w,
                "elapsed_sec": round(summary.elapsed_sec, 3),
                "speedup": round(speedup, 2),
                "efficiency_pct": round(eff_pct, 1),
                "million_ticks_per_sec": round(m_ticks_s, 1),
            }
            results["ray"].append(row)
            print(f"  [Ray {w}核] elapsed={row['elapsed_sec']}s | speedup={row['speedup']}x | eff={row['efficiency_pct']}% | {row['million_ticks_per_sec']}M ticks/s")

        # Shut down Ray before measuring ProcessPool so worker RAM is completely clean
        import ray  # type: ignore

        if ray.is_initialized():
            ray.shutdown()

        # 2) Warm ProcessPool + Arrow mmap Scaling (1 / 2 / 4 / 8 cores)
        t1_proc = 0.0
        arrow_str = str(arrow_path.resolve())
        for w in cores_list:
            db_p = work_dir / f"proc_w{w}.sqlite3"
            if w == 1:
                # Warm in-process Numba + mmap before timing 1-core baseline
                _worker_init_pin_pcore(arrow_str)
                warm_db = work_dir / "proc_warm.sqlite3"
                GridSearchScheduler(warm_db, max_workers=1, backend="serial").run_grid_search(
                    arrow_path, "000001.SZ", "njit_dual_ma_maker", grid[:2], top_k_stress_gate=0
                )
                sched = GridSearchScheduler(db_p, max_workers=1, backend="serial")
                summary = sched.run_grid_search(
                    arrow_path, "000001.SZ", "njit_dual_ma_maker", grid, top_k_stress_gate=0, microbatch_size=4
                )
                t1_proc = summary.elapsed_sec
            else:
                with ProcessPoolExecutor(
                    max_workers=w, initializer=_worker_init_pin_pcore, initargs=(arrow_str,)
                ) as pool:
                    # Ensure all W workers warm up JIT + mmap before steady-state clock starts
                    warm_db = work_dir / f"proc_warm_{w}.sqlite3"
                    GridSearchScheduler(
                        warm_db, max_workers=w, backend="process_mmap", external_pool=pool
                    ).run_grid_search(
                        arrow_path, "000001.SZ", "njit_dual_ma_maker", grid[: w * 2], top_k_stress_gate=0, microbatch_size=1
                    )
                    sched = GridSearchScheduler(
                        db_p, max_workers=w, backend="process_mmap", external_pool=pool
                    )
                    summary = sched.run_grid_search(
                        arrow_path, "000001.SZ", "njit_dual_ma_maker", grid, top_k_stress_gate=0, microbatch_size=4
                    )

            speedup = t1_proc / max(1e-6, summary.elapsed_sec)
            eff_pct = (speedup / w) * 100.0
            m_ticks_s = (total_ticks_eval / 1e6) / max(1e-6, summary.elapsed_sec)
            row = {
                "cores": w,
                "elapsed_sec": round(summary.elapsed_sec, 3),
                "speedup": round(speedup, 2),
                "efficiency_pct": round(eff_pct, 1),
                "million_ticks_per_sec": round(m_ticks_s, 1),
            }
            results["process_mmap"].append(row)
            print(f"  [Arrow-mmap {w}核] elapsed={row['elapsed_sec']}s | speedup={row['speedup']}x | eff={row['efficiency_pct']}% | {row['million_ticks_per_sec']}M ticks/s")
    finally:
        close_all_arrow_mmaps()

    return {
        "dataset_ticks": n_rows,
        "grid_tasks": total_combos,
        "total_tick_evaluations": total_ticks_eval,
        "scaling": results,
    }


def main() -> None:
    print("=== [Part 1/2] Running Live API + WebSocket End-to-End Latency Benchmark ===")
    lat_res = asyncio.run(run_online_e2e_ws_benchmark(n_warmup=25, n_measured=200))
    print(json.dumps(lat_res, indent=2, ensure_ascii=False))

    print("\n=== [Part 2/2] Running Ray & Arrow-mmap 1/2/4/8-Core Scaling Benchmark ===")
    scale_res = run_multicore_scaling_benchmark(n_rows=2_500_000, cores_list=(1, 2, 4, 8))

    out_dir = PROJECT_ROOT / "data" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "latest_e2e_and_ray_benchmark.json"
    combined = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "online_e2e_latency": lat_res,
        "distributed_scaling": scale_res,
    }
    out_file.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Done] Benchmark report written to {out_file}")


if __name__ == "__main__":
    main()
