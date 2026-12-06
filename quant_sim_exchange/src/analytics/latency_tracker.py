"""High-Precision End-to-End API & WebSocket Latency Telemetry (`time.perf_counter_ns()`).

Tracks three strict latency distributions (in microseconds `µs`):
1. `engine_core_us`: Cython Pre-Risk + Freeze + LOB Match + Double-Entry Clearing execution time;
2. `gateway_to_hub_us`: HTTP Order Ingress -> Cython Core -> MarketDataHub Ring/Queue Fanout;
3. `e2e_ws_roundtrip_us`: Full end-to-end "Order Request Sent -> Risk & Match -> WS Push Frame
   Delivered to Client" latency (`time.perf_counter_ns()` delta).
"""

from __future__ import annotations

from collections import deque
from typing import Any
import numpy as np


def _percentiles_us(samples_ns: deque[int]) -> dict[str, float | int]:
    if not samples_ns:
        return {
            "count": 0,
            "min_us": 0.0,
            "p50_us": 0.0,
            "p95_us": 0.0,
            "p99_us": 0.0,
            "max_us": 0.0,
            "mean_us": 0.0,
        }
    arr = np.array(samples_ns, dtype=np.float64) / 1_000.0  # ns -> µs
    p50, p95, p99 = np.percentile(arr, [50, 95, 99])
    return {
        "count": int(arr.size),
        "min_us": round(float(np.min(arr)), 2),
        "p50_us": round(float(p50), 2),
        "p95_us": round(float(p95), 2),
        "p99_us": round(float(p99), 2),
        "max_us": round(float(np.max(arr)), 2),
        "mean_us": round(float(np.mean(arr)), 2),
    }


class EndToEndLatencyTracker:
    """Rolling nanosecond telemetry collector for Online API + WebSocket latency verification."""

    def __init__(self, window_size: int = 4096) -> None:
        self.engine_core_ns: deque[int] = deque(maxlen=window_size)
        self.gateway_to_hub_ns: deque[int] = deque(maxlen=window_size)
        self.e2e_ws_delivery_ns: deque[int] = deque(maxlen=window_size)
        # Tracks in-flight `order_id -> gateway_ingress_perf_ns` until WebSocket writer flushes frame!
        self._pending_order_ingress_ns: dict[int, int] = {}

    def record_order_ingress(self, order_id: int, t_in_ns: int, t_core_done_ns: int, t_hub_done_ns: int) -> None:
        self.engine_core_ns.append(max(0, t_core_done_ns - t_in_ns))
        self.gateway_to_hub_ns.append(max(0, t_hub_done_ns - t_in_ns))
        if len(self._pending_order_ingress_ns) > 2048:
            self._pending_order_ingress_ns.clear()
        self._pending_order_ingress_ns[order_id] = t_in_ns

    def record_ws_frame_sent(self, frame: dict[str, Any], t_sent_ns: int) -> None:
        oid = frame.get("order_id") or frame.get("taker_order_id")
        if oid is not None:
            t_in = self._pending_order_ingress_ns.pop(int(oid), None)
            if t_in is not None and t_sent_ns >= t_in:
                self.e2e_ws_delivery_ns.append(t_sent_ns - t_in)

    def record_client_measured_e2e_ns(self, duration_ns: int) -> None:
        if duration_ns > 0:
            self.e2e_ws_delivery_ns.append(int(duration_ns))

    def summary(self) -> dict[str, Any]:
        return {
            "engine_core": _percentiles_us(self.engine_core_ns),
            "gateway_to_hub": _percentiles_us(self.gateway_to_hub_ns),
            "e2e_ws_Loop": _percentiles_us(self.e2e_ws_delivery_ns),
        }
