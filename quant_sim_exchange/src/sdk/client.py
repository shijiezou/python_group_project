"""Lightweight Standalone Python Strategy Client SDK for Simulated Stock Exchange.

Enables researchers and strategy developers to connect from local Python scripts,
CLI runners, or Jupyter Notebooks without being restricted to the browser UI:
- `SimExchangeClient`: Synchronous REST client + `IsomorphicStrategy` polling runner.
- `AsyncSimExchangeClient`: Low-latency `asyncio` REST + WebSocket market-stream client
  with automatic `frame_seq` gap recovery (`resync`) and nanosecond E2E latency measurement.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable
import json
import time
from typing import Any

import httpx
import numpy as np

from src.core.fixed_point import PRICE_SCALE, cash_from_str
from src.core.models import OrderType, Side, STPMode, TimeInForce
from src.strategies.builtin_strategies import IsomorphicStrategy, TickView


class ExternalSDKStrategyContext:
    """Bridges an unmodified `IsomorphicStrategy` to the remote Exchange REST/WS Gateway."""

    def __init__(self, client: SimExchangeClient, account_id: int = 1) -> None:
        self.client = client
        self._account_id = account_id
        self._now_ns: int = time.time_ns()
        self._px_hist: dict[str, deque[int]] = {}
        self._cached_cash_micro: int = cash_from_str("10000000")
        self._cached_pos: dict[str, int] = {}

    @property
    def account_id(self) -> int:
        return self._account_id

    def sync_account(self) -> dict[str, Any]:
        acc = self.client.get_account(self._account_id)
        self._cached_cash_micro = int(acc["cash_available_micro"])
        for p in acc["positions"]:
            self._cached_pos[p["symbol"]] = int(p["available_qty"])
        return acc

    def ingest_snapshot(self, snap: dict[str, Any], ts_ns: int | None = None) -> TickView | None:
        self._now_ns = ts_ns or time.time_ns()
        sym = snap["symbol"]
        bids = snap.get("bids", [])
        asks = snap.get("asks", [])
        if not bids or not asks:
            return None
        lpx = int(snap["last_price_tick"])
        hist = self._px_hist.setdefault(sym, deque(maxlen=512))
        hist.append(lpx)
        return TickView(
            ts_ns=self._now_ns,
            symbol=sym,
            bid_px_tick=int(bids[0]["price_tick"]),
            bid_qty=int(bids[0]["qty"]),
            ask_px_tick=int(asks[0]["price_tick"]),
            ask_qty=int(asks[0]["qty"]),
            last_px_tick=lpx,
            interval_volume=int(snap.get("cum_volume", 0)),
        )

    def submit_order(
        self,
        symbol: str,
        side: Side,
        order_type: OrderType,
        price_tick: int,
        qty: int,
        tif: TimeInForce = TimeInForce.GTC,
        stp_mode: STPMode = STPMode.CANCEL_OLDEST,
    ) -> int:
        otype_str = {
            OrderType.LIMIT: "LIMIT",
            OrderType.MARKET_5LVL_IOC: "MARKET_5LVL_IOC",
            OrderType.POST_ONLY: "POST_ONLY",
        }[order_type]
        tif_str = {
            TimeInForce.GTC: "GTC",
            TimeInForce.IOC: "IOC",
            TimeInForce.FOK: "FOK",
        }[tif]
        stp_str = {
            STPMode.NONE: "NONE",
            STPMode.CANCEL_OLDEST: "CANCEL_OLDEST",
            STPMode.CANCEL_NEWEST: "CANCEL_NEWEST",
            STPMode.CANCEL_BOTH: "CANCEL_BOTH",
        }[stp_mode]
        res = self.client.place_order(
            symbol=symbol,
            side="BUY" if side == Side.BUY else "SELL",
            qty=int(qty),
            price=round(price_tick / PRICE_SCALE, 4),
            order_type=otype_str,
            tif=tif_str,
            stp_mode=stp_str,
            account_id=self._account_id,
        )
        self.sync_account()
        return int(res["order_id"]) if res.get("accepted") else -1

    def cancel_order(self, symbol: str, order_id: int) -> bool:
        _ = symbol
        ok = bool(self.client.cancel_order(order_id).get("canceled"))
        self.sync_account()
        return ok

    def cash_available_micro(self) -> int:
        return self._cached_cash_micro

    def position_available(self, symbol: str) -> int:
        return self._cached_pos.get(symbol, 0)

    def now_ns(self) -> int:
        return self._now_ns

    def history_last_prices(self, symbol: str, lookback: int, adjusted: bool = True) -> np.ndarray:
        _ = adjusted
        h = self._px_hist.get(symbol)
        if not h:
            return np.empty(0, dtype=np.int64)
        return np.array(list(h)[-lookback:], dtype=np.int64)


class SimExchangeClient:
    """Synchronous Python Client SDK for interactive research, scripts, and Jupyter Notebooks."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8765",
        timeout: float = 15.0,
        http_client: Any | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._owns_client = http_client is None
        self._http = http_client if http_client is not None else httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> SimExchangeClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _check(self, resp: Any) -> dict[str, Any]:
        if resp.status_code >= 400:
            raise RuntimeError(f"Exchange API error ({resp.status_code}): {resp.text}")
        return resp.json()

    def get_symbols(self) -> dict[str, Any]:
        return self._check(self._http.get("/api/symbols"))

    def login(self, username: str, password: str) -> dict[str, Any]:
        return self._check(self._http.post("/api/auth/login", json={"username": username, "password": password}))

    def logout(self) -> None:
        self._http.post("/api/auth/logout").raise_for_status()

    def get_snapshot(self, symbol: str = "000001.SZ") -> dict[str, Any]:
        return self._check(self._http.get(f"/api/snapshot/{symbol}"))

    def get_klines(self, symbol: str = "000001.SZ", interval: str = "1s", limit: int = 120) -> dict[str, Any]:
        return self._check(self._http.get(f"/api/klines/{symbol}", params={"interval": interval, "limit": limit}))

    def get_account(self, account_id: int = 1) -> dict[str, Any]:
        return self._check(self._http.get(f"/api/account/{account_id}"))

    def place_order(
        self,
        symbol: str,
        side: str,
        qty: int,
        price: float = 0.0,
        order_type: str = "LIMIT",
        tif: str = "GTC",
        stp_mode: str = "CANCEL_OLDEST",
        account_id: int = 1,
        market_id: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "account_id": account_id,
            "symbol": symbol,
            "side": side.upper(),
            "order_type": order_type.upper(),
            "tif": tif.upper(),
            "price": float(price),
            "qty": int(qty),
            "stp_mode": stp_mode.upper(),
        }
        if market_id is not None:
            payload["market_id"] = market_id
        return self._check(self._http.post("/api/order", json=payload))

    def cancel_order(self, order_id: int, market_id: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"order_id": int(order_id)}
        if market_id is not None:
            payload["market_id"] = market_id
        return self._check(self._http.post("/api/cancel", json=payload))

    def cancel_all_orders(self, account_id: int = 1, symbol: str | None = None) -> int:
        acc = self.get_account(account_id)
        canceled = 0
        for o in acc.get("open_orders", []):
            if symbol is None or o.get("symbol") == symbol:
                if self.cancel_order(int(o["order_id"])).get("canceled"):
                    canceled += 1
        return canceled

    def trigger_shock(self, symbol: str = "000001.SZ", side: str = "BUY") -> dict[str, Any]:
        return self._check(self._http.post("/api/shock", json={"symbol": symbol, "side": side.upper()}))

    def set_sim_speed(self, speed_multiplier: float = 1.0, poisson_mode: bool = True) -> dict[str, Any]:
        return self._check(
            self._http.post(
                "/api/sim/speed",
                json={"speed_multiplier": speed_multiplier, "poisson_mode": poisson_mode},
            )
        )

    def save_snapshot(self, label: str = "SDK快照") -> dict[str, Any]:
        return self._check(self._http.post("/api/snapshots/save", json={"label": label}))

    def load_snapshot(self, snapshot_id: str) -> dict[str, Any]:
        return self._check(self._http.post("/api/snapshots/load", json={"snapshot_id": snapshot_id}))

    def list_snapshots(self) -> dict[str, Any]:
        return self._check(self._http.get("/api/snapshots"))

    def get_audit_dashboard(self) -> dict[str, Any]:
        return self._check(self._http.get("/api/audit/dashboard"))

    def get_latency_stats(self) -> dict[str, Any]:
        return self._check(self._http.get("/api/latency/stats"))

    def run_strategy_polling(
        self,
        strategy: IsomorphicStrategy,
        symbol: str = "000001.SZ",
        account_id: int = 1,
        steps: int = 20,
        interval_sec: float = 0.05,
    ) -> dict[str, Any]:
        ctx = ExternalSDKStrategyContext(self, account_id=account_id)
        ctx.sync_account()
        strategy.on_init(ctx)
        ticks_processed = 0
        for _ in range(steps):
            snap = self.get_snapshot(symbol)
            tick = ctx.ingest_snapshot(snap)
            if tick is not None:
                strategy.on_tick(ctx, tick)
                ticks_processed += 1
            if interval_sec > 0:
                time.sleep(interval_sec)
        final_acc = ctx.sync_account()
        return {
            "symbol": symbol,
            "account_id": account_id,
            "ticks_processed": ticks_processed,
            "final_equity_cny": final_acc["total_equity_cny"],
            "open_orders": len(final_acc["open_orders"]),
        }


class AsyncSimExchangeClient:
    """Asynchronous Low-Latency REST + WebSocket Client SDK with Auto Sequence Resync."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8765",
        ws_base_url: str | None = None,
        timeout: float = 15.0,
        async_http: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        if ws_base_url is not None:
            self.ws_base_url = ws_base_url.rstrip("/")
        else:
            self.ws_base_url = self.base_url.replace("https://", "wss://").replace("http://", "ws://")
        self._owns_http = async_http is None
        self._http = async_http if async_http is not None else httpx.AsyncClient(base_url=self.base_url, timeout=timeout)

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def login(self, username: str, password: str) -> dict[str, Any]:
        response = await self._http.post("/api/auth/login", json={"username": username, "password": password})
        response.raise_for_status()
        return response.json()

    def _websocket_headers(self) -> dict[str, str]:
        return {"Cookie": "; ".join(f"{cookie.name}={cookie.value}" for cookie in self._http.cookies.jar)}

    async def __aenter__(self) -> AsyncSimExchangeClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def place_order(
        self,
        symbol: str,
        side: str,
        qty: int,
        price: float = 0.0,
        order_type: str = "LIMIT",
        tif: str = "GTC",
        stp_mode: str = "CANCEL_OLDEST",
        account_id: int = 1,
    ) -> dict[str, Any]:
        r = await self._http.post(
            "/api/order",
            json={
                "account_id": account_id,
                "symbol": symbol,
                "side": side.upper(),
                "order_type": order_type.upper(),
                "tif": tif.upper(),
                "price": float(price),
                "qty": int(qty),
                "stp_mode": stp_mode.upper(),
            },
        )
        r.raise_for_status()
        return r.json()

    async def cancel_order(self, order_id: int) -> dict[str, Any]:
        r = await self._http.post("/api/cancel", json={"order_id": int(order_id)})
        r.raise_for_status()
        return r.json()

    async def get_snapshot(self, symbol: str = "000001.SZ") -> dict[str, Any]:
        r = await self._http.get(f"/api/snapshot/{symbol}")
        r.raise_for_status()
        return r.json()

    async def get_account(self, account_id: int = 1) -> dict[str, Any]:
        r = await self._http.get(f"/api/account/{account_id}")
        r.raise_for_status()
        return r.json()

    async def stream_market(
        self,
        symbol: str,
        on_frame: Callable[[dict[str, Any]], Awaitable[bool | None] | bool | None],
        *,
        max_frames: int | None = None,
        auto_resync: bool = True,
    ) -> int:
        """Subscribe to real-time L2/Trade WebSocket stream with automatic gap recovery."""
        import websockets

        url = f"{self.ws_base_url}/ws/market?symbol={symbol}"
        expected_next_seq: int | None = None
        received = 0

        async with websockets.connect(url, ping_interval=20, additional_headers=self._websocket_headers()) as ws:
            while max_frames is None or received < max_frames:
                raw = await ws.recv()
                frame = json.loads(raw)
                ftype = frame.get("type")
                fseq = frame.get("frame_seq")

                if ftype == "L2_SNAPSHOT" and fseq is not None:
                    expected_next_seq = int(fseq) + 1
                elif ftype in ("TRADE", "BOOK_DELTA") and fseq is not None:
                    seq_i = int(fseq)
                    if auto_resync and expected_next_seq is not None and seq_i > expected_next_seq:
                        await ws.send(
                            json.dumps({"op": "resync", "symbol": symbol, "from_seq": expected_next_seq})
                        )
                    expected_next_seq = seq_i + 1
                elif ftype == "RESYNC_RESPONSE":
                    expected_next_seq = int(frame.get("latest_seq", 0)) + 1

                received += 1
                res = on_frame(frame)
                if asyncio.iscoroutine(res):
                    res = await res
                if res is False:
                    break

        return received

    async def benchmark_e2e_ws_latency(
        self,
        symbol: str = "000001.SZ",
        n_orders: int = 50,
        account_id: int = 1,
    ) -> dict[str, Any]:
        """Measure true client-side end-to-end latency (`Order Sent -> Matching -> WS Push Received`)
        using `time.perf_counter_ns()` across `n_orders` live HTTP + WebSocket roundtrips."""
        import numpy as np
        import websockets

        snap = await self.get_snapshot(symbol)
        # Choose passive resting price inside cage so every order deterministically emits a BOOK_DELTA(REST) WS frame
        base_bid = float(snap["bids"][0]["price"]) if snap.get("bids") else float(snap["last_price"])
        lower_lim = float(snap["lower_limit"])
        passive_px = round(max(lower_lim + 0.02, base_bid - 0.03), 2)

        ws_url = f"{self.ws_base_url}/ws/market?symbol={symbol}"
        latencies_us: list[float] = []
        created_oids: list[int] = []

        async with websockets.connect(ws_url, ping_interval=None, additional_headers=self._websocket_headers()) as ws:
            # Drain initial baseline snapshot
            _ = json.loads(await ws.recv())

            for _ in range(n_orders):
                t_send_ns = time.perf_counter_ns()
                ord_res = await self.place_order(
                    symbol=symbol,
                    side="BUY",
                    qty=100,
                    price=passive_px,
                    order_type="POST_ONLY",
                    tif="GTC",
                    account_id=account_id,
                )
                target_oid = int(ord_res["order_id"])
                if ord_res.get("accepted") and ord_res.get("status_code") == 1:
                    created_oids.append(target_oid)

                # Wait on WebSocket until matching push frame for `target_oid` arrives
                while True:
                    frame = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                    f_oid = frame.get("order_id") or frame.get("taker_order_id")
                    if f_oid == target_oid:
                        t_recv_ns = time.perf_counter_ns()
                        dur_ns = max(1, t_recv_ns - t_send_ns)
                        latencies_us.append(dur_ns / 1_000.0)
                        await self._http.post("/api/latency/report", json={"e2e_duration_ns": dur_ns})
                        break

        # Clean up passive test orders so account freeze returns cleanly to baseline
        for oid in created_oids:
            await self.cancel_order(oid)

        arr = np.array(latencies_us, dtype=np.float64)
        p50, p95, p99 = np.percentile(arr, [50, 95, 99])
        return {
            "samples": int(arr.size),
            "min_us": round(float(np.min(arr)), 2),
            "p50_us": round(float(p50), 2),
            "p95_us": round(float(p95), 2),
            "p99_us": round(float(p99), 2),
            "max_us": round(float(np.max(arr)), 2),
            "mean_us": round(float(np.mean(arr)), 2),
        }
