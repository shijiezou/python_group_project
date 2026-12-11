"""Module 3: Real-Time Market Data Slicer, K-Line Aggregator & Gap-Recovery Pub/Sub Hub.

Features:
1. Consumes Cython `FastClearingExchange.drain_events()` zero-allocation event tuples.
2. Maintains strictly gapless per-symbol `frame_seq` (`1, 2, 3, ...`) inside a bounded
   `SymbolReplayRing` (`capacity=65,536`) for deterministic packet-loss detection & catch-up:
   - Small gap (`oldest_seq <= from_seq <= latest_seq` and gap <= `max_incremental_catchup`):
     returns missing incremental frames in exact sequence order (`mode="INCREMENTAL"`).
   - Large gap (`from_seq < oldest_seq` or gap > `max_incremental_catchup`):
     falls back to full L2 snapshot baseline reset (`mode="SNAPSHOT_RESET"`).
3. Real-time OHLCV K-line bars from one second to one day using exact integer ticks.
4. Bounded per-subscriber `asyncio.Queue(maxsize=256)` with automatic conflation/drop-oldest
   backpressure protection (preventing slow WebSocket consumers from stalling matching or OOMing).
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
import time
from typing import Any

from src.core.fixed_point import CASH_SCALE, PRICE_SCALE

EV_ORDER_REST = 1
EV_TRADE_EXEC = 2
EV_ORDER_CANCEL = 3
KLINE_SECONDS = {"1s": 1, "1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "1d": 86400}
LONG_KLINE_INTERVALS = tuple(KLINE_SECONDS)[2:]
CHINA_UTC_OFFSET = 8 * 3600


@dataclass(slots=True)
class KLineBar:
    bucket_sec: int
    open_tick: int
    high_tick: int
    low_tick: int
    close_tick: int
    volume: int
    turnover_micro: int
    trade_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "time": self.bucket_sec,
            "open": self.open_tick / PRICE_SCALE,
            "high": self.high_tick / PRICE_SCALE,
            "low": self.low_tick / PRICE_SCALE,
            "close": self.close_tick / PRICE_SCALE,
            "open_tick": self.open_tick,
            "high_tick": self.high_tick,
            "low_tick": self.low_tick,
            "close_tick": self.close_tick,
            "volume": self.volume,
            "turnover": round(self.turnover_micro / CASH_SCALE, 2),
            "trade_count": self.trade_count,
        }


class KLineSeries:
    """Bounded rolling OHLCV bar series for a single `(symbol, interval_sec)`."""

    def __init__(self, interval_sec: int = 1, max_bars: int = 500) -> None:
        self.interval_sec = interval_sec
        self._offset = CHINA_UTC_OFFSET if interval_sec == KLINE_SECONDS["1d"] else 0
        self.bars: deque[KLineBar] = deque(maxlen=max_bars)

    def on_trade(self, ts_ns: int, price_tick: int, qty: int, notional_micro: int) -> KLineBar:
        ts_sec = max(1, int(ts_ns // 1_000_000_000))
        bucket = self.trade_bucket(ts_sec)
        return self.merge_bar(bucket, price_tick, price_tick, price_tick, price_tick, qty, notional_micro, 1)

    def trade_bucket(self, ts_sec: int) -> int:
        return (ts_sec + self._offset) // self.interval_sec * self.interval_sec - self._offset

    def merge_bar(
        self, bucket: int, open_tick: int, high_tick: int, low_tick: int, close_tick: int,
        volume: int, turnover_micro: int = 0, trade_count: int = 0,
    ) -> KLineBar:
        index = len(self.bars) - 1
        while index >= 0 and self.bars[index].bucket_sec > bucket:
            index -= 1
        if index >= 0 and self.bars[index].bucket_sec == bucket:
            bar = self.bars[index]
            if high_tick > bar.high_tick:
                bar.high_tick = high_tick
            if low_tick < bar.low_tick:
                bar.low_tick = low_tick
            bar.close_tick = close_tick
            bar.volume += volume
            bar.turnover_micro += turnover_micro
            bar.trade_count += trade_count
            return bar

        bar = KLineBar(
            bucket_sec=bucket,
            open_tick=open_tick,
            high_tick=high_tick,
            low_tick=low_tick,
            close_tick=close_tick,
            volume=volume,
            turnover_micro=turnover_micro,
            trade_count=trade_count,
        )
        if index == len(self.bars) - 1:
            self.bars.append(bar)
        elif index >= 0 or len(self.bars) < self.bars.maxlen:
            if len(self.bars) == self.bars.maxlen:
                self.bars.popleft()
                index -= 1
            self.bars.insert(index + 1, bar)
        return bar

    def export_bars(self, limit: int = 200) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        items = list(self.bars)[-limit:]
        return [b.to_dict() for b in items]


class SymbolReplayRing:
    """Per-symbol bounded ring buffer keyed by strictly consecutive `frame_seq` (`1..N`)."""

    def __init__(self, symbol: str, capacity: int = 65_536) -> None:
        self.symbol = symbol
        self.capacity = capacity
        self.frames: deque[dict[str, Any]] = deque(maxlen=capacity)
        self.latest_seq: int = 0

    @property
    def oldest_seq(self) -> int:
        if not self.frames:
            return 1
        return int(self.frames[0]["frame_seq"])

    def append_frame(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.latest_seq += 1
        frame = {"frame_seq": self.latest_seq, **payload}
        self.frames.append(frame)
        return frame

    def get_range(self, from_seq: int) -> list[dict[str, Any]] | None:
        """Return frames `[from_seq .. latest_seq]` if still retained in ring, else `None`."""
        if from_seq > self.latest_seq:
            return []
        if not self.frames or from_seq < self.oldest_seq:
            return None
        offset = from_seq - self.oldest_seq
        return list(self.frames)[offset:]


class SubscriberClient:
    """Bounded async queue wrapper with slow-consumer conflation protection."""

    def __init__(self, symbols: set[str] | None = None, max_queue_size: int = 256) -> None:
        self.symbols: set[str] | None = symbols  # None = subscribe to all symbols
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=max_queue_size)
        self.dropped_frames: int = 0

    def push_nonblocking(self, msg: dict[str, Any]) -> None:
        sym = msg.get("symbol")
        if self.symbols is not None and sym is not None and sym not in self.symbols:
            return
        if self.queue.full():
            try:
                self.queue.get_nowait()
                self.dropped_frames += 1
            except asyncio.QueueEmpty:
                pass
        try:
            self.queue.put_nowait(msg)
        except asyncio.QueueFull:
            pass


class MarketDataHub:
    """Central L1/L2 + Incremental Tick + K-Line Market Data Slicer & Broadcaster."""

    def __init__(
        self,
        exchange: Any,
        ring_capacity: int = 65_536,
        max_incremental_catchup: int = 2_048,
        snapshot_depth: int = 10,
    ) -> None:
        self.exchange = exchange
        self.ring_capacity = ring_capacity
        self.max_incremental_catchup = max_incremental_catchup
        self.snapshot_depth = snapshot_depth

        self._rings: dict[str, SymbolReplayRing] = {}
        self._klines_1s: dict[str, KLineSeries] = {}
        self._klines_1m: dict[str, KLineSeries] = {}
        self.long_klines: dict[str, dict[str, KLineSeries]] = {}
        self._recent_trades: dict[str, deque[dict[str, Any]]] = {}
        self._subscribers: set[SubscriberClient] = set()
        self.total_ingested_events: int = 0
        self.total_broadcast_frames: int = 0
        self.journal = None

        for sym in getattr(exchange, "id_to_sym", []):
            self.ensure_symbol(sym)

    def ensure_symbol(self, symbol: str) -> None:
        if symbol not in self._rings:
            self._rings[symbol] = SymbolReplayRing(symbol, capacity=self.ring_capacity)
            self._klines_1s[symbol] = KLineSeries(interval_sec=1, max_bars=600)
            self._klines_1m[symbol] = KLineSeries(interval_sec=60, max_bars=600)
            self.long_klines[symbol] = {
                interval: KLineSeries(KLINE_SECONDS[interval], max_bars=600)
                for interval in LONG_KLINE_INTERVALS
            }
            self._recent_trades[symbol] = deque(maxlen=80)

    def subscribe(self, symbols: set[str] | None = None, max_queue_size: int = 256) -> SubscriberClient:
        sub = SubscriberClient(symbols=symbols, max_queue_size=max_queue_size)
        self._subscribers.add(sub)
        return sub

    def unsubscribe(self, sub: SubscriberClient) -> None:
        self._subscribers.discard(sub)

    def ingest_from_exchange(self, emit_snapshots: bool = True, *, retain_book_deltas: bool = True) -> int:
        """Drain unread Cython ring events, update K-lines & replay logs, and fan out."""
        raw_events = self.exchange.drain_events(16_384)
        if not raw_events:
            return 0

        if self.journal is not None:
            self.journal.record_events(raw_events)

        touched_sym_ids: set[int] = set()
        id_to_sym = self.exchange.id_to_sym
        now_wall_ns = time.time_ns()

        for (
            engine_seq,
            ts_ns,
            ev_type,
            sym_id,
            oid,
            maker_oid,
            acc_id,
            maker_acc_id,
            side,
            px_tick,
            qty,
            reason,
        ) in raw_events:
            sym = id_to_sym[sym_id]
            self.ensure_symbol(sym)
            touched_sym_ids.add(sym_id)
            eff_ts_ns = ts_ns if ts_ns > 100_000_000_000_000_000 else now_wall_ns

            if ev_type == EV_TRADE_EXEC:
                notional_micro = px_tick * qty * 100
                bar_1s = self._klines_1s[sym].on_trade(eff_ts_ns, px_tick, qty, notional_micro)
                bar_1m = self._klines_1m[sym].on_trade(eff_ts_ns, px_tick, qty, notional_micro)
                self.update_long_klines(sym, eff_ts_ns, px_tick, qty, notional_micro)

                trade_rec = {
                    "type": "TRADE",
                    "symbol": sym,
                    "engine_seq": engine_seq,
                    "ts_ns": eff_ts_ns,
                    "price_tick": px_tick,
                    "price": round(px_tick / PRICE_SCALE, 4),
                    "qty": qty,
                    "taker_side": "BUY" if side == 1 else "SELL",
                    "taker_order_id": oid,
                    "maker_order_id": maker_oid,
                    "taker_account_id": acc_id,
                    "maker_account_id": maker_acc_id,
                    "bar_1s": bar_1s.to_dict(),
                    "bar_1m": bar_1m.to_dict(),
                }
                frame = self._rings[sym].append_frame(trade_rec)
                self._recent_trades[sym].appendleft(frame)
                self._broadcast(frame)
                self.on_trade(frame)
            elif retain_book_deltas:
                delta_rec = {
                    "type": "BOOK_DELTA",
                    "action": "REST" if ev_type == EV_ORDER_REST else "CANCEL",
                    "symbol": sym,
                    "engine_seq": engine_seq,
                    "ts_ns": eff_ts_ns,
                    "side": "BUY" if side == 1 else "SELL",
                    "price_tick": px_tick,
                    "price": round(px_tick / PRICE_SCALE, 4),
                    "qty": qty,
                    "order_id": oid,
                    "reason": reason,
                }
                frame = self._rings[sym].append_frame(delta_rec)
                self._broadcast(frame)

        self.total_ingested_events += len(raw_events)

        if emit_snapshots:
            self.publish_snapshots(id_to_sym[sid] for sid in touched_sym_ids)

        return len(raw_events)

    def on_trade(self, frame: dict[str, Any]) -> None:
        """Optional extension point for replay account fill notifications."""

    def update_long_klines(self, symbol: str, ts_ns: int, price_tick: int, qty: int, notional_micro: int) -> None:
        for series in self.long_klines[symbol].values():
            series.on_trade(ts_ns, price_tick, qty, notional_micro)

    def latest_long_klines(self, symbol: str) -> dict[str, dict[str, Any]]:
        return {
            interval: series.bars[-1].to_dict()
            for interval, series in self.long_klines[symbol].items()
            if series.bars
        }

    def publish_snapshots(self, symbols: Iterable[str]) -> None:
        if not self._subscribers:
            return
        subscriptions = [sub.symbols for sub in self._subscribers]
        for symbol in symbols:
            if any(selected is None or symbol in selected for selected in subscriptions):
                self._broadcast(self.build_l2_snapshot(symbol))

    def _broadcast(self, msg: dict[str, Any]) -> None:
        self.total_broadcast_frames += 1
        for sub in tuple(self._subscribers):
            sub.push_nonblocking(msg)

    def build_l2_snapshot(self, symbol: str, depth: int | None = None) -> dict[str, Any]:
        """Build formatted L1/L2 snapshot synchronized with `latest_seq` of the symbol replay ring."""
        self.ensure_symbol(symbol)
        sid = self.exchange.sym_to_id[symbol]
        raw = self.exchange.snapshot_l2(sid, depth or self.snapshot_depth)
        ring = self._rings[symbol]

        bids_fmt = [
            {"price_tick": px, "price": round(px / PRICE_SCALE, 4), "qty": q, "orders": cnt}
            for px, q, cnt in raw["bids"]
        ]
        asks_fmt = [
            {"price_tick": px, "price": round(px / PRICE_SCALE, 4), "qty": q, "orders": cnt}
            for px, q, cnt in raw["asks"]
        ]
        best_bid = bids_fmt[0]["price"] if bids_fmt else None
        best_ask = asks_fmt[0]["price"] if asks_fmt else None
        spread = round(best_ask - best_bid, 4) if (best_bid is not None and best_ask is not None) else None

        return {
            "type": "L2_SNAPSHOT",
            "symbol": symbol,
            "frame_seq": ring.latest_seq,
            "engine_seq": raw["last_seq_id"],
            "last_price_tick": raw["last_price_tick"],
            "last_price": round(raw["last_price_tick"] / PRICE_SCALE, 4),
            "lower_limit": round(raw["lower_limit_tick"] / PRICE_SCALE, 4),
            "upper_limit": round(raw["upper_limit_tick"] / PRICE_SCALE, 4),
            "best_bid": best_bid,
            "best_ask": best_ask,
            "spread": spread,
            "cum_volume": raw["cum_volume"],
            "cum_turnover": round(raw["cum_turnover_micro"] / CASH_SCALE, 2),
            "bids": bids_fmt,
            "asks": asks_fmt,
            "recent_trades": list(self._recent_trades[symbol])[:25],
            "chart_bars": self.latest_long_klines(symbol),
        }

    def resync_client(self, symbol: str, from_frame_seq: int) -> dict[str, Any]:
        """Two-tier sequence gap recovery protocol (`断线补帧`)."""
        self.ensure_symbol(symbol)
        ring = self._rings[symbol]
        gap = ring.latest_seq - from_frame_seq + 1

        if gap <= 0:
            return {
                "type": "RESYNC_RESPONSE",
                "mode": "INCREMENTAL",
                "symbol": symbol,
                "from_seq": from_frame_seq,
                "latest_seq": ring.latest_seq,
                "frames": [],
            }

        if gap <= self.max_incremental_catchup:
            frames = ring.get_range(from_frame_seq)
            if frames is not None:
                return {
                    "type": "RESYNC_RESPONSE",
                    "mode": "INCREMENTAL",
                    "symbol": symbol,
                    "from_seq": from_frame_seq,
                    "latest_seq": ring.latest_seq,
                    "frames": frames,
                }

        # Fallback: gap exceeded ring retention or catchup threshold -> push full L2 snapshot baseline
        snap = self.build_l2_snapshot(symbol)
        return {
            "type": "RESYNC_RESPONSE",
            "mode": "SNAPSHOT_RESET",
            "symbol": symbol,
            "requested_from_seq": from_frame_seq,
            "latest_seq": ring.latest_seq,
            "snapshot": snap,
        }

    def get_klines(self, symbol: str, interval: str = "1s", limit: int = 200) -> list[dict[str, Any]]:
        self.ensure_symbol(symbol)
        interval = self.kline_interval(interval)
        if interval in self.long_klines[symbol]:
            return self.long_klines[symbol][interval].export_bars(limit=limit)
        if interval == "1m":
            return self._klines_1m[symbol].export_bars(limit=limit)
        return self._klines_1s[symbol].export_bars(limit=limit)

    def kline_interval(self, interval: str) -> str:
        if interval == "60m":
            return "1h"
        return interval if interval in KLINE_SECONDS else "1s"
