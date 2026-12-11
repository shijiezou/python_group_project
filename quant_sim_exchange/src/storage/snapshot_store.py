"""Lossless SQLite + Zlib Snapshot Persistence for Simulated Exchange & Arena State (Save / Load)."""

from __future__ import annotations

from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import time
from typing import Any
import zlib


class ExchangeSnapshotStore:
    """Persists and restores complete OrderBook FIFO queues, Double-Entry Ledger, K-Lines & Bot state."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=20.0)
        con.execute("PRAGMA journal_mode=WAL;")
        return con

    def _init_schema(self) -> None:
        with closing(self._connect()) as con, con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS exchange_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    total_trades INTEGER NOT NULL,
                    active_orders INTEGER NOT NULL,
                    fee_revenue_micro INTEGER NOT NULL,
                    compressed_blob BLOB NOT NULL
                )
                """
            )

    def save_arena_snapshot(
        self,
        arena: Any,
        label: str = "手动盘口快照",
        snapshot_id: str | None = None,
        runtime_state: dict | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        sid = snapshot_id or f"snap_{int(now * 1000)}"
        ex_state = arena.exchange.export_state()

        # Also capture K-line series, recent trades & market-maker active_oids so bots resume cleanly!
        klines_1s = {
            sym: [
                {
                    "bucket_sec": b.bucket_sec,
                    "open_tick": b.open_tick,
                    "high_tick": b.high_tick,
                    "low_tick": b.low_tick,
                    "close_tick": b.close_tick,
                    "volume": b.volume,
                    "turnover_micro": b.turnover_micro,
                    "trade_count": b.trade_count,
                }
                for b in series.bars
            ]
            for sym, series in arena.hub._klines_1s.items()
        }
        klines_1m = {
            sym: [
                {
                    "bucket_sec": b.bucket_sec,
                    "open_tick": b.open_tick,
                    "high_tick": b.high_tick,
                    "low_tick": b.low_tick,
                    "close_tick": b.close_tick,
                    "volume": b.volume,
                    "turnover_micro": b.turnover_micro,
                    "trade_count": b.trade_count,
                }
                for b in series.bars
            ]
            for sym, series in arena.hub._klines_1m.items()
        }
        mm_oids = [list(mm.active_oids) for mm in getattr(arena, "mm_bots", [])]

        envelope = {
            "runtime_state": runtime_state,
            "version": 1,
            "snapshot_id": sid,
            "label": label,
            "created_at": now,
            "oid_counter": int(getattr(arena, "_oid_counter", 100_000)),
            "bot_settings": asdict(arena.bot_settings) if hasattr(arena, "bot_settings") else None,
            "mm_active_oids": mm_oids,
            "symbol_specs": [asdict(spec) for spec in arena.specs.values()],
            "exchange_state": ex_state,
            "klines_1s": klines_1s,
            "klines_1m": klines_1m,
            "long_klines": {
                sym: {interval: [asdict(bar) for bar in series.bars] for interval, series in intervals.items()}
                for sym, intervals in arena.hub.long_klines.items()
            },
        }
        raw_bytes = json.dumps(envelope, separators=(",", ":")).encode("utf-8")
        comp = zlib.compress(raw_bytes, level=6)

        sc = ex_state["scalars"]
        n_active = len(ex_state["resting_orders"])
        with closing(self._connect()) as con, con:
            con.execute(
                """
                INSERT OR REPLACE INTO exchange_snapshots
                (snapshot_id, label, created_at, total_trades, active_orders, fee_revenue_micro, compressed_blob)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    label.strip() or sid,
                    now,
                    int(sc["total_trades"]),
                    n_active,
                    int(sc["exchange_fee_revenue"]),
                    comp,
                ),
            )

        return {
            "snapshot_id": sid,
            "label": label.strip() or sid,
            "created_at": now,
            "total_trades": int(sc["total_trades"]),
            "active_orders": n_active,
            "size_bytes": len(comp),
        }

    def list_snapshots(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as con:
            rows = con.execute(
                """
                SELECT snapshot_id, label, created_at, total_trades, active_orders, fee_revenue_micro, length(compressed_blob)
                FROM exchange_snapshots WHERE snapshot_id != '__autosave__'
                ORDER BY created_at DESC
                LIMIT 50
                """
            ).fetchall()
        return [
            {
                "snapshot_id": r[0],
                "label": r[1],
                "created_at": r[2],
                "total_trades": r[3],
                "active_orders": r[4],
                "fee_revenue_cny": round(r[5] / 1_000_000, 2),
                "size_bytes": r[6],
            }
            for r in rows
        ]

    def _read(self, snapshot_id: str) -> tuple[str, float, dict]:

        with closing(self._connect()) as con:
            row = con.execute(
                "SELECT label, created_at, compressed_blob FROM exchange_snapshots WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"快照不存在：{snapshot_id}")

        label, created_at, blob = row
        envelope = json.loads(zlib.decompress(blob).decode("utf-8"))
        return label, created_at, envelope

    def restore_terminal(self, arena: Any, snapshot_id: str) -> tuple[Any, dict]:
        from src.bots.simulation_agents import DEFAULT_SYMBOLS, MultiAgentExchangeArena, SymbolSpec

        row = self._read(snapshot_id)
        envelope = row[2]
        existing = tuple(arena.specs.values())
        saved = envelope.get("symbol_specs")
        if saved is not None:
            specs = tuple(SymbolSpec(**spec) for spec in saved)
        else:
            # Legacy terminal snapshots predate the expanded symbol universe.
            keys = ("symbol", "lower_px", "upper_px", "tick_step")
            stored = [tuple(symbol[key] for key in keys) for symbol in envelope["exchange_state"]["symbols"]]
            legacy = [(sp.symbol, sp.lower_px_tick, sp.upper_px_tick, sp.tick_step) for sp in DEFAULT_SYMBOLS]
            specs = DEFAULT_SYMBOLS if stored == legacy else existing
        if existing != specs:
            arena = MultiAgentExchangeArena(
                symbols=specs, warmup_steps=0, broad_market=len(specs) > len(DEFAULT_SYMBOLS),
            )
        return arena, self._restore(arena, snapshot_id, row)

    def load_into_arena(self, arena: Any, snapshot_id: str) -> dict[str, Any]:
        return self._restore(arena, snapshot_id, self._read(snapshot_id))

    def _restore(self, arena: Any, snapshot_id: str, row: tuple[str, float, dict]) -> dict[str, Any]:
        from src.bots.simulation_agents import BotSettings
        from src.market_data.hub import KLineBar

        label, created_at, envelope = row
        audit = arena.exchange.restore_state(envelope["exchange_state"])
        flow = getattr(arena, "market_flow", None)
        if flow is not None:
            flow.marks = [symbol["last_px"] or spec.ref_px_tick for spec, symbol in
                          zip(flow.specs, envelope["exchange_state"]["symbols"], strict=True)]

        max_oid = max(
            [int(envelope.get("oid_counter", 1_000))]
            + [int(o[0]) for o in envelope["exchange_state"]["resting_orders"]]
        )
        if hasattr(arena, "_oid_counter"):
            arena._oid_counter = max_oid + 10

        if envelope.get("bot_settings") and hasattr(arena, "bot_settings"):
            arena.bot_settings = BotSettings(**envelope["bot_settings"])
            for mm in getattr(arena, "mm_bots", []):
                mm.configure(arena.bot_settings)

        saved_mm_oids = envelope.get("mm_active_oids", [])
        for idx, mm in enumerate(getattr(arena, "mm_bots", [])):
            mm.active_oids = list(saved_mm_oids[idx]) if idx < len(saved_mm_oids) else []

        # Restore K-line histories & reset replay sequence ring cleanly
        for sym, bars_raw in envelope.get("klines_1s", {}).items():
            if sym in arena.hub._klines_1s:
                arena.hub._klines_1s[sym].bars.clear()
                for b in bars_raw:
                    arena.hub._klines_1s[sym].bars.append(KLineBar(**b))
        for sym, bars_raw in envelope.get("klines_1m", {}).items():
            if sym in arena.hub._klines_1m:
                arena.hub._klines_1m[sym].bars.clear()
                for b in bars_raw:
                    arena.hub._klines_1m[sym].bars.append(KLineBar(**b))

        saved_long_klines = envelope.get("long_klines", {})
        for sym, intervals in arena.hub.long_klines.items():
            for interval, series in intervals.items():
                series.bars.clear()
                saved_bars = saved_long_klines.get(sym, {}).get(interval)
                if saved_bars is not None:
                    series.bars.extend(KLineBar(**bar) for bar in saved_bars)
                else:
                    # Earlier snapshots only contain one-second and one-minute bars.
                    for bar in arena.hub._klines_1m[sym].bars:
                        series.merge_bar(
                            series.trade_bucket(bar.bucket_sec), bar.open_tick, bar.high_tick, bar.low_tick,
                            bar.close_tick, bar.volume, bar.turnover_micro, bar.trade_count,
                        )

        for ring in arena.hub._rings.values():
            ring.frames.clear()
        for rt in arena.hub._recent_trades.values():
            rt.clear()

        return {
            "snapshot_id": snapshot_id,
            "label": label,
            "created_at": created_at,
            "audit": audit,
            "runtime_state": envelope.get("runtime_state"),
        }

    def delete_snapshot(self, snapshot_id: str) -> bool:
        with closing(self._connect()) as con, con:
            cur = con.execute("DELETE FROM exchange_snapshots WHERE snapshot_id = ?", (snapshot_id,))
        return cur.rowcount > 0
