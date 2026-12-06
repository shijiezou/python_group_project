"""Module 4: High-Compression Parquet + DuckDB Columnar Tick Storage Engine.

Capabilities:
1. Hive-partitioned columnar layout: `<root>/date=YYYY-MM-DD/symbol=XXXXXX/part-000.parquet`
   sorted strictly by `(ts_ns ASC, seq_id ASC)` with ZSTD compression and fixed-point `int64` columns.
2. Numba `@njit`-accelerated multi-regime synthetic L2 tick generator capable of producing
   10,000,000+ realistic ticks in seconds for streaming & backtest stress benchmarks.
3. Low-memory millisecond slice streaming via DuckDB `fetch_record_batch(rows_per_batch=...)`
   with Hive partition pruning + Parquet RowGroup Min-Max statistics pushdown.
4. Zero-copy export to uncompressed PyArrow IPC `.arrow` files for Windows `pa.memory_map`
   multi-process shared backtesting (solving B-W2 & B-B3).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import duckdb
from numba import njit
import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq

TICK_ARROW_SCHEMA = pa.schema(
    [
        ("ts_ns", pa.int64()),
        ("seq_id", pa.int64()),
        ("bid_px_1", pa.int64()),
        ("bid_qty_1", pa.int64()),
        ("bid_px_2", pa.int64()),
        ("bid_qty_2", pa.int64()),
        ("ask_px_1", pa.int64()),
        ("ask_qty_1", pa.int64()),
        ("ask_px_2", pa.int64()),
        ("ask_qty_2", pa.int64()),
        ("last_px_tick", pa.int64()),
        ("interval_volume", pa.int64()),
        ("turnover_micro", pa.int64()),
    ]
)


@njit(cache=True)
def _generate_l2_arrays_njit(
    n_rows: int,
    start_ts_ns: int,
    step_ns: int,
    init_mid_tick: int,
    tick_step: int,
    seed: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Numba C-speed realistic L2 tick generator with alternating momentum & mean-reversion regimes."""
    np.random.seed(seed)
    ts_ns = np.empty(n_rows, dtype=np.int64)
    seq_id = np.empty(n_rows, dtype=np.int64)
    bid_px_1 = np.empty(n_rows, dtype=np.int64)
    bid_qty_1 = np.empty(n_rows, dtype=np.int64)
    bid_px_2 = np.empty(n_rows, dtype=np.int64)
    bid_qty_2 = np.empty(n_rows, dtype=np.int64)
    ask_px_1 = np.empty(n_rows, dtype=np.int64)
    ask_qty_1 = np.empty(n_rows, dtype=np.int64)
    ask_px_2 = np.empty(n_rows, dtype=np.int64)
    ask_qty_2 = np.empty(n_rows, dtype=np.int64)
    last_px = np.empty(n_rows, dtype=np.int64)
    vol = np.empty(n_rows, dtype=np.int64)
    turnover = np.empty(n_rows, dtype=np.int64)

    mid = init_mid_tick
    anchor = init_mid_tick
    lo_px = (init_mid_tick * 90) // 100
    hi_px = (init_mid_tick * 110) // 100
    lo_px = (lo_px // tick_step) * tick_step
    hi_px = (hi_px // tick_step) * tick_step

    b1_q = np.int64(4000)
    a1_q = np.int64(4000)
    drift = np.int64(0)

    for i in range(n_rows):
        ts_ns[i] = start_ts_ns + i * step_ns
        seq_id[i] = i + 1

        # Switch persistent institutional order-flow regime every 2048 ticks
        if (i & 2047) == 0:
            r_reg = np.random.randint(0, 3)
            if r_reg == 0:
                drift = tick_step
            elif r_reg == 1:
                drift = -tick_step
            else:
                drift = 0

        if (i & 15) == 0:
            shock = np.random.randint(-1, 2) * tick_step
            reversion = ((anchor - mid) // (120 * tick_step)) * tick_step
            mid = mid + drift + shock + reversion
        elif (i & 3) == 0:
            mid = mid + np.random.randint(-1, 2) * tick_step

        if mid <= lo_px + 2 * tick_step:
            mid = lo_px + 2 * tick_step
        elif mid >= hi_px - 2 * tick_step:
            mid = hi_px - 2 * tick_step
        mid = (mid // tick_step) * tick_step

        spread_ticks = 1 if (i % 5 != 0) else 2
        bp1 = mid
        ap1 = mid + spread_ticks * tick_step

        # Evolve queue depth with realistic arrivals & cancellations
        dq_b = np.random.randint(-800, 850)
        dq_a = np.random.randint(-800, 850)
        b1_q = max(np.int64(200), min(np.int64(25000), b1_q + dq_b))
        a1_q = max(np.int64(200), min(np.int64(25000), a1_q + dq_a))

        v = np.int64(np.random.randint(0, 12) * 100)
        if v == 0:
            lpx = bp1 if (i & 1) == 0 else ap1
        else:
            lpx = ap1 if np.random.randint(0, 2) == 1 else bp1

        bid_px_1[i] = bp1
        bid_qty_1[i] = b1_q
        bid_px_2[i] = bp1 - tick_step
        bid_qty_2[i] = b1_q + 1500
        ask_px_1[i] = ap1
        ask_qty_1[i] = a1_q
        ask_px_2[i] = ap1 + tick_step
        ask_qty_2[i] = a1_q + 1500
        last_px[i] = lpx
        vol[i] = v
        turnover[i] = lpx * v * 100

    return (
        ts_ns,
        seq_id,
        bid_px_1,
        bid_qty_1,
        bid_px_2,
        bid_qty_2,
        ask_px_1,
        ask_qty_1,
        ask_px_2,
        ask_qty_2,
        last_px,
        vol,
        turnover,
    )


class ParquetTickStore:
    """Columnar Parquet + DuckDB storage manager with Hive `(date, symbol)` partitioning."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _partition_dir(self, trade_date: str, symbol: str) -> Path:
        p = self.root_dir / f"date={trade_date}" / f"symbol={symbol}"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def write_partition_table(
        self,
        trade_date: str,
        symbol: str,
        table: pa.Table,
        part_index: int = 0,
        row_group_size: int = 262_144,
    ) -> Path:
        """Write pre-sorted Arrow table into Hive partition with ZSTD compression."""
        out_path = self._partition_dir(trade_date, symbol) / f"part-{part_index:03d}.parquet"
        pq.write_table(
            table,
            out_path,
            compression="zstd",
            compression_level=3,
            row_group_size=row_group_size,
            use_dictionary=False,
            write_statistics=True,
        )
        return out_path

    def generate_and_store_synthetic(
        self,
        trade_date: str,
        symbol: str,
        n_rows: int,
        start_ts_ns: int = 1_765_000_200_000_000_000,
        step_ns: int = 500_000,  # 0.5 ms per tick
        init_mid_tick: int = 100_000,
        tick_step: int = 10,
        seed: int = 42,
        chunk_rows: int = 2_500_000,
    ) -> list[Path]:
        """Generate up to 10M+ ticks in bounded RAM chunks and write ZSTD Parquet partitions."""
        written: list[Path] = []
        rem = n_rows
        part_idx = 0
        cur_ts = start_ts_ns
        seq_offset = 0

        while rem > 0:
            batch_n = min(rem, chunk_rows)
            cols = _generate_l2_arrays_njit(
                batch_n, cur_ts, step_ns, init_mid_tick, tick_step, seed + part_idx
            )
            if seq_offset > 0:
                cols[1][:] += seq_offset
            tbl = pa.Table.from_arrays(list(cols), schema=TICK_ARROW_SCHEMA)
            p = self.write_partition_table(trade_date, symbol, tbl, part_index=part_idx)
            written.append(p)

            rem -= batch_n
            cur_ts += batch_n * step_ns
            seq_offset += batch_n
            part_idx += 1

        return written

    def _glob_pattern(self) -> str:
        return str((self.root_dir / "date=*" / "symbol=*" / "*.parquet").as_posix())

    def count_rows(
        self,
        symbols: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> int:
        con = duckdb.connect(":memory:")
        try:
            where_clauses, params = self._build_where(symbols, start_date, end_date, None, None)
            sql = f"SELECT COUNT(*) FROM read_parquet('{self._glob_pattern()}', hive_partitioning=true) {where_clauses}"
            row = con.execute(sql, params).fetchone()
            return int(row[0]) if row else 0
        finally:
            con.close()

    def _build_where(
        self,
        symbols: list[str] | None,
        start_date: str | None,
        end_date: str | None,
        start_ts_ns: int | None,
        end_ts_ns: int | None,
    ) -> tuple[str, list[Any]]:
        conds: list[str] = []
        params: list[Any] = []
        if symbols:
            placeholders = ", ".join(["?"] * len(symbols))
            conds.append(f"symbol IN ({placeholders})")
            params.extend(symbols)
        if start_date is not None:
            conds.append("date >= ?")
            params.append(start_date)
        if end_date is not None:
            conds.append("date <= ?")
            params.append(end_date)
        if start_ts_ns is not None:
            conds.append("ts_ns >= ?")
            params.append(start_ts_ns)
        if end_ts_ns is not None:
            conds.append("ts_ns <= ?")
            params.append(end_ts_ns)
        if not conds:
            return "", params
        return "WHERE " + " AND ".join(conds), params

    def stream_record_batches(
        self,
        symbols: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        start_ts_ns: int | None = None,
        end_ts_ns: int | None = None,
        batch_size: int = 131_072,
        ordered: bool = False,
    ) -> Iterator[pa.RecordBatch]:
        """Stream Arrow `RecordBatch`es in constant low memory via DuckDB partition pruning."""
        con = duckdb.connect(":memory:")
        con.execute("SET memory_limit='2GB'; SET threads=4;")
        try:
            where_sql, params = self._build_where(
                symbols, start_date, end_date, start_ts_ns, end_ts_ns
            )
            order_sql = "ORDER BY ts_ns ASC, seq_id ASC" if ordered else ""
            sql = (
                f"SELECT ts_ns, seq_id, symbol, bid_px_1, bid_qty_1, bid_px_2, bid_qty_2, "
                f"ask_px_1, ask_qty_1, ask_px_2, ask_qty_2, last_px_tick, interval_volume, turnover_micro "
                f"FROM read_parquet('{self._glob_pattern()}', hive_partitioning=true) "
                f"{where_sql} {order_sql}"
            )
            rel = con.sql(sql, params=params) if params else con.sql(sql)
            reader = rel.to_arrow_reader(batch_size=batch_size)
            for batch in reader:
                if batch.num_rows > 0:
                    yield batch
        finally:
            con.close()

    def materialize_arrow_mmap_slice(
        self,
        out_arrow_path: str | Path,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
        start_ts_ns: int | None = None,
        end_ts_ns: int | None = None,
        batch_size: int = 262_144,
    ) -> tuple[Path, int]:
        """Materialize a single-symbol chronological slice into an uncompressed `.arrow` IPC file
        for zero-copy `pyarrow.memory_map` sharing across Windows worker processes (Module 6)."""
        out_p = Path(out_arrow_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        total_rows = 0
        writer: pa_ipc.RecordBatchFileWriter | None = None

        with pa.OSFile(str(out_p), "wb") as sink:
            try:
                for batch in self.stream_record_batches(
                    symbols=[symbol],
                    start_date=start_date,
                    end_date=end_date,
                    start_ts_ns=start_ts_ns,
                    end_ts_ns=end_ts_ns,
                    batch_size=batch_size,
                    ordered=False,
                ):
                    numeric_batch = batch.select(
                        [
                            "ts_ns",
                            "seq_id",
                            "bid_px_1",
                            "bid_qty_1",
                            "ask_px_1",
                            "ask_qty_1",
                            "last_px_tick",
                            "interval_volume",
                            "turnover_micro",
                        ]
                    )
                    if writer is None:
                        writer = pa_ipc.new_file(sink, numeric_batch.schema)
                    writer.write_batch(numeric_batch)
                    total_rows += numeric_batch.num_rows
            finally:
                if writer is not None:
                    writer.close()

        return out_p, total_rows


_WORKER_MMAP_CACHE: dict[str, tuple[pa.MemoryMappedFile, dict[str, np.ndarray]]] = {}


def load_arrow_mmap_columns(arrow_path: str | Path) -> dict[str, np.ndarray]:
    """Open an `.arrow` IPC file via OS `memory_map` with per-worker handle caching (B-W2 safe)."""
    key = str(Path(arrow_path).resolve())
    cached = _WORKER_MMAP_CACHE.get(key)
    if cached is not None:
        return cached[1]

    mmap = pa.memory_map(key, "r")
    reader = pa_ipc.open_file(mmap)
    tbl = reader.read_all()
    out: dict[str, np.ndarray] = {}
    for name in tbl.column_names:
        col = tbl[name]
        arr = col.chunk(0).to_numpy(zero_copy_only=True) if col.num_chunks == 1 else col.to_numpy()
        arr.flags.writeable = False
        out[name] = arr
    _WORKER_MMAP_CACHE[key] = (mmap, out)
    return out


def close_all_arrow_mmaps() -> None:
    """Explicitly close cached `pa.MemoryMappedFile` handles so Windows allows unlinking `.arrow` files."""
    for mmap, _ in _WORKER_MMAP_CACHE.values():
        try:
            mmap.close()
        except Exception:
            pass
    _WORKER_MMAP_CACHE.clear()
