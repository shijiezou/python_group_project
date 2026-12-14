"""Import unadjusted public A-share OHLCV into a local replay database."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from itertools import groupby
import json
from pathlib import Path
import re
import sqlite3
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from src.core.fixed_point import PRICE_SCALE, price_from_str
from src.market_data.catalog import STOCK_NAMES

CHINA_TIME = timezone(timedelta(hours=8))
PERIOD_CODES = {"5m": 5, "15m": 15, "30m": 30, "60m": 60, "1d": 240}
CHART_PERIODS = {
    "15m": ("15m", "5m"),
    "30m": ("30m", "15m", "5m"),
    "1h": ("60m", "30m", "15m", "5m"),
    "1d": ("1d",),
}
SOURCE = "新浪财经"
ENDPOINTS = (
    "https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData",
    "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData",
)
FETCH_LIMIT = 1023
KNOWN_NAMES = {"000001.SZ": "平安银行", "300750.SZ": "宁德时代", "600519.SH": "贵州茅台"}
MAX_SYMBOLS = 100
MAX_BARS = 800_000


def bundled_history_path() -> Path | None:
    root = Path(__file__).resolve().parents[2]
    paths = (root / "assets" / "market_history.sqlite3", root / "data" / "bundled" / "market_history.sqlite3")
    return next((path for path in paths if path.is_file()), None)


@dataclass(frozen=True, slots=True)
class HistoricalBar:
    symbol: str
    ts: int
    open: int
    high: int
    low: int
    close: int
    volume: int

    def to_dict(self) -> dict:
        return {
            "time": self.ts, "open": self.open / PRICE_SCALE, "high": self.high / PRICE_SCALE,
            "low": self.low / PRICE_SCALE, "close": self.close / PRICE_SCALE,
            "volume": self.volume,
        }


def historical_bucket_end(stamp: int, interval: str) -> int:
    """Align end-stamped A-share bars to a target period within the trading session."""
    local_second = (stamp + 8 * 3600) % 86400
    if interval == "1d":
        return stamp - local_second + 15 * 3600
    seconds = 3600 if interval == "1h" else PERIOD_CODES[interval] * 60
    offset = 1800 if interval == "1h" and local_second <= 11 * 3600 + 1800 else 0
    return (stamp - offset - 1) // seconds * seconds + seconds + offset


def validate_selection(symbols: list[str], period: str, start: date, end: date) -> list[str]:
    symbols = list(dict.fromkeys(symbol.strip().upper() for symbol in symbols))
    if not 1 <= len(symbols) <= MAX_SYMBOLS:
        raise ValueError(f"请选择 1–{MAX_SYMBOLS} 个股票标的")
    for symbol in symbols:
        if not re.fullmatch(r"(?:6\d{5}\.SH|[03]\d{5}\.SZ)", symbol):
            raise ValueError(f"股票代码格式无效：{symbol}，示例 000001.SZ、600519.SH")
    if period not in PERIOD_CODES or start > end:
        raise ValueError("请选择有效的 K 线粒度与日期区间")
    return symbols


def fetch_sina(
    symbol: str, period: str, start: date, end: date, *, limit: int = FETCH_LIMIT,
) -> tuple[str, list[HistoricalBar]]:
    code, market = symbol.split(".")
    query = urlencode({
        "symbol": market.lower() + code, "scale": PERIOD_CODES[period],
        "ma": "no", "datalen": limit,
    })
    errors = []
    for endpoint in ENDPOINTS:
        request = Request(f"{endpoint}?{query}", headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urlopen(request, timeout=8) as response:
                payload = json.load(response)
            break
        except HTTPError as error:
            if error.code < 500:
                raise RuntimeError(f"{symbol} 的公开行情请求失败（HTTP {error.code}）") from error
            errors.append(str(error))
        except (OSError, ValueError) as error:
            errors.append(str(error))
    else:
        raise RuntimeError(f"{symbol} 的公开行情暂不可用：{errors[-1]}")
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"{symbol} 没有可下载的 {period} 行情")
    now = datetime.now(CHINA_TIME)
    bars = []
    for row in payload:
        stamp = row["day"]
        bar_time = datetime.fromisoformat(stamp).replace(tzinfo=CHINA_TIME)
        if period == "1d":
            bar_time = datetime.combine(bar_time.date(), time(15), CHINA_TIME)
        if not start <= bar_time.date() <= end or bar_time > now:
            continue
        prices = [price_from_str(row[field]) for field in ("open", "high", "low", "close")]
        shares = Decimal(row["volume"])
        if not (0 < prices[2] <= min(prices[0], prices[3])
                and max(prices[0], prices[3]) <= prices[1]
                and shares.is_finite() and shares >= 0 and shares == int(shares)):
            raise ValueError(f"{symbol} 的行情字段无效：{stamp}")
        bars.append(HistoricalBar(symbol, int(bar_time.timestamp()), *prices, int(shares)))
    if not bars:
        first = min(row["day"] for row in payload)[:10]
        last = max(row["day"] for row in payload)[:10]
        raise ValueError(f"{symbol} 在所选区间没有已完成的 K 线，数据源当前范围 {first} 至 {last}")
    return KNOWN_NAMES.get(symbol, STOCK_NAMES.get(symbol, symbol)), bars


class HistoryStore:
    def __init__(self, path: Path, *, seed_path: Path | None = None) -> None:
        self.path = path
        self.seed_path = seed_path

    def connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=30, uri=True)
        db.executescript("""
            CREATE TABLE IF NOT EXISTS instruments (symbol TEXT PRIMARY KEY, name TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS bars (
                period TEXT NOT NULL, symbol TEXT NOT NULL, ts INTEGER NOT NULL,
                open INTEGER NOT NULL, high INTEGER NOT NULL, low INTEGER NOT NULL, close INTEGER NOT NULL,
                volume INTEGER NOT NULL,
                PRIMARY KEY (period, symbol, ts)
            );
        """)
        try:
            if self.seed_path is not None:
                self._merge_offline_seed(db, self.seed_path)
            return db
        except Exception:
            db.close()
            raise

    def _merge_offline_seed(self, db: sqlite3.Connection, seed: Path) -> None:
        stamp = seed.stat()
        version = f"{stamp.st_size}:{stamp.st_mtime_ns}"
        db.execute("CREATE TABLE IF NOT EXISTS imported_offline_seeds (version TEXT PRIMARY KEY)")
        if db.execute("SELECT 1 FROM imported_offline_seeds WHERE version=?", (version,)).fetchone():
            return
        db.execute("ATTACH DATABASE ? AS packaged", (seed.resolve().as_uri() + "?mode=ro",))
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                if not db.execute("SELECT 1 FROM imported_offline_seeds WHERE version=?", (version,)).fetchone():
                    db.execute("INSERT OR IGNORE INTO instruments SELECT * FROM packaged.instruments")
                    db.execute("INSERT OR IGNORE INTO bars SELECT * FROM packaged.bars")
                    db.execute("INSERT INTO imported_offline_seeds VALUES (?)", (version,))
        finally:
            db.execute("DETACH DATABASE packaged")

    def download(self, symbols: list[str], period: str, start: date, end: date) -> list[dict]:
        symbols = validate_selection(symbols, period, start, end)
        # Download every requested symbol before changing the cache.
        try:
            series = [(symbol, *fetch_sina(symbol, period, start, end)) for symbol in symbols]
        except (KeyError, TypeError, ArithmeticError) as error:
            raise RuntimeError(f"数据源返回了无法识别的行情格式：{error}") from error
        with closing(self.connect()) as db, db:
            for symbol, name, bars in series:
                db.execute("INSERT OR REPLACE INTO instruments VALUES (?, ?)", (symbol, name))
                db.executemany(
                    "INSERT OR REPLACE INTO bars VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    ((period, b.symbol, b.ts, b.open, b.high, b.low, b.close, b.volume) for b in bars),
                )
        return [
            {"symbol": symbol, "name": name, **coverage(len(bars), min(b.ts for b in bars), max(b.ts for b in bars))}
            for symbol, name, bars in series
        ]

    def catalog(self) -> list[dict]:
        with closing(self.connect()) as db:
            rows = db.execute("""
                SELECT b.period, b.symbol, i.name, COUNT(*), MIN(b.ts), MAX(b.ts)
                FROM bars b JOIN instruments i ON b.symbol = i.symbol
                GROUP BY b.period, b.symbol, i.name ORDER BY b.period, b.symbol
            """).fetchall()
        return [
            {"period": period, "symbol": symbol, "name": name, **coverage(count, first, last)}
            for period, symbol, name, count, first, last in rows
        ]

    def chart_bars(self, symbol: str, interval: str, before: int, limit: int) -> list[dict]:
        """Read completed candles, filling missing target periods from finer cached candles."""
        if self.seed_path is not None:
            connection = self.connect()
        elif self.path.is_file():
            connection = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        else:
            return []
        periods = CHART_PERIODS[interval]
        target_period = periods[0]
        seconds = 86400 if interval == "1d" else PERIOD_CODES[target_period] * 60
        candles: dict[int, HistoricalBar] = {}
        with closing(connection) as db:
            for period in periods:
                source_seconds = PERIOD_CODES[period] * 60
                count = 1 if period == target_period else seconds // source_seconds
                rows = db.execute("""
                    SELECT ts, open, high, low, close, volume
                    FROM bars
                    WHERE symbol = ? AND period = ? AND ts <= ?
                    ORDER BY ts DESC LIMIT ?
                """, (symbol, period, before, (limit + 2) * count)).fetchall()
                if period == target_period:
                    candles.update((row[0], HistoricalBar(symbol, *row)) for row in rows)
                    continue
                groups = groupby(reversed(rows), key=lambda row: historical_bucket_end(row[0], interval))
                for end, group in groups:
                    if end in candles or end > before:
                        continue
                    bars = list(group)
                    # An incomplete period can be present at the edge of a download.
                    expected = range(end - seconds + source_seconds, end + 1, source_seconds)
                    if [row[0] for row in bars] != list(expected):
                        continue
                    candles[end] = HistoricalBar(
                        symbol, end, bars[0][1], max(row[2] for row in bars),
                        min(row[3] for row in bars), bars[-1][4], sum(row[5] for row in bars),
                    )
        result = []
        for end in sorted(candles)[-limit:]:
            start = end - (15 * 3600 if interval == "1d" else seconds)
            result.append({**candles[end].to_dict(), "time": start, "end_time": end})
        return result

    def load(self, symbols: list[str], period: str, start: date, end: date) -> tuple[dict[str, str], list[HistoricalBar]]:
        symbols = validate_selection(symbols, period, start, end)
        lower = int(datetime.combine(start, time.min, CHINA_TIME).timestamp())
        upper = int(datetime.combine(end, time.max, CHINA_TIME).timestamp())
        placeholders = ",".join("?" for _ in symbols)
        with closing(self.connect()) as db:
            rows = db.execute(f"""
                SELECT b.symbol, b.ts, b.open, b.high, b.low, b.close, b.volume, i.name
                FROM bars b JOIN instruments i ON b.symbol = i.symbol
                WHERE b.period = ? AND b.symbol IN ({placeholders}) AND b.ts BETWEEN ? AND ?
                ORDER BY b.ts, b.symbol LIMIT ?
            """, (period, *symbols, lower, upper, MAX_BARS + 1)).fetchall()
        if len(rows) > MAX_BARS:
            raise ValueError(f"单次回放最多 {MAX_BARS:,} 根 K 线，请缩小范围或选择更长的粒度")
        names = {row[0]: row[-1] for row in rows}
        missing = [s for s in symbols if s not in names]
        if missing:
            raise ValueError(f"所选区间缺少已下载行情：{', '.join(missing)}")
        return {symbol: names[symbol] for symbol in symbols}, [HistoricalBar(*row[:-1]) for row in rows]


def coverage(count: int, first: int, last: int) -> dict:
    return {
        "bars": count,
        "start": datetime.fromtimestamp(first, CHINA_TIME).date().isoformat(),
        "end": datetime.fromtimestamp(last, CHINA_TIME).date().isoformat(),
    }
