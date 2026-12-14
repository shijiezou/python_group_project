from contextlib import closing
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from src.bots.historical_replay import HistoricalReplayArena
from src.market_data.history import CHINA_TIME, HistoricalBar, HistoryStore
from src.market_data.hub import EV_TRADE_EXEC, LONG_KLINE_INTERVALS, MarketDataHub
from src.terminal import app as terminal


SYMBOL = "000001.SZ"


def china_stamp(day: int, hour: int, minute: int) -> int:
    return int(datetime(2026, 11, day, hour, minute, tzinfo=CHINA_TIME).timestamp())


def test_live_long_candles_use_trade_ohlcv_and_beijing_daily_boundary() -> None:
    trades = [
        (china_stamp(26, 23, 45), 100_000, 100),
        (china_stamp(26, 23, 51), 110_000, 200),
        (china_stamp(26, 23, 54), 90_000, 300),
        (china_stamp(26, 23, 57), 105_000, 400),
        (china_stamp(27, 0, 0), 103_000, 500),
    ]
    events = [
        (seq, stamp * 1_000_000_000, EV_TRADE_EXEC, 0, seq, 0, 1, 2, 1, price, qty, 0)
        for seq, (stamp, price, qty) in enumerate(trades, start=1)
    ]
    exchange = SimpleNamespace(id_to_sym=[SYMBOL], drain_events=lambda _limit: events)
    hub = MarketDataHub(exchange)
    assert hub.ingest_from_exchange(emit_snapshots=False) == len(trades)

    for interval in ("15m", "30m", "1h", "1d"):
        previous, latest = hub.get_klines(SYMBOL, interval)
        assert (previous["open"], previous["high"], previous["low"], previous["close"]) == (10, 11, 9, 10.5)
        assert (previous["volume"], previous["trade_count"], latest["volume"]) == (1000, 4, 500)
        assert latest["time"] == china_stamp(27, 0, 0)
        assert hub.latest_long_klines(SYMBOL)[interval] == latest
    assert set(hub.latest_long_klines(SYMBOL)) == set(LONG_KLINE_INTERVALS)
    assert hub.get_klines(SYMBOL, "1d", limit=0) == []


def test_replay_long_candles_follow_completed_source_bars_and_skip_lunch() -> None:
    bars = [
        HistoricalBar(SYMBOL, china_stamp(26, hour, minute), price, price + 500, price - 500, price + 200, 100)
        for hour, minute, price in [(9, 35, 100_000), (9, 45, 104_000), (10, 30, 103_000), (13, 5, 102_000)]
    ]
    arena = HistoricalReplayArena({SYMBOL: "平安银行"}, bars, "5m")
    hub = arena.hub
    assert hub.get_klines(SYMBOL, "1m") == [bars[0].to_dict()]
    assert hub.get_klines(SYMBOL, "15m")[0]["volume"] == 100
    arena.advance()
    merged = hub.get_klines(SYMBOL, "15m")[0]
    assert (merged["open"], merged["high"], merged["low"], merged["close"], merged["volume"]) == (10, 10.45, 9.95, 10.42, 200)
    assert hub.build_l2_snapshot(SYMBOL)["chart_bars"]["15m"] == merged

    arena.advance()
    arena.advance()
    hourly = hub.get_klines(SYMBOL, "1h")
    assert [(bar["time"], bar["volume"]) for bar in hourly] == [
        (china_stamp(26, 10, 30), 300),
        (china_stamp(26, 14, 0), 100),
    ]
    assert hub.get_klines(SYMBOL, "1d")[0]["volume"] == 400


def test_chart_history_prefers_cached_periods_and_aggregates_only_completed_bars(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(terminal, "DATA_DIR", tmp_path)
    monkeypatch.setattr(terminal, "bundled_history_path", lambda: None)
    cache = tmp_path / "replay" / "sina.sqlite3"
    with closing(HistoryStore(cache).connect()) as db, db:
        rows = [
            ("5m", SYMBOL, china_stamp(26, 9, minute), 100_000, 110_000 + minute, 90_000, 100_000 + minute, 100)
            for minute in range(35, 60, 5)
        ]
        rows[0:0] = [
            ("15m", SYMBOL, china_stamp(26, 9, 45), 101_000, 108_000, 99_000, 105_000, 275),
            ("5m", SYMBOL, china_stamp(26, 10, 0), 100_000, 111_000, 89_000, 105_000, 150),
            ("5m", SYMBOL, china_stamp(26, 10, 5), 105_000, 112_000, 90_000, 101_000, 200),
            ("1d", SYMBOL, china_stamp(26, 15, 0), 100_000, 112_000, 89_000, 101_000, 950),
        ]
        db.executemany("INSERT INTO bars VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    # This read-only route does not need the simulator lifespan, which advances the shared demo arena.
    with closing(TestClient(terminal.app)) as client:
        path = f"/api/history/chart/{SYMBOL}"
        quarter = client.get(path, params={"interval": "15m", "before": china_stamp(26, 10, 0)}).json()["bars"]
        assert [(bar["time"], bar["end_time"], bar["volume"]) for bar in quarter] == [
            (china_stamp(26, 9, 30), china_stamp(26, 9, 45), 275),
            (china_stamp(26, 9, 45), china_stamp(26, 10, 0), 350),
        ]
        half = client.get(path, params={"interval": "30m", "before": china_stamp(26, 10, 30)}).json()["bars"]
        assert len(half) == 1
        assert tuple(half[0][field] for field in ("open", "high", "low", "close", "volume")) == (10, 11.1, 8.9, 10.5, 650)
        assert client.get(path, params={"interval": "1d", "before": china_stamp(26, 14, 59)}).json()["bars"] == []
        daily = client.get(path, params={"interval": "1d", "before": china_stamp(26, 15, 0)}).json()["bars"]
        assert (daily[0]["time"], daily[0]["end_time"]) == (china_stamp(26, 0, 0), china_stamp(26, 15, 0))
        assert client.get("/api/history/chart/510300.SH?interval=1d").json()["bars"] == []


def test_first_chart_request_loads_bundled_history_into_new_profile(tmp_path: Path, monkeypatch) -> None:
    profile = tmp_path / "first-profile"
    seed = tmp_path / "bundled.sqlite3"
    monkeypatch.setattr(terminal, "DATA_DIR", profile)
    monkeypatch.setattr(terminal, "bundled_history_path", lambda: seed)
    end = china_stamp(26, 15, 0)
    with closing(HistoryStore(seed).connect()) as db, db:
        db.execute("INSERT INTO instruments VALUES (?, ?)", (SYMBOL, SYMBOL))
        db.execute("INSERT INTO bars VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                   ("1d", SYMBOL, end, 100_000, 101_000, 99_000, 100_500, 200))

    assert not profile.exists()
    with closing(TestClient(terminal.app)) as client:
        response = client.get(f"/api/history/chart/{SYMBOL}", params={"interval": "1d", "before": end})
        assert response.status_code == 200
        assert [(bar["end_time"], bar["close"]) for bar in response.json()["bars"]] == [(end, 10.05)]
    assert (profile / "replay" / "sina.sqlite3").is_file()
