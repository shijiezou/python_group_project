from datetime import datetime
from types import SimpleNamespace

from src.bots.historical_replay import HistoricalReplayArena
from src.market_data.history import CHINA_TIME, HistoricalBar
from src.market_data.hub import EV_TRADE_EXEC, LONG_KLINE_INTERVALS, MarketDataHub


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
