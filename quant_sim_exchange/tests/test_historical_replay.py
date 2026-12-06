from datetime import date, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from src.bots.historical_replay import HistoricalReplayArena
from src.core.models import OrderType, Side, TimeInForce
from src.market_data import history
from src.strategies.builtin_strategies import IsomorphicStrategy
from src.terminal import app as terminal


DAY = date(2026, 11, 30)
SYMBOLS = ["000001.SZ", "600519.SH"]


def fixture_bars(symbol: str) -> list[history.HistoricalBar]:
    base = 120_000 if symbol == SYMBOLS[0] else 15_000_000
    return [
        history.HistoricalBar(
            symbol, int(datetime(2026, 11, 30, 9, minute, tzinfo=history.CHINA_TIME).timestamp()),
            base + shift, base + shift + 200, base + shift - 100, base + shift, 10_000,
        )
        for minute, shift in [(35, 0), (40, 1_000), (45, 2_000)]
    ]


def test_history_api_replay_order_and_market_switch(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(terminal, "DATA_DIR", tmp_path)
    monkeypatch.setattr(history, "fetch_sina", lambda symbol, *_: (symbol, fixture_bars(symbol)))
    selection = {"symbols": SYMBOLS, "period": "5m", "start": DAY.isoformat(), "end": DAY.isoformat()}
    with TestClient(terminal.app) as client:
        demo_id = client.get("/api/symbols").json()["market_id"]
        download = client.post("/api/history/download", json=selection)
        assert download.status_code == 200
        assert all(item["bars"] == 3 for item in download.json()["series"])
        replay = client.post("/api/replay/start", json=selection)
        assert replay.status_code == 200
        replay_id = replay.json()["market_id"]
        try:
            market = client.get("/api/symbols").json()
            assert [item["symbol"] for item in market["symbols"]] == SYMBOLS
            assert market["replay"]["position"] == 1
            assert not market["sim_running"]
            symbol = SYMBOLS[0]
            candle = fixture_bars(symbol)[0].to_dict()
            assert client.get(f"/api/klines/{symbol}").json()["bars"] == [candle]
            with client.websocket_connect(f"/ws/market?symbol={symbol}") as ws:
                snapshot = ws.receive_json()
            assert snapshot["market_id"] == replay_id
            assert snapshot["historical_bar"] == candle
            assert snapshot["sim_last_price"] is None
            order = {
                "symbol": symbol, "side": "BUY", "price": snapshot["asks"][0]["price"], "qty": 100,
                "market_id": replay_id,
            }
            assert client.post("/api/order", json={**order, "market_id": demo_id}).status_code == 409
            placed = client.post("/api/order", json=order)
            assert placed.json()["status"] == "FILLED"
            assert placed.json()["snapshot"]["historical_bar"] == candle
            assert placed.json()["snapshot"]["sim_last_price"] == order["price"]
            result = client.post("/api/replay/step").json()
            assert result["replay"]["position"] == 2
            candles = client.get(f"/api/klines/{symbol}").json()["bars"]
            assert candles == [bar.to_dict() for bar in fixture_bars(symbol)[:2]]
            assert client.get("/api/reconcile").json()["passed"]
        finally:
            client.post("/api/replay/stop")
        assert client.get("/api/symbols").json()["replay"] is None


class ProbeStrategy(IsomorphicStrategy):
    def __init__(self) -> None:
        self.seen = []
        self.fills = []

    def on_tick(self, ctx, tick) -> None:
        self.seen.append((tick.ts_ns, tick.last_px_tick))
        if len(self.seen) == 1:
            ctx.submit_order(tick.symbol, Side.BUY, OrderType.LIMIT, tick.ask_px_tick, 100, TimeInForce.IOC)

    def on_fill(self, ctx, symbol, side, price_tick, qty, fee_micro, ts_ns) -> None:
        self.fills.append((symbol, side, qty, ctx.now_ns(), ts_ns))


def test_trusted_strategy_gets_only_completed_bars_and_its_own_simulated_fills() -> None:
    symbol = SYMBOLS[0]
    strategy = ProbeStrategy()
    bars = fixture_bars(symbol)
    arena = HistoricalReplayArena({symbol: symbol}, bars, "5m", strategy)
    assert strategy.seen == [(bars[0].ts * 1_000_000_000, bars[0].close)]
    assert strategy.fills == [(symbol, Side.BUY, 100, arena.ts_ns, arena.ts_ns)]
    arena.advance()
    assert strategy.seen[-1] == (bars[1].ts * 1_000_000_000, bars[1].close)
    assert arena.reconcile().passed
