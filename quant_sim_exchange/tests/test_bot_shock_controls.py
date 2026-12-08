"""The configured order book and the matched shock experiment share the same mechanics."""

from datetime import date, datetime

from fastapi.testclient import TestClient

from src.market_data import history
from src.terminal import app as terminal


DAY = date(2026, 11, 30)
SYMBOLS = ["000001.SZ", "600519.SH"]


def test_paused_replay_requotes_with_exact_settings_and_shock_quantity(tmp_path, monkeypatch):
    _cache_fixture(tmp_path, monkeypatch)
    monkeypatch.delenv("SIMEX_REPLAY_STRATEGY", raising=False)
    with TestClient(terminal.app) as client:
        synthetic = client.get("/api/bots/settings").json()
        selection = {"symbols": SYMBOLS, "period": "5m", "start": DAY.isoformat(), "end": DAY.isoformat()}
        replay = client.post("/api/replay/start", json=selection).json()
        try:
            assert not replay["sim_running"]
            settings = {
                "market_id": replay["market_id"], "quote_levels": 3, "quote_qty": 150,
                "shock_qty": 30, "fixed_quote_qty": True,
            }
            assert client.post("/api/bots/settings", json={**settings, "market_id": synthetic["market_id"]}).status_code == 409
            assert client.post("/api/bots/settings", json={**settings, "quote_levels": 11}).status_code == 422
            response = client.post("/api/bots/settings", json=settings)
            assert response.status_code == 200
            symbol = SYMBOLS[0]
            snapshot = client.get(f"/api/snapshot/{symbol}").json()
            assert [row["qty"] for row in snapshot["bids"]] == [150] * 3
            assert [row["qty"] for row in snapshot["asks"]] == [150] * 3
            shock = {"market_id": replay["market_id"], "symbol": symbol, "side": "BUY"}
            result = client.post("/api/shock", json=shock).json()
            assert result["filled_qty"] == 8 * 30
            assert result["post_shock_snapshot"]["historical_bar"] == snapshot["historical_bar"]
            assert result["reconciliation"]["passed"]
            assert client.post("/api/bots/settings", json={**settings, "shock_qty": 0}).status_code == 200
            assert client.post("/api/shock", json=shock).status_code == 409
        finally:
            client.post("/api/replay/stop")
        assert client.get("/api/bots/settings").json()["bot_settings"] == synthetic["bot_settings"]


def test_shock_comparison_changes_dose_only_and_reports_realized_volume(tmp_path, monkeypatch):
    _cache_fixture(tmp_path, monkeypatch)
    payload = {
        "symbols": SYMBOLS, "period": "5m", "strategy": "dual_ma",
        "window": {"start": DAY.isoformat(), "end": DAY.isoformat()},
        "quote_levels": 3, "quote_qty": 120, "shock_every": 2, "strengths": [0, 10, 300],
    }
    with TestClient(terminal.app) as client:
        active_before = client.get("/api/bots/settings").json()
        response = client.post("/api/backtest/history/shock-compare", json=payload)
        assert response.status_code == 200, response.text
        report = response.json()
        windows = report["windows"]
        assert report["symbols"] == SYMBOLS
        assert report["shock_experiment"] == {"quote_levels": 3, "quote_qty": 120, "shock_every": 2, "orders_per_sweep": 8}
        assert [row["shock_sweeps"] for row in windows] == [0, 4, 4]
        assert [row["shock_filled_qty"] for row in windows] == [0, 4 * 8 * 10, 4 * 3 * 120]
        assert all(row["steps"] == 4 and row["cash_drift_micro"] == 0 for row in windows)
        assert len({(row["actual_start"], row["actual_end"]) for row in windows}) == 1
        assert client.post("/api/backtest/history/shock-compare", json=payload).json() == report
        assert client.post("/api/backtest/history/shock-compare", json={**payload, "strengths": [0, 0]}).status_code == 422
        assert client.post("/api/backtest/history/shock-compare", json={**payload, "shock_every": 5}).status_code == 422
        assert client.get("/api/bots/settings").json() == active_before


def _cache_fixture(tmp_path, monkeypatch):
    def fetch(symbol, *_):
        price = 120_000 if symbol == SYMBOLS[0] else 14_000_000
        bars = []
        for minute in (35, 40, 45, 50):
            stamp = datetime(DAY.year, DAY.month, DAY.day, 9, minute, tzinfo=history.CHINA_TIME)
            bars.append(history.HistoricalBar(symbol, int(stamp.timestamp()), price, price, price, price, 50_000))
        return symbol, bars

    monkeypatch.setattr(history, "fetch_sina", fetch)
    monkeypatch.setattr(terminal, "DATA_DIR", tmp_path)
    monkeypatch.setattr(terminal, "bundled_history_path", lambda: None)
    terminal.history_store().download(SYMBOLS, "5m", DAY, DAY)
