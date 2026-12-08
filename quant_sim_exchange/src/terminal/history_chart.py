"""Read-only chart API. The standalone app can serve an already running terminal."""

import time
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, FastAPI, Path, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware

from src.market_data.history import SOURCE, HistoryStore, bundled_history_path
from src.storage.data_paths import data_directory


router = APIRouter()


def chart_history_store() -> HistoryStore:
    return HistoryStore(data_directory() / "replay" / "sina.sqlite3", seed_path=bundled_history_path())


@router.get("/api/history/chart/{symbol}")
def get_chart_history(
    symbol: Annotated[str, Path(pattern=r"^\d{6}\.(SZ|SH)$")],
    interval: Literal["15m", "30m", "1h", "1d"],
    store: Annotated[HistoryStore, Depends(chart_history_store)],
    before: Annotated[int | None, Query(ge=0)] = None,
    limit: Annotated[int, Query(ge=1, le=600)] = 600,
) -> dict:
    now = int(time.time())
    end = now if before is None else min(before, now)
    return {
        "symbol": symbol,
        "interval": interval,
        "source": SOURCE,
        "bars": store.chart_bars(symbol, interval, end, limit),
    }


app = FastAPI(title="SIMEX Local Chart History", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(
    CORSMiddleware, allow_origins=["http://localhost:8765", "http://127.0.0.1:8765"], allow_methods=["GET"],
)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
app.include_router(router)
