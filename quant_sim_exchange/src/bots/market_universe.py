"""Build the live simulation universe from offline closing marks."""

from contextlib import closing
from pathlib import Path
import sqlite3

from src.bots.simulation_agents import DEFAULT_SYMBOLS, SymbolSpec
from src.core.fixed_point import PRICE_SCALE


def market_universe(seed_path: Path | None) -> tuple[SymbolSpec, ...]:
    if seed_path is None:
        return DEFAULT_SYMBOLS

    with closing(sqlite3.connect(seed_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""
            SELECT i.symbol, i.name, (
                SELECT close FROM bars WHERE period='1d' AND symbol=i.symbol ORDER BY ts DESC LIMIT 1
            ) FROM instruments i ORDER BY i.symbol
        """).fetchall()
    specs = {spec.symbol: spec for spec in DEFAULT_SYMBOLS}
    for symbol, name, close in rows:
        if close is None:
            continue
        step = PRICE_SCALE // 100
        close = max(step, round(close / step) * step)
        cage = max(26 * step, close // (4 * step) * step)
        specs[symbol] = SymbolSpec(symbol, name, close, max(step, close - cage), close + cage, step)
    return tuple(specs.values())
