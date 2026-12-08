"""Correlated synthetic quote anchors and institutional order flow."""

from __future__ import annotations

import random

from src.core.models import OrderType, Side, STPMode, TimeInForce
from src.market_data.catalog import STOCK_SECTORS


class BroadMarketFlow:
    """Persistent market and sector factors drive IOC orders on the shared book."""

    ACCOUNT_ID = 98

    def __init__(self, specs, seed: int) -> None:
        self.specs = tuple(specs)
        self.rng = random.Random(seed + 11)
        self.sector_by_sid = tuple(STOCK_SECTORS.get(spec.symbol, "指数基金") for spec in self.specs)
        self.sectors = dict.fromkeys(self.sector_by_sid, 0.0)
        self.market = 0.0
        self.regime = 0
        self.remaining = 0
        self.marks = [spec.ref_px_tick for spec in self.specs]
        self.signals = [0.0] * len(self.specs)

    def advance(self, exchange) -> dict[int, int]:
        if self.remaining == 0:
            self.regime = self.rng.choices((-1, 0, 1), (1, 2, 1))[0]
            self.remaining = self.rng.randint(20, 100)
        self.remaining -= 1
        self.market = 0.91 * self.market + 0.14 * self.regime + self.rng.gauss(0, 0.24)
        for sector in self.sectors:
            self.sectors[sector] = 0.87 * self.sectors[sector] + self.rng.gauss(0, 0.30)

        for sid, spec in enumerate(self.specs):
            step = spec.tick_step
            mid = self.marks[sid]
            last = exchange.snapshot_l2(sid, 1)["last_price_tick"]
            pressure = max(-4, min(4, (last - mid) / step)) if last else 0
            signal = self.market + 0.65 * self.sectors[self.sector_by_sid[sid]]
            self.signals[sid] = signal
            change = (
                signal * 0.00016 * mid + self.rng.gauss(0, 0.7 * step)
                + pressure * 0.12 * step + 0.001 * (spec.ref_px_tick - mid)
            )
            margin = 18 * step
            self.marks[sid] = max(
                spec.lower_px_tick + margin,
                min(spec.upper_px_tick - margin, round((mid + change) / step) * step),
            )
        return dict(enumerate(self.marks))

    def submit(self, exchange, next_order_id, ts_ns: int, depth_scale: float) -> None:
        for sid in self.rng.sample(range(len(self.specs)), max(1, len(self.specs) // 8)):
            buy_probability = min(0.9, max(0.1, 0.5 + 0.16 * self.signals[sid]))
            side = Side.BUY if self.rng.random() < buy_probability else Side.SELL
            qty = 100 * max(1, round(self.rng.randint(1, 9) * depth_scale))
            exchange.submit_order(
                next_order_id(), self.ACCOUNT_ID, sid, int(side),
                int(OrderType.MARKET_5LVL_IOC), int(TimeInForce.IOC),
                0, qty, int(STPMode.CANCEL_OLDEST), ts_ns,
            )

    def status(self) -> dict:
        return {
            "phase": {-1: "避险", 0: "均衡", 1: "风险偏好"}[self.regime],
            "sectors": len(self.sectors),
            "counterparty_accounts": len(self.specs) * 4 + 2,
        }
