"""Independent resting limit orders for the game exchange."""

from dataclasses import dataclass
from random import Random

from src.bots.simulation_agents import MultiAgentExchangeArena
from src.core.fixed_point import cash_from_str
from src.core.models import OrderType, Side, STPMode, TimeInForce


RESTING_ACCOUNTS = (96, 97, 98)


@dataclass(frozen=True)
class QuoteBatch:
    anchor: int
    depth: float
    expires_ns: int
    order_ids: tuple[int, ...]


class RestingLiquidity:
    def __init__(self, arena: MultiAgentExchangeArena, seed: int) -> None:
        self.rng = Random(seed ^ 0xB00C)
        self.batches: dict[tuple[int, int], QuoteBatch] = {}
        for account in RESTING_ACCOUNTS:
            arena.exchange.deposit_cash(account, cash_from_str("150000000"))
            for sid in range(len(arena.specs)):
                arena.exchange.deposit_security(account, sid, 200_000)

    def refresh(
        self, arena: MultiAgentExchangeArena, references: dict[int, int], ts_ns: int,
        *, depth_scale: float = 1.0, force: bool = False,
    ) -> None:
        exchange = arena.exchange
        depth = max(0.15, min(1.0, depth_scale))
        reach = round(64 * (0.5 + depth / 2))
        for symbol, spec in arena.specs.items():
            sid = exchange.sym_to_id[symbol]
            reference = references.get(sid)
            if reference is None:
                reference = exchange.snapshot_l2(sid, 1)["last_price_tick"] or spec.ref_px_tick
            tick = spec.tick_step
            anchor = round(reference / tick) * tick
            for account in RESTING_ACCOUNTS:
                key = (account, sid)
                batch = self.batches.get(key)
                if (batch and not force and batch.depth == depth and ts_ns < batch.expires_ns
                        and abs(anchor - batch.anchor) < 8 * tick):
                    continue
                if batch:
                    for order_id in batch.order_ids:
                        exchange.cancel_order(order_id, ts_ns)
                order_ids = []
                for side, sign in ((Side.BUY, -1), (Side.SELL, 1)):
                    for distance in range(8, reach + 1):
                        price = anchor + sign * distance * tick
                        if not spec.lower_px_tick <= price <= spec.upper_px_tick:
                            continue
                        if self.rng.random() >= 0.52 * depth:
                            continue
                        lots = min(14, int(self.rng.paretovariate(1.9) * (1 + distance / 36) * depth))
                        qty = 100 * max(1, lots)
                        order_id = arena.next_order_id()
                        rc = exchange.submit_order(
                            order_id, account, sid, int(side), int(OrderType.POST_ONLY), int(TimeInForce.GTC),
                            price, qty, int(STPMode.CANCEL_OLDEST), ts_ns,
                        )
                        if rc in (1, 2):
                            order_ids.append(order_id)
                expires_ns = ts_ns + self.rng.randint(1_000_000_000, 3_000_000_000)
                self.batches[key] = QuoteBatch(anchor, depth, expires_ns, tuple(order_ids))

    def snapshot(self) -> tuple:
        return self.batches.copy(), self.rng.getstate()

    def restore(self, state: tuple) -> None:
        batches, rng_state = state
        self.batches = batches.copy()
        self.rng.setstate(rng_state)
