"""JSON state accompanying the order-book snapshot: strategies, costs and simulation state."""

from collections import deque
from dataclasses import asdict

from src.bots.simulation_agents import PoissonRegimeSpec
from src.strategies.live_manager import LiveStrategyInstance, OrderRecord, PositionCostTracker


def capture_terminal_state(state) -> dict:
    arena = state.demo_arena
    manager = arena.live_manager
    manager.ingest_hub_trades(arena)
    strategies = []
    for strategy in manager.strategies.values():
        data = asdict(strategy)
        data.update(active_oids=sorted(strategy.active_oids), px_history=list(strategy.px_history),
                    pnl_sparkline=list(strategy.pnl_sparkline))
        strategies.append(data)
    scheduler = arena.flow_scheduler
    flow = arena.market_flow
    adapter = arena.live_iso_adapter
    return {
        "sim_speed": state.sim_speed, "poisson_mode": state.poisson_mode,
        "manager": {"seq_counter": manager._seq_counter, "strategies": strategies,
            "orders": [asdict(order) for order in manager.order_records.values()],
            "history": list(manager.order_history_ids), "fills": list(manager.trade_blotter),
            "marks": {symbol: list(marks) for symbol, marks in manager.kline_marks.items()},
            "costs": [[account, symbol, asdict(cost)] for (account, symbol), cost in manager.account_cost_trackers.items()],
            "oid_to_strategy": manager.oid_to_strategy},
        "rng": arena.rng.getstate(),
        "scheduler": {key: value for key, value in vars(scheduler).items() if key not in ("_rng", "_forced_regime")},
        "scheduler_rng": scheduler._rng.getstate(),
        "forced_regime": asdict(scheduler._forced_regime) if scheduler._forced_regime else None,
        "trend_windows": [list(bot.px_window) for bot in arena.trend_bots],
        "reversion_anchors": [bot.anchor_px for bot in arena.rev_bots],
        "adapter": {"oid_seq": adapter._oid_seq, "now_ns": adapter._now_ns,
            "history": {symbol: list(prices) for symbol, prices in adapter._history.items()},
            "adjusted_history": {symbol: list(prices) for symbol, prices in adapter._adj_history.items()}},
        "flow": {key: getattr(flow, key) for key in ("sectors", "market", "regime", "remaining", "marks", "signals")} if flow else None,
        "flow_rng": flow.rng.getstate() if flow else None,
    }


def restore_terminal_state(state, data: dict) -> None:
    arena = state.demo_arena
    manager = arena.live_manager
    manager.reset_for_new_arena()
    saved = data["manager"]
    manager._seq_counter = saved["seq_counter"]
    manager.order_records = {row["order_id"]: OrderRecord(**row) for row in saved["orders"]}
    for raw in saved["strategies"]:
        strategy = dict(raw)
        strategy["active_oids"] = set(strategy["active_oids"])
        strategy["px_history"] = deque(strategy["px_history"], maxlen=240)
        strategy["pnl_sparkline"] = deque(strategy["pnl_sparkline"], maxlen=60)
        strategy["cost_tracker"] = PositionCostTracker(**strategy["cost_tracker"])
        instance = LiveStrategyInstance(**strategy)
        if "entry_order_id" not in raw and instance.template == "tp_sl_guard":
            # Older snapshots only encoded the linked order in the generated name.
            prefix = "止盈止损盯盘 · #"
            suffix = instance.name.removeprefix(prefix)
            if instance.name.startswith(prefix) and suffix.isdecimal():
                entry = manager.order_records.get(int(suffix))
                if (entry and entry.source_type == "MANUAL" and entry.account_id == instance.account_id
                        and entry.symbol == instance.symbol):
                    instance.entry_order_id = entry.order_id
        manager.strategies[instance.strategy_id] = instance
    manager.sync_attached_guards()
    manager.order_history_ids.extend(saved["history"])
    manager.trade_blotter.extend(saved["fills"])
    manager.kline_marks = {symbol: deque(marks, maxlen=80) for symbol, marks in saved["marks"].items()}
    manager.account_cost_trackers = {(account, symbol): PositionCostTracker(**cost) for account, symbol, cost in saved["costs"]}
    manager.oid_to_strategy = {int(oid): owner for oid, owner in saved["oid_to_strategy"].items()}
    arena.rng.setstate(_tuples(data["rng"]))
    for key, value in data["scheduler"].items():
        setattr(arena.flow_scheduler, key, value)
    arena.flow_scheduler._rng.setstate(_tuples(data["scheduler_rng"]))
    arena.flow_scheduler._forced_regime = PoissonRegimeSpec(**data["forced_regime"]) if data["forced_regime"] else None
    for bot, window in zip(arena.trend_bots, data["trend_windows"], strict=True):
        bot.px_window.clear()
        bot.px_window.extend(window)
    for bot, anchor in zip(arena.rev_bots, data["reversion_anchors"], strict=True):
        bot.anchor_px = anchor
    adapter = arena.live_iso_adapter
    adapter._oid_seq = data["adapter"]["oid_seq"]
    adapter._now_ns = data["adapter"]["now_ns"]
    adapter._history = {symbol: deque(prices, maxlen=4096) for symbol, prices in data["adapter"]["history"].items()}
    adapter._adj_history = {symbol: deque(prices, maxlen=4096) for symbol, prices in data["adapter"]["adjusted_history"].items()}
    if data["flow"] is not None:
        for key, value in data["flow"].items():
            setattr(arena.market_flow, key, value)
        arena.market_flow.rng.setstate(_tuples(data["flow_rng"]))
    state.sim_speed = data["sim_speed"]
    state.poisson_mode = data["poisson_mode"]
    state.sim_running = False


def _tuples(value):
    return tuple(_tuples(item) for item in value) if isinstance(value, list) else value
