"""Live Strategy Trading, Execution Blotter & Real-Time Market-Watch Manager.

Powers interactive strategy trading directly inside the Live Simulated Trading Terminal:
1. Built-in Live Quantitative Bot Templates:
   - `dual_ma`: Dual Moving Average Crossover Trend Bot
   - `grid_maker`: Multi-Level Passive Grid Market-Making Bot
   - `rsi_reversion`: Wilder RSI Oversold/Overbought Mean-Reversion Bot
   - `twap_exec`: Institutional Time-Weighted Average Price (TWAP) Order Slicer
   - `tp_sl_guard`: Conditional Take-Profit / Stop-Loss OCO Position Guard
2. Per-Order & Per-Strategy Attribution:
   - Tracks exact resting `order_id`s, executed fills, fees, realized & unrealized PnL,
     live indicator signal strings, rolling PnL sparklines, and K-line `B`/`S` markers.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import time
from typing import Any

import numpy as np

from src.core.fixed_point import (
    CASH_PER_PRICE_TICK,
    CASH_SCALE,
    PRICE_SCALE,
    calc_fee_micro,
    calc_notional_micro,
    price_from_str,
)
from src.core.models import OrderType, Side, STPMode, TimeInForce


STRATEGY_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "dual_ma",
        "name": "双均线趋势跟踪",
        "badge": "CTA 趋势",
        "desc": "实时计算快慢均线差值，金叉突破阈值主动买入，死叉自动止盈平仓",
    },
    {
        "id": "grid_maker",
        "name": "盘口区间网格做市",
        "badge": "高频网格",
        "desc": "围绕盘口中枢双边对称铺设 Post-Only 限价网格，自动高抛低吸赚取价差",
    },
    {
        "id": "rsi_reversion",
        "name": "RSI 超买超卖回归",
        "badge": "均值回归",
        "desc": "监控实时 Wilder RSI 指标，超卖区逢低吸纳、超买区分批派发",
    },
    {
        "id": "twap_exec",
        "name": "TWAP 算法匀速拆单",
        "badge": "算法执行",
        "desc": "将大额母单按设定时间步长均匀拆分为小额子单执行，降低盘口冲击滑点",
    },
    {
        "id": "tp_sl_guard",
        "name": "条件止盈止损盯盘",
        "badge": "风控盯盘",
        "desc": "毫秒级盯盘最新成交价，触及止盈价或止损保护价时立即触发五档市价平仓",
    },
]


@dataclass(slots=True)
class OrderRecord:
    order_id: int
    account_id: int
    symbol: str
    side: str
    order_type: str
    tif: str
    price_tick: int
    qty: int
    filled_qty: int
    status: str
    source_type: str       # "MANUAL" | "STRATEGY"
    source_label: str      # "手动交易" or strategy name
    strategy_id: str | None
    created_ts_sec: int
    stp_mode: str = "CANCEL_OLDEST"

    @property
    def can_amend(self) -> bool:
        return (self.source_type == "MANUAL" and self.tif == "GTC"
                and self.order_type in ("LIMIT", "POST_ONLY")
                and self.status in ("ACCEPTED", "PARTIALLY_FILLED"))


@dataclass(slots=True)
class PositionCostTracker:
    net_qty: int = 0
    avg_cost_tick: int = 0
    realized_pnl_micro: int = 0

    def on_fill(self, side: str, price_tick: int, qty: int, fee_micro: int) -> int:
        """Update weighted average cost & return realized PnL delta (in micro-CNY) for this fill."""
        realized_delta = -fee_micro
        if side == "BUY":
            if self.net_qty >= 0:
                total_cost = self.net_qty * self.avg_cost_tick + qty * price_tick
                self.net_qty += qty
                self.avg_cost_tick = total_cost // max(1, self.net_qty)
            else:
                cover = min(qty, -self.net_qty)
                realized_delta += cover * (self.avg_cost_tick - price_tick) * CASH_PER_PRICE_TICK
                self.net_qty += qty
                if self.net_qty > 0:
                    self.avg_cost_tick = price_tick
                elif self.net_qty == 0:
                    self.avg_cost_tick = 0
        else:
            if self.net_qty > 0:
                closed = min(qty, self.net_qty)
                realized_delta += closed * (price_tick - self.avg_cost_tick) * CASH_PER_PRICE_TICK
                self.net_qty -= qty
                if self.net_qty == 0:
                    self.avg_cost_tick = 0
                elif self.net_qty < 0:
                    self.avg_cost_tick = price_tick
            else:
                total_short = (-self.net_qty) * self.avg_cost_tick + qty * price_tick
                self.net_qty -= qty
                self.avg_cost_tick = total_short // max(1, -self.net_qty)

        self.realized_pnl_micro += realized_delta
        return realized_delta


@dataclass
class LiveStrategyInstance:
    strategy_id: str
    name: str
    template: str
    symbol: str
    account_id: int
    params: dict[str, Any]
    status: str = "RUNNING"  # "RUNNING" | "PAUSED" | "COMPLETED" | "TRIGGERED" | "STOPPED"
    created_at: float = field(default_factory=time.time)
    step_count: int = 0
    latest_signal: str = "等待下一笔盘口行情触发计算…"
    last_action_text: str = "策略已初始化就绪"

    active_oids: set[int] = field(default_factory=set)
    total_orders: int = 0
    total_fills: int = 0
    cum_buy_qty: int = 0
    cum_sell_qty: int = 0
    total_fees_micro: int = 0
    cost_tracker: PositionCostTracker = field(default_factory=PositionCostTracker)
    px_history: deque[int] = field(default_factory=lambda: deque(maxlen=240))
    pnl_sparkline: deque[float] = field(default_factory=lambda: deque(maxlen=60))
    anchor_px_tick: int = 0
    entry_order_id: int | None = None
    prior_filled_qty: int = 0

    def compute_metrics(self, mark_px_tick: int) -> dict[str, Any]:
        net_q = self.cost_tracker.net_qty
        avg_t = self.cost_tracker.avg_cost_tick
        unreal_micro = 0
        if net_q > 0 and avg_t > 0:
            unreal_micro = net_q * (mark_px_tick - avg_t) * CASH_PER_PRICE_TICK
        elif net_q < 0 and avg_t > 0:
            unreal_micro = (-net_q) * (avg_t - mark_px_tick) * CASH_PER_PRICE_TICK
        tot_micro = self.cost_tracker.realized_pnl_micro + unreal_micro
        return {
            "strategy_id": self.strategy_id,
            "name": self.name,
            "template": self.template,
            "symbol": self.symbol,
            "account_id": self.account_id,
            "status": self.status,
            "params": self.params,
            "entry_order_id": self.entry_order_id,
            "step_count": self.step_count,
            "latest_signal": self.latest_signal,
            "last_action_text": self.last_action_text,
            "active_order_count": len(self.active_oids),
            "active_oids": sorted(self.active_oids)[:12],
            "total_orders": self.total_orders,
            "total_fills": self.total_fills,
            "cum_buy_qty": self.cum_buy_qty,
            "cum_sell_qty": self.cum_sell_qty,
            "net_position_qty": net_q,
            "avg_cost_price": round(avg_t / PRICE_SCALE, 4) if avg_t > 0 else None,
            "mark_price": round(mark_px_tick / PRICE_SCALE, 4),
            "realized_pnl_cny": round(self.cost_tracker.realized_pnl_micro / CASH_SCALE, 2),
            "unrealized_pnl_cny": round(unreal_micro / CASH_SCALE, 2),
            "total_pnl_cny": round(tot_micro / CASH_SCALE, 2),
            "total_fees_cny": round(self.total_fees_micro / CASH_SCALE, 2),
            "pnl_sparkline": list(self.pnl_sparkline),
        }


class LiveStrategyManager:
    """Manages interactive live strategies, manual order/fill blotter, and K-line execution markers."""

    def __init__(self) -> None:
        self._seq_counter: int = 0
        self.strategies: dict[str, LiveStrategyInstance] = {}
        self.oid_to_strategy: dict[int, str] = {}
        self.order_records: dict[int, OrderRecord] = {}
        self.order_history_ids: deque[int] = deque(maxlen=300)
        self.trade_blotter: deque[dict[str, Any]] = deque(maxlen=300)
        self.kline_marks: dict[str, deque[dict[str, Any]]] = {}
        self.account_cost_trackers: dict[tuple[int, str], PositionCostTracker] = {}
        self._hub_frame_cursors: dict[str, int] = {}
        self.journal = None

    def reset_for_new_arena(self) -> None:
        self.strategies.clear()
        self.oid_to_strategy.clear()
        self.order_records.clear()
        self.order_history_ids.clear()
        self.trade_blotter.clear()
        self.kline_marks.clear()
        self.account_cost_trackers.clear()
        self._hub_frame_cursors.clear()

    def seed_account_position_cost(self, account_id: int, symbol: str, qty: int, ref_px_tick: int) -> None:
        key = (account_id, symbol)
        if key not in self.account_cost_trackers:
            self.account_cost_trackers[key] = PositionCostTracker(
                net_qty=qty, avg_cost_tick=ref_px_tick, realized_pnl_micro=0
            )

    def create_strategy(
        self,
        template: str,
        symbol: str,
        account_id: int = 1,
        params: dict[str, Any] | None = None,
        custom_name: str | None = None,
        strategy_id: str | None = None,
    ) -> LiveStrategyInstance:
        valid_ids = {t["id"] for t in STRATEGY_TEMPLATES}
        if template not in valid_ids:
            raise ValueError(f"不支持的策略模板：{template}")

        self._seq_counter += 1
        sid = strategy_id or f"strat_{self._seq_counter}"
        tpl_meta = next(t for t in STRATEGY_TEMPLATES if t["id"] == template)
        p = dict(params or {})

        if template == "dual_ma":
            p.setdefault("fast_window", 5)
            p.setdefault("slow_window", 15)
            p.setdefault("threshold_ticks", 15)
            p.setdefault("order_qty", 300)
            p.setdefault("max_position", 1500)
            if int(p["fast_window"]) >= int(p["slow_window"]):
                raise ValueError("双均线策略要求快线周期严格小于慢线周期")
        elif template == "grid_maker":
            p.setdefault("grid_step_ticks", 200)   # 0.02 CNY for stocks
            p.setdefault("levels_per_side", 3)
            p.setdefault("order_qty", 200)
            p.setdefault("max_inventory", 1800)
        elif template == "rsi_reversion":
            p.setdefault("rsi_period", 12)
            p.setdefault("oversold", 34)
            p.setdefault("overbought", 66)
            p.setdefault("order_qty", 300)
            p.setdefault("max_position", 1500)
        elif template == "twap_exec":
            p.setdefault("side", "BUY")
            p.setdefault("total_qty", 1500)
            p.setdefault("slice_qty", 300)
            p.setdefault("interval_steps", 2)
        elif template == "tp_sl_guard":
            p.setdefault("close_side", "SELL")
            p.setdefault("qty", 200)
            p.setdefault("take_profit_price", None)
            p.setdefault("stop_loss_price", None)
            if not p.get("take_profit_price") and not p.get("stop_loss_price"):
                raise ValueError("止盈触发价与止损触发价至少需填写一项")

        label = (custom_name or "").strip() or f"{tpl_meta['name']} #{self._seq_counter}"
        inst = LiveStrategyInstance(
            strategy_id=sid,
            name=label,
            template=template,
            symbol=symbol,
            account_id=int(account_id),
            params=p,
        )
        self.strategies[sid] = inst
        if self.journal is not None:
            self.journal.record_strategy(inst)
        return inst

    def register_order(
        self,
        order_id: int,
        account_id: int,
        symbol: str,
        side: str,
        order_type: str,
        tif: str,
        price_tick: int,
        qty: int,
        status_code: int,
        ts_ns: int,
        strategy_id: str | None = None,
        stp_mode: str = "CANCEL_OLDEST",
    ) -> None:
        status_map = {
            1: "ACCEPTED",
            2: "PARTIALLY_FILLED",
            3: "FILLED",
            4: "CANCELED",
        }
        st_label = status_map.get(status_code, f"REJECTED_{status_code}")
        strat = self.strategies.get(strategy_id) if strategy_id else None
        rec = OrderRecord(
            order_id=order_id,
            account_id=account_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            tif=tif,
            price_tick=price_tick,
            qty=qty,
            filled_qty=qty if status_code == 3 else 0,
            status=st_label,
            source_type="STRATEGY" if strat else "MANUAL",
            source_label=strat.name if strat else "手动委托",
            strategy_id=strategy_id,
            created_ts_sec=max(1, int(ts_ns // 1_000_000_000)),
            stp_mode=stp_mode,
        )
        self.order_records[order_id] = rec
        if self.journal is not None:
            self.journal.record_order(asdict(rec), status_code, ts_ns)
        self.order_history_ids.appendleft(order_id)
        if strat is not None:
            self.oid_to_strategy[order_id] = strat.strategy_id
            strat.total_orders += 1
            if status_code in (1, 2):
                strat.active_oids.add(order_id)

    def ingest_hub_trades(self, arena: Any) -> None:
        """Scan newly appended MarketDataHub frames to attribute fills & K-line markers."""
        ex = arena.exchange
        hub = arena.hub
        for sym, ring in hub._rings.items():
            last_seq = self._hub_frame_cursors.get(sym, 0)
            if ring.latest_seq <= last_seq:
                continue
            frames = ring.get_range(last_seq + 1)
            if frames is None:
                frames = list(ring.frames)
            self._hub_frame_cursors[sym] = ring.latest_seq

            for frm in frames:
                ftype = frm.get("type")
                if ftype == "BOOK_DELTA" and frm.get("action") == "CANCEL":
                    c_oid = int(frm.get("order_id", 0))
                    if c_oid in self.order_records and self.order_records[c_oid].status in ("ACCEPTED", "PARTIALLY_FILLED"):
                        self.order_records[c_oid].status = "CANCELED"
                    sid_owner = self.oid_to_strategy.get(c_oid)
                    if sid_owner and sid_owner in self.strategies:
                        self.strategies[sid_owner].active_oids.discard(c_oid)
                    continue

                if ftype != "TRADE":
                    continue

                t_acc = int(frm["taker_account_id"])
                m_acc = int(frm["maker_account_id"])
                t_oid = int(frm["taker_order_id"])
                m_oid = int(frm["maker_order_id"])
                px_tick = int(frm["price_tick"])
                qty = int(frm["qty"])
                t_side = str(frm["taker_side"])
                m_side = "SELL" if t_side == "BUY" else "BUY"
                ts_sec = max(1, int(frm["ts_ns"] // 1_000_000_000))
                notional = calc_notional_micro(px_tick, qty)

                # Process Taker side & Maker side if human/strategy accounts (#1..#9) or tracked strategy order
                for acc_id, oid, side_s, is_taker in (
                    (t_acc, t_oid, t_side, True),
                    (m_acc, m_oid, m_side, False),
                ):
                    sid_owner = self.oid_to_strategy.get(oid)
                    if not 1 <= acc_id <= 9 and sid_owner is None and oid not in self.order_records:
                        continue

                    fee_ppm = ex.taker_fee_ppm if is_taker else ex.maker_fee_ppm
                    fee_m = calc_fee_micro(notional, fee_ppm)

                    # Update account-level cost basis
                    if (acc_id, sym) not in self.account_cost_trackers:
                        cur_pos = ex.get_sec_available(acc_id, ex.sym_to_id[sym]) + ex.get_sec_frozen(acc_id, ex.sym_to_id[sym])
                        # Reconstruct prior position before this fill
                        prior_pos = cur_pos - qty if side_s == "BUY" else cur_pos + qty
                        spec_ref = arena.specs[sym].ref_px_tick
                        self.account_cost_trackers[(acc_id, sym)] = PositionCostTracker(
                            net_qty=max(0, prior_pos), avg_cost_tick=spec_ref if prior_pos > 0 else 0
                        )
                    realized_m = self.account_cost_trackers[(acc_id, sym)].on_fill(side_s, px_tick, qty, fee_m)

                    # Update order record
                    rec = self.order_records.get(oid)
                    if rec is not None:
                        rec.filled_qty = min(rec.qty, rec.filled_qty + qty)
                        rec.status = "FILLED" if rec.filled_qty >= rec.qty else "PARTIALLY_FILLED"

                    strat = self.strategies.get(sid_owner) if sid_owner else None
                    if strat is not None:
                        strat.total_fills += 1
                        strat.total_fees_micro += fee_m
                        if side_s == "BUY":
                            strat.cum_buy_qty += qty
                        else:
                            strat.cum_sell_qty += qty
                        strat.cost_tracker.on_fill(side_s, px_tick, qty, fee_m)
                        if rec is not None and rec.status == "FILLED":
                            strat.active_oids.discard(oid)

                    src_label = strat.name if strat else (rec.source_label if rec else f"账户#{acc_id}")
                    self.trade_blotter.appendleft(
                        {
                            "seq": frm.get("frame_seq", 0),
                            "time": ts_sec,
                            "order_id": oid,
                            "account_id": acc_id,
                            "symbol": sym,
                            "side": side_s,
                            "role": "Taker" if is_taker else "Maker",
                            "price": round(px_tick / PRICE_SCALE, 4),
                            "qty": qty,
                            "notional_cny": round(notional / CASH_SCALE, 2),
                            "fee_cny": round(fee_m / CASH_SCALE, 4),
                            "realized_pnl_cny": round(realized_m / CASH_SCALE, 2),
                            "source_type": "STRATEGY" if strat else "MANUAL",
                            "source_label": src_label,
                            "strategy_id": sid_owner,
                        }
                    )

                    marks = self.kline_marks.setdefault(sym, deque(maxlen=80))
                    marks.append(
                        {
                            "time": ts_sec,
                            "price": round(px_tick / PRICE_SCALE, 4),
                            "side": side_s,
                            "qty": qty,
                            "tag": "B" if side_s == "BUY" else "S",
                            "is_strategy": strat is not None,
                            "label": src_label,
                            "strategy_id": sid_owner,
                        }
                    )

        self.sync_attached_guards()

    def sync_attached_guards(self) -> None:
        for guard in self.strategies.values():
            if guard.entry_order_id is None or guard.status not in ("RUNNING", "PAUSED"):
                continue
            entry = self.order_records[guard.entry_order_id]
            qty = guard.prior_filled_qty + entry.filled_qty
            previous = guard.params["qty"]
            guard.params["qty"] = qty
            if qty == 0:
                guard.latest_signal = "等待原单成交"
                if entry.status == "CANCELED":
                    guard.status = "STOPPED"
                    guard.latest_signal = "原单已撤销，未成交"
            elif previous == 0:
                guard.latest_signal = "原单已有成交"
            guard.last_action_text = f"保护数量 {qty} 股"

    def _submit_bot_order(
        self,
        arena: Any,
        inst: LiveStrategyInstance,
        side: Side,
        order_type: OrderType,
        tif: TimeInForce,
        price_tick: int,
        qty: int,
        ts_ns: int,
    ) -> int:
        if qty <= 0 or inst.symbol not in arena.exchange.sym_to_id:
            return -1
        sid = arena.exchange.sym_to_id[inst.symbol]
        spec = arena.specs[inst.symbol]
        if order_type != OrderType.MARKET_5LVL_IOC:
            price_tick = max(spec.lower_px_tick, min(spec.upper_px_tick, (price_tick // spec.tick_step) * spec.tick_step))
        else:
            price_tick = 0

        oid = arena.next_order_id()
        rc = arena.exchange.submit_order(
            oid,
            inst.account_id,
            sid,
            int(side),
            int(order_type),
            int(tif),
            int(price_tick),
            int(qty),
            int(STPMode.CANCEL_OLDEST),
            ts_ns,
        )
        otype_name = {
            OrderType.LIMIT: "LIMIT",
            OrderType.MARKET_5LVL_IOC: "MARKET_5LVL_IOC",
            OrderType.POST_ONLY: "POST_ONLY",
        }[order_type]
        tif_name = {TimeInForce.GTC: "GTC", TimeInForce.IOC: "IOC", TimeInForce.FOK: "FOK"}[tif]
        self.register_order(
            order_id=oid,
            account_id=inst.account_id,
            symbol=inst.symbol,
            side="BUY" if side == Side.BUY else "SELL",
            order_type=otype_name,
            tif=tif_name,
            price_tick=price_tick,
            qty=qty,
            status_code=rc,
            ts_ns=ts_ns,
            strategy_id=inst.strategy_id,
        )
        return rc

    def cancel_strategy_orders(self, arena: Any, inst: LiveStrategyInstance, ts_ns: int) -> int:
        canceled = 0
        for oid in list(inst.active_oids):
            if arena.exchange.cancel_order(oid, ts_ns):
                canceled += 1
                if oid in self.order_records:
                    self.order_records[oid].status = "CANCELED"
            inst.active_oids.discard(oid)
        return canceled

    def step_all(self, arena: Any, ts_ns: int) -> None:
        """Advance all RUNNING live strategies on the latest order-book state."""
        self.ingest_hub_trades(arena)
        ex = arena.exchange
        emitted_orders = False

        for inst in list(self.strategies.values()):
            if inst.symbol not in ex.sym_to_id:
                continue
            if inst.entry_order_id is not None and emitted_orders:
                # Earlier strategies in this tick may have filled the entry.
                arena.hub.ingest_from_exchange(emit_snapshots=False)
                self.ingest_hub_trades(arena)
                emitted_orders = False
            sid = ex.sym_to_id[inst.symbol]
            snap = ex.snapshot_l2(sid, 3)
            lpx = arena.mark_price_tick(inst.symbol) if hasattr(arena, "mark_price_tick") else int(snap["last_price_tick"])
            if lpx <= 0:
                lpx = arena.specs[inst.symbol].ref_px_tick

            # Always append sparkline point if running
            if inst.status != "RUNNING":
                continue

            inst.step_count += 1
            inst.px_history.append(lpx)
            bids = snap["bids"]
            asks = snap["asks"]
            best_bid = int(bids[0][0]) if bids else lpx
            best_ask = int(asks[0][0]) if asks else lpx
            spec = arena.specs[inst.symbol]
            step_t = spec.tick_step
            p = inst.params

            if inst.template == "dual_ma":
                fw = int(p["fast_window"])
                sw = int(p["slow_window"])
                thresh = int(p["threshold_ticks"])
                o_qty = int(p["order_qty"])
                max_pos = int(p.get("max_position", o_qty * 4))
                if len(inst.px_history) < sw:
                    inst.latest_signal = f"采样预热中 ({len(inst.px_history)}/{sw} Ticks)"
                else:
                    arr = list(inst.px_history)
                    f_ma = sum(arr[-fw:]) / fw
                    s_ma = sum(arr[-sw:]) / sw
                    diff_ticks = (f_ma - s_ma) / step_t
                    cur_net = inst.cost_tracker.net_qty
                    inst.latest_signal = (
                        f"MA{fw}={f_ma / PRICE_SCALE:.3f} vs MA{sw}={s_ma / PRICE_SCALE:.3f} "
                        f"({diff_ticks:+.1f} 档)"
                    )
                    if (f_ma - s_ma) >= thresh * step_t * 0.1 and cur_net < max_pos and asks:
                        rc = self._submit_bot_order(
                            arena, inst, Side.BUY, OrderType.LIMIT, TimeInForce.IOC, best_ask, o_qty, ts_ns
                        )
                        if rc in (2, 3):
                            inst.last_action_text = f"多头金叉买入 {o_qty} 股 @ {best_ask / PRICE_SCALE:.2f}"
                            emitted_orders = True
                    elif (s_ma - f_ma) >= thresh * step_t * 0.1 and cur_net > 0 and bids:
                        sell_q = min(o_qty, cur_net)
                        rc = self._submit_bot_order(
                            arena, inst, Side.SELL, OrderType.LIMIT, TimeInForce.IOC, best_bid, sell_q, ts_ns
                        )
                        if rc in (2, 3):
                            inst.last_action_text = f"死叉止盈卖出 {sell_q} 股 @ {best_bid / PRICE_SCALE:.2f}"
                            emitted_orders = True

            elif inst.template == "grid_maker":
                g_step = max(step_t, (int(p["grid_step_ticks"]) // step_t) * step_t)
                lvls = max(1, min(5, int(p["levels_per_side"])))
                o_qty = int(p["order_qty"])
                max_inv = int(p.get("max_inventory", o_qty * 6))
                if inst.anchor_px_tick <= 0 or abs(lpx - inst.anchor_px_tick) > lvls * g_step * 2:
                    inst.anchor_px_tick = (lpx // step_t) * step_t

                # Refresh passive grid every 3 steps or if all orders filled
                if inst.step_count % 3 == 1 or not inst.active_oids:
                    self.cancel_strategy_orders(arena, inst, ts_ns)
                    center = ((best_bid + best_ask) // (2 * step_t)) * step_t
                    cur_net = inst.cost_tracker.net_qty
                    placed_b = placed_s = 0
                    for lv in range(1, lvls + 1):
                        if cur_net < max_inv:
                            b_px = center - lv * g_step
                            rc_b = self._submit_bot_order(
                                arena, inst, Side.BUY, OrderType.POST_ONLY, TimeInForce.GTC, b_px, o_qty, ts_ns
                            )
                            if rc_b == 1:
                                placed_b += 1
                        if cur_net > -max_inv and ex.get_sec_available(inst.account_id, sid) >= o_qty:
                            a_px = center + lv * g_step
                            rc_a = self._submit_bot_order(
                                arena, inst, Side.SELL, OrderType.POST_ONLY, TimeInForce.GTC, a_px, o_qty, ts_ns
                            )
                            if rc_a == 1:
                                placed_s += 1
                    emitted_orders = True
                    lo_g = (center - lvls * g_step) / PRICE_SCALE
                    hi_g = (center + lvls * g_step) / PRICE_SCALE
                    inst.latest_signal = f"网格中枢 {center / PRICE_SCALE:.2f} · 区间 [{lo_g:.2f}, {hi_g:.2f}] · 挂买{placed_b}/卖{placed_s}笔"
                    inst.last_action_text = f"刷新双边网格挂单（步长 {g_step / PRICE_SCALE:.2f} 元）"

            elif inst.template == "rsi_reversion":
                period = max(4, int(p["rsi_period"]))
                os_th = float(p["oversold"])
                ob_th = float(p["overbought"])
                o_qty = int(p["order_qty"])
                max_pos = int(p.get("max_position", o_qty * 4))
                if len(inst.px_history) < period + 1:
                    inst.latest_signal = f"RSI 窗口预热中 ({len(inst.px_history)}/{period + 1})"
                else:
                    arr = np.array(list(inst.px_history)[-(period + 1) :], dtype=np.float64)
                    diffs = np.diff(arr)
                    gains = float(np.mean(np.maximum(diffs, 0.0)))
                    losses = float(np.mean(np.maximum(-diffs, 0.0)))
                    rsi = 100.0 if losses < 1e-9 else (100.0 - 100.0 / (1.0 + gains / losses))
                    cur_net = inst.cost_tracker.net_qty
                    inst.latest_signal = f"实时 RSI({period}) = {rsi:.1f}（超卖≤{os_th:.0f} / 超买≥{ob_th:.0f}）"
                    if rsi <= os_th and cur_net < max_pos and asks:
                        rc = self._submit_bot_order(
                            arena, inst, Side.BUY, OrderType.LIMIT, TimeInForce.IOC, best_ask, o_qty, ts_ns
                        )
                        if rc in (2, 3):
                            inst.last_action_text = f"RSI={rsi:.1f} 超卖低吸买入 {o_qty} 股"
                            emitted_orders = True
                    elif rsi >= ob_th and cur_net > 0 and bids:
                        sell_q = min(o_qty, cur_net)
                        rc = self._submit_bot_order(
                            arena, inst, Side.SELL, OrderType.LIMIT, TimeInForce.IOC, best_bid, sell_q, ts_ns
                        )
                        if rc in (2, 3):
                            inst.last_action_text = f"RSI={rsi:.1f} 超买派发卖出 {sell_q} 股"
                            emitted_orders = True

            elif inst.template == "twap_exec":
                side_str = str(p.get("side", "BUY")).upper()
                tot_q = max(100, int(p["total_qty"]))
                sl_q = max(100, int(p["slice_qty"]))
                iv_steps = max(1, int(p["interval_steps"]))
                done_q = inst.cum_buy_qty if side_str == "BUY" else inst.cum_sell_qty
                if done_q >= tot_q:
                    inst.status = "COMPLETED"
                    inst.latest_signal = f"TWAP 拆单执行完毕：累计成交 {done_q}/{tot_q} 股 (100%)"
                    continue
                if (inst.step_count - 1) % iv_steps == 0:
                    child_q = min(sl_q, tot_q - done_q)
                    sd = Side.BUY if side_str == "BUY" else Side.SELL
                    px_t = (best_ask + 2 * step_t) if sd == Side.BUY else (best_bid - 2 * step_t)
                    rc = self._submit_bot_order(
                        arena, inst, sd, OrderType.LIMIT, TimeInForce.IOC, px_t, child_q, ts_ns
                    )
                    if rc in (2, 3):
                        emitted_orders = True
                        inst.last_action_text = f"TWAP 子单{('买入' if sd == Side.BUY else '卖出')} {child_q} 股 @ {px_t / PRICE_SCALE:.2f}"
                done_after = inst.cum_buy_qty if side_str == "BUY" else inst.cum_sell_qty
                pct = min(100.0, 100.0 * done_after / tot_q)
                inst.latest_signal = f"TWAP 进度 {done_after}/{tot_q} 股 ({pct:.0f}%) · 每 {iv_steps} 步拆单 {sl_q} 股"

            elif inst.template == "tp_sl_guard":
                c_side = str(p.get("close_side", "SELL")).upper()
                q_guard = int(p["qty"])
                if q_guard == 0:
                    continue
                tp_px = float(p["take_profit_price"]) if p.get("take_profit_price") else None
                sl_px = float(p["stop_loss_price"]) if p.get("stop_loss_price") else None
                cur_px = lpx / PRICE_SCALE
                tp_txt = f"{tp_px:.2f}" if tp_px is not None else "未设"
                sl_txt = f"{sl_px:.2f}" if sl_px is not None else "未设"
                inst.latest_signal = (
                    f"实时盯盘价 {cur_px:.2f} · 止盈 {tp_txt} / 止损 {sl_txt}"
                )
                hit_tp = hit_sl = False
                if c_side == "SELL":
                    hit_tp = tp_px is not None and cur_px >= tp_px
                    hit_sl = sl_px is not None and cur_px <= sl_px
                else:
                    hit_tp = tp_px is not None and cur_px <= tp_px
                    hit_sl = sl_px is not None and cur_px >= sl_px

                if hit_tp or hit_sl:
                    if inst.entry_order_id is not None:
                        ex.cancel_order(inst.entry_order_id, ts_ns)
                    sd = Side.SELL if c_side == "SELL" else Side.BUY
                    rc = self._submit_bot_order(
                        arena, inst, sd, OrderType.MARKET_5LVL_IOC, TimeInForce.IOC, 0, q_guard, ts_ns
                    )
                    emitted_orders = True
                    reason = "止盈触发" if hit_tp else "止损保护触发"
                    inst.status = "TRIGGERED"
                    inst.latest_signal = f"{reason} @ {cur_px:.2f} 元 · 已发五档市价单 ({q_guard} 股, 状态码 {rc})"
                    inst.last_action_text = inst.latest_signal

            m = inst.compute_metrics(lpx)
            inst.pnl_sparkline.append(m["total_pnl_cny"])

        if emitted_orders:
            arena.hub.ingest_from_exchange(emit_snapshots=False)
            self.ingest_hub_trades(arena)

    def dashboard_payload(self, arena: Any, symbol_filter: str | None = None) -> dict[str, Any]:
        self.ingest_hub_trades(arena)
        ex = arena.exchange
        items: list[dict[str, Any]] = []
        running_cnt = 0
        total_pnl = 0.0
        total_fills = 0
        for inst in self.strategies.values():
            if inst.symbol not in ex.sym_to_id:
                continue
            sid = ex.sym_to_id[inst.symbol]
            snap = ex.snapshot_l2(sid, 1)
            lpx = arena.mark_price_tick(inst.symbol) if hasattr(arena, "mark_price_tick") else int(snap["last_price_tick"])
            m = inst.compute_metrics(lpx)
            items.append(m)
            if inst.status == "RUNNING":
                running_cnt += 1
            total_pnl += m["total_pnl_cny"]
            total_fills += m["total_fills"]

        marks = list(self.kline_marks.get(symbol_filter, ())) if symbol_filter else []
        return {
            "templates": STRATEGY_TEMPLATES,
            "running_count": running_cnt,
            "total_count": len(items),
            "aggregate_pnl_cny": round(total_pnl, 2),
            "aggregate_fills": total_fills,
            "strategies": items,
            "kline_marks": marks[-50:],
        }
