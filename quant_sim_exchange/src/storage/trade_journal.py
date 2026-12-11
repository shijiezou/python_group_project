"""Durable experiment journals. Amounts stay in integer micro-yuan until presentation."""

from __future__ import annotations

from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
import csv
from html import escape
import io
import json
from pathlib import Path
import sqlite3
import time
from uuid import uuid4

from src.analytics.journal import summarize_fills
from src.core.fixed_point import CASH_SCALE, PRICE_SCALE, calc_fee_micro, calc_notional_micro


STATUS = {1: "ACCEPTED", 2: "PARTIALLY_FILLED", 3: "FILLED", 4: "CANCELED"}
REASONS = {1: "主动撤单", 2: "立即成交后撤余量", 3: "五档成交后撤余量", 4: "无法全部成交", 5: "全部成交委托遇自成交保护", 6: "只挂单委托会立即成交", 7: "自成交保护"}
EVENT_LABELS = {"ORDER": "提交委托", "CARRY": "接续挂单", "FILL": "成交", "CANCEL": "撤单", "STRATEGY": "策略配置", "CONFIG": "市场设置"}


class TradeJournalStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as con, con:
            con.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS journal_sessions (
                    session_id TEXT PRIMARY KEY, label TEXT NOT NULL, started_ns INTEGER NOT NULL,
                    ended_ns INTEGER, end_reason TEXT, initial_json TEXT NOT NULL, final_json TEXT
                );
                CREATE TABLE IF NOT EXISTS journal_orders (
                    session_id TEXT NOT NULL, order_id INTEGER NOT NULL, account_id INTEGER NOT NULL,
                    symbol TEXT NOT NULL, side TEXT NOT NULL, order_type TEXT NOT NULL, tif TEXT NOT NULL,
                    price_tick INTEGER NOT NULL, qty INTEGER NOT NULL, filled_qty INTEGER NOT NULL DEFAULT 0,
                    canceled_qty INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL, source_type TEXT NOT NULL,
                    source_label TEXT NOT NULL, strategy_id TEXT, ts_ns INTEGER NOT NULL, carried INTEGER NOT NULL,
                    PRIMARY KEY (session_id, order_id)
                );
                CREATE TABLE IF NOT EXISTS journal_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
                    event_key TEXT NOT NULL, event_type TEXT NOT NULL, ts_ns INTEGER NOT NULL,
                    order_id INTEGER, account_id INTEGER, symbol TEXT, side TEXT,
                    price_tick INTEGER NOT NULL DEFAULT 0, qty INTEGER NOT NULL DEFAULT 0,
                    notional_micro INTEGER NOT NULL DEFAULT 0, fee_micro INTEGER NOT NULL DEFAULT 0,
                    role TEXT, reason TEXT, source_type TEXT, source_label TEXT, strategy_id TEXT,
                    detail_json TEXT, UNIQUE (session_id, event_key)
                );
                CREATE INDEX IF NOT EXISTS journal_event_lookup ON journal_events(session_id, event_id);
            """)

    def connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=20)
        con.row_factory = sqlite3.Row
        return con

    def start(self, label: str, initial: dict) -> str:
        sid = uuid4().hex
        with closing(self.connect()) as con, con:
            con.execute("INSERT INTO journal_sessions VALUES (?, ?, ?, NULL, NULL, ?, NULL)",
                        (sid, label, time.time_ns(), json.dumps(initial, ensure_ascii=False)))
        return sid

    def finish(self, sid: str, reason: str, final: dict) -> None:
        with closing(self.connect()) as con, con:
            con.execute("UPDATE journal_sessions SET ended_ns=?, end_reason=?, final_json=? WHERE session_id=? AND ended_ns IS NULL",
                        (time.time_ns(), reason, json.dumps(final, ensure_ascii=False), sid))

    def list_sessions(self) -> list[dict]:
        with closing(self.connect()) as con:
            rows = con.execute("""SELECT s.session_id, s.label, s.started_ns, s.ended_ns, s.end_reason,
                (SELECT COUNT(*) FROM journal_events e WHERE e.session_id=s.session_id AND e.event_type='FILL') AS fills
                FROM journal_sessions s ORDER BY s.started_ns DESC""").fetchall()
        return [dict(row) for row in rows]

    def session(self, sid: str) -> dict:
        with closing(self.connect()) as con:
            row = con.execute("SELECT * FROM journal_sessions WHERE session_id=?", (sid,)).fetchone()
        if row is None:
            raise KeyError("实验记录不存在")
        result = dict(row)
        result["initial"] = json.loads(result.pop("initial_json"))
        raw_final = result.pop("final_json")
        result["final"] = json.loads(raw_final) if raw_final else None
        return result

    def review(self, sid: str, filters: dict, *, limit: int | None = 100, offset: int = 0) -> dict:
        session = self.session(sid)
        where, args = _where(sid, filters)
        with closing(self.connect()) as con:
            summary = dict(con.execute(f"""SELECT COUNT(*) AS events,
                COALESCE(SUM(event_type='ORDER'),0) AS submitted_orders,
                COALESCE(SUM(event_type='CARRY'),0) AS carried_orders,
                COALESCE(SUM(event_type='FILL'),0) AS fills,
                COALESCE(SUM(CASE WHEN event_type='FILL' THEN qty ELSE 0 END),0) AS filled_qty,
                COALESCE(SUM(event_type='CANCEL'),0) AS cancels,
                COALESCE(SUM(notional_micro),0) AS turnover_micro,
                COALESCE(SUM(fee_micro),0) AS fee_micro
                FROM journal_events WHERE {where}""", args).fetchone())
            sql = f"SELECT * FROM journal_events WHERE {where} ORDER BY event_id DESC"
            query_args = list(args)
            if limit is not None:
                sql += " LIMIT ? OFFSET ?"
                query_args.extend((limit, offset))
            events = [dict(row) for row in con.execute(sql, query_args)]
            # Order status covers the entire experiment, even when the event time range is narrowed.
            orders = [dict(row) for row in con.execute("SELECT * FROM journal_orders WHERE session_id=? ORDER BY ts_ns DESC, order_id DESC", (sid,))]
            fill_filters = {key: value for key, value in filters.items() if key != "event_type"}
            fill_where, fill_args = _where(sid, {**fill_filters, "event_type": "FILL"})
            analytics = summarize_fills(con, fill_where, fill_args)
            analytics["filters"] = fill_filters
        order_lookup = {order["order_id"]: order for order in orders}
        for event in events:
            event["detail"] = json.loads(event.pop("detail_json") or "null")
            order = order_lookup.get(event["order_id"], {})
            event["order_type"] = order.get("order_type")
            event["tif"] = order.get("tif")
        return {"session": session, "summary": summary, "events": events, "orders": orders,
                "offset": offset, "limit": limit, "filters": filters, "analytics": analytics}

    def record_order(self, sid: str, order: dict, status_code: int, ts_ns: int, *, carried: bool = False) -> None:
        status = "ACCEPTED" if carried else STATUS.get(status_code, f"REJECTED_{status_code}")
        with closing(self.connect()) as con, con:
            con.execute("""INSERT INTO journal_orders
                (session_id,order_id,account_id,symbol,side,order_type,tif,price_tick,qty,status,
                 source_type,source_label,strategy_id,ts_ns,carried) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (sid, order["order_id"], order["account_id"], order["symbol"], order["side"],
                 order["order_type"], order["tif"], order["price_tick"], order["qty"], status,
                 order["source_type"], order["source_label"], order.get("strategy_id"), ts_ns, int(carried)))
            _insert_event(con, sid, f"order:{order['order_id']}", "CARRY" if carried else "ORDER", ts_ns,
                          order, price_tick=order["price_tick"], qty=order["qty"], reason=status)

    def note(self, sid: str, kind: str, detail: dict, *, symbol: str | None = None,
             strategy_id: str | None = None, label: str | None = None,
             account_id: int | None = None, source_type: str | None = None) -> None:
        with closing(self.connect()) as con, con:
            _insert_event(con, sid, uuid4().hex, kind, time.time_ns(),
                          {"symbol": symbol, "strategy_id": strategy_id, "source_label": label,
                           "account_id": account_id, "source_type": source_type}, detail=detail)


class JournalSession:
    """Connects one live arena to an immutable experiment identifier."""

    def __init__(self, store: TradeJournalStore, session_id: str, exchange) -> None:
        self.store = store
        self.session_id = session_id
        self.exchange = exchange
        self._tracked_order_ids: set[int] = set()

    def record_order(self, order: dict, status_code: int, ts_ns: int, *, carried: bool = False) -> None:
        self.store.record_order(self.session_id, order, status_code, ts_ns, carried=carried)
        self._tracked_order_ids.add(order["order_id"])

    def record_strategy(self, strategy, action: str = "create") -> None:
        self.store.note(self.session_id, "STRATEGY", {"action": action, "template": strategy.template,
            "params": strategy.params, "account_id": strategy.account_id, "status": strategy.status},
            symbol=strategy.symbol, strategy_id=strategy.strategy_id, label=strategy.name,
            account_id=strategy.account_id, source_type="STRATEGY")

    def record_events(self, events: list) -> None:
        with closing(self.store.connect()) as con, con:
            for seq, ts_ns, kind, sym_id, oid, maker_oid, acc, maker_acc, side, price, qty, reason in events:
                if kind not in (2, 3):
                    continue
                participants = ((oid, True), (maker_oid, False)) if kind == 2 else ((oid, False),)
                for order_id, taker in participants:
                    if order_id not in self._tracked_order_ids:
                        continue
                    row = con.execute("SELECT * FROM journal_orders WHERE session_id=? AND order_id=?",
                                      (self.session_id, order_id)).fetchone()
                    if row is None:
                        continue
                    order = dict(row)
                    notional = calc_notional_micro(price, qty) if kind == 2 else 0
                    fee = calc_fee_micro(notional, self.exchange.taker_fee_ppm if taker else self.exchange.maker_fee_ppm) if kind == 2 else 0
                    inserted = _insert_event(con, self.session_id, f"engine:{seq}:{order_id}",
                        "FILL" if kind == 2 else "CANCEL", ts_ns, order, price_tick=price, qty=qty,
                        notional_micro=notional, fee_micro=fee, role=("Taker" if taker else "Maker") if kind == 2 else None,
                        reason=REASONS.get(reason, str(reason)) if kind == 3 else None)
                    if not inserted:
                        continue
                    field = "filled_qty" if kind == 2 else "canceled_qty"
                    con.execute(f"UPDATE journal_orders SET {field}={field}+? WHERE session_id=? AND order_id=?",
                                (qty, self.session_id, order_id))
                    con.execute("""UPDATE journal_orders SET status=CASE
                        WHEN filled_qty>=qty THEN 'FILLED' WHEN canceled_qty>0 THEN 'CANCELED'
                        WHEN filled_qty>0 THEN 'PARTIALLY_FILLED' ELSE status END
                        WHERE session_id=? AND order_id=?""", (self.session_id, order_id))


def arena_configuration(arena) -> dict:
    ex = arena.exchange
    accounts = []
    for account_id in range(1, 10):
        positions = {symbol: {"available_qty": ex.get_sec_available(account_id, sid),
                              "frozen_qty": ex.get_sec_frozen(account_id, sid)}
                     for sid, symbol in enumerate(ex.id_to_sym)
                     if ex.get_sec_available(account_id, sid) or ex.get_sec_frozen(account_id, sid)}
        cash = ex.get_cash_available(account_id)
        frozen = ex.get_cash_frozen(account_id)
        if cash or frozen or positions:
            accounts.append({"account_id": account_id, "cash_available_micro": cash,
                             "cash_frozen_micro": frozen, "positions": positions})
    return {"mode": "synthetic", "accounts": accounts, "symbols": [asdict(spec) for spec in arena.specs.values()],
            "bot_settings": asdict(arena.bot_settings), "maker_fee_ppm": ex.maker_fee_ppm,
            "taker_fee_ppm": ex.taker_fee_ppm,
            "strategies": [{"strategy_id": s.strategy_id, "name": s.name, "template": s.template,
                            "params": s.params, "account_id": s.account_id, "symbol": s.symbol, "status": s.status}
                           for s in arena.live_manager.strategies.values()],
            "system_strategy": {"name": type(arena.live_iso_strategy).__name__,
                                "params": {k: getattr(arena.live_iso_strategy, k) for k in
                                           ("symbol", "fast_window", "slow_window", "order_qty", "threshold_ticks")}}}


def _where(sid: str, filters: dict) -> tuple[str, list]:
    clauses, args = ["session_id=?"], [sid]
    for key in ("symbol", "source_type", "strategy_id", "account_id", "event_type"):
        if filters.get(key) is not None:
            clauses.append(f"{key}=?")
            args.append(filters[key])
    if filters.get("start_ns") is not None:
        clauses.append("ts_ns>=?")
        args.append(filters["start_ns"])
    if filters.get("end_ns") is not None:
        clauses.append("ts_ns<=?")
        args.append(filters["end_ns"])
    return " AND ".join(clauses), args


def _insert_event(con, sid, key, kind, ts_ns, order, *, price_tick=0, qty=0, notional_micro=0,
                  fee_micro=0, role=None, reason=None, detail=None) -> bool:
    cur = con.execute("""INSERT OR IGNORE INTO journal_events
        (session_id,event_key,event_type,ts_ns,order_id,account_id,symbol,side,price_tick,qty,
         notional_micro,fee_micro,role,reason,source_type,source_label,strategy_id,detail_json)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (sid, key, kind, ts_ns, order.get("order_id"), order.get("account_id"), order.get("symbol"),
         order.get("side"), price_tick, qty, notional_micro, fee_micro, role, reason,
         order.get("source_type"), order.get("source_label"), order.get("strategy_id"),
         json.dumps(detail, ensure_ascii=False) if detail is not None else None))
    return cur.rowcount == 1


def event_csv(report: dict) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["实验编号", "实验名称", "事件编号", "时间(UTC)", "事件", "订单编号", "账户", "股票", "方向",
                     "价格(元)", "数量(股)", "成交额(元)", "手续费(元)", "成交角色", "来源", "策略编号", "状态或原因", "配置", "委托类型", "有效方式"])
    session = report["session"]
    for event in report["events"]:
        writer.writerow([_csv_text(value) for value in [session["session_id"], session["label"], event["event_id"],
            _utc(event["ts_ns"]), EVENT_LABELS[event["event_type"]], event["order_id"], event["account_id"],
            event["symbol"], event["side"], f"{event['price_tick'] / PRICE_SCALE:.4f}", event["qty"],
            f"{event['notional_micro'] / CASH_SCALE:.6f}", f"{event['fee_micro'] / CASH_SCALE:.6f}",
            event["role"], event["source_label"], event["strategy_id"], event["reason"],
            json.dumps(event["detail"], ensure_ascii=False) if event["detail"] else "", event["order_type"], event["tif"]]])
    return "\ufeff" + buffer.getvalue()


def _csv_text(value):
    # Spreadsheet programs otherwise interpret user-supplied strategy names as formulas.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _utc(ts_ns: int) -> str:
    return datetime.fromtimestamp(ts_ns / 1_000_000_000, timezone.utc).isoformat(timespec="milliseconds")


def report_html(report: dict) -> str:
    session, stats = report["session"], report["summary"]
    rows = "".join("<tr>" + "".join(f"<td>{escape(str(value if value is not None else '—'))}</td>" for value in (
        _utc(e["ts_ns"]), EVENT_LABELS[e["event_type"]], e["order_id"], e["account_id"], e["symbol"], e["side"],
        f"{e['price_tick'] / PRICE_SCALE:.4f}", e["qty"], f"{e['fee_micro'] / CASH_SCALE:.6f}",
        e["source_label"], e["reason"], json.dumps(e["detail"], ensure_ascii=False) if e["detail"] else "")) + "</tr>"
        for e in report["events"])
    orders = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in (
        o["order_id"], o["symbol"], o["side"], o["order_type"], o["tif"], f"{o['price_tick'] / PRICE_SCALE:.4f}",
        o["qty"], o["filled_qty"], o["canceled_qty"], o["status"], o["carried"])) + "</tr>"
        for o in report["orders"])
    config = escape(json.dumps(session["initial"], ensure_ascii=False, indent=2))
    final = escape(json.dumps(session["final"], ensure_ascii=False, indent=2)) if session["final"] else "实验尚未结束"
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>SIMEX 交易复盘报告</title>
    <style>body{{font:14px/1.6 system-ui,sans-serif;max-width:1400px;margin:40px auto;padding:0 24px;color:#172033}}
    table{{border-collapse:collapse;width:100%;font-size:12px}}th,td{{border:1px solid #ccd3dd;padding:8px;text-align:left}}
    th{{background:#eef1f7}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6fa;padding:16px}}
    @media print{{body{{margin:0}}thead{{display:table-header-group}}tr{{break-inside:avoid}}}}</style>
    <h1>{escape(session['label'])} · 交易复盘报告</h1><p>实验编号：{session['session_id']}<br>
    开始时间：{_utc(session['started_ns'])}；结束时间：{_utc(session['ended_ns']) if session['ended_ns'] else '进行中或未正常结束'}（UTC）</p>
    <p>新委托 {stats['submitted_orders']} 笔 · 接续挂单 {stats['carried_orders']} 笔 · 成交记录 {stats['fills']} 条 ·
    成交数量 {stats['filled_qty']} 股 · 撤单事件 {stats['cancels']} 条 · 成交额 {stats['turnover_micro'] / CASH_SCALE:.6f} 元 ·
    手续费 {stats['fee_micro'] / CASH_SCALE:.6f} 元</p>
    <pre>{escape(json.dumps(report['filters'], ensure_ascii=False, indent=2))}</pre>
    <h2>事件明细</h2><table><thead><tr><th>时间 UTC</th><th>事件</th><th>订单</th><th>账户</th><th>股票</th><th>方向</th>
    <th>价格</th><th>数量</th><th>手续费</th><th>来源</th><th>状态或原因</th><th>配置</th></tr></thead><tbody>{rows}</tbody></table>
    <h2>全部订单（不随筛选变化）</h2><table><thead><tr><th>订单</th><th>股票</th><th>方向</th>
    <th>委托类型</th><th>有效方式</th><th>委托价</th><th>跟踪数量</th><th>已成交</th><th>已撤销</th><th>状态</th><th>接续挂单</th></tr></thead><tbody>{orders}</tbody></table>
    <h2>起始账户与实验配置</h2><pre>{config}</pre><h2>结束账户与实验配置</h2><pre>{final}</pre></html>"""
