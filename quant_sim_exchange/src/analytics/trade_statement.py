"""Printable simulated-trading statements; net cash flow is never presented as profit."""

import csv
from datetime import datetime, timezone
from decimal import Decimal
from html import escape
import io
import time

from src.core.fixed_point import CASH_SCALE, PRICE_SCALE


def amount(micro: int) -> str:
    return f"{Decimal(micro) / CASH_SCALE:,.6f}"


def statement_lines(report: dict) -> list[dict]:
    cumulative = 0
    result = []
    for event in sorted(report["events"], key=lambda e: (e["ts_ns"], e["event_id"])):
        inflow = event["notional_micro"] - event["fee_micro"] if event["side"] == "SELL" else 0
        outflow = event["notional_micro"] + event["fee_micro"] if event["side"] == "BUY" else 0
        cumulative += inflow - outflow
        result.append({**event, "cash_in_micro": inflow, "cash_out_micro": outflow,
                       "cash_flow_micro": inflow - outflow, "cumulative_cash_flow_micro": cumulative})
    return result


def statement_csv(report: dict) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["实验编号", "时间(UTC)", "事件编号", "订单编号", "账户", "股票", "方向", "价格(元)",
                     "数量(股)", "成交额(元)", "手续费(元)", "收入(已扣手续费,元)", "支出(含手续费,元)",
                     "交易净收支(元)", "累计交易净收支(非余额,元)", "来源", "策略编号"])
    for row in statement_lines(report):
        writer.writerow([_csv_safe(value) for value in (
            report["session"]["session_id"], _utc(row["ts_ns"]), row["event_id"], row["order_id"], row["account_id"],
            row["symbol"], "买入" if row["side"] == "BUY" else "卖出", f"{Decimal(row['price_tick']) / PRICE_SCALE:.4f}",
            row["qty"], _plain(row["notional_micro"]), _plain(row["fee_micro"]), _plain(row["cash_in_micro"]),
            _plain(row["cash_out_micro"]), _plain(row["cash_flow_micro"]), _plain(row["cumulative_cash_flow_micro"]),
            row["source_label"], row["strategy_id"])])
    return "\ufeff" + buffer.getvalue()


def statement_html(report: dict) -> str:
    session, analytics = report["session"], report["analytics"]
    totals = analytics["totals"]
    generated_ns = time.time_ns()
    statement_id = f"SX-{session['session_id'][:8].upper()}-{generated_ns}"
    lines = statement_lines(report)
    rows = "".join(_cells((index, _utc(row["ts_ns"]), row["account_id"], row["symbol"],
        row["order_id"], "买入" if row["side"] == "BUY" else "卖出", f"{Decimal(row['price_tick']) / PRICE_SCALE:.4f}",
        row["qty"], amount(row["notional_micro"]), amount(row["fee_micro"]), amount(row["cash_in_micro"]),
        amount(row["cash_out_micro"]), amount(row["cumulative_cash_flow_micro"]), row["source_label"]))
        for index, row in enumerate(lines, start=1))
    if not rows:
        rows = '<tr><td colspan="14" class="empty">暂无成交</td></tr>'
    account_rows = "".join(_cells((f"账户 #{row['account_id']}", row["fills"], amount(row["buy_outflow_micro"]),
        amount(row["sell_inflow_micro"]), amount(row["fee_micro"]), amount(row["net_cash_flow_micro"])))
        for row in analytics["by_account"])
    symbol_rows = "".join(_cells((row["symbol"], row["buy_qty"], row["sell_qty"], amount(row["turnover_micro"]),
        amount(row["fee_micro"]), amount(row["net_cash_flow_micro"]))) for row in analytics["by_symbol"])
    filter_labels = {"symbol": "股票", "account_id": "账户", "source_type": "来源", "strategy_id": "策略", "start_ns": "开始时间 UTC", "end_ns": "结束时间 UTC"}
    filters = escape(" · ".join(f"{filter_labels[key]}：{_utc(value) if key.endswith('_ns') else value}"
                               for key, value in analytics["filters"].items()) or "全部成交")
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>SIMEX 模拟交易账单 · {escape(session['label'])}</title><style>
    :root{{font:14px/1.7 system-ui,"Microsoft YaHei",sans-serif;color:#20283a;background:#eef1f6}}
    *{{box-sizing:border-box}}body{{max-width:1400px;margin:32px auto;padding:0 24px}}h1,h2,p{{margin:0}}h1{{font-size:30px;font-weight:650}}h2{{font-size:17px;margin:0 0 14px}}
    .sheet{{background:white;border:1px solid #dce1eb;border-radius:12px;padding:36px}}header{{display:flex;justify-content:space-between;gap:20px;border-bottom:2px solid #555e9f;padding-bottom:24px}}
    .brand{{font-size:12px;letter-spacing:2px;color:#535c9f;margin-bottom:12px}}.meta,.note{{font-size:12px;color:#616c80}}.meta{{margin-top:14px;overflow-wrap:anywhere}}
    .toolbar{{display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;gap:14px}}button{{background:#535c9f;border:0;border-radius:6px;padding:10px 18px;color:white;cursor:pointer;font:inherit}}
    .totals{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:24px 0}}.totals>div{{border:1px solid #dce1eb;border-radius:7px;padding:16px}}.totals span{{font-size:12px;color:#616c80;display:block}}.totals strong{{font-size:21px;display:block;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}}
    section{{margin-top:28px}}.table-wrap{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:11px;font-variant-numeric:tabular-nums}}th,td{{padding:9px 8px;border-bottom:1px solid #dce1eb;text-align:right;white-space:nowrap}}th{{background:#f2f4f8;color:#535f75;font-weight:550}}th:first-child,td:first-child{{text-align:left}}.empty{{text-align:center;padding:24px}}
    .note{{background:#f4f6fa;border-left:3px solid #535c9f;padding:13px 16px;margin-top:18px}}.columns{{display:grid;grid-template-columns:1fr 1fr;gap:24px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px;background:#f4f6fa;padding:16px}}svg{{width:100%;height:auto;display:block}}
    @media(max-width:800px){{body{{padding:0 10px;margin:12px auto}}.sheet{{padding:20px}}header{{flex-direction:column}}.totals{{grid-template-columns:1fr 1fr}}.columns{{grid-template-columns:1fr}}.toolbar{{flex-wrap:wrap}}}}
    @page{{size:A4 landscape;margin:12mm}}@media print{{:root{{background:white}}body{{max-width:none;margin:0;padding:0;font-size:10px}}.sheet{{border:0;padding:0}}.toolbar{{display:none}}h1{{font-size:24px}}.totals strong{{font-size:17px}}thead{{display:table-header-group}}tr,.totals,.note{{break-inside:avoid}}.table-wrap{{overflow:visible}}table{{font-size:8px}}th,td{{white-space:normal;overflow-wrap:anywhere;padding:6px 4px}}section{{margin-top:18px}}}}
    @media print{{header{{flex-direction:row;padding-bottom:12px;break-inside:avoid}}header .meta{{font-size:9px;margin-top:0;max-width:65%}}.brand{{margin-bottom:6px}}
    .totals{{grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin:14px 0}}.totals>div{{padding:10px}}.totals span{{font-size:9px}}.totals strong{{font-size:16px}}
    .note{{font-size:9px;margin-top:10px;padding:9px 12px}}h2{{font-size:12px;margin-bottom:8px;break-after:avoid}}section{{margin-top:12px}}.columns{{grid-template-columns:1fr 1fr;gap:18px;break-inside:avoid}}
    .cash-chart-section{{break-inside:avoid}}.cash-chart-section svg{{height:120px}}pre{{padding:8px;font-size:9px}}}}
    </style></head><body><div class="toolbar"><button type="button" onclick="window.print()">打印 / 保存 PDF</button></div>
    <article class="sheet"><header><div><p class="brand">SIMEX</p><h1>模拟交易账单</h1><p>{escape(session['label'])}</p></div>
    <div class="meta">账单编号：{statement_id}<br>实验编号：{session['session_id']}<br>生成时间：{_utc(generated_ns)}<br>成交范围：{_utc(totals['first_fill_ns'])} 至 {_utc(totals['last_fill_ns'])}（UTC）</div></header>
    <div class="totals"><div><span>买入支出（含手续费 / 元）</span><strong>{amount(totals['buy_outflow_micro'])}</strong></div>
    <div><span>卖出收入（已扣手续费 / 元）</span><strong>{amount(totals['sell_inflow_micro'])}</strong></div>
    <div><span>手续费合计（元）</span><strong>{amount(totals['fee_micro'])}</strong></div><div><span>净收支（元，非盈亏）</span><strong>{amount(totals['net_cash_flow_micro'])}</strong></div></div>
    <section class="cash-chart-section"><h2>累计净收支（元，非盈亏）</h2>{_cash_chart(analytics['series'])}</section>
    <div class="columns"><section><h2>账户收支汇总</h2><div class="table-wrap"><table><thead><tr><th>账户</th><th>成交记录</th><th>买入支出</th><th>卖出收入</th><th>手续费</th><th>净收支</th></tr></thead><tbody>{account_rows}</tbody></table></div></section>
    <section><h2>股票成交汇总</h2><div class="table-wrap"><table><thead><tr><th>股票</th><th>买入股数</th><th>卖出股数</th><th>成交额</th><th>手续费</th><th>净收支</th></tr></thead><tbody>{symbol_rows}</tbody></table></div></section></div>
    <section><h2>逐笔流水（元）</h2><div class="table-wrap"><table><thead><tr><th>序号</th><th>时间 UTC</th><th>账户</th><th>股票</th><th>订单</th><th>方向</th><th>价格</th><th>数量</th><th>成交额</th><th>手续费</th><th>收入</th><th>支出</th><th>累计净收支</th><th>来源</th></tr></thead><tbody>{rows}</tbody></table></div></section>
    <section><h2>筛选范围</h2><p class="meta">{filters}</p></section>
    </article></body></html>"""


def _plain(micro: int) -> Decimal:
    return (Decimal(micro) / CASH_SCALE).quantize(Decimal("0.000001"))


def _utc(ns: int | None) -> str:
    return datetime.fromtimestamp(ns / 1_000_000_000, timezone.utc).isoformat(timespec="milliseconds") if ns is not None else "无成交"


def _cells(values) -> str:
    return "<tr>" + "".join(f"<td>{escape(str(value if value is not None else '—'))}</td>" for value in values) + "</tr>"


def _csv_safe(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        # Amount columns use Decimal values so genuine negative amounts remain numeric.
        return "'" + value
    return value


def _cash_chart(series: list[dict]) -> str:
    if not series:
        return '<p class="meta">暂无成交数据</p>'
    values = [0, *(row["cumulative_net_cash_flow_micro"] for row in series)]
    low, high = min(values), max(values)
    extent = max(high - low, CASH_SCALE)
    y = lambda value: 125 - 100 * (value - low) / extent
    points = " ".join(f"{60 + 880 * index / max(1, len(values) - 1):.2f},{y(value):.2f}" for index, value in enumerate(values))
    return f'''<svg viewBox="0 0 1000 155" role="img" aria-label="累计交易净收支走势，末值 {amount(values[-1])} 元">
    <line x1="60" x2="950" y1="{y(0):.2f}" y2="{y(0):.2f}" stroke="#c8cfdd" stroke-dasharray="4 4"/>
    <text x="5" y="25" font-size="10" fill="#616c80">{amount(high)}</text><text x="5" y="130" font-size="10" fill="#616c80">{amount(low)}</text>
    <polyline points="{points}" fill="none" stroke="#535c9f" stroke-width="2.5"/>
    <text x="60" y="150" font-size="10" fill="#616c80">统计起点</text><text x="945" y="150" text-anchor="end" font-size="10" fill="#616c80">末值：{amount(values[-1])} 元</text></svg>'''
