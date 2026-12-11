"use strict";
const journalChartNumber = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 6 });
const journalAxisNumber = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 2 });
let journalChartMetric = "turnover";

function journalSvg(tag, attributes = {}, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}
function chartMoney(micro) { return journalChartNumber.format(micro / 1e6); }
function chartTick(micro) {
  const value = micro / 1e6;
  if (Math.abs(value) >= 1e8) return `${journalAxisNumber.format(value / 1e8)}亿`;
  if (Math.abs(value) >= 1e4) return `${journalAxisNumber.format(value / 1e4)}万`;
  return Math.abs(value) >= 1 ? journalAxisNumber.format(value) : journalChartNumber.format(value);
}
function emptyChart(container, readout, message) {
  const empty = document.createElement("p"); empty.className = "chart-empty"; empty.textContent = message;
  container.replaceChildren(empty);
  if (readout) { readout.textContent = ""; readout.hidden = true; }
}
function renderJournalLine(containerId, readoutId, rows, field, label, color) {
  const container = document.getElementById(containerId), readout = document.getElementById(readoutId);
  if (!rows.length) { emptyChart(container, readout, "当前筛选范围暂无成交"); return; }
  const width = Math.max(290, container.clientWidth), height = 210;
  const left = 66, right = width - 18, top = 16, bottom = 174;
  const low = Math.min(0, ...rows.map(row => row[field]));
  const high = Math.max(0, ...rows.map(row => row[field]));
  const extent = high - low || 1e6;
  const firstTime = rows[0].last_fill_ns, lastTime = rows.at(-1).last_fill_ns;
  const x = row => lastTime === firstTime ? (left + right) / 2 : left + (right - left) * (row.last_fill_ns - firstTime) / (lastTime - firstTime);
  const y = value => bottom - (bottom - top) * (value - low) / extent;
  const svg = journalSvg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `${label}走势，末值 ${chartMoney(rows.at(-1)[field])} 元` });
  for (let index = 0; index <= 3; index++) {
    const value = low + extent * index / 3, py = y(value);
    svg.append(journalSvg("line", { x1: left, x2: right, y1: py, y2: py, class: "plot-grid" }));
    svg.append(journalSvg("text", { x: left - 10, y: py + 4, "text-anchor": "end", class: "plot-label" }, chartTick(value)));
  }
  const zero = y(0);
  svg.append(journalSvg("line", { x1: left, x2: right, y1: zero, y2: zero, class: "plot-zero" }));
  const path = rows.map((row, index) => `${index ? "L" : "M"}${x(row).toFixed(2)},${y(row[field]).toFixed(2)}`).join(" ");
  if (rows.length > 1) svg.append(journalSvg("path", { d: `${path} L${x(rows.at(-1))},${zero} L${x(rows[0])},${zero} Z`, fill: color, opacity: ".07" }));
  svg.append(journalSvg("path", { d: path, fill: "none", stroke: color, "stroke-width": 2.2, "stroke-linejoin": "round" }));
  for (const row of rows) {
    const caption = `截至 ${new Date(row.last_fill_ns / 1e6).toLocaleString("zh-CN", { hour12: false })} · ${label} ${chartMoney(row[field])} 元`;
    const point = journalSvg("g", { tabindex: "0", class: "chart-point", "aria-label": caption });
    point.append(journalSvg("title", {}, caption));
    point.append(journalSvg("circle", { cx: x(row), cy: y(row[field]), r: 9, fill: "transparent" }));
    point.append(journalSvg("circle", { cx: x(row), cy: y(row[field]), r: rows.length > 1 ? 2.5 : 4, fill: color, class: "point-dot" }));
    for (const event of ["pointerenter", "focus", "click"]) point.addEventListener(event, () => {
      readout.textContent = caption;
      readout.hidden = false;
    });
    svg.append(point);
  }
  const timeLabel = ns => new Date(ns / 1e6).toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", ...(lastTime - firstTime < 60e9 ? { second: "2-digit" } : {}), hour12: false });
  svg.append(journalSvg("text", { x: left, y: 201, class: "plot-label" }, timeLabel(firstTime)));
  if (lastTime !== firstTime) svg.append(journalSvg("text", { x: right, y: 201, "text-anchor": "end", class: "plot-label" }, timeLabel(lastTime)));
  container.replaceChildren(svg);
  readout.textContent = "";
  readout.hidden = true;
}
function renderJournalBars(containerId, rows) {
  const container = document.getElementById(containerId);
  if (!rows.length || rows.every(row => row.value === 0)) { emptyChart(container, null, "暂无成交"); return; }
  const max = Math.max(...rows.map(row => row.value));
  container.replaceChildren();
  for (const item of rows) {
    const row = document.createElement("div"); row.className = "chart-bar-row";
    const heading = document.createElement("div"); heading.className = "chart-bar-heading";
    const label = document.createElement("span"); label.textContent = item.label;
    const value = document.createElement("strong"); value.textContent = `${chartMoney(item.value)} 元`;
    heading.append(label, value);
    const track = document.createElement("div"); track.className = "chart-bar-track";
    const fill = document.createElement("span"); fill.style.width = `${100 * item.value / max}%`; fill.style.background = item.color;
    track.append(fill); row.append(heading, track); container.append(row);
  }
}
function renderJournalAnalytics(analytics) {
  const totals = analytics.totals, cash = journalChartMetric === "cash";
  document.getElementById("trendTitle").textContent = cash ? "累计净收支（元，非盈亏）" : "累计成交额（元）";
  for (const button of document.querySelectorAll("[data-chart-metric]")) button.setAttribute("aria-pressed", String(button.dataset.chartMetric === journalChartMetric));
  renderJournalLine("turnoverChart", "turnoverReadout", analytics.series, cash ? "cumulative_net_cash_flow_micro" : "cumulative_turnover_micro", cash ? "累计交易净收支" : "累计成交额", "var(--accent)");
  renderJournalLine("feeChart", "feeReadout", analytics.series, "cumulative_fee_micro", "累计手续费", "var(--chart-amber)");
  renderJournalBars("sideChart", totals.fills ? [
    { label: `买入 · ${journalChartNumber.format(totals.buy_qty)} 股`, value: totals.buy_notional_micro, color: "var(--chart-green)" },
    { label: `卖出 · ${journalChartNumber.format(totals.sell_qty)} 股`, value: totals.sell_notional_micro, color: "var(--chart-red)" },
  ] : []);
  const symbols = analytics.by_symbol.slice(0, 6).map(row => ({ label: row.symbol, value: row.turnover_micro, color: "var(--accent)" }));
  if (analytics.by_symbol.length > 6) symbols.push({ label: "其余股票合计", value: analytics.by_symbol.slice(6).reduce((sum, row) => sum + row.turnover_micro, 0), color: "var(--chart-amber)" });
  renderJournalBars("symbolChart", symbols);
  document.getElementById("analyticsScope").textContent = `${totals.fills} 条成交`;
  for (const [id, field] of [["billBuy", "buy_outflow_micro"], ["billSell", "sell_inflow_micro"], ["billFees", "fee_micro"], ["billNet", "net_cash_flow_micro"]]) document.getElementById(id).textContent = chartMoney(totals[field]);
}
