"use strict";
const el = id => document.getElementById(id);
const eventLabels = { ORDER: "提交委托", CARRY: "接续挂单", FILL: "成交", CANCEL: "撤单", STRATEGY: "策略配置", CONFIG: "市场设置" };
const statusLabels = { ACCEPTED: "挂单中", PARTIALLY_FILLED: "部分成交", FILLED: "全部成交", CANCELED: "已撤销", REJECTED_10: "价格超出范围", REJECTED_11: "资金不足", REJECTED_12: "持仓不足", REJECTED_13: "参数无效", REJECTED_14: "订单编号重复" };
const filterIds = { symbol: "filterSymbol", source_type: "filterSource", strategy_id: "filterStrategy", account_id: "filterAccount", event_type: "filterEvent" };
const number = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 6 });
let selectedSession = null;
let appliedFilters = {};
let offset = 0;
let busy = false;
let lastReport = null;

function textCell(row, text) { const cell = row.insertCell(); cell.textContent = text ?? "—"; return cell; }
function sideCell(row, side) {
  if (side === "BUY") textCell(row, "买入").className = "px-up";
  else if (side === "SELL") textCell(row, "卖出").className = "px-down";
  else textCell(row, "—");
}
function localTime(ns) { return ns ? new Date(Number(ns) / 1e6).toLocaleString("zh-CN", { hour12: false }) : "—"; }
function message(text, error = false) { el("status").textContent = text; el("status").dataset.error = String(error); }
async function request(url, payload) {
  const response = await fetch(url, payload === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
  if (!response.ok) { const body = await response.json().catch(() => null); throw new Error(typeof body?.detail === "string" ? body.detail : `请求失败（${response.status}）`); }
  return response.json();
}
async function perform(action) {
  if (busy) return;
  busy = true;
  const controls = [...document.querySelectorAll("main button, main input, main select")];
  const disabled = controls.map(control => control.disabled);
  controls.forEach(control => control.disabled = true);
  try { await action(); }
  catch (error) { message(error.message, true); }
  finally {
    controls.forEach((control, index) => control.disabled = disabled[index]);
    busy = false;
    updatePagination();
  }
}
function readFilters() {
  const result = {};
  for (const [key, id] of Object.entries(filterIds)) if (el(id).value) result[key] = el(id).value;
  if (el("filterStart").value) result.start_ns = new Date(el("filterStart").value).getTime() * 1e6;
  if (el("filterEnd").value) result.end_ns = new Date(el("filterEnd").value).getTime() * 1e6 + 999999999;
  if (result.start_ns > result.end_ns) throw new Error("开始时间不能晚于结束时间");
  return result;
}
function fillSelect(id, items, placeholder) {
  const select = el(id), previous = select.value;
  select.replaceChildren(new Option(placeholder, ""));
  for (const [value, label] of items) select.add(new Option(label, value));
  if ([...select.options].some(option => option.value === previous)) select.value = previous;
}
async function loadSessions(preferred = selectedSession) {
  const result = await request("/api/journal/sessions");
  const select = el("sessionSelect");
  select.replaceChildren();
  for (const session of result.sessions) {
    const state = session.session_id === result.current_session_id ? "当前" : (session.ended_ns ? "已结束" : "未正常结束");
    select.add(new Option(`${session.label} · ${localTime(session.started_ns)} · ${state}`, session.session_id));
  }
  selectedSession = result.sessions.some(session => session.session_id === preferred) ? preferred : (result.current_session_id || result.sessions[0]?.session_id);
  select.value = selectedSession || "";
  el("recordingState").textContent = result.recording ? "主模拟盘 · 正在记录" : "主模拟盘记录已暂停";
  el("newSessionForm").dataset.available = String(result.recording);
  await loadReview();
}
async function loadReview() {
  if (!selectedSession) { message("暂无实验记录"); return; }
  const query = new URLSearchParams({ ...appliedFilters, limit: "100", offset: String(offset) });
  const report = await request(`/api/journal/sessions/${selectedSession}?${query}`);
  lastReport = report;
  const { session, summary, events, orders } = report;
  renderJournalAnalytics(report.analytics);
  fillSelect("filterSymbol", session.initial.symbols.map(spec => [spec.symbol, `${spec.symbol} ${spec.name}`]), "全部股票");
  const strategies = new Map(session.initial.strategies.map(strategy => [strategy.strategy_id, strategy.name]));
  for (const order of orders) if (order.strategy_id) strategies.set(order.strategy_id, order.source_label);
  fillSelect("filterStrategy", strategies, "全部策略");
  const accounts = new Set([...session.initial.accounts.map(account => account.account_id), ...orders.map(order => order.account_id)]);
  fillSelect("filterAccount", [...accounts].sort((a, b) => a - b).map(id => [String(id), `账户 #${id}`]), "全部账户");
  el("statOrders").textContent = number.format(summary.submitted_orders);
  el("statCarried").textContent = `接续挂单 ${summary.carried_orders} 笔`;
  el("statFills").textContent = number.format(summary.fills);
  el("statQty").textContent = `成交 ${number.format(summary.filled_qty)} 股`;
  el("statCancels").textContent = number.format(summary.cancels);
  el("statTurnover").textContent = number.format(summary.turnover_micro / 1e6);
  el("statFees").textContent = number.format(summary.fee_micro / 1e6);
  const tbody = el("eventRows"); tbody.replaceChildren();
  for (const event of events) {
    const row = tbody.insertRow();
    textCell(row, localTime(event.ts_ns));
    textCell(row, eventLabels[event.event_type]).className = `event-${event.event_type.toLowerCase()}`;
    const orderCell = textCell(row, event.order_id ?? "—");
    if (event.account_id) { const account = document.createElement("small"); account.textContent = `账户 #${event.account_id}`; orderCell.append(account); }
    textCell(row, event.symbol);
    sideCell(row, event.side);
    textCell(row, event.price_tick ? (event.price_tick / 1e4).toFixed(4) : "—");
    textCell(row, event.qty || "—"); textCell(row, event.event_type === "FILL" ? (event.fee_micro / 1e6).toFixed(6) : "—");
    textCell(row, event.source_label);
    textCell(row, event.detail ? JSON.stringify(event.detail) : (statusLabels[event.reason] || event.reason));
  }
  if (!events.length) { const cell = textCell(tbody.insertRow(), "暂无记录"); cell.colSpan = 10; cell.className = "empty"; }
  const orderBody = el("orderRows"); orderBody.replaceChildren();
  for (const order of orders) {
    const row = orderBody.insertRow();
    textCell(row, order.order_id);
    textCell(row, order.symbol);
    sideCell(row, order.side);
    for (const value of [order.order_type, order.tif, order.price_tick ? (order.price_tick / 1e4).toFixed(4) : "—", order.qty, order.filled_qty, order.canceled_qty, statusLabels[order.status] || order.status, order.carried ? "是" : "否"]) textCell(row, value);
  }
  el("initialConfig").textContent = JSON.stringify(session.initial, null, 2);
  const exportQuery = new URLSearchParams(appliedFilters);
  for (const [id, path] of [["csvExport", "events.csv"], ["htmlExport", "report.html"]]) {
    el(id).href = `/api/journal/sessions/${selectedSession}/${path}?${exportQuery}`;
    el(id).setAttribute("aria-disabled", "false");
  }
  const billQuery = new URLSearchParams(report.analytics.filters);
  for (const [id, path] of [["billPreview", "bill.html"], ["billHtml", "bill.html"], ["billCsv", "bill.csv"]]) {
    const query = new URLSearchParams(billQuery);
    if (id === "billHtml") query.set("download", "true");
    el(id).href = `/api/journal/sessions/${selectedSession}/${path}?${query}`;
    el(id).setAttribute("aria-disabled", "false");
  }
  message("");
}
function updatePagination() {
  const total = lastReport?.summary.events || 0;
  el("prevPage").disabled = busy || offset === 0;
  el("nextPage").disabled = busy || offset + 100 >= total;
  el("pageMeta").textContent = total ? `第 ${offset + 1}–${Math.min(offset + 100, total)} 条，共 ${total} 条` : "共 0 条";
  el("newSessionForm").querySelector("button").disabled = busy || el("newSessionForm").dataset.available !== "true";
}
el("refresh").addEventListener("click", () => perform(() => loadSessions()));
for (const button of document.querySelectorAll("[data-chart-metric]")) button.addEventListener("click", () => {
  journalChartMetric = button.dataset.chartMetric;
  if (lastReport) renderJournalAnalytics(lastReport.analytics);
});
window.addEventListener("resize", () => { if (lastReport) renderJournalAnalytics(lastReport.analytics); });
el("sessionSelect").addEventListener("change", () => perform(async () => {
  selectedSession = el("sessionSelect").value; appliedFilters = {}; offset = 0; el("filterForm").reset(); await loadReview();
}));
el("filterForm").addEventListener("submit", event => { event.preventDefault(); perform(async () => { appliedFilters = readFilters(); offset = 0; await loadReview(); }); });
el("clearFilters").addEventListener("click", () => perform(async () => { el("filterForm").reset(); appliedFilters = {}; offset = 0; await loadReview(); }));
el("prevPage").addEventListener("click", () => perform(async () => { offset = Math.max(0, offset - 100); await loadReview(); }));
el("nextPage").addEventListener("click", () => perform(async () => { offset += 100; await loadReview(); }));
el("newSessionForm").addEventListener("submit", event => {
  event.preventDefault();
  perform(async () => {
    const label = el("sessionLabel").value.trim();
    if (!label) throw new Error("请填写实验名称");
    const result = await request("/api/journal/sessions", { label });
    appliedFilters = {}; offset = 0; el("filterForm").reset(); el("sessionLabel").value = "";
    await loadSessions(result.session_id);
  });
});
perform(() => loadSessions());

const reviewTabs = [...document.querySelectorAll(".review-nav button")];
for (const tab of reviewTabs) {
  tab.addEventListener("click", () => {
    for (const item of reviewTabs) {
      const selected = item === tab;
      item.classList.toggle("active", selected);
      item.setAttribute("aria-pressed", String(selected));
      el(item.getAttribute("aria-controls")).hidden = !selected;
    }
    if (lastReport && !el("overview").hidden) renderJournalAnalytics(lastReport.analytics);
  });
}

function connectMarket() {
  const protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const socket = new WebSocket(protocol + "//" + location.host + "/ws/market");
  socket.onopen = () => {
    el("wsDot").className = "dot dot-green";
    el("wsLabel").textContent = "行情在线";
  };
  socket.onclose = () => {
    el("wsDot").className = "dot dot-amber";
    el("wsLabel").textContent = "重连中";
    setTimeout(connectMarket, 1500);
  };
}
connectMarket();

const palette = el("cmdBackdrop");
const search = el("cmdInput");
const commandList = el("cmdList");
function renderCommands() {
  const query = search.value.trim().toLowerCase();
  const actions = [...reviewTabs, el("refresh"), el("clearFilters"), ...document.querySelectorAll(".topbar nav a:not([aria-current])")];
  commandList.replaceChildren();
  for (const action of actions) {
    if (!action.textContent.toLowerCase().includes(query)) continue;
    addCommand(action.textContent, action.tagName === "A" ? "工作区" : "复盘", () => action.click());
  }
  for (const option of el("filterSymbol").options) {
    if (!option.text.toLowerCase().includes(query)) continue;
    addCommand(option.text, "筛选股票", () => {
      el("filterSymbol").value = option.value;
      el("filterForm").requestSubmit();
    });
  }
  if (!commandList.children.length) commandList.textContent = "无匹配指令";
  commandList.firstElementChild?.classList.add("focused");
}

function addCommand(label, hint, run) {
  const button = document.createElement("button");
  button.className = "cmd-item";
  const detail = document.createElement("span");
  detail.className = "muted";
  detail.textContent = hint;
  button.append(label, detail);
  button.onclick = () => {
    palette.close();
    run();
  };
  commandList.append(button);
}

el("cmdTrigger").onclick = () => {
  search.value = "";
  renderCommands();
  palette.showModal();
};
palette.onclick = event => { if (event.target === palette) palette.close(); };
search.oninput = renderCommands;
document.addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    if (palette.open) palette.close();
    else el("cmdTrigger").click();
  }
});
search.onkeydown = event => {
  const current = commandList.querySelector(".focused");
  if (event.isComposing || !current) return;
  if (event.key === "Enter") return current.click();
  if (!["ArrowDown", "ArrowUp"].includes(event.key)) return;
  event.preventDefault();
  const next = event.key === "ArrowDown"
    ? current.nextElementSibling || commandList.firstElementChild
    : current.previousElementSibling || commandList.lastElementChild;
  current.classList.remove("focused");
  next.classList.add("focused");
  next.scrollIntoView({block: "nearest"});
};
