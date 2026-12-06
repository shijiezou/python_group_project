# 低延迟模拟证券交易所与分布式策略回测平台（v2.0 完整交付版）

> **工程定位**：完整还原现代电子证券交易所“事前风控预冻结 $\rightarrow$ 限价订单簿高速撮合 $\rightarrow$ 原子自成交防护与回滚 $\rightarrow$ 定点双录清算 $\rightarrow$ 实时序列行情广播”全闭环，并构建与之 **100% 策略接口同构** 的千万级列式存储、复权双轨、多标的共享资金池轮动与 Ray / Arrow 零拷贝分布式回测寻优平台。  
> **完整说明书**：项目的架构拓扑、数学契约、交易规则、API/SDK 规范与实测基准详见 [系统描述与技术说明书](docs/00_project_description.md)。  
> **目录隔离**：全部代码、编译扩展、测试与架构文档独立位于 `quant_sim_exchange/` 下，不干扰工作区根目录其他文件。

---

## 一、当前交易所与回测平台功能全景

| 核心能力域 | 已实现功能明细 | 终端 / 代码入口 |
| :--- | :--- | :--- |
| **1. 高速撮合与微观订单类型** | Cython `nogil` 稠密档位侵入式双向链表 LOB + $O(1)$ 开放寻址哈希撤单；支持 `LIMIT`、`POST_ONLY`、A 股 **五档即时成交剩余撤销（`MARKET_5LVL_IOC`）** 及 `GTC / IOC / FOK`；支持 `CANCEL_OLDEST / NEWEST / BOTH` 自成交防护（STP）与 **FOK 扫盘遇 STP 100% 整单原子回滚** | 模拟委托面板、[_fast_core.pyx](src/matching/_fast_core.pyx) |
| **2. 事前风控、双录清算与可视化审计** | 64 位精确整数定点价格（$10^{-4}$ 元）与微元现金（$10^{-6}$ 元）、防溢出 `muldiv64_ceil`、买单涨停价/委托价最坏手续费预冻结、纯比例 Maker/Taker 费率；终端内置 **「清算与风控审计看板」** 实时展示资金/持仓零误差状态灯、STP 拦截数、FOK 回滚数及预冻结托管明细 | 顶部「清算与风控看板」、[reconcile_audit.py](src/ledger/reconcile_audit.py) |
| **3. 序列行情网关与端到端纳秒遥测** | 实时十档 L2 快照、逐笔成交、从 1 秒到日线的七档 K 线聚合、WebSocket `frame_seq` 增量补帧与全量快照回退。内置 `time.perf_counter_ns()` 三阶段延迟探针（撮合内核 / 网关至行情中枢 / WebSocket 推送端到端 `P50 / P95 / P99`）与一键 40 笔在线压测 | 顶部延迟 HUD、[latency_tracker.py](src/analytics/latency_tracker.py) |
| **4. 非齐次泊松订单流与多倍速仿真** | 引入非齐次泊松过程（`NHPPFlowScheduler`）动态切换「开盘簇拥流、连续均衡流、流动性瞬间枯竭、尾盘高频簇」四类盘口生态，支持终端一键切换 **`1x / 5x / 10x`** 倍速与均匀/泊松节拍 | 仿真控制面板、[simulation_agents.py](src/bots/simulation_agents.py) |
| **5. 盘口与账户状态无损快照（Save / Load）** | 基于 SQLite `WAL` + `zlib` 序列化完整订单簿各档位 FIFO 排队序列、各账户可用/预冻结资产、K 线序列与做市商挂单上下文，支持一键保存与秒级无损恢复极端行情现场（恢复后守恒误差严格为 `0`） | 仿真控制「快照持久化」、[snapshot_store.py](src/storage/snapshot_store.py) |
| **6. 复权因子双轨机制与防未来沙箱** | 策略信号计算采用严格无前视偏差的 **后复权连续价（`adj_factor_ppm`）** 杜绝分红送转除权跳空引发均线伪死叉；撮合挂单、涨停预冻结、滑点与分红派息入账严格采用 **真实不复权成交价**；支持口径 A（`0.7` 日常 / `1.0` 纯悲观准入）排队模型与价格穿越 100% 成交兜底 | [corporate_actions.py](src/backtest/corporate_actions.py)、[engine.py](src/backtest/engine.py) |
| **7. 共享资金池多标的动态轮动回测** | 单一共享现金池支持跨多只标的（如平安银行、宁德时代、贵州茅台、沪深300ETF）截面动量打分与「先卖释放现金 $\rightarrow$ 再按最坏预冻结整手买入」两阶段动态调仓再平衡，支持同屏叠加后复权双轨 vs 纯不复权信号对照及动态仓位权重图 | 策略回测「组合轮动与复权双轨」、[portfolio_engine.py](src/backtest/portfolio_engine.py) |
| **8. 通用 L2 寻优、二维参数热力图与 Ray 扩展** | 支持选择任意缓存 Arrow 零拷贝 L2 数据集或在线生成新标的切片，自定义快慢均线搜索起止与步长，支持 **Arrow 零拷贝进程池** 与 **Ray 分布式 Actor** 双后端，自动渲染 **二维参数高原热力图（Parameter Heatmap）** 诊断过拟合风险 | 策略回测「合成数据寻优与热力图」、[grid_scheduler.py](src/distributed/grid_scheduler.py) |
| **9. 独立 Python 策略接入 SDK** | 提供同步 `SimExchangeClient` 与异步 `AsyncSimExchangeClient`（REST 委托/撤单/快照 + WebSocket 自动断线补帧行情流 + 同构策略外部轮询运行器），可在本地脚本或 Jupyter Notebook 直接接入模拟交易所 | [src/sdk/client.py](src/sdk/client.py)、[sdk_live_strategy_demo.py](examples/sdk_live_strategy_demo.py) |

---

## 二、在线延迟与离线吞吐双指标实测摘要

| 指标类别 | 测试链路 / 场景 | 实测指标表现 |
| :--- | :--- | :--- |
| **离线批流极限吞吐** | Cython `nogil` 环形批流全闭环（风控 + 涨停预冻 + LOB 撮合 + 双录清算） | **`6,450,643 笔/秒`（645.1 万笔/秒）**；Python 逐笔绑定 **`180.3 万笔/秒`** |
| **在线撮合内核延迟** | `ex.submit_order` 单笔事前风控 + 撮合 + 双录清算（`perf_counter_ns`） | **P50 = `5.2 µs`** \| P95 = `6.4 µs` \| **P99 = `11.6 µs`** |
| **在线网关至 WebSocket 推送** | HTTP 委托进入网关 $\rightarrow$ 风控撮合 $\rightarrow$ 行情切片 $\rightarrow$ `ws.send_json` 帧发出 | **P50 = `618.6 µs`（0.62 ms）** \| P95 = `771.7 µs` \| **P99 = `1,002.6 µs`（1.00 ms）** |
| **跨进程客户端完整回路** | 独立进程 `httpx` 发单 $\rightarrow$ Windows Loopback TCP $\rightarrow$ 撮合 $\rightarrow$ WS 客户端收帧解码 | **P50 = `10.92 ms`** \| P95 = `12.59 ms` \| **P99 = `13.68 ms`** |
| **分布式 6 亿 Tick 多核扩展** | 240 组超参数 × 250 万 L2 Tick（6 亿 Tick），`1 / 2 / 4 / 8` 核加速曲线 | **Arrow-mmap 8 核**：`1.041s`（**`6.16x` 加速，5.76 亿 Tick/秒**）<br/>**Ray Actor 8 核**：`1.169s`（**`5.42x` 加速，5.13 亿 Tick/秒**） |
| **双录账本全局守恒** | 100 万笔混合冲击、快照存取恢复、除权分红与共享资金池轮动 | 现金净漂移 **`0` 微元**，证券总持仓净漂移 **`0` 股** |

---

## 三、快速启动与 SDK 调用示例

### 1. 编译、测试与启动 Web 终端

```powershell
cd "d:\antigravity project\quant_sim_exchange"
python -m pip install setuptools -r requirements.txt
python setup_cython.py build_ext --inplace
python -m pytest tests -v
python run_terminal.py
```

浏览器访问 `http://127.0.0.1:8765` 即可使用完整模拟交易与策略回测终端。

### 2. 使用独立 Python SDK 接入外部策略

```python
from src.sdk import SimExchangeClient
from src.strategies.builtin_strategies import PassiveSpreadMakerStrategy

with SimExchangeClient("http://127.0.0.1:8765") as client:
    strategy = PassiveSpreadMakerStrategy(symbol="000001.SZ", quote_qty=100, requote_interval_ticks=3)
    summary = client.run_strategy_polling(strategy, symbol="000001.SZ", steps=20, interval_sec=0.05)
    print(summary)
    print(client.get_audit_dashboard()["risk_counters"])
```

### 3. 复现端到端延迟与 Ray 1/2/4/8 核加速基准

```powershell
python scripts/benchmark_latency_and_ray_scaling.py
python scripts/run_final_acceptance_benchmark.py
```
