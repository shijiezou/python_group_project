# 低延迟模拟证券交易所与分布式策略回测平台 — 系统描述与技术说明书

> **版本**：v2.0 全链路完整交付版  
> **运行平台**：Windows 11（MSVC `14.44` 原生编译） / Linux / Google Colab（Python `3.13+`）  
> **工程根目录**：`quant_sim_exchange/`

---

## 一、项目概述与核心设计理念

本项目面向高频微观市场结构研究、量化交易策略研发与金融工程教学实训，从零构建了一套集 **微秒级模拟电子证券交易所（在线交易闭环）** 与 **亿级 Tick 分布式策略回测寻优平台（离线投研闭环）** 于一体的全栈量化基础设施。

系统围绕三大核心工程准则设计：

1. **双录账本零误差优先（Zero-Drift Double-Entry Ledger）**  
   全链路摒弃 `float64` 浮点账务运算，统一采用 **64 位精确整数定点数（Scaled `int64`）** 表示价格、股数、微元资金、百万分比费率与复权因子；所有委托预冻结、部分成交价差退回、撤单解冻、手续费归集及除权分红均遵循封闭会计恒等式，任何时刻全市场资金与证券净漂移严格等于 `0`。
2. **内存亲和与无锁编译加速（Cache-Friendly Native Kernels）**  
   核心限价订单簿与事前风控清算状态机采用 Cython `cdef` 连续结构体数组与 `nogil` 环形指令批流实现（吞吐达 **645.1 万笔/秒**，网关内单笔撮合中位延迟 **5.2 µs**）；参数化策略网格回测采用 Numba `@njit` 编译核配合 PyArrow IPC `memory_map` 操作系统级零拷贝页共享与 Ray 有状态 Actor 集群，单机 8 核吞吐突破 **5.76 亿 Tick/秒**。
3. **实盘与回测 100% 接口同构（Isomorphic Strategy Sandbox）**  
   策略代码仅依赖统一的 `IsomorphicStrategy` 与 `IsomorphicContext` 协议，无需修改一行逻辑即可在 **历史事件驱动防未来沙箱**、**公开历史 K 线仿真回放场**、**内置多代理对抗合成盘** 以及 **外部独立 Python SDK 进程** 四种环境中无缝运行。

---

## 二、总体系统架构与工程模块全景

### 2.1 双闭环数据流拓扑

```mermaid
flowchart TB
    subgraph Access["交互终端与外部接入层"]
        UI["Linear 精密 Web 终端<br/>(十档盘口 / K线 / 风控审计抽屉 / 热力图)"]
        SDK["独立 Python 策略 SDK<br/>(SimExchangeClient / Async WS)"]
        Bots["多代理对抗生态 + 非齐次泊松调度器<br/>(做市 / 动量 / 均值回归 / 五档冲击)"]
    end

    subgraph Online["闭环一：在线低延迟模拟交易所"]
        GW["FastAPI + WebSocket 网关<br/>(perf_counter_ns 端到端延迟探针)"]
        Core["Cython nogil 风控撮合清算一体核<br/>(涨停预冻结 + 数组双向链表LOB + STP + FOK回滚)"]
        Hub["实时行情切片与广播中枢<br/>(1 秒至日线聚合 + frame_seq 二级断线补帧)"]
        Snap["SQLite + Zlib 无损状态快照库<br/>(盘口 FIFO 队列与账户一键 Save/Load)"]
        Audit["独立双录对账与硬件风控计数器"]
    end

    subgraph Offline["闭环二：离线列式存储与分布式回测"]
        Store["Hive 分区 ZSTD Parquet + DuckDB 2.0 流式引擎<br/>+ Arrow IPC 内存映射切片器"]
        Hist["新浪财经公开历史 K 线缓存库<br/>(5m~1d 多标的回放与冲击剂量对照)"]
        Sandbox["防未来函数同构回测引擎<br/>(口径A 0.7/1.0 排队 + 价格穿越 + 复权双轨制)"]
        Port["共享资金池多标的组合轮动引擎<br/>(截面动量 + 先卖后买再平衡 + 分红送转结算)"]
        Dist["分布式参数网格调度器<br/>(Arrow-mmap 进程池 / Ray Actor + SQLite 断点续跑)"]
        Attr["向量化绩效归因与二维参数高原热力图"]
    end

    UI <-->|REST & WebSocket| GW
    SDK <-->|REST & Auto-Resync WS| GW
    Bots -->|动态泊松节拍 1x/5x/10x| Core
    GW --> Core
    Core --> Hub
    Hub -->|增量推送 / 快照重置| GW
    Core <--> Snap
    Core --> Audit

    Store -->|零拷贝 OS 页共享| Dist
    Store --> Sandbox
    Hist --> GW
    Hist --> Port
    Dist --> Sandbox
    Sandbox --> Attr
    Port --> Attr
    Attr --> UI
```

### 2.2 源码目录结构与职责映射

| 路径 | 所属子系统 | 核心功能职责 |
| :--- | :--- | :--- |
| [fixed_point.py](../src/core/fixed_point.py) | 数值契约基石 | 64 位定点标度定义、防溢出商余分解乘除算子 `muldiv64_ceil`、最坏成本线性预冻函数 |
| [models.py](../src/core/models.py) | 领域数据模型 | 委托单、成交单、订单状态、A 股五档市价、STP 自成交模式与账本分录契约 |
| [order_book.py](../src/matching/order_book.py) | 撮合参考实现 | 纯 Python 预分配数组槽位双向链表限价订单簿（用于与 Cython 核逐微元差分对拍） |
| [_fast_core.pyx](../src/matching/_fast_core.pyx) | 高性能撮合清算核 | Cython `nogil` 事前风控、预冻结、稠密档位 LOB、原子 STP、`FOK` 回滚、风控计数与快照导出恢复 |
| [clearing_house.py](../src/ledger/clearing_house.py) | 双录清算参考核 | 独立双录记账状态机（现金与证券可用/冻结四象限流转、纯比例 Maker/Taker 计费） |
| [reconcile_audit.py](../src/ledger/reconcile_audit.py) | 独立守恒审计器 | 扫描全市场账户余额、手续费归集与盘口未成交挂单，独立验证资金/证券零漂移与双射一致性 |
| [hub.py](../src/market_data/hub.py) | 实时行情中枢 | 消费撮合事件环，生成 L2 十档快照与 1 秒至日线的七档 K 线，维护 65,536 帧环形缓存实现断线补帧与慢客户端降级 |
| [history.py](../src/market_data/history.py) | 公开历史行情源 | 对接新浪财经公开 A 股 K 线接口（`5m/15m/30m/60m/1d`），本地 SQLite 持久化缓存与覆盖范围校验 |
| [parquet_store.py](../src/storage/parquet_store.py) | 列式 Tick 存储 | Hive `(date, symbol)` 分区 ZSTD Parquet 读写、Numba 千万级合成器、DuckDB 流式裁剪与 `.arrow` 切片物化 |
| [snapshot_store.py](../src/storage/snapshot_store.py) | 状态快照持久化 | 基于 SQLite `WAL` + `zlib` 的交易所完整盘口 FIFO 队列、账户资产与 K 线无损保存/恢复管理器 |
| [sandbox.py](../src/backtest/sandbox.py) | 微观排队与沙箱 | 防未来函数校验、口径 A（`0.7` 日常 / `1.0` 压测）被动排队消耗模型与价格穿越 100% 成交规则 |
| [corporate_actions.py](../src/backtest/corporate_actions.py) | 复权因子双轨层 | 分红派息与送转拆股事件建模、严格因果无前视偏差的后复权因子序列（`adj_factor_ppm`）计算 |
| [engine.py](../src/backtest/engine.py) | 事件驱动回测引擎 | 同构策略回测主循环（含网关延迟队列、成交参与率上限、平方根冲击滑点、复权双轨与 Numba 网格加速核） |
| [portfolio_engine.py](../src/backtest/portfolio_engine.py) | 多标的组合轮动 | 统一共享现金池下的跨标的截面动量打分、先卖后买两阶段动态调仓、除权结算与等权基准归因 |
| [historical_comparison.py](../src/backtest/historical_comparison.py) | 历史多窗口对照 | 同一策略在多个历史区间或不同五档扫盘冲击强度下的横向收益、回撤与滑点（bp）对照实验 |
| [builtin_strategies.py](../src/strategies/builtin_strategies.py) | 同构策略与适配器 | `IsomorphicStrategy` 抽象基类、双均线趋势策略、被动价差做市策略及实盘直连适配器 |
| [grid_scheduler.py](../src/distributed/grid_scheduler.py) | 分布式寻优调度 | 支持 `Arrow-mmap` 进程池与 `Ray` 分布式 Actor、微批动态工作窃取、SQLite 断点续跑与二维参数热力图构建 |
| [simulation_agents.py](../src/bots/simulation_agents.py) | 对抗仿真机器人 | 库存偏置双边做市商、盘口失衡动量代理、均值回归套利代理、五档冲击代理与 `NHPPFlowScheduler` 泊松调度器 |
| [historical_replay.py](../src/bots/historical_replay.py) | 历史行情回放场 | 将公开历史 K 线作为外生锚点驱动独立模拟订单簿，支持暂停/单步/倍速委托与本地策略挂接 |
| [attribution.py](../src/analytics/attribution.py) | 量化绩效归因 | 年化收益、波动率、夏普、索提诺、卡尔玛、最大回撤、胜率及“毛利 − 手续费 − 滑点 = 净损益”分解 |
| [latency_tracker.py](../src/analytics/latency_tracker.py) | 端到端延迟探针 | 采集撮合内核、网关至行情中枢、下单至 WebSocket 推送三阶段纳秒分布（`Min / P50 / P95 / P99 / Mean`） |
| [client.py](../src/sdk/client.py) | 独立 Python SDK | 同步 `SimExchangeClient` 与异步 `AsyncSimExchangeClient`，支持外部脚本或 Notebook 接入模拟交易所 |
| [app.py](../src/terminal/app.py) / [index.html](../src/terminal/static/index.html) | 全栈交易与回测终端 | FastAPI 异步网关 + 零外部前端框架依赖的 Linear 精密暗色交易与量化分析工作台 |

---

## 三、核心数学规范与交易业务规则

### 3.1 64 位定点数值体系与防溢出算子

为消除浮点精度尾差并适配 Windows 64 位 MSVC `LLP64` 模型（其中 C `long` 仅为 32 位，全部底层代码显式绑定 `int64_t`），系统定义如下定点尺度：

| 物理量 | 内部类型 | 缩放倍率 | 最小分辨精度 | 单账户安全表示上限 |
| :--- | :---: | :---: | :--- | :--- |
| 价格 `PriceTick` | `int64` | $10^4$ | `0.0001` 元（兼容股票 `0.01` 与 ETF `0.001`） | $9.22 \times 10^{14}$ 元 |
| 数量 `Qty` | `int64` | $10^0$ | `1` 股 | $9.22 \times 10^{18}$ 股 |
| 现金 `CashMicro` | `int64` | $10^6$ | $10^{-6}$ 元（`1` 微元） | `9.22 万亿元` |
| 费率 `FeePpm` | `int64` | $10^6$ | `1 ppm = 0.01 bps`（如万 2.5 记为 `250`） | `100%` |
| 复权因子 `AdjPpm` | `int64` | $10^6$ | $10^{-6}$ 倍（初始基准 `1,000,000`） | $9.22 \times 10^{12}$ 倍 |

- **成交本金换算**：$\text{Notional}_{\text{micro}} = \text{price\_tick} \times \text{qty} \times 100$。
- **防中间乘法溢出上取整算子（`muldiv64_ceil`）**：
  $$\text{Fee}_{\text{micro}} = \left\lfloor \frac{\text{Notional}}{10^6} \right\rfloor \cdot r_{\text{ppm}} + \left\lceil \frac{(\text{Notional} \bmod 10^6) \cdot r_{\text{ppm}}}{10^6} \right\rceil$$
  将百亿级名义本金的乘法上界压缩至 $< 10^{12}$，无需 128 位整数即可在任意平台上杜绝溢出。
- **拆单预冻结线性次可加性守恒**：引擎关闭单笔最低佣金限制（`enable_min_commission = False`），采用纯比例 Maker（默认 `1.0 bps`）/ Taker（默认 `2.5 bps`）费率，买单按每股最坏成本线性预冻结：
  $$\text{Freeze}(P_{\text{worst}}, Q, r_{\max}) = Q \times \left(100 P_{\text{worst}} + \text{muldiv64\_ceil}(100 P_{\text{worst}}, r_{\max}, 10^6)\right)$$
  从而在数学上保证任意分笔部分成交的实收本金与手续费之和恒小于等于释放的预冻结额，价差与费差实时退回可用现金，挂单全成或撤单后冻结余额精确归零。

### 3.2 微观订单类型、五档市价与 `FOK + STP` 原子回滚

1. **涨跌停价格笼子**：每只标的注册 `[lower_limit_tick, upper_limit_tick]` 与最小报价单位 `tick_step`，越界限价单在事前风控阶段直接拒单（`REJECTED_PRICE_BAND`）。
2. **A 股五档即时成交剩余撤销（`MARKET_5LVL_IOC`）**：
   - 买单事前按当日 **涨停价** 计算最大预冻结资金；
   - 撮合时严格按价格优先连续扫穿对手盘最优 **至多 5 个不同价格档位**；
   - 扫满 5 档或对手盘耗尽后，剩余未成交股数立即触发自动撤单（`CX_5LVL_IOC`），未动用预冻资金与成交价改善结余原子退回买方可用账户。
3. **自成交防护（STP）与 `FOK` 整单原子回滚**：
   - 普通委托（`GTC / IOC / MARKET_5LVL_IOC`）支持 `CANCEL_OLDEST`（默认撤旧挂单并解冻，新单继续扫盘）、`CANCEL_NEWEST`、`CANCEL_BOTH`；
   - **`FOK + STP` 原子性保障**：当 `FOK` 订单在前序档位可顺利吃掉他人挂单、但在后续档位遭遇同账户挂单触发 STP 时，引擎执行 **两阶段只读可行性预演拦截（`FOK_STP_ROLLBACK`）**——前序档位不发生任何成交，己方旧挂单亦不被误撤，整笔 `FOK` 无副作用撤单解冻。

### 3.3 被动排队模型（口径 A）与复权因子双轨制

1. **口径 A 被动挂单排队消耗公式**：
   设全局悲观系数 $p \in [0.0, 1.0]$（对应撤单发生在队尾的比例），队首有效减少量为：
   $$\Delta Q_{\text{ahead}} = V_{\text{trade}} + \lfloor V_{\text{net\_cancel}} \times (1 - p) \rfloor$$
   - **日常策略筛选**：默认采用 $p = 0.7$（假设仅 30% 净撤单位于我方挂单前方）；
   - **实盘上线前强制准入压测**：自动对 Top-K 参数组复跑 $p = 1.0$（纯悲观边界，必须完全依靠真实成交量吃穿前方全部队列）；
   - **价格穿越兜底（Price-Through Override）**：一旦历史行情最新成交价严格劣于我方被动挂单价（买单遇 $P_{\text{last}} < P_{\text{bid}}$ 或卖单遇 $P_{\text{last}} > P_{\text{ask}}$），无论剩余估算队列多少，立即判定 **100% 全部按挂单价成交**。
2. **复权因子双轨机制（Dual-Track Corporate Actions）**：
   - **信号轨（后复权连续价）**：以回测起点 $t_0$ 为锚（$AF(t_0) = 1.0$），仅在除权除息时刻 $t_{\text{ex}} \le t$ 递推累乘 $AF(t)$，既保持跨越分红送转日的价格序列平滑连续（防止均线/动量指标因除权跳空发出虚假卖出信号），又严格满足因果律（绝不泄漏未来分红信息，区别于存在未来函数污染的前复权）；
   - **清算轨（真实不复权价）**：委托价格校验、买单预冻结、成交扣款及除权日红股派发/现金红利入账均严格使用当日真实不复权市场价格与整手股数。

---

## 四、功能工作区与子系统使用说明

### 4.1 模拟交易工作区（Live Trading & Replay）

1. **实时盯盘 K 线与十档盘口**。顶部行情带展示标的涨跌幅、窗口最高/最低、成交量额、序列号与延迟。主图支持 1 秒、1 分钟、5 分钟、15 分钟、30 分钟、1 小时和日线，可用滚轮缩放，或点击「回到最新」恢复默认视野。连接旧版行情服务时，较长周期采用现有 1 分钟成交数据聚合，覆盖范围取决于服务保留的分钟线。十字线标出北京时间和指针对应的价格。悬停在蜡烛实体上可查看最高价、最低价及相对上一根收盘的涨跌幅，缺少上一根时显示本根开收幅。图中可叠加 MA、EMA、阻力与支撑线、持仓成本与盈亏，以及成交买卖点。盘口底部显示十档买卖力量占比。
2. **双模式交易面板（手动委托 + 实盘策略 Bot）**：
   - **手动委托模式**：提供红买绿卖胶囊切换、价格步进器、数量与成交额（CNY）双向整手换算、五档比例滑块，以及 **「附带止盈 / 止损盯盘」** 条件触发框；
   - **策略交易模式**：支持直接在模拟盘一键创建并启动 **双均线趋势跟踪、盘口区间网格做市、RSI 超买超卖回归、TWAP 匀速拆单、条件止盈止损盯盘** 五类实盘机器人。
3. **底部五页签综合工作台**：
   - **当前委托**：支持按「全部 / 仅手动委托 / 仅策略挂单」筛选、查看已成/未成股数及一键全撤；
   - **历史委托与成交**：完整记录手动与策略每笔成交的角色（Maker/Taker）、成交额、手续费与单笔实现盈亏；
   - **资产与持仓**：展示总权益、可用/冻结现金、持仓成本均价、浮动盈亏及一键「看图 / 止盈止损 / 市价卖平」快捷操作；
   - **策略交易与实时盯盘**：毫秒级刷新每个策略的实时指标信号、净持仓、挂单/成交数、累计净收益、迷你净值火花线，支持随时暂停、恢复、平仓终止或移除；
   - **盘口冲击与快照设置**：集成五档市价冲击注入、对手盘做市参数调节及 SQLite 状态快照无损存取（Save / Load）。
5. **清算与风控审计看板**：点击顶部「清算与风控看板」，实时查看资金/证券双录守恒指示灯、STP 拦截数、FOK 原子回滚数、五档撤单数、事前风控拒单细分、买单预冻结托管表以及 **在线三阶段延迟分位数表**（支持一键运行 40 笔端到端压测）。
6. **公开历史行情回放**。点击顶部「历史回放」，可按代码与日期下载新浪财经沪深 A 股历史 K 线并启动独立回放会话。支持暂停、单步推进、模拟下单及通过环境变量挂载本地自定义策略。盯盘图可在回放基准周期与更粗周期之间切换，聚合使用已播放的行情。

### 4.2 策略回测工作区（Distributed Backtest & Portfolio）

回测工作区提供三大专业模式页签：

1. **历史行情对比**：基于本地缓存的公开 A 股 K 线，支持「不同日期区间对照（2~4 段）」与「同区间不同扫盘冲击强度对照（剂量响应实验）」，输出净收益率、最大回撤、成交滑点（bp 与元）及多曲线叠加对比图。
2. **组合轮动与复权双轨**：在统一共享资金池下运行多标的截面动量动态轮动回测，支持一键勾选对比「后复权信号双轨制 vs 纯不复权原始信号」，展示双轨复权增益、等权买入持有基准超额收益、多标的动态仓位权重曲线及分标的成交/分红/复权因子归因表。
3. **合成数据寻优与热力图**：
   - 支持从下拉列表选择任意缓存 L2 `.arrow` 数据集，或指定标的与 Tick 规模（6 万 ~ 60 万条）在线生成新数据集；
   - 支持自定义快慢均线搜索起点、终点、步长，自由切换 **Arrow 零拷贝进程池** 或 **Ray 分布式 Actor** 后端及 `1 / 2 / 4 / 8` 并发核数；
   - 自动渲染交互式 **二维参数热力图（`Fast × Slow` 平均夏普分布与参数高原稳健度评分）**，悬停可检视单元格收益/夏普，点击色块直接联动下方参数排名、净值与水下回撤曲线。

---

## 五、接口规范与独立 Python SDK

### 5.1 核心 REST 与 WebSocket 接口速查

| 方法与路径 | 功能描述 |
| :--- | :--- |
| `GET /api/symbols` | 获取当前市场全部标的参数、最新价、涨跌停笼子与仿真状态 |
| `GET /api/snapshot/{symbol}` | 获取指定标的十档 L2 盘口快照、买卖价差与最近逐笔成交 |
| `GET /api/klines/{symbol}?interval=1s&limit=120` | 获取指定标的 K 线序列，模拟盘支持 `1s`、`1m`、`5m`、`15m`、`30m`、`1h`、`1d`，回放支持基准周期及更粗周期 |
| `GET /api/account/{account_id}` | 查询账户可用/冻结现金、持仓市值与活跃未成交挂单列表 |
| `POST /api/order` / `POST /api/cancel` | 提交委托单（返回状态码与撮合内核微秒耗时）/ 撤销指定挂单 |
| `POST /api/shock` / `POST /api/bots/settings` | 注入五档市价流动性冲击 / 在线重配做市商档数与挂单量 |
| `GET/POST /api/sim/speed` / `POST /api/sim/toggle` | 查询或切换 `1x/5x/10x` 倍速与非齐次泊松流 / 暂停或恢复仿真 |
| `GET /api/audit/dashboard` / `GET /api/reconcile` | 获取清算守恒状态灯、风控硬件计数与预冻结明细 / 触发独立全量对账 |
| `GET /api/latency/stats` / `POST /api/latency/benchmark` | 查询实时三阶段延迟分位数 / 运行多笔自动端到端延迟压测 |
| `GET /api/snapshots` / `POST /api/snapshots/save\|load` | 列出、保存或无损恢复交易所盘口与账户快照 |
| `GET /api/datasets/l2` / `POST /api/datasets/l2/generate` | 列出本地 Arrow 零拷贝 L2 数据集 / 在线生成指定标的 L2 数据集 |
| `POST /api/backtest/run_grid` | 执行自定义参数范围与指定后端（`process_mmap` / `ray`）网格寻优并返回热力图 |
| `POST /api/backtest/portfolio/run` | 执行共享资金池多标的动态轮动与后复权/不复权双轨对比回测 |
| `WS /ws/market?symbol=000001.SZ` | 实时推送 `L2_SNAPSHOT`、`TRADE`、`BOOK_DELTA`；支持 `{"op":"resync","from_seq":N}` 断线补帧 |

### 5.2 独立 Python 策略 SDK 接入示例

无需打开网页编辑器，策略研发人员可在本地脚本或 Jupyter Notebook 中通过 `src.sdk` 直接接入运行中的模拟交易所：

```python
import asyncio
from src.sdk import AsyncSimExchangeClient, SimExchangeClient
from src.strategies.builtin_strategies import PassiveSpreadMakerStrategy

# 1. 同步模式：外部直接驱动零修改同构策略并查询风控审计看板
with SimExchangeClient("http://127.0.0.1:8765") as client:
    strat = PassiveSpreadMakerStrategy(symbol="000001.SZ", quote_qty=100, requote_interval_ticks=3)
    result = client.run_strategy_polling(strat, symbol="000001.SZ", account_id=1, steps=20, interval_sec=0.05)
    client.cancel_all_orders(account_id=1, symbol="000001.SZ")
    print("外部策略运行摘要:", result)

# 2. 异步模式：订阅 WebSocket 实时行情流（内置 frame_seq 丢包自动补帧）与端到端延迟测量
async def async_demo():
    async with AsyncSimExchangeClient("http://127.0.0.1:8765") as aclient:
        bench = await aclient.benchmark_e2e_ws_latency(symbol="000001.SZ", n_orders=30)
        print(f"客户端实测端到端延迟 P50={bench['p50_us']} µs, P99={bench['p99_us']} µs")

asyncio.run(async_demo())
```

---

## 六、实测性能基准与自动化验证体系

### 6.1 核心性能实测汇总（Intel Core i9-14900HX · Windows 11 · Python 3.13.7）

| 评估维度 | 测试方法与工作负载 | 实测结果 |
| :--- | :--- | :--- |
| **离线批流撮合清算吞吐** | 100 万笔混合委托（含风控、涨停预冻、LOB、STP、双录清算） | Cython `nogil` 批流：**`645.1 万笔/秒`**；Python 逐笔调用：**`180.3 万笔/秒`** |
| **在线撮合内核延迟** | 网关内 `submit_order` 单笔实测（200 笔预热后采样） | **P50 = `5.20 µs`**，P95 = `6.38 µs`，**P99 = `11.59 µs`** |
| **服务端网关至 WS 帧推出** | HTTP 委托入站 $\to$ 风控撮合 $\to$ 行情切片 $\to$ `ws.send_json` 完成 | **P50 = `618.60 µs`（0.62 ms）**，P95 = `771.66 µs`，**P99 = `1,002.58 µs`（1.00 ms）** |
| **跨进程客户端完整回路** | 独立进程 `httpx` POST $\to$ TCP Loopback $\to$ 撮合 $\to$ WS 客户端收帧 | **P50 = `10.92 ms`**，P95 = `12.59 ms`，**P99 = `13.68 ms`** |
| **千万级列式存储与扫描** | 1,000 万条 L2 Tick ZSTD Parquet 落盘与 DuckDB 2.0 流式读取 | 磁盘占用 `198.7 MB`（`4.99x` 压缩），全量流式扫描 **`774.1 万行/秒`**（内存增量 `+243 MB`） |
| **6 亿 Tick 多核扩展加速** | 240 组参数 × 250 万 Tick（`1 / 2 / 4 / 8` 核实测） | **Arrow-mmap 8 核**：`1.041s`（**`6.16x` 加速，5.76 亿 Tick/秒**）<br/>**Ray Actor 8 核**：`1.169s`（**`5.42x` 加速，5.13 亿 Tick/秒**） |

### 6.2 自动化测试

运行 `python -m pytest tests -v` 可执行全部 **29 项**自动化测试。

- [test_core_contracts_and_rules.py](../tests/test_core_contracts_and_rules.py)：定点数次可加性预冻结、五档市价余量撤单、`FOK+STP` 整单回滚、口径 A 排队与价格穿越、防未来函数酷刑测试。
- [test_fast_core_cython.py](../tests/test_fast_core_cython.py)：64 位 `LLP64` 溢出防护验证、Cython 内核与纯 Python 参考实现 5 万笔随机指令逐微元 100% 一致对拍。
- [test_full_8modules_acceptance.py](../tests/test_full_8modules_acceptance.py)：WebSocket 增量补帧与慢消费者背压保护、同构策略跨回测/实盘零修改运行、SQLite `WAL` 中途断电恢复续跑、REST/WS 端到端对账。
- [test_historical_replay.py](../tests/test_historical_replay.py) & [test_historical_comparison.py](../tests/test_historical_comparison.py) & [test_bot_shock_controls.py](../tests/test_bot_shock_controls.py)：公开行情下载缓存、回放时钟推进、多区间/多冲击剂量对照实验与机器人参数隔离验证。
- [test_nine_improvements.py](../tests/test_nine_improvements.py)：专项验证在线端到端延迟压测、通用 L2 热力图、无损快照存取、除权双轨复权防伪卖、共享资金池组合轮动、Python SDK、泊松多倍速流、风控审计硬件计数及 Ray 分布式结果一致性。
- [test_live_strategy_trading.py](../tests/test_live_strategy_trading.py) 覆盖网格做市、TWAP 策略的运行流程及手动委托附带的止盈止损触发。[test_kline_periods.py](../tests/test_kline_periods.py) 覆盖多周期 K 线聚合、北京时间日界线和历史回放午间休市。

---

## 七、系统已知边界与扩展说明

1. **公开历史回放的数据粒度边界**：新浪财经免费公开接口提供的是已完成分钟线/日线 OHLCV（外生参考价格路径），不含历史真实逐笔 L3 委托流；深度十档与冲击滑点研究建议使用内置事件驱动 L2 回测引擎或导入自有历史逐笔 Parquet 数据。
2. **交易制度覆盖边界**：系统已完整实现涨跌停笼子、五档市价、Post-Only、STP、FOK 原子回滚、Maker/Taker 纯比例费率与除权分红双轨结算；尚未引入 A 股 `T+1` 隔日交收锁仓、科创板盘后固定价格交易或真实外部券商实盘柜台通道。
3. **硬件内存建议**：在 16 GB 内存主机上运行千万级参数网格时，建议并发 Worker 数保持在物理大核数以内（`<= 8`），以充分利用 Arrow `memory_map` 零拷贝共享优势并避免操作系统虚拟内存交换开销。
