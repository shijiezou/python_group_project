# 低延迟模拟证券交易所与分布式策略回测平台 — 初步系统架构设计

> **文档版本**：v0.3 定稿版（已锁定 A 股五档市价、`FOK+STP` 整单回滚、纯比例费率、**口径 A（`0.7` 日常 / `1.0` 压测）排队模型 + 价格穿越兜底**，以及**原生 Windows + MSVC** 主力工具链）  
> **对齐范围**：《项目说明文档三》全部 8 个核心模块、双闭环数据流与四阶段实施路径  
> **核心设计信条**：**账本零误差优先（Zero-Drift Ledger） $\rightarrow$ 内存布局亲和加速（Cache-Friendly Kernel） $\rightarrow$ 实盘回测同构隔离（Isomorphic Sandbox）**

---

## 一、总体架构与双闭环拓扑

系统采用**“单写者确定性序列器（Single-Writer Deterministic Sequencer）+ 事件溯源（Event Sourcing）”**架构。所有改变订单簿与账户资金状态的指令必须经过严格单调递增的全局/分片序列号（`seq_id`），从而同时满足**高吞吐无锁撮合**、**并发撤单/成交无竞态**以及**回测可 100% 确定性重放**三大工程目标。

```mermaid
flowchart TB
    subgraph Clients["接入与策略层 (模块5/7/8)"]
        Term["模块8: 交易终端 UI & 对账台"]
        Bots["模块7: 对抗性做市与冲击机器人"]
        Strat["模块5: 统一同构策略实例 (BaseStrategy)"]
    end

    subgraph LiveLoop["闭环一：模拟实盘交易链路 (单写者事件序列器)"]
        GW["接入网关 / 订单路由"]
        Risk["模块2A: 前置风控校验 & 最坏成本预冻结"]
        LOB["模块1: 核心限价订单簿撮合引擎<br/>(数组双向链表 + 原子STP + Cython/Numba内核)"]
        Clear["模块2B: 双录记账原子清算状态机"]
        MD["模块3: L1/L2 行情切片合成 & 环形重传缓存"]
    end

    subgraph BacktestLoop["闭环二：分布式策略回测链路"]
        Store["模块4: Parquet分区列式存储 + DuckDB流式引擎"]
        Replay["模块5A: 单向时间推进回放器 + 防未来函数沙箱"]
        VMatch["模块5B: 虚拟撮合器 (队列位置/滑点/成交占比/阶梯费率)"]
        Dist["模块6: 分布式网格寻优调度器 + 共享内存数据平面 + 断点续跑"]
        Attr["模块8B: 量化绩效归因与多维对比报表"]
    end

    Term -->|REST / WS 下单撤单| GW
    Bots -->|异步并发委托流| GW
    Strat -->|Live ExecutionContext| GW
    GW --> Risk
    Risk -->|风控通过 OrderAccepted| LOB
    LOB -->|TradeExec / OrderCanceled / BookDelta| Clear
    LOB -->|L3 逐笔事件流 seq_id| MD
    MD -->|WS 增量推送 + 断线补帧| Term
    MD -->|实时行情事件| Bots
    MD -->|实时行情事件| Strat
    MD -.->|盘后归档落地| Store

    Store -->|Arrow RecordBatch 零拷贝流| Replay
    Replay -->|严格 <= t 历史截面视图| Strat
    Strat -->|Backtest ExecutionContext| VMatch
    VMatch -->|仿真成交回报 + 账本清算| Clear
    Dist -->|参数分片调度 & 断点管理| Replay
    VMatch --> Attr
```

---

## 二、全局精确数值规范与数据契约（Phase 1 基石）

为彻底杜绝 IEEE-754 `float64`（如 `0.1 + 0.2 != 0.3`）导致的账本尾差，同时兼顾 **Cython `nogil` / Numba `@njit` 原生 C 级整型加速**（Python `Decimal` 为堆分配对象，无法进入 `nogil` 或 `@njit` 循环），全系统统一采用 **64 位有符号定点数整数（Scaled `int64`）** 作为唯一内部计算表示，仅在 UI 展示与外部 JSON 序列化边界转换为格式化十进制字符串。

### 2.1 定点数尺度与防溢出证明

| 物理量 | 内部类型 | 缩放因子（Scale） | 最小精度单位 | `int64` 最大表示上限（$\approx 9.22 \times 10^{18}$） |
| :--- | :--- | :--- | :--- | :--- |
| **委托/成交价格 `PriceTick`** | `int64` | $S_P = 10^4$ | `0.0001` 元（兼容股票 `0.01` 与 ETF/债券 `0.001`） | $9.22 \times 10^{14}$ 元/股 |
| **委托/持仓数量 `QtyUnit`** | `int64` | $S_Q = 10^0$ | `1` 股（支持配置 `lot_size=100` 整手买与零股卖） | $9.22 \times 10^{18}$ 股 |
| **资金与账本余额 `CashMicro`** | `int64` | $S_C = 10^6$ | $10^{-6}$ 元（`1` 微元 = `0.0001` 分） | **$9.22 \times 10^{12}$ 元（9.22 万亿元/账户）** |
| **费率 `FeeRatePpm`** | `int64` | $S_F = 10^6$ | `1 ppm` = `0.01 bps` = $10^{-6}$（如万 2.5 为 `250`） | 100% 对应 `1,000,000` |
| **时间戳 `TimestampNs`** | `int64` | $10^9$ ns/s | `1` 纳秒（UTC Unix Epoch 纳秒） | 公元 2262 年 |

- **成交金额（Notional）精确换算公式**（无除法、无截断误差）：
  $$\text{Notional}_{\text{micro}} = \text{price\_tick} \times \text{qty} \times \frac{S_C}{S_P \cdot S_Q} = \text{price\_tick} \times \text{qty} \times 100$$
- **防 `int64` 中间乘法溢出的安全乘除算子（`muldiv64_ceil`）**：
  当单笔大宗成交金额达到百亿元级（$\text{Notional}_{\text{micro}} \sim 10^{16}$）时，在 Cython/C 中直接计算 `notional * fee_ppm` 会超过 $9.22 \times 10^{18}$ 触发有符号溢出（且 Windows MSVC 不支持 `__int128`）。因此强制采用商余分解式：
  $$\text{Fee}_{\text{micro}} = \left\lfloor \frac{\text{Notional}}{10^6} \right\rfloor \cdot r_{\text{ppm}} + \left\lceil \frac{(\text{Notional} \bmod 10^6) \cdot r_{\text{ppm}}}{10^6} \right\rceil$$
  其中余数乘积上界为 $(10^6 - 1) \times 10^6 < 10^{12} \ll 9.22 \times 10^{18}$，**从代数上彻底消除 64 位整型中间溢出可能**。

### 2.2 拆单手续费“次可加性超冻陷阱”的数学消解

在部分成交场景下，由于上取整函数满足 $\lceil a \rceil + \lceil b \rceil \ge \lceil a + b \rceil$（例如单股原始费率 `0.4` 微元，`2` 股整体上取整冻结 `1` 微元，但分两次各成交 `1` 股将实收 `1 + 1 = 2` 微元，导致冻结资金被击穿为 `-1` 微元）。  
**本架构采用“单位最坏成本线性预冻函数”**：
$$\text{FreezeCost}(P_{\lim}, Q, r_{\max}) = Q \times \Big( P_{\lim} \times 100 + \text{muldiv64\_ceil}(P_{\lim} \times 100,\; r_{\max},\; 10^6) \Big)$$
对任意正整数拆单组合 $Q = \sum_{i=1}^k q_i$ 及任意实际成交价 $P_i \le P_{\lim}$、实际费率 $r_i \le r_{\max}$，恒有：
$$\sum_{i=1}^k \text{ActualCost}(P_i, q_i, r_i) \le \sum_{i=1}^k q_i \cdot \text{UnitWorstCost}(P_{\lim}, r_{\max}) = \text{FreezeCost}(P_{\lim}, Q, r_{\max})$$
每次部分成交 $q_i$ 后，令剩余应冻金额为 $\text{FreezeCost}(P_{\lim}, Q_{\text{rem}}, r_{\max})$，释放冻结差额 $\Delta F = F_{\text{before}} - F_{\text{after}}$：其中 $\text{ActualCost}_i$ 划转给对手方与交易所手续费账户，价差与费差结余 $(\Delta F - \text{ActualCost}_i) \ge 0$ **实时退回买方可用资金账户**；当 $Q_{\text{rem}} = 0$ 或撤单时，冻结余额严格归零，绝无尾差残留。

---

## 三、八大核心模块工程详细设计

### 模块 1：核心限价订单簿撮合模块（Matching Engine）

1. **内存布局与数据结构（突破纯 Python 性能瓶颈）**：
   - 摒弃“每笔订单实例化一个 Python 对象 + 指针链表”的传统写法（GC 压力大、CPU 缓存命中率极低、且无法通过 Numba/Cython `nogil` 编译）。
   - **订单池（Order Arena）**：预分配连续定长数组（Struct-of-Arrays / C Struct 数组），每个槽位含 `(order_id, account_id, price_tick, open_qty, prev_slot, next_slot, status)`，通过空闲栈 `free_list` 实现 $O(1)$ 零堆分配槽位复用。
   - **价格档位表（Price Level Table）**：每个价格档位维护 `(head_slot, tail_slot, total_qty, order_count)` 侵入式双向链表头尾索引；活跃买卖价格集合采用 **`dict[price_tick, level_idx]` + 懒删除极值堆（Min-Heap 维护卖盘最优 Ask，Max-Heap 维护买盘最优 Bid）**（或在涨跌停价格笼子区间内直接采用**稠密 Tick 数组 + 64 叉分层位图 Bitset Tree**）。
   - **复杂度指标**：同档位挂单 $O(1)$、任意位置撤单（由 `order_id -> slot_idx` 哈希直达并摘除双向链表前驱后继）**严格 $O(1)$**、最优盘口查询均摊 $O(1)$。
2. **指令语义与边界保护（v0.2 已定稿）**：
   - **限价单（GTC / IOC / FOK / Post-Only）**：严格按价格优先、同价位 `head -> tail` 时间优先扫单，委托价必须在标的当日 `[lower_limit_tick, upper_limit_tick]` 涨跌停笼子内。
   - **A 股五档即时成交剩余撤销市价单（`MARKET_5LVL_IOC`）**：
     - **前置冻结**：买单严格按当日**涨停价（`upper_limit_tick`）**与最大比例费率计算最坏预冻结资金（不足则前置拒单）；卖单冻结委托股数并以跌停价为保护下限；
     - **撮合执行**：最多连续扫穿对手盘最优 **5 个不同价格档位**（`max_price_levels = 5`），扫满五档或流动性耗尽后，未成交剩余股数立即生成 `FIVE_LEVEL_IOC_REMAINDER` 自动撤单事件，将未用冻结资金与“涨停价 − 实际成交价”的价差结余 **100% 原子退回可用余额**。
3. **引擎内原子自成交防护（In-Engine Atomic STP）与 `FOK` 整单回滚**：
   - 普通订单（`GTC / IOC / MARKET_5LVL_IOC`）在配对瞬间检测到同账户挂单时，默认执行 `CANCEL_OLDEST`（撤销挂单方旧单并解冻，新单继续向后匹配）；
   - **`FOK + STP` 全单原子回滚规则**：当 `FOK`（全部成交否则整单撤销）订单在扫盘途中前几档顺利匹配他人挂单、后续档位却撞上同账户挂单触发 STP 时，**前面已匹配部分全部回滚作废（等价于无副作用预演拦截 `FOK_STP_ROLLBACK`）**——既不吃掉前序他人挂单，也不撤销自己的旧挂单，整笔 `FOK` 全额撤单解冻。
   - **纯比例费率契约**：引擎级锁死 `enable_min_commission = False`，关闭单笔最低佣金限制，全面采用纯比例 `Maker / Taker` 费率，配合线性单位预冻函数从数学上保证任意拆单零透支。
4. **三级编译加速后端设计**：
   - 定义统一的 `OrderBookKernelProtocol`，提供：(1) **Tier-0 纯 Python 数组槽位内核**（无编译依赖即可运行，吞吐量约 `3万~6万笔/秒`）；(2) **Tier-1 Cython `cdef class` + `nogil` C 数组内核**（目标吞吐 `50万~150万笔/秒`）；(3) **Tier-2 Numba `@njit` 数组内核**（适合批量回测虚拟撮合）。

---

### 模块 2：风控与账户清算模块（Pre-Risk & Double-Entry Clearing）

1. **双录记账科目体系（Chart of Accounts）**：
   系统设置四大类封闭会计科目，每笔业务事件必须生成借贷相等（$\sum \text{Credit} - \sum \text{Debit} = 0$）的原子分录（`JournalBatch`）：
   - **资金科目（单位：`CashMicro`）**：
     - `ASSET:USER_AVAILABLE:{uid}`（用户可用资金）
     - `ASSET:USER_FROZEN:{uid}`（用户交易冻结资金）
     - `REVENUE:EXCHANGE_FEE`（交易所手续费归集专户）
     - `EQUITY:INITIAL_ISSUANCE`（初始注资权益对冲科目）
   - **证券科目（单位：`QtyUnit`，按标的 `symbol` 独立核算）**：
     - `SEC:USER_AVAILABLE:{uid}:{sym}`（用户可用持仓）
     - `SEC:USER_FROZEN:{uid}:{sym}`（用户卖单冻结持仓）
     - `SEC:INITIAL_CUSTODY:{sym}`（初始证券托管总账科目）

2. **全生命周期原子分录表**：

| 业务动作 | 资金分录（Delta 守恒） | 证券分录（Delta 守恒） |
| :--- | :--- | :--- |
| **买单委托冻结** | `USER_AVAILABLE[B] -= F0`<br/>`USER_FROZEN[B] += F0` | 无变动 |
| **卖单委托冻结** | 无变动 | `SEC_AVAIL[S] -= Q0`<br/>`SEC_FROZEN[S] += Q0` |
| **撮合成交清算**<br/>（成交额 $N$，买费 $f_B$，卖费 $f_S$，买方释放冻结 $\Delta F$） | `USER_FROZEN[B] -= ΔF`<br/>`USER_AVAILABLE[B] += (ΔF - N - f_B)`<br/>`USER_AVAILABLE[S] += (N - f_S)`<br/>`EXCHANGE_FEE += (f_B + f_S)`<br/>*核验：$-\Delta F + (\Delta F - N - f_B) + (N - f_S) + (f_B + f_S) \equiv 0$* | `SEC_FROZEN[S] -= q`<br/>`SEC_AVAIL[B] += q`<br/>*核验：$-q + q \equiv 0$* |
| **撤单 / IOC 剩余撤销 / STP 撤单** | 买单：`USER_FROZEN[B] -= F_rem`，`USER_AVAILABLE[B] += F_rem` | 卖单：`SEC_FROZEN[S] -= Q_rem`，`SEC_AVAIL[S] += Q_rem` |

3. **独立全局守恒审计器（Reconciliation Auditor）**：
   任意时刻运行独立核验函数，强制断言以下四个恒等式绝对误差为 `0`：
   1. $\forall u, s$: `avail >= 0` 且 `frozen >= 0`（无透支、无超冻）；
   2. $\sum_u (\text{CashAvail}_u + \text{CashFrozen}_u) + \text{ExchangeFee} \equiv -\text{EquityInitialIssuance}$；
   3. $\forall s,\; \sum_u (\text{SecAvail}_{u,s} + \text{SecFrozen}_{u,s}) \equiv -\text{SecInitialCustody}_s$；
   4. $\forall u$: `CashFrozen[u] == sum(active_buy_orders[u].frozen_cash)` 且 `SecFrozen[u,s] == sum(active_sell_orders[u,s].open_qty)`（订单簿挂单状态与账本冻结状态严格双射对齐）。

---

### 模块 3：实时行情切片与广播模块（Market Data Slicer & Gateway）

1. **撮合与广播异步解耦**：撮合线程仅向定长无锁环形缓冲区（RingBuffer）追加轻量级二进制/元组事件 `(seq_id, ts_ns, event_type, price, qty, side)`，耗时 $< 200\text{ ns}$，绝不等待网络 I/O。
2. **双流合成机制**：
   - **逐笔流（Incremental Stream）**：每条盘口变动与逐笔成交携带严格连续递增的 `symbol_seq_id`。
   - **定时切片流（L1/L2 Snapshot Conflation）**：按可配置窗口（如 `50ms` / `100ms`）合成 Top-10 买卖档位快照 `(last_seq_id, bids[10], asks[10], last_price, cum_vol, cum_turnover, vwap)`，解决高频冲击下前端渲染过载问题。
3. **序列号断线检测与两级补帧协议**：
   - 客户端检测 `msg.seq_id > local_seq_id + 1` 即判定丢包，发送 `{"op": "resync", "symbol": "000001.SZ", "from_seq": local_seq_id + 1}`：
     - **轻量级增量补帧**：若缺口 $\Delta \text{seq} \le 4096$ 且仍在服务端内存 `ReplayRingBuffer(capacity=65536)` 窗口内，直接按序补发缺失的增量帧；
     - **全量快照降级重建**：若断线过久超出环形窗口，服务端立即下发最新完整 `L2Snapshot(last_seq_id=S)`，客户端清空本地镜像并以 `S` 为新基线继续消费 `seq_id > S` 的增量流。

---

### 模块 4：历史行情存储引擎模块（Parquet + DuckDB）

1. **列式存储 Schema 与物理分区规范**：
   - 采用 Hive 分区目录：`data/parquet/market={mkt}/date={YYYY-MM-DD}/symbol={sym}/part-000.parquet`，每分区内**写入前强制按 `(ts_ns ASC, seq_id ASC)` 预排序**，启用 `ZSTD(level=3)` 压缩与字典编码（`symbol`）+ Delta 编码（`ts_ns`, `price_tick`）。
   - 核心字段全部采用定点数整数存储（`ts_ns: INT64`, `seq_id: INT64`, `event_type: UINT8`, `price_tick: INT64`, `qty: INT64`, `bid_px_1..5: INT64`, `ask_px_1..5: INT64`），压缩比可达原始 CSV/JSON 的 `8x ~ 15x`。
2. **毫秒级低内存流式读取路径**：
   - 利用 DuckDB 分区裁剪（Partition Pruning）与 Parquet RowGroup Min-Max 统计索引跳过无关区间；
   - **严禁使用 `fetchdf()` 全量拉入内存或 `fetchone()` 逐行装箱**；统一调用 `conn.execute(sql).fetch_record_batch(rows_per_batch=65536)` 输出零拷贝 PyArrow `RecordBatch` 列块，在多标的回测时通过堆优先队列对各标的块游标执行多路归并推进。

---

### 模块 5：事件驱动策略回测引擎与防未来函数沙箱

1. **零修改同构策略契约（Isomorphic Strategy Contract）**：
   策略仅继承唯一抽象基类 `BaseStrategy` 并通过注入的 `StrategyContext` 交互，完全感知不到底层连接的是 `LiveExchangeAdapter` 还是 `HistoricalBacktestAdapter`：
   ```python
   class BaseStrategy(Protocol):
       def on_init(self, ctx: StrategyContext) -> None: ...
       def on_market_tick(self, ctx: StrategyContext, tick: MarketSnapshotView) -> None: ...
       def on_order_update(self, ctx: StrategyContext, report: OrderReport) -> None: ...
       def on_trade_fill(self, ctx: StrategyContext, fill: TradeFill) -> None: ...
       def on_timer(self, ctx: StrategyContext, ts_ns: int) -> None: ...
   ```
2. **三层防未来函数（Anti-Lookahead）硬件级沙箱隔离**：
   - **时钟劫持层**：禁用真实系统时间，策略只能调用 `ctx.now_ns()`，返回值严格锁定为当前正在分发的事件时间戳 $t_{\text{curr}}$。
   - **内存边界遮罩层（Zero-Copy Bounded Read-Only View）**：底层全量历史 NumPy 列数组存储于引擎私有闭包中；每次推进至索引 `cursor_idx`（对应 $t \le t_{\text{curr}}$）时，仅构造 `arr[:cursor_idx + 1]` 的 `flags.writeable = False` 切片拷贝/受控窗口缓冲区（禁止暴露 `.base` 指向全量未来数组的原始引用！详见原型 `sandbox.py` 实现）。
   - **异步委托延迟对齐层**：策略在 `on_market_tick(t0)` 中调用 `submit_order()` **绝不在 $t_0$ 当笔 Tick 立即成交**！委托被封装为未来时间戳 $t_0 + \Delta t_{\text{latency}}$（默认模拟网关往返延迟 `1ms ~ 5ms`）的 `OrderArrivalEvent` 压入事件队列，彻底杜绝“看到当前 Tick 成交价后以同一历史瞬时价格零延迟买入”的隐性未来函数。
3. **高保真虚拟撮合器（Virtual Matcher）**：
   - **主动吃单（Taker）**：按对手盘多档深度逐档扣减 + 冲击滑点模型 $\Delta P = \eta \cdot \sigma \cdot (q / V_{\text{adv}})^\gamma$，并施加**单 Tick 最大成交占比上限**（如不超过当笔历史真实成交量的 `10% ~ 20%`）。
   - **被动挂单（Maker 口径 A 排队消耗 + 价格穿越兜底模型，v0.3 已定稿）**：
     - **初始入队**：挂单进入某价位 $P_0$ 时置于队尾，`queue_ahead = visible_depth(P_0)`；
     - **价格穿越兜底规则（Price-Through Override）**：只要历史行情最新成交价严格穿透我方被动挂单价（买单出现 `last_px < order_px`，如挂 `10.00` 买而市场成交 `9.99`；卖单出现 `last_px > order_px`），无论估算剩余多少排队量，**一律立即判定该笔挂单 100% 全部按挂单价成交**；
     - **同价位排队消耗公式（口径 A：`tail_cancel_pessimism` $\in [0.0, 1.0]$）**：设区间真实同价成交量为 $V_{\text{trade}}$，盘口净撤单量为 $V_{\text{net\_cancel}} = \max(0, \Delta D_{\text{drop}} - V_{\text{trade}})$：
       $$\Delta Q_{\text{cancel\_ahead}} = \left\lfloor V_{\text{net\_cancel}} \times (1 - \text{tail\_cancel\_pessimism}) \right\rfloor$$
       $$\text{queue\_after\_cancel} = \max\big(0,\; Q_{\text{ahead}} - \Delta Q_{\text{cancel\_ahead}}\big)$$
       $$\text{fillable\_qty} = \min\Big(\text{open\_qty},\; \max(0,\; V_{\text{trade}} - \text{queue\_after\_cancel})\Big)$$
       - **准入标准**：日常策略筛选默认 `tail_cancel_pessimism = 0.7`（仅将 30% 净撤单归因至前方）；实盘上线前压力测试强制设为 `1.0`（前方撤单归因 0%，必须 100% 靠真实成交量吃穿队列或触发价格穿越兜底）。前方撤单仅将排位推进至队首（`0`），绝不在零成交时虚构撮合。
   - **纯比例 Maker/Taker 与周期阶梯费率**：关闭单笔最低佣金门槛，统一复用模块 2 双录清算内核记账。

---

### 模块 6：分布式网格寻优调度模块

1. **可插拔执行后端 + 共享内存零拷贝数据平面**：
   - 针对网格寻优“同一份 GB 级历史行情、数百组不同超参数”的典型读密集特征，若通过 Redis/网络反复序列化发送行情数据，I/O 开销将吞噬 80% 以上算力。
   - **单机多核模式（支持 Windows / Linux 无外部中间件运行）**：主进程通过 DuckDB 将目标回测区间行情一次性加载至 `multiprocessing.shared_memory`（或内存映射 Arrow IPC 文件 `mmap`），Worker 进程仅接收 `(task_id, shm_name, schema_meta, params_dict)`（消息体 `< 1 KB`），实现多进程**物理内存零拷贝共享**与接近线性的多核加速比。
   - **多机集群模式**：封装统一 `TaskBackend` 抽象，Linux 集群优先启用 `Ray`（原生 Plasma 共享内存对象存储），异构队列环境支持 `Celery + Redis`（Worker 节点本地挂载共享 Parquet/只读缓存）。
2. **幂等断点续跑（Checkpoint & Resume）**：
   - 对 `(strategy_version_hash, data_range_hash, canonical_json(params))` 计算 `SHA-256` 作为唯一确定性 `task_key`，持久化状态表 `PENDING -> RUNNING(heartbeat_ts) -> COMPLETED / FAILED`（本地默认 SQLite WAL 模式，集群支持 Redis/Postgres）。进程意外中断后重启自动跳过 `COMPLETED` 任务并回收超时僵尸 `RUNNING` 任务。

---

### 模块 7 & 模块 8：对抗性仿真机器人与终端归因

1. **模块 7（多生态仿真代理群）**：
   - **库存偏置做市商（Avellaneda-Stoikov 简化版）**：围绕公允中间价 $m_t$ 计算保留价 $r_t = m_t - q_{\text{inv}} \gamma \sigma^2$，双边高频挂撤单提供盘口深度，并在库存偏离时主动斜移报价；
   - **动量趋势代理 & 均值回归套利代理**：消费模块 3 实时切片流，制造跨档扫单与均值回复力量；
   - **泊松流动性压力注入器（Shock Bot）**：按泊松过程随机触发大额保护市价冲击单或瞬时撤空单边流动性，专门检验模块 1/2 在极端行情下的撮合稳定性与账本守恒性。
2. **模块 8（交易终端与归因面板）**：
   - **后端网关**：`FastAPI + uvicorn + websockets`（当前主机环境已预装就绪），暴露下单/撤单/账户查询 REST 接口与多频道行情/成交推送 WebSocket；
   - **前端可视化**：基于 TradingView `Lightweight Charts` 渲染毫秒级 K 线与深度图（Depth Chart）+ 十档盘口闪烁面板 + 多策略净值/水下回撤对比曲线；
   - **量化归因指标库**：向量化计算年化收益率（CAGR）、年化波动率、夏普比率（Sharpe）、索提诺比率（Sortino）、卡尔玛比率（Calmar）、最大回撤及修复期、胜率、盈亏比、换手率与手续费损耗占比。
