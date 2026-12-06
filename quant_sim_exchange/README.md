# 低延迟模拟证券交易所与分布式策略回测平台（v1.0 全链路交付版）

> **工程范围**：完整还原现代电子证券交易所“前置风控冻结 $\rightarrow$ 限价订单簿高速撮合 $\rightarrow$ 双录原子清算 $\rightarrow$ 实时行情广播”闭环，并构建与之 **100% 策略接口同构** 的千万级列式存储与多核零拷贝分布式回测寻优平台。  
> **目录说明**：本工程全部代码、编译扩展、测试与架构文档独立位于 `quant_sim_exchange/` 下，不干扰工作区根目录其他项目文件。

---

## 当前功能与使用范围

终端启动后可以在两个工作区操作。**模拟交易**可使用本机机器人生成的连续行情，也可下载公开历史 K 线进行交互回放。**策略回测**支持用已缓存的公开 K 线比较多个区间，也保留合成 L2 样本的网格寻优。

| 模块 | 当前实现 | 使用入口 |
| --- | --- | --- |
| 撮合 | Cython 限价订单簿支持价格优先、时间优先、撤单、五档市价余量撤销和仅挂单。限价委托带 GTC、IOC、FOK 选项。引擎覆盖自成交防护和 FOK 遇自成交的原子回滚 | 模拟委托、账户挂单 |
| 风控与清算 | 定点价格与现金、涨跌停校验、买单资金与卖单持仓预冻结、Maker/Taker 比例费率、双录清算和独立守恒对账 | 账户持仓、核验账本 |
| 实时行情 | L2 十档、逐笔成交、秒线与分钟线、按标的订阅。WebSocket 网关支持按序列增量补帧和全量快照回退 | 模拟交易、校验补帧 |
| 历史存储 | 按日期和标的分区的 Parquet，DuckDB 区间裁剪和流式读取，Arrow IPC 内存映射切片 | 存储模块和验收脚本 |
| 策略回测 | Python 事件驱动引擎和 Numba 参数化内核。事件驱动引擎支持共享策略接口、防未来数据、模拟队列、滑点、成交占比与费率 | 策略模块、策略回测 |
| 网格调度 | Arrow 内存映射单机多进程、SQLite 任务断点、按 p = 0.7 筛选、前十组按 p = 1.0 复核。调度器另有可选 Ray 路径 | 运行回测、调度模块 |
| 实时仿真 | 库存偏置做市、动量、均值回归、五档流动性冲击。内置双均线策略通过实时适配器运行 | 仿真控制、机器人模块 |
| 绩效归因 | 净值与回撤、收益、夏普、索提诺、卡尔玛、胜率、毛利、费用、滑点和现金差额 | 策略回测、参数排名 |

- **交易终端**固定使用模拟账户 1，提供平安银行、宁德时代、贵州茅台、沪深 300 ETF 四个标的。撮合与账户状态存于进程内，服务重启后重置。暂停仿真控制后台机器人，手动委托和压力注入仍可使用。
- **回测终端**的「历史行情对比」可选择缓存周期、多个股票和 2 至 4 段日期，使用内置双均线或本地 Python 策略比较收益、回撤和滑点。「合成数据寻优」仍使用平安银行 2026-12-04 的 120,000 条合成 L2 Tick 和内置策略，单次 64 组参数，支持断点续算和重新计算。外部实时行情与券商订单接入尚未实现。
- **历史回放**支持沪深 A 股、不复权 5/15/30/60 分钟与日线、日期过滤、多标的同步播放、单步与模拟委托。仿真控制提供可调的报价档数、每档股数和扫盘强度，历史回测可在同一区间对比多个扫盘强度。使用方式与指标口径见 [历史回放与策略实测](docs/05_historical_replay.md)。
- **低延迟验收**见 [v1.0 验收报告](docs/04_final_acceptance_report.md)。报告的每秒 645.1 万笔是 Cython 批流撮合与清算的历史吞吐量。终端的后台仿真循环每轮休眠约 300 毫秒，浏览器与 API 端到端延迟尚未建立验收数据。

---

## 📂 工程目录全景图

```text
quant_sim_exchange/
├── README.md                                        # 项目总览、模块导航与一键运行手册
├── requirements.txt                                 # Windows Python 3.13 & Colab 全兼容依赖清单
├── setup_cython.py                                  # 跨平台 Cython 编译脚本（MSVC /O2 /GL 与 GCC -O3）
├── run_terminal.py                                  # 一键启动实时交易与回测归因 Web 终端 (127.0.0.1:8765)
├── docs/
│   ├── 01_system_architecture_and_contracts.md      # 系统架构设计与定点双录契约详设 (v0.3)
│   ├── 02_bottlenecks_and_unresolved_issues.md      # 工程瓶颈攻克记录与 Windows 底层红线清单
│   ├── 03_windows_msvc_and_colab_guide.md           # 原生 Windows MSVC 配置与 Google Colab 协同指南
│   └── 04_final_acceptance_report.md                # v1.0 全链路 8 大模块与 4 大验收指标实测报告
├── src/
│   ├── core/
│   │   ├── fixed_point.py                           # 64位定点数算子、防溢出 muldiv64_ceil 与线性预冻结函数
│   │   └── models.py                                # 订单、A股五档市价、FOK+STP回滚、快照与双录分录契约
│   ├── matching/
│   │   ├── order_book.py                            # 模块1参考实现：预分配槽位双向链表 LOB + 原子 STP
│   │   ├── _fast_core.pyx                           # 模块1&2联合Cython nogil内核 (645万笔/秒全闭环)
│   │   └── _fast_core.cp313-win_amd64.pyd           # MSVC 编译生成的原生高性能扩展模块
│   ├── ledger/
│   │   ├── clearing_house.py                        # 模块2参考实现：涨停预冻结、纯比例费率双录清算内核
│   │   └── reconcile_audit.py                       # 独立自动化全市场资金/持仓守恒与盘口双射审计器
│   ├── market_data/
│   │   └── hub.py                                   # 模块3：L1/L2切片、1s/1m K线合成、seq_id断线补帧网关
│   ├── storage/
│   │   └── parquet_store.py                         # 模块4：Hive分区ZSTD Parquet + DuckDB流式引擎 + Arrow mmap
│   ├── backtest/
│   │   ├── sandbox.py                               # 模块5A：防未来函数沙箱、口径A排队与价格穿越100%成交兜底
│   │   └── engine.py                                # 模块5B：滑点/成交占比/阶梯费率同构回测引擎 + Numba加速核
│   ├── strategies/
│   │   └── builtin_strategies.py                    # 实盘与回测零修改共用的同构策略基类、双均线与被动做市策略
│   ├── distributed/
│   │   └── grid_scheduler.py                        # 模块6：Arrow mmap多进程/Ray调度、SQLite断点续跑与1.0压测
│   ├── bots/
│   │   └── simulation_agents.py                     # 模块7：库存偏置做市商、动量趋势、均值回归与五档流动性冲击代理
│   ├── analytics/
│   │   └── attribution.py                           # 模块8A：夏普/索提诺/卡尔玛/最大回撤与毛利-费用-滑点归因引擎
│   └── terminal/
│       ├── app.py                                   # 模块8B：FastAPI + WebSocket 实时交易与回测归因服务端
│       └── static/index.html                        # 自包含高分屏 K 线、十档盘口、冲击注入与净值对比终端 UI
├── scripts/
│   └── run_final_acceptance_benchmark.py            # 四大验收指标自动化压测脚本 (1M撮合/10M存储/600M并行回测)
└── tests/
    ├── verify_preliminary_design.py                 # 核心定点契约、A股五档市价、FOK+STP与排队边界验证
    ├── test_core_contracts_and_rules.py             # 核心业务规则与防未来函数酷刑单测套件
    ├── test_fast_core_cython.py                     # Cython vs Python 5万笔逐微元差分对拍 + 100万笔压测
    └── test_full_8modules_acceptance.py             # 模块 3~8 全栈集成、断点续跑与 WebSocket 补帧测试
```

---

## 🏆 核心实测性能与验收指标摘要

- **核心撮合 + 双录清算吞吐量**：Python 逐笔调用 **`180.3 万笔/秒`**，Cython `nogil` 批流 **`645.1 万笔/秒`**；
- **账本绝对守恒性**：100 万笔混合冲击与多代理五档市价风暴后，独立对账校验全市场现金与证券误差绝对值严格为 **`0`**；
- **千万级列式存储与流式读取**：1,000 万笔 L2 Tick 压缩落盘仅 `198.7 MB`，全量流式读取达 **`774.1 万行/秒`**（内存增量仅 `+243 MB`）；
- **多核并行网格寻优加速比**：240 组参数 × 250 万 Tick（共 6 亿 Tick），8 核 Arrow `mmap` 零拷贝并行耗时 **`1.131s`**（较单核 `8.714s` 实现 **`7.70x` 加速比，96.3% 线性扩展效率**），自动完成 `0.7` 筛选与 `1.0` 纯悲观准入压测。

---

## 快速启动

使用 Windows 时，请先安装 Visual Studio Build Tools 的 C++ 工具集。详细说明见 [Windows 与 Colab 编译指南](docs/03_windows_msvc_and_colab_guide.md)。

```powershell
git clone https://github.com/shijiezou/python_group_project.git
cd python_group_project/quant_sim_exchange

python -m pip install setuptools -r requirements.txt
python setup_cython.py build_ext --inplace
python -m pytest tests -q
python run_terminal.py
```

打开 [本地终端](http://127.0.0.1:8765)。启动器也可指定端口，例如 `python run_terminal.py --port 8766`。

源码包含 Cython 内核。编译产物、本机数据缓存和 SQLite 回测检查点由本机生成。首次运行合成数据寻优时，终端会创建演示数据。要使用公开历史行情，请在「模拟交易 → 历史回放」里先下载所需标的和日期，再打开「策略回测 → 历史行情对比」。

完整性能基准可运行 `python scripts/run_final_acceptance_benchmark.py`。
