# SIMEX 模拟证券交易所与策略回测

SIMEX 是一个本地运行的证券交易仿真平台，用于验证撮合、清算、市场冲击和量化策略。它包含实时模拟交易、公开历史行情回放、策略回测和独立的久留美交易模拟器。各模式均使用模拟资金。

## 快速开始

**Windows 桌面版**。下载 `SIMEX-Setup-x64.exe`，安装后从开始菜单打开 SIMEX。安装包包含撮合与回测依赖、预置行情和微软签名的 WebView2 离线安装程序，大小为 408.1 MB。 [下载安装包](https://github.com/shijiezou/python_group_project/releases/tag/simex-2026.12.08) · [桌面版使用与构建](desktop/README.md) · [更新日志](CHANGELOG.md)

**源码版**。按下文编译启动，在浏览器打开本机终端。安装包与源码版都支持深色、浅色和跟随系统主题。

## 功能入口

首页点击「登录 / 注册」创建本地账号。主交易终端、回测、复盘和游戏需登录后进入。同一应用实例一次使用一个账号，切换账号会退出原登录；每个账号拥有独立的模拟市场、交易账户、策略、行情缓存、快照与复盘数据库。

主模拟盘在操作成功后、每 30 秒及正常关闭时自动保存。再次登录或重启后恢复资金、持仓、挂单、订单历史、策略参数与执行进度，市场默认暂停，点击继续后再推进交易。登录会话有效期为 7 天，可主动退出。自动存档不包含历史回放进度和游戏会话进度；游戏在切换账号后重新开始。

账号信息保存在 `data/accounts.sqlite3`，密码使用加盐 scrypt 散列，登录凭据只保存散列。个人文件位于 `data/profiles/<用户编号>/`；桌面版仍以 `%LOCALAPPDATA%\\SIMEX\\data` 为根目录。已有无账号数据保留在原目录，不会自动归入新账号。新账号使用原主终端的初始模拟资金与持仓规则。

| 模式 | 功能 |
| --- | --- |
| [首页](http://127.0.0.1:8765/) | 项目封面，以及模拟交易、策略回测、交易复盘和游戏的统一入口 |
| [模拟交易](http://127.0.0.1:8765/terminal) | 手动委托、策略挂单、实时盘口与逐笔成交、资产与持仓、清算审计、延迟统计、盘口快照 |
| [交易复盘](http://127.0.0.1:8765/journal) | 实验分组、持久交易事件、按股票/策略/时间查询、CSV 明细和离线 HTML 报告 |
| 模拟交易 → 历史回放 | 下载并缓存多只沪深标的的公开 K 线，按同一时钟逐步或连续回放，在模拟盘口下单 |
| 策略回测 → 历史行情对比 | 用同一策略比较不同日期区间或不同扫盘强度，查看净收益率、最大回撤和成交滑点 |
| 策略回测 → 合成数据寻优 | 生成 L2 数据，运行快慢均线参数网格、组合轮动和复权信号对照，查看收益曲线与参数热力图 |
| [久留美模拟器](http://127.0.0.1:8765/game) | 独立账户与盘口、四个章节、杠杆与 SAN、突发事件、情报与跟单、可调时间倍率 |

## 安装与启动

以下命令适用于 Windows 源码安装，已验证 Python 3.13 和 MSVC。Windows 需要 Visual Studio Build Tools 的 C++ 工作负载。Linux 或 Colab 的编译说明见 [Windows 与 Colab 构建指南](docs/03_windows_msvc_and_colab_guide.md)。

```powershell
git clone https://github.com/shijiezou/python_group_project.git
cd python_group_project/quant_sim_exchange
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install setuptools -r requirements.txt
.\.venv\Scripts\python.exe setup_cython.py build_ext --inplace
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe run_terminal.py
```

打开 [SIMEX 首页](http://127.0.0.1:8765/)，选择模拟交易、策略回测、交易复盘或久留美模拟器。也可直接打开 [交易终端](http://127.0.0.1:8765/terminal)。服务默认绑定本机回环地址。若端口已占用，可用 `python run_terminal.py --port 8766` 启动另一实例，并访问对应端口。接口定义可在运行时查看 [FastAPI 文档](http://127.0.0.1:8765/docs)。

源码版首次运行可直接使用基础合成盘与久留美模拟器。为全部 100 支 A 股准备本地历史缓存并启用扩展模拟盘，请在项目目录执行以下命令，再启动终端。也可在历史回放面板按需下载特定标的和周期。完整安装包已带预置缓存。

```powershell
.\.venv\Scripts\python.exe -m scripts.build_market_history --start 2023-12-07 --end 2026-12-07
.\.venv\Scripts\python.exe -m scripts.build_market_history --period 5m --start 2023-12-07 --end 2026-12-07
.\.venv\Scripts\python.exe -m scripts.build_market_history --period 60m --start 2023-12-07 --end 2026-12-07
```

## 模拟交易与盯盘

- 支持 `LIMIT`、`POST_ONLY` 和五档即时成交后撤销余量（`MARKET_5LVL_IOC`），以及 `GTC / IOC / FOK`。撮合按价格和时间优先，支持自成交保护和 FOK 回滚。
- 委托面板可拖动仓位比例并吸附到 0%、25%、50%、75%、100%，可查看或撤销当前委托。底部面板固定高度，通过内部滚动查看完整列表。
- K 线支持 1 秒、1 分、5 分、15 分、30 分、1 小时和 1 日。滚轮缩放、拖动回看，十字线显示时间和价格，悬停蜡烛查看高低价和涨跌幅。
- 主终端的 15 分、30 分、1 小时和日线可接入本地历史缓存。1 秒、1 分和 5 分在盯盘页使用当前仿真进程积累的成交。游戏使用独立的模拟历史和实时成交。
- 在「盘口冲击与快照设置」调整做市报价档数、每档数量和扫盘强度。可切换仿真节拍、注入买卖五档冲击或保存盘面快照。

## 行情来源与市场冲击

「模拟交易 → 历史回放」支持下载新浪财经公开的沪深 A 股不复权 OHLCV。选择股票、日期以及 5 分、15 分、30 分、60 分或日线。每次请求可获得的范围受数据源限制，页面会显示缓存实际覆盖的首末日期。已下载数据可在本机重复使用。

| 数据模式 | 价格、流动性与冲击 |
| --- | --- |
| 实时合成盘 | 做市商根据最近成交和库存调整报价，动量与均值回归代理观察价格和盘口。扩展模拟盘增加持续变化的大盘和行业因子、个股噪声，以及按这些因子交易一篮子股票的机构席位。吃单消耗深度，成交影响库存及后续报价。 |
| 历史 K 线回放 | 已完成 K 线给出历史参考价，模拟做市商提供可交易的盘口。策略委托能影响模拟成交、库存和滑点，原始历史 K 线路径保持为外生数据。 |
| 事件驱动 L2 回测 | 根据盘口深度、排队模型、成交参与率和平方根冲击估计执行，支持手续费与网关延迟建模。终端参数网格使用单独的 Numba 执行核。 |
| 久留美游戏 | 标的参考价受共同因子、个股噪声、均值回归和消息情绪影响。多个做市席位在不同价位提交可成交的独立限价单，流动性收缩会减少深度。 |

公开 K 线只包含区间 OHLCV。逐笔成交顺序、历史挂单队列和委托造成的真实反事实价格需要更细粒度的数据。回放模型和可调参数见 [公开行情回放与策略实测](docs/05_historical_replay.md)。

### 完整安装包预置行情

| 周期 | 覆盖范围 | 股票数 | K 线数 |
| --- | --- | ---: | ---: |
| 日线 | 2023-12-07 至 2026-12-07 | 100 | 72,560 |
| 60 分钟 | 约两年，截止 2026-12-07 | 100 | 196,600 |
| 5 分钟 | 2026-10-12 至 2026-12-07 | 100 | 193,100 |

共 462,260 根不复权 OHLCV。个股停牌会减少实际根数。盯盘页可用完整的 5 分钟线合成 15 分钟和 30 分钟线。下载菜单与回测周期列表以本地已有数据为准。

## 扩展模拟市场

100 支 A 股的最近日收盘价为模拟盘提供起始参考，连同原有沪深 300 ETF 共 101 个可交易标的。可按代码、简称或行业搜索。每个标的有两个做市席位、一个趋势席位和一个反转席位。跨标的机构根据大盘趋势和行业因子买卖一篮子股票，模拟避险、均衡和风险偏好阶段。成交后的库存和成交价会影响后续报价。手动单、策略单和机构单共用同一撮合与清算引擎。

## 策略回测与 Python 策略

1. 选择预置缓存已有的股票和周期，或在「模拟交易 → 历史回放」下载同周期、多标的的历史行情。
2. 在「策略回测 → 历史行情对比」刷新缓存列表并选择股票与策略。
3. 选择 **不同日期区间** 比较 2 至 4 个时间窗口，或选择 **不同扫盘强度** 在同一窗口比较 2 至 4 组冲击。冲击对照也可设定报价档数、每档挂单量和冲击间隔。
4. 对照表显示各组实际覆盖日期、净收益率、最大回撤和成交滑点。滑点以发单时最近已发布的历史收盘价为基准，正值表示执行成本。各组分别从相同初始资金和随机种子开始。

自定义策略在本地 Python 模块中实现 [`IsomorphicStrategy`](src/strategies/builtin_strategies.py) 接口。用 `on_tick(ctx, tick)` 处理当前标的已发布的行情，通过 `on_fill` 接收模拟成交。以下用内置策略演示注册，实际使用时改成自己的 `module:Class`。

```powershell
$env:SIMEX_REPLAY_STRATEGY = 'src.strategies.builtin_strategies:DualMATrendStrategy'
$env:SIMEX_REPLAY_STRATEGY_PARAMS = '{"symbol":"000001.SZ","fast_window":6,"slow_window":20,"order_qty":200,"threshold_ticks":100}'
.\.venv\Scripts\python.exe run_terminal.py
```

重启后，可在历史回放挂载该策略，也可在历史区间或冲击对比中选择「本地 Python」。独立运行策略可使用 [同步与异步 SDK](src/sdk/client.py)，参考 [外部策略示例](examples/sdk_live_strategy_demo.py)。

外部策略同样需要登录。先在网页注册账号，再在 Python 中调用 `client.login(username, password)`；异步客户端使用 `await client.login(username, password)`，行情连接会携带同一登录会话。示例程序可用 `python examples/sdk_live_strategy_demo.py --username your_name` 启动，密码由终端隐藏输入。`--base-url` 可指定实际服务地址。退出会话会使该会话的交易访问失效。

```python
from getpass import getpass
from src.sdk import SimExchangeClient

with SimExchangeClient("http://127.0.0.1:8765") as client:
    client.login("your_name", getpass("Password: "))
    print(client.get_account())
```

新增账号接口：`POST /api/auth/register`、`POST /api/auth/login`、`GET /api/auth/me` 和 `POST /api/auth/logout`。注册和登录使用 JSON 字段 `username` 与 `password`。用户名为 3–32 位字母、数字、中文、下划线、点或短横线，密码为 8–128 位；浏览器使用 HttpOnly、SameSite=Strict 会话 Cookie。行情 WebSocket 也要求登录。接口保持只监听本机。

## 交易记录与复盘

主终端顶部点击「交易复盘」，或打开 `/journal`。程序启动后自动创建一份实验记录，持久保存手动委托、页面创建的策略和内置同构策略的订单参数、逐笔成交、撤单原因、手续费，以及策略和市场设置变化。记录使用独立 SQLite 数据库，重启程序后仍可查询，数量不受界面最近 300 条成交的限制。

1. 在模拟交易中下单或创建策略，再进入「交易复盘」点击「刷新记录」。
2. 选择实验，按股票、交易来源、具体策略、账户、事件类型或时间筛选。统计覆盖全部匹配事件，时间线每页显示 100 条。
3. 点击「下载 CSV」保存全部匹配事件，或下载可离线打开和打印的 HTML 报告。报告包含事件明细、完整实验的订单状态，以及起始和结束账户配置。
4. 填写名称并点击「开始新记录实验」，从当前账户状态切分下一份记录。此操作不会重置资金、持仓、盘口或运行中的策略；已有挂单只接续剩余数量。恢复盘口快照也会自动切分新实验，避免订单编号和撮合序列回退后混入旧记录。

### 图表与交易账单

复盘页提供累计成交额、累计手续费、买卖成交金额和各股票成交额图表。累计成交额图可切换为「累计交易净收支」，悬停、点击或按 Tab 聚焦数据点可查看时间与金额。时间区间按成交跨度自动汇总为最多约 81 个点，股票分布显示成交额最高的 6 只，其余合并。

图表与账单沿用已应用的股票、来源、策略、账户和时间筛选，统计全部匹配成交，不受事件类型和时间线分页影响。例如选择「撤单」后，时间线只显示撤单，而图表和账单仍展示该股票、账户及时间范围内的成交。页面已分别标注统计口径。

在「生成交易账单」中可预览独立账单，下载 HTML 或 CSV，或在预览中点击「打印 / 保存 PDF」。HTML 账单不依赖联网资源，可离线打开；PDF 使用浏览器的打印功能生成。账单包括实验及生成时间、买卖资金汇总、账户汇总、股票汇总和按时间排列的逐笔资金流水。

- 买入支出 = 买入成交额 + 买入手续费。
- 卖出收入 = 卖出成交额 - 卖出手续费。
- 交易净收支 = 卖出收入 - 买入支出；手续费已计入收支，不再扣第二次。
- 累计交易净收支从零开始，不含期初现金，不代表账户余额，也不是投资盈亏。未成交委托、冻结资金和撤单不产生账单收支。

账单金额按整数微元计算，以六位小数的元导出。双方都被记录的成交按账户分别列出；可通过账户筛选生成单账户账单。空筛选结果会生成零金额账单，不补造数据。

记录范围为主合成模拟盘，不包含历史回放、独立回测和游戏，也不包含延迟压测直接生成的诊断委托。切换历史回放期间，主模拟盘实验保留，回放订单不写入其中。记录不是交易账户存档，不能用于恢复账户。正常关闭会保存结束账户；异常退出前已提交的事件仍保留，未正常结束的实验会在列表中标出。

金额按整数微元累计，导出时转为元。成交和手续费按账户分别记录：若一次撮合的买卖双方均在记录范围，两边各有一条成交，汇总成交额不是全市场去重成交额。复盘模块不计算收益率和胜率；接续挂单只统计本实验内的成交与撤销数量。页面筛选使用本机时间，CSV 与报告使用 UTC。恢复快照后无法确认来源的接续订单会标为「来源未知」。

SQLite 写入发生在 Python 订单登记和行情事件读取阶段，不改变 Cython 撮合规则，但会增加网关到行情读取的耗时；原性能验收数字不代表启用交易记录后的新测量。

新增接口：

| 接口 | 用途 |
| --- | --- |
| `GET /api/journal/sessions` | 实验列表与当前记录状态 |
| `POST /api/journal/sessions` | 以 `{"label":"实验名称"}` 开始下一份记录 |
| `GET /api/journal/sessions/{id}` | 统计、分页事件与完整实验订单状态 |
| `GET /api/journal/sessions/{id}/events.csv` | 导出全部匹配事件 |
| `GET /api/journal/sessions/{id}/report.html` | 导出离线复盘报告 |
| `GET /api/journal/sessions/{id}/bill.html` | 预览可打印账单；`download=true` 下载 HTML |
| `GET /api/journal/sessions/{id}/bill.csv` | 下载逐笔成交资金流水 |

查询和导出共同支持 `symbol`、`source_type`、`strategy_id`、`account_id`、`event_type`、`start_ns`、`end_ns`；时间参数为 Unix 纳秒。JSON 查询另外支持 `limit`（1–500）与 `offset`。导出不受分页限制。订单状态表始终覆盖完整实验，页面与报告均有标注。

针对本模块运行 `python -m pytest tests/test_trade_journal.py -q`，覆盖真实撮合、部分成交后撤单、Maker/Taker 手续费、策略归属、超过 300 条成交、SQLite 重开、实验接续、快照切分、回放隔离、图表汇总、资金收支与实际现金核对、空账单和导出。

## 久留美交易模拟器

- **市场与账户。** 游戏包含 4 个真实代码的模拟标的和 4 个虚构标的，使用独立撮合、行情与游戏账户。仿真时间支持 0.25×–20×，K 线与主终端共用显示组件。
- **深度盘口。** 多个席位可以在同一价格挂单。档距支持合并显示，每侧可选 10、20 或 40 档，超出视窗的档位滚动查看。空档保留位置，委托面板的位置保持稳定。点有单的档位可填入该档实际最优价。
- **消息与事件。** 快讯可多选股票筛选。利好和利空经过延迟逐步影响报价和订单流，传闻可能证实或被辟谣。第 4 章的突发选项会展示盈亏条件，选择后可以开仓、做市、撤单或减仓。事件开仓最多使用 5% 可用自有现金，上限 15,000 元，按实际成交净额结算，未使用资金退回。中间的「事件执行」显示进度和净盈亏。
- **情报与跟单。** 可用游戏现金购买提前消息、机构目标价和防守价。机构跟单使用独立预算，成交手续费计入盈亏，正收益的 20% 付给机构。
- **杠杆与 SAN。** 回撤、追保、成交滑点和剧情会扣理智值。SAN 低于 50 时，手动限价委托可能偏离输入价。低于 25 时，平仓会触发犹豫确认。冰美式可恢复 SAN，章节内的「后悔药」可恢复至最近的命运存档。可在「久留美日报」查看结果。

福贺久留美立绘来自 [动画官网](https://fxkurumi-info.com/#character)，页面在立绘下方标注来源。

## 架构与接口

```mermaid
flowchart LR
    UI["Web 交易终端 / Python SDK"] --> API["FastAPI"]
    API --> Sim["实时合成盘"]
    API --> Replay["历史回放"]
    API --> Game["久留美模拟器"]
    Sim --> Core["Cython 限价撮合与定点清算"]
    Replay --> Core
    Game --> Core
    Core --> Hub["L2、逐笔和 K 线"]
    Hub -->|WebSocket| UI
    Cache["SQLite 历史行情"] --> Replay
    Cache --> Backtest["历史区间与冲击对照"]
    L2["Arrow / Parquet L2"] --> Grid["参数网格与组合回测"]
    API --> Backtest
    API --> Grid
```

撮合采用整数价格和微元现金，支持资产预冻结与独立账本对账。实时行情附带 `frame_seq`，客户端可请求补帧，必要时回退至完整快照。合成盘、历史回放和游戏分别维护各自的账户和订单簿。

| 功能 | 接口 |
| --- | --- |
| 委托、撤单、账户 | `POST /api/order`、`POST /api/cancel`、`GET /api/account/{account_id}` |
| 盘口、K 线与行情流 | `GET /api/snapshot/{symbol}`、`GET /api/klines/{symbol}`、`WS /ws/market?symbol=000001.SZ` |
| 历史下载与回放 | `POST /api/history/download`、`POST /api/replay/start`、`POST /api/replay/step` |
| 历史回测与冲击对照 | `POST /api/backtest/history/compare`、`POST /api/backtest/history/shock-compare` |
| 游戏 | `GET /api/game/state`、`POST /api/game/action`、`WS /ws/market?mode=game&symbol=SIM01` |

## 本地数据与快照

| 路径 | 用途 |
| --- | --- |
| `data/journal/trade_journal.sqlite3` | 持久实验、订单与交易事件；桌面版随 `SIMEX_DATA_DIR` 定位 |
| `data/replay/sina.sqlite3` | 公开 K 线缓存。首次使用预置行情时按缺失记录合并，保留已有条目。 |
| `data/bundled/market_history.sqlite3` | 源码版预置行情，由构建脚本下载生成 |
| `data/snapshots/arena_snapshots.sqlite3` | 主终端已保存的盘口、账户和行情快照 |
| `data/snapshots/kurumi_fate_snapshots.sqlite3` | 游戏命运存档的底层盘口与账本快照。当前游戏会话由运行中的进程维护。 |
| `data/checkpoints/` | 参数网格回测检查点 |
| `data/cache/`、`data/terminal_parquet/`、`data/l2_generated_pq/` | 列式行情与合成 L2 缓存 |

源码版默认将用户数据存放在项目的 `data/` 下，桌面版使用 `%LOCALAPPDATA%\SIMEX\data`。可用 `SIMEX_DATA_DIR` 指定数据目录。Git 忽略本地行情、检查点、快照库和编译产物。

## 验证与进一步阅读

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe scripts/benchmark_latency_and_ray_scaling.py
.\.venv\Scripts\python.exe scripts/run_final_acceptance_benchmark.py
```

测试覆盖撮合、双录守恒、盘口快照恢复、历史回放与回测、游戏事件盈亏和深度挂单。历史验收记录包含撮合内核、API 到 WebSocket 延迟、Arrow 多进程及 Ray 扩展的实测结果。各指标的口径和运行环境见 [验收报告](docs/04_final_acceptance_report.md)。

- [版本记录与本次验收](CHANGELOG.md)
- [系统总览与技术说明](docs/00_project_description.md)
- [系统架构、交易规则与接口契约](docs/01_system_architecture_and_contracts.md)
- [性能瓶颈与模型边界](docs/02_bottlenecks_and_unresolved_issues.md)
- [历史回放、市场反身性、冲击与自定义策略](docs/05_historical_replay.md)
