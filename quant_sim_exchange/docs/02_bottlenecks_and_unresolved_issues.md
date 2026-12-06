# 低延迟模拟证券交易所与分布式策略回测平台 — 瓶颈点与工程红线清单（v0.3 定稿版）

> **版本状态（v0.3）**：全部金融业务规则（`B-A1 ~ B-A5`）已 100% 拍板闭环并合入原型通过测试；主力开发运行环境确定为**原生 Windows 11 + Python 3.13.7 + 补装 MSVC C++ Build Tools**（同时保持对 Google Colab 的跨平台兼容）。经 `pip --dry-run --only-binary=:all:` 实测核验，本机 Python 3.13 下所有核心库均具备官方预编译二进制包，仅剩 **MSVC 编译器补装** 与 **Windows 底层 C-ABI / 进程模型红线** 需要在后续阶段严格遵守。

---

## 📊 瓶颈闭环与工程红线总表（v0.3）

| 编号 | 类别 | 瓶颈 / 风险点名称 | 当前状态 | 最终裁决 / 强制工程红线 |
| :--- | :--- | :--- | :---: | :--- |
| **B-A1** | 业务语义 | 市价买单无委托价预冻结悖论 | ✅ **已闭环** | A 股五档即时成交剩余撤销：按**涨停价**预冻最大资金，扫完 **5 档**后余量自动撤单解冻 |
| **B-A2** | 架构边界 | `FOK` 连续扫盘中途撞上自有挂单（STP） | ✅ **已闭环** | 引擎内原子执行；`FOK` 遇 STP 触发 **100% 整单回滚作废**（前序档位不成交、自有旧单不撤） |
| **B-A3** | 账本数学 | 单笔最低佣金导致碎单超冻或实收为负 | ✅ **已闭环** | 锁死 `enable_min_commission = False`，采用纯比例 Maker/Taker 费率 |
| **B-A4/A5** | 回测微观 | 被动排队不可观测与 `0.7 / 1.0` 符号反转 | ✅ **已闭环（口径 A）** | 锁定 $\Delta Q_{\text{cancel\_ahead}} = \lfloor V_{\text{net\_cancel}} \times (1 - p) \rfloor$（日常 $p=0.7$、上线前压测强制 $p=1.0$）+ **价格穿越 100% 成交兜底** |
| **B-B1** | 宿主机工具链 | 原生 Windows 缺失 `cl.exe` 编译器阻塞 Cython | ✅ **已闭环** | 已补装 `MSVC 14.44.35207`，成功编译 `_fast_core.cp313-win_amd64.pyd` |
| **B-W1** | **Windows C-ABI 陷阱** | **64 位 Windows MSVC (`LLP64`) 下 C `long` 仅为 32 位！** | 🔴 **编码红线** | Cython `.pyx` 中写 `cdef long` 在账户满 `2,148` 元时即静默溢出！**强制全用 `libc.stdint.int64_t`**，严禁 `long` 与 GCC 专有 `__int128` |
| **B-W2** | **Windows 多进程陷阱** | **Windows `spawn` 模式与 `SharedMemory` 句柄即时销毁机制** | 🔴 **编码红线** | 主进程关闭或 GC 回收 `SharedMemory` 句柄会令子进程立即报 `WinError 2`；优先采用 **Arrow 磁盘内存映射 (`mmap`)** 或由主进程生命周期强持有句柄 |
| **B-B3** | 宿主机硬件失配 | `i9-14900HX`（32 线程大小核）配 `15.63 GB` 内存易触发页面文件耗尽 (`WinError 1455`) | 🔴 **运行红线** | 本机并行回测 Worker 默认上限锁为 **`8` 进程**（对齐 8 颗 P-Core），撮合主进程通过 `psutil` 绑核至 P-Core |
| **B-C1** | Amdahl 定律卡点 | 双录清算对象装箱占全闭环耗时 `81%`（纯 Python 全闭环 `3.19 万/秒`） | ✅ **已攻克（189x 提速）** | 联合编译 `_fast_core.pyx` 后，单核全闭环达 **逐笔调用 `181.1 万笔/秒` / `nogil` 批流 `604.5 万笔/秒`**，百万笔冲击对账误差 `== 0` |
| **B-C2~C4** | 扩展与网关 | 跨标的现金池锁冲突、沙箱长窗口拷贝与 WS 慢客户端背压 | 🟡 **架构已内置** | 单线程多标的序列器 + Cython 只读 Buffer 视图 + WebSocket 有界队列快照降级 |

---

## 一、原生 Windows + MSVC 路线下必须严防的三大底层技术陷阱

既然确定在原生 Windows 11（`Python 3.13.7`）上补装 MSVC，不仅省去了 WSL2 跨盘 `/mnt/d` 的 I/O 损耗与虚拟机内存切分，还能直接跑满本地 NVMe 固态硬盘带宽。但在 Windows 平台编写 Cython 高频金融内核与多进程调度器时，存在 **3 个与 Linux 截然不同的底层坑点**，必须作为研发铁律执行：

### 1. `B-W1`：Windows 64 位 `LLP64` 数据模型下 `long` 只有 32 位（极隐蔽资金溢出！）
- **底层差异**：在 64 位 Linux / Google Colab（`LP64` 模型）上，C 语言 `long` 为 **64 位**；而在 64 位 Windows MSVC（`LLP64` 模型）上，**C 语言 `long` 永远只有 32 位（上限 `2,147,483,647`）**！
- **灾难后果**：由于本系统 `CashMicro` 缩放因子为 $10^6$，一旦 Cython 代码中误写 `cdef long balance` 或 Python `array('l')`，只要账户资金超过 **`2,147.48` 元**，在 Windows MSVC 编译出的 `.pyd` 中就会**瞬间发生 32 位有符号整数翻转变为负数**（而在 Colab Linux 上测试却完全正常）！此外，MSVC 不支持 GCC 的 `__int128` 类型。
- **强制规范**（已在 [fixed_point.py](file:///d:/antigravity%20project/quant_sim_exchange/src/core/fixed_point.py)、[order_book.py](file:///d:/antigravity%20project/quant_sim_exchange/src/matching/order_book.py) 与 [setup_cython.py](file:///d:/antigravity%20project/quant_sim_exchange/setup_cython.py) 落实）：
  1. Python 层数组一律使用 `array('q')`（`signed long long`，跨平台保证 64 位）；
  2. Cython `.pyx` 层一律显式声明 `from libc.stdint cimport int64_t, int32_t, uint8_t`，代码审查严禁出现裸 `long`；
  3. 费用乘除统一调用商余分解算子 `muldiv64_ceil`，无需 `__int128` 即可在纯 64 位整型下抵御百亿级成交溢出。

---

### 2. `B-W2`：Windows `spawn` 进程启动与 `SharedMemory` 内核引用计数销毁机制
- **底层差异**：
  1. Windows 无 `fork()` 系统调用，`ProcessPoolExecutor` / `multiprocessing` 强制采用 `spawn` 启动新 Python 解释器——若顶层脚本缺少 `if __name__ == "__main__":` 保护，将瞬间递归派生进程把机器卡死；且任何放入任务参数的大数组都会被 `pickle` 全量拷贝序列化。
  2. **Windows 命名共享内存（Named File Mapping）陷阱**：在 Linux 上 `/dev/shm` 文件在显式 `unlink()` 前一直存在；而在 Windows 上，只要当前打开该共享内存的所有句柄（Handle）被关闭或被垃圾回收（GC），**Windows 内核会立即销毁该共享内存块**！若主进程在局部函数里创建 `shm` 后局部变量退出作用域，子进程连接时将直接崩溃报 `FileNotFoundError: [WinError 2] 系统找不到指定的文件`。
  3. **中间件取舍**：在原生 Windows 上，Celery 不支持 `prefork`，无官方原生 Redis；虽实测 `ray-2.61.0` 有 Windows Python 3.13 轮子，但 Ray 在 Windows 下的对象存储与防火墙弹窗稳定性弱于 Linux。
- **架构解法（模块 6 标准数据平面）**：
  - 单机并行回测统一采用 **PyArrow 内存映射文件（`pa.memory_map("data/cache/slice.arrow", "r")`）+ `ProcessPoolExecutor` + `SQLite WAL` 断点续跑库**：由操作系统虚拟内存管理器将同一份磁盘 `.arrow` 文件零拷贝映射进 8 个子进程的只读地址空间，**既彻底绕开 Windows `SharedMemory` 句柄提前销毁 Bug，又在 `15.63 GB` 内存机器上做到近乎零额外物理内存占用**！

---

### 3. `B-B3`：`i9-14900HX`（8P + 16E，32 线程）+ `15.63 GB` 内存的并发上限与大小核调度
- **Windows 提交内存限制（`WinError 1455`）**：Windows 下每 `spawn` 一个加载了 NumPy/DuckDB 的子进程约需预留 `150~220 MB` 提交电荷（Commit Charge）。若按 `os.cpu_count() == 32` 全开 32 个进程，仅空载解释器就消耗近 `6 GB`，极易触发 `MemoryError` 或 `WinError 1455 (页面文件太小)`。
- **大小核频率差**：Windows 11 线程调度器在后台批处理时可能将单线程撮合主循环迁移至 `E-Core`（能效核），导致延迟飙升 `40%+`。
- **强制规范**：
  - 模块 6 默认并行度设为 `DEFAULT_WORKERS = 8`（精准匹配 8 颗高性能物理 P-Core，动态队列逐个拉取任务消除长尾）；
  - 模块 1 撮合压测启动时通过 `psutil.Process().cpu_affinity([0, 2, 4, 6, 8, 10, 12, 14])` 锁定在 P-Core 逻辑核上运行。

---

## 二、本机 Python 3.13.7 核心依赖轮子实测清单（全部就绪）

已在当前宿主机执行 `python -m pip install --dry-run --only-binary=:all:` 实测确认，无需降级 Python 版本，以下二进制轮子全部原生可用：

| 依赖包 | 实测可装预编译版本 (`cp313-win_amd64`) | 对应系统模块 |
| :--- | :--- | :--- |
| `Cython` | `Cython-3.3.2` | 模块 1 & 2 撮合清算 `nogil` 编译加速（需补装 MSVC `cl.exe`） |
| `Numba` | `numba-0.68.1` (`llvmlite-0.50.0`) | 模块 1 / 5 / 8 数值计算与指标归因 JIT 加速（自带 LLVM，无需 MSVC 亦可运行！） |
| `PyArrow` | `pyarrow-26.0.1` | 模块 4 Parquet 读写与模块 6 零拷贝 `memory_map` 数据平面 |
| `DuckDB` | `duckdb-2.0.1` | 模块 4 分区裁剪与毫秒级 Arrow `RecordBatch` 流式查询 |
| `Ray` | `ray-2.61.0` | 模块 6 可选分布式调度后端 |
| `psutil` | `psutil-7.2.2` | `i9-14900HX` P-Core 亲和性绑核与内存水位监控 |
| `FastAPI / Uvicorn / WebSockets` | 已预装（`0.143.3 / 0.54.0 / 17.2`） | 模块 3 行情广播网关与模块 8 交易终端接口 |
