# python_group_project

## SIMEX 模拟证券交易所与策略回测

SIMEX 是一个本地证券交易仿真平台。核心使用 Cython 限价订单簿和整数定点清算，行情经 WebSocket 推送，可用网页终端或 Python SDK 接入。

| 功能 | 内容 |
| --- | --- |
| 实时模拟交易 | 手动与策略委托、盘口、逐笔成交、七档 K 线、账本对账、延迟统计、账户与盘口快照 |
| 公开历史行情 | 下载并缓存沪深 A 股 K 线，多标的同步回放。模拟盘口可交易，历史 K 线提供参考价。 |
| 策略回测与市场冲击 | 用内置或本地 Python 策略对比多个日期区间或不同扫盘强度，查看净收益率、最大回撤和成交滑点。支持 L2 参数寻优和组合轮动。 |
| 久留美模拟器 | 独立游戏账户、四个章节、杠杆与理智值、突发事件真实撮合、情报与跟单、股票快讯筛选及可调深度盘口 |

### 开始使用

从仓库根目录进入 `quant_sim_exchange`，安装依赖、编译 Cython 扩展，运行 `python run_terminal.py`。默认在本机端口 `8765` 提供交易终端和 `/game` 模拟器。首次运行可直接使用合成盘，公开历史行情可从页面下载到本地。

- [完整项目说明与安装步骤](quant_sim_exchange/README.md)
- [公开行情回放、策略接入与冲击对照](quant_sim_exchange/docs/05_historical_replay.md)
- [系统架构与交易接口](quant_sim_exchange/docs/01_system_architecture_and_contracts.md)
- [性能基准与验收报告](quant_sim_exchange/docs/04_final_acceptance_report.md)
