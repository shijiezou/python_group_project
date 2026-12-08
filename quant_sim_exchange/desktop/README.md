# SIMEX Windows 桌面版

从 GitHub Release 下载 `SIMEX-Setup-x64.exe`，安装后从开始菜单打开 SIMEX。桌面版启动时会开启只监听本机的撮合服务。若自行构建了便携 ZIP，请解压整个目录，再双击 `SIMEX.exe`。 [完整离线安装包](https://github.com/shijiezou/python_group_project/releases/tag/simex-2026.12.08)

完整安装包随包提供 Python、Cython 撮合扩展、回测依赖、历史行情和 WebView2 离线安装程序。已有 WebView2 的 Windows 会直接使用系统运行时。 [Microsoft 下载](https://developer.microsoft.com/microsoft-edge/webview2/#download)

桌面端与网页端共用交易界面。顶部可切换深色、浅色和跟随系统。模拟交易可按代码、简称或行业检索标的。

发布版大小为 408,118,754 字节，SHA-256 为 `8850a3ebc93b9fb9c5263989b27339c309dd54e9d2466e66389068c5692fb9a1`。 [更新日志](../CHANGELOG.md)

## 数据和自定义策略

- 预置 100 支沪深 A 股的 462,260 根不复权 K 线，来源为新浪财经。日线覆盖 2023-12-07 至 2026-12-07，60 分钟线覆盖约两年，5 分钟线覆盖约两个月。盯盘页可从完整的 5 分钟线合成 15 分钟和 30 分钟线。预置缓存按缺失记录合并，本地已有记录优先。
- 实时盘口由两个竞争做市席位、趋势单和反转单生成。跨标的机构席位根据市场和行业因子提交可成交订单，成交会反馈到后续报价。
- 行情、回测检查点以及已保存的市场快照存放在 `%LOCALAPPDATA%\SIMEX\data`。桌面版启动时创建自己的目录。源码版可继续使用项目中的 `data`。
- 如需迁移历史行情和市场快照，用独立副本迁移 SQLite 数据库。应先关闭写入该库的程序，或用 SQLite 的在线备份功能，避免遗漏 WAL 中尚未合并的数据。正在运行的会话留在原进程。
- 导入本地策略时，把自己的 Python 模块放进 `%LOCALAPPDATA%\SIMEX\strategies`。沿用 `SIMEX_REPLAY_STRATEGY` 和 `SIMEX_REPLAY_STRATEGY_PARAMS` 环境变量，从设置了这些变量的终端启动 `SIMEX.exe`。
- 启动或运行日志位于 `%LOCALAPPDATA%\SIMEX\simex.log`。可用 `SIMEX_DATA_DIR` 指向另一个可写数据目录。

## 从源码构建

在 Windows x64 准备 Python 3.13、Cython、setuptools 和 Visual Studio C++ Build Tools。在项目目录安装 `requirements.txt` 中的依赖后，下载行情并调用构建脚本。带 `-SkipArchive` 的命令仅输出完整安装包。

```powershell
python -m pip install setuptools -r requirements.txt
python -m scripts.build_market_history --start 2023-12-07 --end 2026-12-07
python -m scripts.build_market_history --period 5m --start 2023-12-07 --end 2026-12-07
python -m scripts.build_market_history --period 60m --start 2023-12-07 --end 2026-12-07
pwsh -File scripts/build_desktop.ps1 -NsisCompiler 'C:\Tools\NSIS\makensis.exe' -SkipArchive
```

构建默认把成品写入 `dist`，把临时源码、编译中间产物和运行时组件放在系统临时目录。可用 `-Wheelhouse` 指向已下载的 Windows x64 Python wheels，或通过 `-MarketHistory` 指定本地预置行情数据库。
