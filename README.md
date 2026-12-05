# informed_trading_analysis

用沪深 300 成分股的高频成交数据计算两类日频**知情交易概率**指标——PIN（EKOP 模型）和 DPIN（Chang, Chang & Wang, 2014），分析它们与波动率、规模、动量的关系，并把它们当作选股因子做 IC 检验和五分组回测。

本项目是《高频数据分析》课程大作业（题目六：知情交易分析）的代码部分。

> **仓库不含数据。** 原始高频数据来自授权数据平台，不能公开；中间缓存、因子文件和论文 PDF 也没有上传。要复现结果需要自备数据，格式见[数据准备](#数据准备)。`output/` 里保留了已经算好的结果，可以直接查看。

## 结果概览

回测区间 2024-02-19 ~ 2026-10-30（655 个交易日），股票池为逐日的沪深 300 成分股，每日调仓、五分组等权。

| 因子 | IC 均值 | RankIC 均值 | RankIC t 值 | 多空年化收益 | 多空 Sharpe | 扣费后多空年化 |
|---|---:|---:|---:|---:|---:|---:|
| PIN | 0.003 | 0.001 | 0.28 | 3.4% | 0.31 | −6.9% |
| DPIN_BASE | 0.007 | −0.006 | −0.80 | 6.6% | 0.40 | −3.8% |
| DPIN_DISP | −0.006 | −0.007 | −0.78 | −8.1% | −0.28 | −22.3% |
| DPIN_SIZE | 0.001 | −0.015 | −1.72 | 0.5% | 0.14 | −8.7% |
| 波动率 | −0.003 | −0.033 | −2.49 | −5.6% | 0.02 | −7.1% |
| 规模 | 0.008 | 0.016 | 2.34 | −4.8% | −0.22 | −5.7% |
| 1 个月动量 | 0.002 | −0.010 | −1.09 | 4.9% | 0.31 | −11.8% |
| 3 个月动量 | 0.010 | −0.002 | −0.17 | −0.5% | 0.13 | −10.6% |
| 12 个月动量 | 0.017 | 0.015 | 1.42 | 0.0% | 0.16 | −5.5% |

多空 = G5（因子值最高）− G1（最低）；年化收益为复利口径；扣费按单边 10bp 估算，仅作示意。

主要结论：

- **知情交易类因子对次日收益的预测力很弱。** PIN 和三个 DPIN 的 RankIC 都不显著（|t| < 2），只有波动率和规模显著；扣除交易成本后所有多空组合的年化收益都为负。
- **PIN 与规模负相关**（截面 Spearman 相关 −0.22），与"小公司知情交易概率更高"的经典结论一致。
- **PIN 与 DPIN 弱负相关**（约 −0.17），两类指标衡量的并不是同一件事。
- **DPIN 与波动率正相关**（BASE 0.40、SIZE 0.52）；DPIN_BASE 与 DPIN_SIZE 高度相关（0.88）。
- **DPIN_DISP 与 1 个月动量强负相关**（−0.60），这是构造带来的：它只在过去累计收益为负的 bar 上取值。

完整图表见 [output/factor_report.html](output/factor_report.html)（自包含 HTML，下载后用浏览器打开），汇总表见 [output/factor_summary.csv](output/factor_summary.csv)，相关矩阵见 [output/factor_correlation.csv](output/factor_correlation.csv)。

## 方法

所有因子在 t 日只使用 t 日收盘时已知的信息。

### 因子

| 因子 | 定义 |
|---|---|
| `volatility` | 过去 252 个交易日日收益率的标准差（至少 120 个有效日） |
| `size` | 过去 252 个交易日的平均总市值 |
| `mom_1m` / `mom_3m` / `mom_12m` | 过去 21 / 63 / 252 个交易日的累计复权收益（有效日 ≥ 80%） |
| `pin` | EKOP 模型，滚动 60 个交易日（至少 50 个有效日）逐日做极大似然估计 |
| `dpin_base` / `dpin_disp` / `dpin_size` | Chang et al. (2014) 的三个版本，日度值取 20 日滚动均值（至少 15 个有效日） |

### PIN

- 模型为 EKOP（Easley, Kiefer, O'Hara & Paperman, 1996），允许买卖方的非知情到达率不同（εb ≠ εs）：PIN = αμ / (αμ + εb + εs)。输入是每只股票每天买方、卖方发起的成交笔数。
- 对数似然用 log-sum-exp 改写，避免成交笔数上千时数值溢出。
- 似然面多峰，所以每天都做多起点估计：从 Yan & Zhang (2012) 初值网格中取似然最好的 25 组，加上前一交易日的最优解，先批量做带边界的投影 BFGS，再用 scipy L-BFGS-B 精修最好的 2 个解。
- 若未收敛，或 PIN 与前一日相差超过 0.02，则用全部网格点重估。
- 本样本共估计 192,353 个股票-日，收敛率 99.99%，约 2.9% 触发全网格重估；PIN 中位数 0.125，5%–95% 分位为 0.080–0.200。

### DPIN

- 用 15 分钟 bar。bar 收益为相邻 bar 末笔成交价的对数差；每天第一个 bar 用当根 bar 的首末笔价格，剔除隔夜跳空。
- 未预期收益 ε 来自回归：截距 + 周二至周五哑变量 + 第 2~16 个 bar 哑变量 + 12 阶滞后收益。
- **与原文的差异：** 原文用全样本回归，这里对每个交易日 t 只用 [t−59, t] 这 60 个交易日的 bar 拟合（至少 480 个有效 bar），只取 t 日的残差，以避免未来函数。
- DPIN_BASE = NB/NT·1(ε<0) + NS/NT·1(ε>0)；DPIN_DISP 再乘 1(过去 10 个 bar 累计收益 < 0)；DPIN_SIZE 再乘大单指示 LT。日度值为当日有效 bar 的均值。
- 数据里没有买一、卖一报价，所以用 bar 末笔成交价代替原文的报价中间价。

公式整理见 [literature/VPIN与DPIN计算方法.md](literature/VPIN与DPIN计算方法.md)。其中的 VPIN 只有公式，代码没有实现。

### 回测口径

- 股票池：当天出现在 PIN 数据中的股票（约等于当日沪深 300 成分股）。
- 收益：t 日收盘的因子值，t+1 日开盘买入、t+2 日开盘卖出，用后复权开盘价计算。
- t+1 日停牌的股票从当日截面剔除；已持有的股票若 t+2 日停牌，顺延到之后第一个有效开盘价。
- 换手率为单边权重换手，上期权重按持有期收益漂移后再比较。
- 所有因子用同一回测区间：起点是所有因子覆盖率都达到 80% 的第一天。

## 目录结构

```
├── run_all.py                    依次运行第 1~4 步
├── requirements.txt
├── src/
│   ├── common.py                 路径、常量、数据读取、股票池、远期收益、回测区间
│   ├── step1_build_factors.py    构造 9 个因子 → factors/（中间结果缓存在 cache/）
│   ├── step2_correlation.py      因子截面相关矩阵 → output/factor_correlation*.csv
│   ├── step3_factor_analysis.py  IC / RankIC / 五分组 / 换手率 → output/factor_analysis/
│   ├── step4_report.py           汇总表与 HTML 报告 → output/factor_report.html
│   └── descriptive_stats.py      独立脚本：原始数据的描述统计与质量检查
├── output/                       已算好的结果
└── literature/                   DPIN、VPIN 公式整理
```

运行后还会生成 `cache/` 和 `factors/`，两者都在 `.gitignore` 里。

## 数据准备

需要三份数据，本仓库都不提供。

**1. 日度买卖笔数**：放在 `data/pin/`，文件名形如 `pin_bs_<年>_<sh|sz>_<任意数字>.csv`，UTF-8 带 BOM。

| 列 | 含义 |
|---|---|
| `SecurityID` | 6 位股票代码 |
| `Exchange` | `SH` / `SZ` |
| `Date` | 日期，格式 `2024.01.02` |
| `B`, `S` | 当日买方、卖方发起的成交笔数 |
| `NLarge`, `NSmall` | 大单、小单笔数（代码未使用） |

**2. 15 分钟 bar**：放在 `data/dpin/`，文件名形如 `dpin_bar_<年>_<sh|sz>_<任意数字>.csv`。

| 列 | 含义 |
|---|---|
| `SecurityID`, `Exchange`, `Date` | 同上 |
| `BarTime` | `09:30m` … `11:15m`、`13:00m` … `14:45m`，每天 16 个 |
| `NB`, `NS`, `NT` | 买方发起、卖方发起、总成交笔数 |
| `Vol` | 成交量 |
| `OpenPx`, `ClosePx` | bar 内首笔、末笔成交价 |
| `LT` | 大单指示（0/1）：成交量是否高于当日该股各 bar 成交量的中位数 |

买卖方向需要在导出数据时就判定好，代码不做方向判定。

**3. 日度行情**：一个 parquet 文件，位置由 [src/common.py](src/common.py) 里的 `MARKET_DIR` 决定，默认读取 `<MARKET_DIR>/stock_daily/daily_stock_data.parquet`。`MARKET_DIR` 目前写的是作者本机的绝对路径，**使用前必须改成你自己的路径**。

| 列 | 含义 |
|---|---|
| `date` | 日期字符串，格式 `20240102` |
| `code` | 6 位股票代码 |
| `open`, `close` | **后复权**开盘价、收盘价 |
| `is_suspended` | 是否停牌 |
| `mkcap` | 总市值 |
| `adj_factor`, `volume` | 复权因子、成交量 |

日度行情要比高频数据早至少一年，否则 252 日窗口的因子在样本前段没有值。

## 运行

开发环境为 Windows + Python 3.13。在项目根目录执行：

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.venv\Scripts\python.exe run_all.py
```

`run_all.py` 的额外参数会原样传给第 1 步：

| 参数 | 作用 |
|---|---|
| `--workers N` | 并行进程数 |
| `--force-pin` | 忽略缓存，重新估计全部 PIN |
| `--force-dpin` | 重新计算 DPIN 日度值 |

PIN 的首次估计很耗时（每只股票每天都要做一次多起点极大似然估计），结果按股票缓存在 `cache/pin/`，输入数据或窗口参数不变时不会重算。

原始数据的描述统计报告单独生成：

```powershell
.venv\Scripts\python.exe src\descriptive_stats.py
```

单独运行某个脚本时，如果 Windows 控制台输出中文报 `UnicodeEncodeError`，先执行 `$env:PYTHONIOENCODING = "utf-8"`。

## 局限

- 持有期只有 1 天，没有检验更长的持有期。
- 因子没有做行业或市值中性化。
- 与公司特征的关系目前只有平均截面相关系数，没有做截面回归。
- DPIN 用成交价代替报价中间价，且日度值很集中（DPIN_BASE 均值约 0.47、标准差约 0.03），区分度有限。
- PIN 用滚动 60 天窗口估计，参数的稳定性有限。
- 没有单元测试。

## 参考文献

- Easley, D., Kiefer, N. M., O'Hara, M., & Paperman, J. B. (1996). Liquidity, information, and infrequently traded stocks. *Journal of Finance*, 51(4), 1405–1436.
- Easley, D., Hvidkjaer, S., & O'Hara, M. (2002). Is information risk a determinant of asset returns? *Journal of Finance*, 57(5), 2185–2221.
- Chang, S. S., Chang, L. V., & Wang, F. A. (2014). A dynamic intraday measure of the probability of informed trading and firm-specific return variation. *Journal of Empirical Finance*, 29, 80–94.
- Easley, D., López de Prado, M. M., & O'Hara, M. (2012). Flow toxicity and liquidity in a high-frequency world. *Review of Financial Studies*, 25(5), 1457–1493.
- Yan, Y., & Zhang, S. (2012). An improved estimation method and empirical properties of the probability of informed trading. *Journal of Banking & Finance*, 36(2), 454–467.
