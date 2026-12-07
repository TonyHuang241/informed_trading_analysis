# -*- coding: utf-8 -*-
"""
题目六“知情交易分析”——因子研究流水线的公共模块。

被 step1 ~ step4 共用，内容包括：
    * 路径与全局常量（数据目录、因子目录、缓存目录、输出目录、窗口长度等）
    * 原始数据读取：PIN 日度买卖笔数、DPIN 15 分钟 bar、日度行情
    * 因子文件的读写（统一为长表 date, code, value 的 parquet）
    * 股票池（每日成分股）、回测收益（open(t+1) → open(t+2)）与回测区间的确定

约定：
    * 日期一律用 pandas datetime64（无时区），股票代码一律为 6 位字符串（如 "600000"）。
    * 因子文件 factors/<name>.parquet 为长表，三列：date, code, value。
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 路径
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent          # 项目根目录（src 的上一级）
DATA_DIR = ROOT / "data"
FACTOR_DIR = ROOT / "factors"                          # 每个因子一个 parquet
CACHE_DIR = ROOT / "cache"                             # 中间结果缓存（PIN 参数、DPIN 日度值等）
OUTPUT_DIR = ROOT / "output"
ANALYSIS_DIR = OUTPUT_DIR / "factor_analysis"          # step3 输出：每个因子一个 parquet

# 外部日度行情（只用日度价格与市值）
MARKET_DIR = Path(r"C:\Users\win11\projects\quant_research\a_share_market_data")
DAILY_PRICE_FILE = MARKET_DIR / "stock_daily" / "daily_stock_data.parquet"
EXRIGHTS_FILE = MARKET_DIR / "adj_factors" / "stock_exrights.csv"
MINUTE_DIR = MARKET_DIR / "stock_minutes"              # 全市场 1 分钟 bar（VPIN 用）：<年>/<日>.parquet 或 <年>.zip

# ----------------------------------------------------------------------------
# 与 descriptive_stats.py 一致的数据约定
# ----------------------------------------------------------------------------
FNAME_RE = re.compile(r"^(?P<kind>pin_bs|dpin_bar)_(?P<year>\d{4})_(?P<exch>sh|sz)_\d+\.csv$")
BAR_ORDER = [
    "09:30m", "09:45m", "10:00m", "10:15m", "10:30m", "10:45m", "11:00m", "11:15m",
    "13:00m", "13:15m", "13:30m", "13:45m", "14:00m", "14:15m", "14:30m", "14:45m",
]
BAR_IDX = {b: i for i, b in enumerate(BAR_ORDER)}
N_BARS = len(BAR_ORDER)
DATE_FMT = "%Y.%m.%d"   # CSV 中的日期格式，如 2023.12.01

# ----------------------------------------------------------------------------
# 因子与窗口参数
# ----------------------------------------------------------------------------
VOL_WINDOW, VOL_MINP = 252, 120          # 波动率：过去 252 日日收益标准差，至少 120 个有效日
SIZE_WINDOW, SIZE_MINP = 252, 120        # 规模：过去 252 日总市值均值
MOM_WINDOWS = {"mom_1m": 21, "mom_3m": 63, "mom_12m": 252}
MOM_MINP_RATIO = 0.8                     # 动量：窗口内有效收益日至少占 80%
VOLZ_WINDOW, VOLZ_MINP = 120, 100        # 成交量时序 Z 值：过去 120 个交易日的复权成交量，至少 100 个有效日

PIN_WINDOW = 120                         # PIN / APIN（adjpin）/ PSOS：滚动 120 个交易日估计 EKOP 与 DY 模型
PIN_MIN_OBS = 100                        # 窗口内至少 100 个有效交易日

# 去趋势版 DY（adjpin_dt / psos_dt，见 docs/成交笔数去趋势流程.md）：
#   第一阶段（count_forecast.py）预测每只股票每天的正常总笔数 m；第二阶段把 m 作为曝光项放进 EKOP / DY 似然
COUNT_BASE_WINDOWS = {60: 40, 20: 15, 5: 4}   # 自身对数笔数基准：回看天数 → 最少有效天数
COUNT_MIN_TRAIN_DAYS = 40                # 逐月扩展窗口重估：训练样本不足 40 个交易日的月份不预测
PIN_DT_WINDOW = 120                      # 带曝光的 EKOP / DY：滚动 120 个交易日估计
PIN_DT_MIN_OBS = 100                     # 窗口内至少 100 个同时有 B、S 和 m 的交易日

GPIN_WINDOW = 120                        # GPIN（Duarte, Hu & Young 2020）：滚动 120 个交易日估计
GPIN_MIN_OBS = 100                       # 窗口内至少 100 个有效交易日（与 PIN / APIN 口径一致）

DPIN_REG_WINDOW = 60                     # DPIN 回归：滚动 60 个交易日的 bar
DPIN_REG_MIN_OBS = 480                   # 回归至少 480 个有效 bar（约 30 天）
DPIN_N_LAGS = 12                         # 收益率滞后阶数
DPIN_CR_BARS = 10                        # DPIN_DISP：过去 10 个 bar 的累计收益
DPIN_SMOOTH = 20                         # 最终因子 = 日度值的 20 日滚动均值
DPIN_SMOOTH_MINP = 15                    # 20 日内至少 15 个有效日度值

VPIN_DATA_START = "2023-06-01"           # VPIN：分钟数据读取起点（给 σ、日均成交量和桶留出预热期）
VPIN_START = "2024-01-01"                # VPIN：因子文件只保存不早于该日期的值
VPIN_BUCKETS_PER_DAY = 50                # 桶大小 V = 日均成交量 / 50
VPIN_N_BUCKETS = 50                      # VPIN 取最近 n = 50 个已完成桶
VPIN_WINDOW = 120                        # σ 与日均成交量：t 之前 120 个交易日（不含 t）
VPIN_MIN_OBS = 100                       # 窗口内至少 100 个有效交易日
VPIN_SMOOTH = 20                         # 最终因子 = 日末 VPIN 的 20 日滚动均值（与 DPIN 相同）
VPIN_SMOOTH_MINP = 15                    # 20 日内至少 15 个有效日末值

# 第 2~4 步评估的因子列表（12 个）。
# 第 1 步照常生成 psos、psos_dt、dpin_disp、dpin_size 的因子文件，但它们不参与第 2~4 步。
# 带曝光的 EKOP 结果（pin_dt）只保留在缓存 cache/pin_dt_w120/ 中，不生成因子文件、不参与评估。
# adjpin 在报告中显示为 “APIN”、dpin_base 显示为 “DPIN”，但内部键名（因子文件名、缓存列名）不变。
FACTORS = ["volatility", "size", "mom_1m", "mom_3m", "mom_12m", "volume_z",
           "pin", "adjpin", "adjpin_dt", "gpin", "dpin_base", "vpin"]
FACTOR_LABELS = {
    "volatility": "波动率（252日）",
    "size": "规模（252日平均总市值）",
    "mom_1m": "1个月动量",
    "mom_3m": "3个月动量",
    "mom_12m": "12个月动量",
    "volume_z": "成交量（120日时序Z值）",
    "pin": "PIN（EKOP，120日MLE）",
    "adjpin": "APIN（DY，120日MLE）",
    "psos": "PSOS（DY，120日MLE）",
    "adjpin_dt": "APIN（去趋势，120日MLE）",
    "psos_dt": "PSOS（去趋势，120日MLE）",
    "gpin": "GPIN（DHY，120日MLE）",
    "dpin_base": "DPIN（20日均值）",
    "dpin_disp": "DPIN_DISP（20日均值）",
    "dpin_size": "DPIN_SIZE（20日均值）",
    "vpin": "VPIN（50桶，20日均值）",
}

# 回测区间起点：固定为交易日历上不早于该日期的第一个交易日（2025-01-01 为假日，
# 实际为 2025 年第一个交易日），所有因子共用
BACKTEST_START = "2025-01-01"
# 覆盖率一致性检查：固定起点当天各因子在股票池中的有效覆盖率应不低于该阈值，
# 低于时仅打印警告（不再用于决定起点）
BACKTEST_MIN_COVERAGE = 0.8
TRADING_DAYS = 252

T0 = time.time()


def log(msg: str) -> None:
    """控制台进度输出（带累计耗时）。"""
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ----------------------------------------------------------------------------
# 原始数据读取
# ----------------------------------------------------------------------------
def list_files(kind: str) -> list[Path]:
    """kind ∈ {"pin_bs", "dpin_bar"}；文件名须符合约定。"""
    sub = "pin" if kind == "pin_bs" else "dpin"
    files = sorted((DATA_DIR / sub).glob(f"{kind}_*.csv"))
    bad = [f.name for f in files if not FNAME_RE.match(f.name)]
    if bad:
        raise SystemExit(f"文件名不符合约定：{bad}")
    if not files:
        raise SystemExit(f"未找到 {DATA_DIR / sub}/{kind}_*.csv")
    return files


def _read_csvs(kind: str) -> pd.DataFrame:
    frames = []
    for f in list_files(kind):
        # CSV 带 UTF-8 BOM；代码列按字符串读入以保留前导 0
        d = pd.read_csv(f, encoding="utf-8-sig", dtype={"SecurityID": str})
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], format=DATE_FMT)
    df = df.rename(columns={"SecurityID": "code", "Date": "date"})
    return df


def load_pin_data() -> pd.DataFrame:
    """日度买方/卖方发起成交笔数：code, Exchange, date, B, S, NLarge, NSmall。"""
    df = _read_csvs("pin_bs")
    df = df.drop_duplicates(["code", "date"], keep="last")
    return df.sort_values(["code", "date"]).reset_index(drop=True)


def load_dpin_data() -> pd.DataFrame:
    """15 分钟 bar：code, Exchange, date, BarTime, bar_idx, NB, NS, NT, Vol, OpenPx, ClosePx, LT。"""
    df = _read_csvs("dpin_bar")
    df["bar_idx"] = df["BarTime"].map(BAR_IDX)
    df = df[df["bar_idx"].notna()].copy()
    df["bar_idx"] = df["bar_idx"].astype(int)
    df = df.drop_duplicates(["code", "date", "bar_idx"], keep="last")
    return df.sort_values(["code", "date", "bar_idx"]).reset_index(drop=True)


def load_daily_prices(codes, start: str = "20220101") -> pd.DataFrame:
    """读取日度行情（只取需要的股票与列）。

    经核对：daily_stock_data.parquet 中的 close 与 open 均已是**后复权**价格
    （价格 = 原始价格 × adj_factor，除权除息日前后价格连续；
    close / adj_factor 与 DPIN 数据中 14:45 bar 的 ClosePx 一致，
    open / adj_factor 与 09:30 bar 的 OpenPx 一致，相对误差中位数约 6e-5），
    因此复权收益率直接用 close / open 的相对变化即可，无需再用 stock_exrights.csv 计算。
    停牌日的 open / close 为前收盘价的填充值（非真实成交价），必须用 is_suspended 剔除。
    mkcap 为按原始价格计算的总市值（除权日随原始价格下跳），停牌日为缺失。
    """
    cols = ["date", "code", "open", "close", "is_suspended", "mkcap", "adj_factor", "volume"]
    df = pd.read_parquet(DAILY_PRICE_FILE, columns=cols,
                         filters=[("date", ">=", start), ("code", "in", list(codes))])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    return df.sort_values(["code", "date"]).reset_index(drop=True)


def price_panels(px: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """把日度行情整理成 date × code 宽表，并计算复权日收益率。

    有效交易日：未停牌、收盘价 > 0。
    ret_t = close_t / close_{上一有效交易日} − 1（停牌后复牌首日的收益包含停牌期间的全部涨跌）；
    当日无效（停牌）时 ret_t 为 NaN。
    open：后复权开盘价，仅在未停牌且开盘价 > 0 时有效（否则 NaN），供回测收益使用。
    """
    close = px.pivot(index="date", columns="code", values="close").sort_index()
    susp = px.pivot(index="date", columns="code", values="is_suspended").reindex_like(close)
    mkcap = px.pivot(index="date", columns="code", values="mkcap").reindex_like(close)
    valid = (susp == False) & (close > 0)  # noqa: E712  (susp 可能含 NaN，不能用 ~)
    c = close.where(valid)
    ret = c / c.ffill().shift(1) - 1.0
    ret = ret.where(valid)
    mkcap = mkcap.where(valid & (mkcap > 0))
    opn = px.pivot(index="date", columns="code", values="open").reindex_like(close)
    opn = opn.where((susp == False) & (opn > 0))  # noqa: E712
    return {"close": c, "ret": ret, "mkcap": mkcap, "valid": valid, "open": opn}


# ----------------------------------------------------------------------------
# 因子文件读写
# ----------------------------------------------------------------------------
def save_factor(name: str, wide: pd.DataFrame) -> Path:
    """宽表（date × code）-> 长表 parquet：date, code, value（丢弃 NaN）。"""
    FACTOR_DIR.mkdir(parents=True, exist_ok=True)
    long = wide.stack().rename("value").reset_index()
    long.columns = ["date", "code", "value"]
    long["value"] = pd.to_numeric(long["value"], errors="coerce").astype("float64")
    long = long[np.isfinite(long["value"].to_numpy())]
    long["code"] = long["code"].astype(str)
    path = FACTOR_DIR / f"{name}.parquet"
    long.to_parquet(path, index=False)
    return path


def load_factor(name: str) -> pd.DataFrame:
    """读取因子长表并转回宽表（date × code）。"""
    long = pd.read_parquet(FACTOR_DIR / f"{name}.parquet")
    return long.pivot(index="date", columns="code", values="value").sort_index()


def load_all_factors(names=FACTORS) -> dict[str, pd.DataFrame]:
    return {n: load_factor(n) for n in names}


# ----------------------------------------------------------------------------
# 股票池与回测区间
# ----------------------------------------------------------------------------
def load_universe() -> pd.DataFrame:
    """每日股票池（布尔宽表 date × code）：当日出现在 PIN 数据中的股票（≈ 当日沪深 300 成分股）。"""
    path = CACHE_DIR / "universe.parquet"
    if path.exists():
        u = pd.read_parquet(path)
    else:
        pin = load_pin_data()
        u = pin[["date", "code"]].copy()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        u.to_parquet(path, index=False)
    u = u.assign(v=True).pivot(index="date", columns="code", values="v")
    return u.fillna(False).astype(bool).sort_index()


def load_forward_returns(universe: pd.DataFrame) -> dict:
    """回测用的远期收益（开盘价到开盘价），行索引为因子日期 t。

    时序（防止未来函数）：t 日收盘时已知的因子值 factor_t，在 t+1 日开盘买入、
    持有至 t+2 日开盘卖出，获得
        ret_oo[t] = open_adj[t+2] / open_adj[t+1] − 1
    其中 open_adj 为后复权开盘价，t+1、t+2 指行情交易日历上 t 之后的第 1、2 个交易日。
    实现上对开盘价宽表做显式平移：
        entry = O.shift(-1)          # 第 t 行 = t+1 日开盘价（买入价）
        exit  = O.bfill().shift(-2)  # 第 t 行 = t+2 日（或其后第一个有效）开盘价（卖出价）

    可交易性：
        * t+1 日无有效开盘价（停牌或开盘价 ≤ 0）的股票无法买入 → ret_oo[t] 为 NaN，
          从 t 日截面中剔除；
        * 已买入的股票若 t+2 日无有效开盘价（停牌），无法按时卖出，收益记到其之后
          第一个有效开盘价（bfill 实现），仍计入 t 日的组合收益；
          若此后再无有效开盘价（如退市、样本结束），收益为 NaN，从截面中剔除。
    样本末尾不足两个后续交易日的 t，shift 后自然为 NaN。

    返回 dict：
        ret        ret_oo 宽表（date t × code），列与 universe 一致
        open       后复权开盘价宽表（无效为 NaN），用于核对
        buy_date   Series：t → t+1（行情日历），买入日
        sell_date  Series：t → t+2（行情日历），计划卖出日
        sell_date_actual  宽表：每只股票实际用到的卖出开盘价所在日期（停牌顺延后）
    """
    codes = list(universe.columns)
    start = (universe.index.min() - pd.Timedelta(days=10)).strftime("%Y%m%d")
    px = load_daily_prices(codes, start=start)
    O = price_panels(px)["open"].reindex(columns=codes)
    cal = O.index

    entry = O.shift(-1)                 # 关键：t 行放 t+1 日开盘价（买入），无效则 NaN → 不可买入
    exit_ = O.bfill().shift(-2)         # 关键：t 行放 t+2 日起第一个有效开盘价（卖出）
    ret_oo = exit_ / entry - 1.0

    # 实际卖出日期（用于核对停牌顺延）：有效开盘日的日期向后填充后同样平移 2 行
    d = pd.DataFrame(np.repeat(cal.to_numpy()[:, None], O.shape[1], axis=1), index=cal, columns=codes)
    sell_actual = d.where(O.notna()).bfill().shift(-2).where(ret_oo.notna())

    buy_date = pd.Series(cal, index=cal).shift(-1)
    sell_date = pd.Series(cal, index=cal).shift(-2)
    return {"ret": ret_oo, "open": O, "buy_date": buy_date, "sell_date": sell_date,
            "sell_date_actual": sell_actual}


def backtest_window(factors: dict[str, pd.DataFrame], universe: pd.DataFrame,
                    fwd_ret: pd.DataFrame,
                    sell_date: pd.Series | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    """回测区间（均指因子日期 t）。

    起点：固定为交易日历（股票池日期）上不早于 BACKTEST_START（2025-01-01）的第一个交易日，
          即 2025 年第一个交易日；
    终点：行情日历上存在 t+2 日开盘价（sell_date 非空）、且股票池中有远期收益
          ret_oo[t] = open(t+2)/open(t+1) − 1 的最后一个交易日。
    所有因子使用同一区间。

    一致性检查：若固定起点当天某个因子在股票池中的非缺失比例低于 BACKTEST_MIN_COVERAGE，
    用 log 打印警告（因子名与覆盖率），不中断运行。
    """
    dates = universe.index
    after = dates[dates >= pd.Timestamp(BACKTEST_START)]
    if len(after) == 0:
        raise SystemExit(f"交易日历上没有不早于 {BACKTEST_START} 的交易日")
    start = after[0]

    # 覆盖率一致性检查（只检查固定起点当天，不影响起点）
    u0 = universe.loc[start]
    n0 = int(u0.sum())
    for name, f in factors.items():
        fv = f.reindex(index=[start], columns=universe.columns).iloc[0]
        cov = float((fv.notna() & u0).sum()) / n0 if n0 > 0 else float("nan")
        if not cov >= BACKTEST_MIN_COVERAGE:
            log(f"警告：回测起点 {start:%Y-%m-%d} 因子 {name} 的覆盖率为 {cov:.1%}，"
                f"低于 {BACKTEST_MIN_COVERAGE:.0%}")

    nr = fwd_ret.reindex(index=dates, columns=universe.columns)
    has_ret = (nr.notna() & universe).sum(axis=1) > 0
    if sell_date is not None:
        has_ret &= sell_date.reindex(dates).notna()
    end = has_ret[has_ret].index[-1]
    return start, end
