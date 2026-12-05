# -*- coding: utf-8 -*-
"""
题目六“知情交易分析”——PIN / DPIN 输入数据的描述统计。

一条命令复现全部输出：
    .venv\\Scripts\\python.exe src\\descriptive_stats.py
可选参数：
    --data-dir  数据目录（默认 <项目根>/data）
    --out       输出的 HTML 报告（默认 <项目根>/output/descriptive_stats.html）

唯一的输出是一个自包含的 HTML 文件：样式内联、图片以 base64 PNG 内嵌，
不另存 CSV / PNG / Markdown。

模块划分：
    模块 0  数据质量与覆盖
    模块 1  总体描述统计表（全样本 / 分年 / 分交易所 / 个股层面）
    模块 2  分布图（直方图、分年箱线图、相关系数热力图、B-S hexbin）
    模块 3  时间序列（日度截面分位数 + 扇形图）
    模块 4  日内与星期模式（仅 DPIN）
    最后生成 HTML 报告
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import re
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy import stats as sps  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ----------------------------------------------------------------------------
# 路径与全局常量
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent  # 项目根目录（src 的上一级）

FNAME_RE = re.compile(r"^(?P<kind>pin_bs|dpin_bar)_(?P<year>\d{4})_(?P<exch>sh|sz)_\d+\.csv$")

# 16 个 15 分钟 bar 的标准顺序
BAR_ORDER = [
    "09:30m", "09:45m", "10:00m", "10:15m", "10:30m", "10:45m", "11:00m", "11:15m",
    "13:00m", "13:15m", "13:30m", "13:45m", "14:00m", "14:15m", "14:30m", "14:45m",
]
BAR_IDX = {b: i for i, b in enumerate(BAR_ORDER)}
N_BARS = len(BAR_ORDER)
WEEKDAY_CN = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]

# 截面分位数
TS_QS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
TS_QNAMES = ["P5", "P10", "P25", "中位数", "P75", "P90", "P95"]

# 描述统计量
DESC_PCTS = [1, 5, 25, 50, 75, 95, 99]

# 配色
C_BAND_OUT = "#cde2fb"   # P5–P95 带
C_BAND_IN = "#86b6ef"    # P25–P75 带
C_MEDIAN = "#184f95"     # 中位数线
C_MEAN = "#eb6834"       # 均值线
CAT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
C_GRID = "#e1e0d9"
C_AXIS = "#52514e"
C_MID = "#f0efec"
CMAP_DIV = LinearSegmentedColormap.from_list(
    "blue_red", ["#184f95", "#5b95dc", C_MID, "#e8826a", "#b3261e"])
CMAP_BLUE = LinearSegmentedColormap.from_list(
    "blues", ["#e6f0fd", "#86b6ef", "#2a78d6", "#184f95", "#0b2a55"])

# ----------------------------------------------------------------------------
# 变量定义：代码 -> (中文含义, 单位, 短标签)
# ----------------------------------------------------------------------------
PIN_RAW = ["B", "S", "NLarge", "NSmall"]
PIN_DER = ["N", "buy_ratio", "OI", "absOI", "large_ratio"]
PIN_VARS = PIN_RAW + PIN_DER
PIN_LABELS = {
    "B": ("买方发起成交笔数 B", "笔", "B"),
    "S": ("卖方发起成交笔数 S", "笔", "S"),
    "NLarge": ("大单笔数 NLarge", "笔", "大单笔数"),
    "NSmall": ("小单笔数 NSmall", "笔", "小单笔数"),
    "N": ("总成交笔数 N=B+S", "笔", "N"),
    "buy_ratio": ("买入占比 B/N", "比例", "买入占比"),
    "OI": ("订单不平衡 OI=(B-S)/N", "比例", "OI"),
    "absOI": ("订单不平衡绝对值 |OI|", "比例", "|OI|"),
    "large_ratio": ("大单占比 NLarge/N", "比例", "大单占比"),
}
PIN_LOG = {"B", "S", "NLarge", "NSmall", "N"}

DPIN_RAW = ["NB", "NS", "NT", "Vol", "OpenPx", "ClosePx", "LT"]
DPIN_DER = ["buy_ratio", "OI", "absOI", "vol_per_trade", "ret_oc", "abs_ret_oc",
            "ret_cc", "ret_cc_intra", "ret_cc_open"]
DPIN_VARS = DPIN_RAW + DPIN_DER
DPIN_LABELS = {
    "NB": ("买方发起成交笔数 NB", "笔", "NB"),
    "NS": ("卖方发起成交笔数 NS", "笔", "NS"),
    "NT": ("总成交笔数 NT", "笔", "NT"),
    "Vol": ("成交量 Vol", "股", "成交量"),
    "OpenPx": ("bar 首笔价格 OpenPx", "元", "OpenPx"),
    "ClosePx": ("bar 末笔价格 ClosePx", "元", "ClosePx"),
    "LT": ("大成交量 bar 指示 LT", "0/1", "LT"),
    "buy_ratio": ("买入占比 NB/NT", "比例", "买入占比"),
    "OI": ("订单不平衡 OI=(NB-NS)/NT", "比例", "OI"),
    "absOI": ("订单不平衡绝对值 |OI|", "比例", "|OI|"),
    "vol_per_trade": ("笔均成交量 Vol/NT", "股/笔", "笔均成交量"),
    "ret_oc": ("bar 内对数收益 ln(Close/Open)", "对数收益", "ret_oc"),
    "abs_ret_oc": ("bar 内对数收益绝对值 |ret_oc|", "对数收益", "|ret_oc|"),
    "ret_cc": ("相邻 bar 对数收益 ret_cc（首 bar 含隔夜）", "对数收益", "ret_cc"),
    "ret_cc_intra": ("ret_cc：日内相邻 bar（不含每日首 bar）", "对数收益", "ret_cc日内"),
    "ret_cc_open": ("ret_cc：每日首 bar（含隔夜）", "对数收益", "ret_cc首bar"),
}
DPIN_LOG = {"NB", "NS", "NT", "Vol", "vol_per_trade", "OpenPx", "ClosePx"}
DPIN_RET = {"ret_oc", "abs_ret_oc", "ret_cc", "ret_cc_intra", "ret_cc_open"}

YEAR_NOTE = "注：2023 年仅含 12 月；2026 年截至 10 月 30 日。"

T0 = time.time()


def log(msg: str) -> None:
    """控制台进度输出（带累计耗时）。"""
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ----------------------------------------------------------------------------
# 通用工具
# ----------------------------------------------------------------------------
def setup_matplotlib() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei"],
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": C_AXIS,
        "axes.labelcolor": C_AXIS,
        "xtick.color": C_AXIS,
        "ytick.color": C_AXIS,
        "axes.grid": True,
        "grid.color": C_GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "lines.linewidth": 1.3,
    })


FIG_DPI = 150
FIGS: dict[str, str] = {}  # 图编号 -> base64 编码的 PNG，最终内嵌进 HTML


def save_fig(fig, key: str) -> None:
    """把图渲染成 PNG 存在内存里（不落盘），供 HTML 报告内嵌。"""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    FIGS[key] = base64.b64encode(buf.getvalue()).decode("ascii")
    log(f"  图已生成：{key}（{buf.tell() / 1024:.0f} KB）")


def describe_array(x) -> dict:
    """单个变量的描述统计量（原始数据，不缩尾）。偏度、峰度为无偏估计，峰度为超额峰度（正态=0）。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    out = {"N": n}
    if n == 0:
        for k in ["均值", "标准差", "偏度", "峰度", "最小值"] + [f"P{p}" for p in DESC_PCTS] + ["最大值", "零值占比"]:
            out[k] = np.nan
        return out
    pct = np.percentile(x, DESC_PCTS)
    out.update({
        "均值": x.mean(),
        "标准差": x.std(ddof=1) if n > 1 else np.nan,
        "偏度": sps.skew(x, bias=False) if n > 2 else np.nan,
        "峰度": sps.kurtosis(x, fisher=True, bias=False) if n > 3 else np.nan,
        "最小值": x.min(),
    })
    for p, v in zip(DESC_PCTS, pct):
        out[f"P{p}"] = v
    out["最大值"] = x.max()
    out["零值占比"] = float(np.mean(x == 0))
    return out


def summary_table(df: pd.DataFrame, variables, labels, group_col=None) -> pd.DataFrame:
    rows = []
    groups = [("全样本", df)] if group_col is None else list(df.groupby(group_col, observed=True))
    for g, sub in groups:
        for v in variables:
            r = {} if group_col is None else {group_col: g}
            r.update({"变量": v, "含义": labels[v][0], "单位": labels[v][1]})
            r.update(describe_array(sub[v].to_numpy()))
            rows.append(r)
    return pd.DataFrame(rows)


def fmt_num(v, kind: str = "auto") -> str:
    """报告中的数字格式化。"""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (pd.Timestamp,)):
        return v.strftime("%Y-%m-%d")
    if isinstance(v, str):
        return v
    v = float(v)
    if kind == "pct":
        return f"{v * 100:.2f}%"
    if kind == "int" or (float(v).is_integer() and abs(v) >= 1):
        return f"{v:,.0f}"
    a = abs(v)
    if a >= 1e4:
        return f"{v:,.0f}"
    if a >= 100:
        return f"{v:,.1f}"
    if a >= 1:
        return f"{v:.3f}"
    if a == 0:
        return "0"
    if a >= 1e-3:
        return f"{v:.4f}"
    return f"{v:.3e}"


def date_axis(ax) -> None:
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_minor_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))


# ----------------------------------------------------------------------------
# 读数与衍生变量
# ----------------------------------------------------------------------------
def list_files(data_dir: Path, sub: str, kind: str):
    files = sorted((data_dir / sub).glob(f"{kind}_*.csv"))
    bad = [f.name for f in files if not FNAME_RE.match(f.name)]
    if bad:
        raise SystemExit(f"文件名不符合约定：{bad}")
    if not files:
        raise SystemExit(f"未找到 {data_dir / sub}/{kind}_*.csv")
    return files


def load_dataset(files, str_cols) -> pd.DataFrame:
    frames = []
    for f in files:
        m = FNAME_RE.match(f.name)
        d = pd.read_csv(f, encoding="utf-8-sig", dtype={c: str for c in str_cols})
        d["file"] = f.name
        d["file_year"] = int(m["year"])
        d["file_exch"] = m["exch"].upper()
        frames.append(d)
        log(f"  读入 {f.name}：{len(d):,} 行")
    df = pd.concat(frames, ignore_index=True)
    df["Date_raw"] = df["Date"]
    df["Date"] = pd.to_datetime(df["Date"], format="%Y.%m.%d", errors="coerce")
    df["file"] = df["file"].astype("category")
    return df


def add_pin_derived(pin: pd.DataFrame) -> pd.DataFrame:
    pin["N"] = pin["B"] + pin["S"]
    n = pin["N"].where(pin["N"] > 0).astype(float)
    pin["buy_ratio"] = pin["B"] / n
    pin["OI"] = (pin["B"] - pin["S"]) / n
    pin["absOI"] = pin["OI"].abs()
    pin["large_ratio"] = pin["NLarge"] / n
    pin["Year"] = pin["Date"].dt.year
    return pin


def add_dpin_derived(dpin: pd.DataFrame, calendar: np.ndarray) -> pd.DataFrame:
    dpin["bar_idx"] = dpin["BarTime"].map(BAR_IDX).fillna(-1).astype(int)
    dpin = dpin.sort_values(["SecurityID", "Date", "bar_idx"], kind="mergesort").reset_index(drop=True)
    nt = dpin["NT"].where(dpin["NT"] > 0).astype(float)
    dpin["buy_ratio"] = dpin["NB"] / nt
    dpin["OI"] = (dpin["NB"] - dpin["NS"]) / nt
    dpin["absOI"] = dpin["OI"].abs()
    dpin["vol_per_trade"] = dpin["Vol"] / nt
    op = dpin["OpenPx"].where(dpin["OpenPx"] > 0)
    cp = dpin["ClosePx"].where(dpin["ClosePx"] > 0)
    dpin["ret_oc"] = np.log(cp / op)
    dpin["abs_ret_oc"] = dpin["ret_oc"].abs()

    # 相邻 bar 收益：同一股票按 (日期, bar) 排序后差分；
    #   日内：同一交易日且上一观测恰为上一个 bar（11:15 -> 13:00 视为紧邻）；
    #   隔夜：本 bar 为 09:30，上一观测恰为上一交易日的 14:45；
    #   其余情形（停牌、缺 bar、样本首条）置为缺失。
    sid = dpin["SecurityID"].cat.codes.to_numpy()
    day = np.searchsorted(calendar, dpin["Date"].to_numpy())
    bi = dpin["bar_idx"].to_numpy()
    lc = np.log(cp.to_numpy(dtype=float))
    p_sid = np.r_[-1, sid[:-1]]
    p_day = np.r_[-10, day[:-1]]
    p_bi = np.r_[-10, bi[:-1]]
    p_lc = np.r_[np.nan, lc[:-1]]
    same = (sid == p_sid) & (bi >= 0) & (p_bi >= 0)
    intra = same & (day == p_day) & (bi == p_bi + 1)
    over = same & (day == p_day + 1) & (bi == 0) & (p_bi == N_BARS - 1)
    r = lc - p_lc
    dpin["ret_cc"] = np.where(intra | over, r, np.nan)
    dpin["ret_cc_type"] = np.where(intra, "日内", np.where(over, "首bar含隔夜", "缺失"))
    dpin["ret_cc_intra"] = np.where(intra, r, np.nan)
    dpin["ret_cc_open"] = np.where(over, r, np.nan)
    dpin["_first_obs"] = sid != p_sid
    dpin["Year"] = dpin["Date"].dt.year
    dpin["Weekday"] = dpin["Date"].dt.day_of_week
    return dpin


# ----------------------------------------------------------------------------
# 模块 0：数据质量与覆盖
# ----------------------------------------------------------------------------
def module0(pin, dpin, raw_missing, dup_info, facts: dict) -> None:
    log("模块 0：数据质量与覆盖")
    checks = []  # (数据集, 检查项, 数量, 说明)

    def add(ds, item, n, note=""):
        checks.append({"数据集": ds, "检查项": item, "数量": int(n), "说明": note})

    # 0.1 文件概览
    rows = []
    for ds, df in [("PIN", pin), ("DPIN", dpin)]:
        for f, sub in df.groupby("file", observed=True):
            rows.append({
                "数据集": ds, "文件": f, "年份": int(sub["file_year"].iloc[0]),
                "交易所": sub["file_exch"].iloc[0], "行数": len(sub),
                "起始日期": sub["Date"].min().strftime("%Y-%m-%d"),
                "截止日期": sub["Date"].max().strftime("%Y-%m-%d"),
                "股票数": sub["SecurityID"].nunique(), "交易日数": sub["Date"].nunique(),
            })
    t01 = pd.DataFrame(rows)
    facts["t01"] = t01

    # 0.2 缺失值
    t02 = raw_missing
    facts["t02"] = t02
    for _, r in t02.iterrows():
        if r["缺失数"] > 0:
            add(r["数据集"], f"列 {r['列']} 缺失（含日期格式无法解析）", r["缺失数"])
    add("PIN", "全部列缺失值合计", t02.loc[t02["数据集"] == "PIN", "缺失数"].sum())
    add("DPIN", "全部列缺失值合计", t02.loc[t02["数据集"] == "DPIN", "缺失数"].sum())

    # 主键重复
    add("PIN", "主键重复行（股票-日，除首条外）", dup_info["PIN"], "若 >0 则分析中仅保留首条")
    add("DPIN", "主键重复行（股票-日-bar，除首条外）", dup_info["DPIN"], "若 >0 则分析中仅保留首条")

    # 文件名与内容一致性
    add("PIN", "Exchange 与文件名交易所不一致", (pin["Exchange"] != pin["file_exch"]).sum())
    add("DPIN", "Exchange 与文件名交易所不一致", (dpin["Exchange"] != dpin["file_exch"]).sum())
    add("PIN", "日期年份与文件名年份不一致", (pin["Date"].dt.year != pin["file_year"]).sum())
    add("DPIN", "日期年份与文件名年份不一致", (dpin["Date"].dt.year != dpin["file_year"]).sum())
    add("PIN", "日期落在周末", (pin["Date"].dt.day_of_week >= 5).sum())
    add("DPIN", "日期落在周末", (dpin["Weekday"] >= 5).sum())
    add("DPIN", "BarTime 不在 16 个标准 bar 之内", (dpin["bar_idx"] < 0).sum())

    # 恒等式
    lhs, rhs = pin["B"] + pin["S"], pin["NLarge"] + pin["NSmall"]
    add("PIN", "B+S = NLarge+NSmall", (lhs == rhs).sum(), "恒等式成立的行数")
    add("PIN", "B+S < NLarge+NSmall", (lhs < rhs).sum())
    add("PIN", "B+S > NLarge+NSmall", (lhs > rhs).sum())
    s = dpin["NB"] + dpin["NS"]
    add("DPIN", "NB+NS = NT", (s == dpin["NT"]).sum(), "成立的 bar 数")
    add("DPIN", "NB+NS < NT", (s < dpin["NT"]).sum())
    add("DPIN", "NB+NS > NT", (s > dpin["NT"]).sum())
    add("DPIN", "LT 不属于 {0,1}", (~dpin["LT"].isin([0, 1])).sum())
    for c in ["OpenPx", "ClosePx", "NT", "Vol"]:
        add("DPIN", f"{c} ≤ 0", (dpin[c] <= 0).sum())
    for c in ["B", "S", "NLarge", "NSmall"]:
        add("PIN", f"{c} < 0", (pin[c] < 0).sum())
    for c in ["NB", "NS"]:
        add("DPIN", f"{c} < 0", (dpin[c] < 0).sum())
    add("PIN", "B = 0", (pin["B"] == 0).sum())
    add("PIN", "S = 0", (pin["S"] == 0).sum())
    add("PIN", "B = 0 且 S = 0", ((pin["B"] == 0) & (pin["S"] == 0)).sum())
    add("DPIN", "NB = 0", (dpin["NB"] == 0).sum())
    add("DPIN", "NS = 0", (dpin["NS"] == 0).sum())
    add("DPIN", "NB = 0 或 NS = 0", ((dpin["NB"] == 0) | (dpin["NS"] == 0)).sum())
    add("DPIN", "NB = 0 且 NS = 0", ((dpin["NB"] == 0) & (dpin["NS"] == 0)).sum())

    # LT 按定义重算：当日该股票各 bar 成交量中位数（按实际存在的 bar 计算）
    med = dpin.groupby(["SecurityID", "Date"], observed=True)["Vol"].transform("median")
    lt_re = (dpin["Vol"] > med).astype(int)
    add("DPIN", "LT 与按定义重算值不一致", (lt_re != dpin["LT"]).sum(),
        "重算：Vol > 当日该股各 bar Vol 中位数（按实际存在的 bar）")

    # ret_cc 缺失构成
    n_first = int(dpin["_first_obs"].sum())
    n_nonadj = int(((dpin["ret_cc_type"] == "缺失") & ~dpin["_first_obs"]).sum())
    add("DPIN", "ret_cc 缺失：股票在样本中的首条观测", n_first)
    add("DPIN", "ret_cc 缺失：前一观测非紧邻 bar / 上一交易日 14:45", n_nonadj)

    # PIN 单边为 0 的行
    one = pin[(pin["B"] == 0) | (pin["S"] == 0)].copy()
    one = one[["SecurityID", "Exchange", "Date", "B", "S", "NLarge", "NSmall"]].sort_values(["Date", "SecurityID"])
    one["Date"] = one["Date"].dt.strftime("%Y-%m-%d")
    facts["pin_one_side"] = one

    # DPIN 单边为 0 的 bar 分布（按年 × 交易所）
    z = dpin.loc[(dpin["NB"] == 0) | (dpin["NS"] == 0), ["Year", "Exchange", "SecurityID", "Date", "NB", "NS"]].copy()
    z["NB0"] = (z["NB"] == 0).astype(int)
    z["NS0"] = (z["NS"] == 0).astype(int)
    z["sd"] = z["SecurityID"].astype(str) + "_" + z["Date"].dt.strftime("%Y%m%d")
    t05 = (z.groupby(["Year", "Exchange"]).agg(
        NB为0=("NB0", "sum"), NS为0=("NS0", "sum"), NB或NS为0的bar数=("NB0", "size"),
        涉及股票日=("sd", "nunique")).reset_index())
    t05 = t05.rename(columns={"Year": "年份", "Exchange": "交易所"})
    facts["t05"] = t05

    t03 = pd.DataFrame(checks)
    facts["t03"] = t03

    # 0.6 每个股票-日的 bar 数分布
    sd = dpin.groupby(["SecurityID", "Date"], observed=True).agg(
        n_bars=("bar_idx", "size"), Exchange=("Exchange", "first")).reset_index()
    dist = sd["n_bars"].value_counts().sort_index()
    t06 = pd.DataFrame({"每股票日bar数": dist.index, "股票日数": dist.values,
                        "占比": dist.values / dist.sum()})
    facts["t06"] = t06
    facts["n_stockday_dpin"] = len(sd)
    facts["n_short_stockday"] = int((sd["n_bars"] < N_BARS).sum())
    facts["n_long_stockday"] = int((sd["n_bars"] > N_BARS).sum())

    # 0.7 不足 16 个 bar 的股票-日按日期 × 交易所汇总
    total_by = sd.groupby(["Date", "Exchange"]).size().rename("当日该交易所股票数")
    short = sd[sd["n_bars"] < N_BARS]
    if len(short):
        sk = short[["SecurityID", "Date"]]
        rows_s = dpin.merge(sk, on=["SecurityID", "Date"], how="inner")
        present = (rows_s.groupby(["SecurityID", "Date"], observed=True)["BarTime"]
                   .apply(lambda x: ",".join(b.rstrip("m") for b in sorted(x, key=lambda b: BAR_IDX.get(b, 99))))
                   .rename("present").reset_index())
        short = short.merge(present, on=["SecurityID", "Date"])
        # 当日 PIN 的 N 与该股前后各 5 个交易日（PIN 中有观测的日子，不含当日）N 中位数之比：
        # 用来看 PIN 的日度笔数是否同样只覆盖了部分时段
        pin_n = {k: g.set_index("Date")["N"].sort_index()
                 for k, g in pin[["SecurityID", "Date", "N"]].groupby("SecurityID", observed=True)}
        ratios = []
        for sid_, d_ in zip(short["SecurityID"], short["Date"]):
            s_ = pin_n.get(sid_)
            if s_ is None or d_ not in s_.index:
                ratios.append(np.nan)
                continue
            pos = s_.index.get_loc(d_)
            nb = pd.concat([s_.iloc[max(0, pos - 5):pos], s_.iloc[pos + 1:pos + 6]])
            ratios.append(s_.iloc[pos] / nb.median() if len(nb) and nb.median() > 0 else np.nan)
        short["n_ratio"] = ratios
        t07 = short.groupby(["Date", "Exchange"]).agg(
            涉及股票数=("SecurityID", "nunique"),
            典型bar数=("n_bars", lambda x: int(x.mode().iloc[0])),
            最少bar数=("n_bars", "min"), 最多bar数=("n_bars", "max"),
            典型现存BarTime=("present", lambda x: x.mode().iloc[0]),
            PIN当日N与前后5日中位数之比_中位数=("n_ratio", "median")).reset_index()
        t07 = t07.merge(total_by.reset_index(), on=["Date", "Exchange"], how="left")
        t07 = t07[["Date", "Exchange", "涉及股票数", "当日该交易所股票数", "典型bar数", "最少bar数", "最多bar数",
                   "典型现存BarTime", "PIN当日N与前后5日中位数之比_中位数"]]
        t07 = t07.sort_values(["Date", "Exchange"])
        t07["Date"] = t07["Date"].dt.strftime("%Y-%m-%d")
        t07 = t07.rename(columns={"Date": "日期", "Exchange": "交易所"})
    else:
        t07 = pd.DataFrame(columns=["日期", "交易所", "涉及股票数", "当日该交易所股票数", "典型bar数", "最少bar数", "最多bar数", "典型现存BarTime"])
    facts["t07"] = t07

    # 0.8 bar 覆盖异常：某日某 bar 出现的股票数 < 当日该交易所股票数的 90%
    cov = dpin.groupby(["Date", "Exchange", "BarTime"], observed=True).size().unstack("BarTime", fill_value=0)
    cov = cov.reindex(columns=[b for b in BAR_ORDER], fill_value=0)
    cov = cov.join(total_by)
    cells = []
    for (d, ex), r in cov.iterrows():
        tot = r["当日该交易所股票数"]
        for b in BAR_ORDER:
            if r[b] < 0.9 * tot:
                cells.append({"日期": d.strftime("%Y-%m-%d"), "交易所": ex, "BarTime": b,
                              "该bar股票数": int(r[b]), "当日该交易所股票数": int(tot)})
    t08 = pd.DataFrame(cells, columns=["日期", "交易所", "BarTime", "该bar股票数", "当日该交易所股票数"])
    facts["t08"] = t08

    # 0.9 两套数据交叉核对
    agg = dpin.groupby(["SecurityID", "Date"], observed=True).agg(
        NB_sum=("NB", "sum"), NS_sum=("NS", "sum"), NT_sum=("NT", "sum"),
        n_bars=("bar_idx", "size")).reset_index()
    agg["SecurityID"] = agg["SecurityID"].astype(str)
    p = pin[["SecurityID", "Date", "Exchange", "B", "S"]].copy()
    p["SecurityID"] = p["SecurityID"].astype(str)
    mg = p.merge(agg, on=["SecurityID", "Date"], how="outer", indicator=True)
    both = mg[mg["_merge"] == "both"].copy()
    full = both[both["n_bars"] == N_BARS]
    xrows = []

    def xadd(item, v, note=""):
        xrows.append({"项目": item, "数值": v, "说明": note})

    xadd("PIN 股票-日数", int((mg["_merge"] != "right_only").sum()))
    xadd("DPIN 股票-日数", int((mg["_merge"] != "left_only").sum()))
    xadd("两边都有的股票-日数", len(both))
    xadd("只在 PIN 出现的股票-日数", int((mg["_merge"] == "left_only").sum()))
    xadd("只在 DPIN 出现的股票-日数", int((mg["_merge"] == "right_only").sum()))
    for name, sub in [("全部共同股票-日", both), ("其中 16 个 bar 齐全的股票-日", full)]:
        xadd(f"[{name}] 样本数", len(sub))
        xadd(f"[{name}] ΣNB = B 的比例", float((sub["NB_sum"] == sub["B"]).mean()) if len(sub) else np.nan)
        xadd(f"[{name}] ΣNS = S 的比例", float((sub["NS_sum"] == sub["S"]).mean()) if len(sub) else np.nan)
        xadd(f"[{name}] ΣNB = B 且 ΣNS = S 的比例",
             float(((sub["NB_sum"] == sub["B"]) & (sub["NS_sum"] == sub["S"])).mean()) if len(sub) else np.nan)
        xadd(f"[{name}] ΣNT = B+S 的比例",
             float((sub["NT_sum"] == sub["B"] + sub["S"]).mean()) if len(sub) else np.nan)
    t09 = pd.DataFrame(xrows, dtype=object)  # object 列：计数保持整数、比例保持小数
    facts["t09"] = t09

    qrows = []
    for name, sub in [("全部共同股票-日", both), ("16 个 bar 齐全的股票-日", full)]:
        for num, den in [("NB_sum", "B"), ("NS_sum", "S"), ("NT_sum", None)]:
            if den is None:
                d = sub["B"] + sub["S"]
                lab = "ΣNT/(B+S)"
            else:
                d = sub[den]
                lab = f"Σ{num[:2]}/{den}"
            ok = d > 0
            ratio = (sub.loc[ok, num] / d[ok]).to_numpy(dtype=float)
            q = np.percentile(ratio, [0, 1, 5, 25, 50, 75, 95, 99, 100]) if ratio.size else [np.nan] * 9
            qrows.append({"样本": name, "比值": lab, "N": int(ratio.size), "分母为0剔除": int((~ok).sum()),
                          "最小值": q[0], "P1": q[1], "P5": q[2], "P25": q[3], "P50": q[4],
                          "P75": q[5], "P95": q[6], "P99": q[7], "最大值": q[8]})
    t010 = pd.DataFrame(qrows)
    facts["t010"] = t010

    only = mg[mg["_merge"] != "both"][["SecurityID", "Date", "_merge", "B", "S", "NB_sum", "NS_sum", "n_bars"]].copy()
    only["出现于"] = only["_merge"].map({"left_only": "仅PIN", "right_only": "仅DPIN"}).astype(str)
    only = only.drop(columns="_merge").sort_values(["Date", "SecurityID"])
    only["Date"] = only["Date"].dt.strftime("%Y-%m-%d")
    facts["only"] = only

    # 0.12 LT 的股票-日均值分布
    ltm = dpin.groupby(["SecurityID", "Date"], observed=True).agg(LT_mean=("LT", "mean"), n_bars=("bar_idx", "size"))
    r1 = describe_array(ltm["LT_mean"]); r1 = {"样本": "全部股票-日", **r1}
    full_lt = ltm.loc[ltm["n_bars"] == N_BARS, "LT_mean"]
    r2 = describe_array(full_lt); r2 = {"样本": "16 个 bar 齐全的股票-日", **r2}
    t012 = pd.DataFrame([r1, r2])
    t012["等于0.5的比例"] = [float((ltm["LT_mean"] == 0.5).mean()), float((full_lt == 0.5).mean())]
    facts["t012"] = t012
    vc = (full_lt * N_BARS).round().astype(int).value_counts().sort_index()
    t013 = pd.DataFrame({"LT=1 的 bar 数（16 bar 齐全日）": vc.index, "股票日数": vc.values,
                         "占比": vc.values / vc.sum()})
    facts["t013"] = t013

    # 图 0-1：每个交易日的股票数
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True)
    for ax, (ds, df) in zip(axes, [("PIN 日频数据", pin), ("DPIN 15 分钟 bar 数据", dpin)]):
        cnt = df.groupby(["Date", "Exchange"])["SecurityID"].nunique().unstack("Exchange")
        for i, ex in enumerate(["SH", "SZ"]):
            if ex in cnt:
                ax.plot(cnt.index, cnt[ex], color=CAT_COLORS[i], lw=1.3,
                        label={"SH": "上交所", "SZ": "深交所"}[ex])
        ax.set_title(f"{ds}：每个交易日的股票数（只）", loc="left")
        ax.set_ylabel("股票数（只）")
        ax.legend(loc="center right", ncol=2)
        date_axis(ax)
    fig.suptitle("图 0-1  两套数据每个交易日覆盖的股票数", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "fig0_1")


# ----------------------------------------------------------------------------
# 模块 1：总体描述统计表
# ----------------------------------------------------------------------------
def stock_level_table(df, variables, labels) -> pd.DataFrame:
    g = df.groupby("SecurityID", observed=True)
    means = g[variables].mean()
    rows = []
    for v in variables:
        r = {"变量": v, "含义": labels[v][0], "单位": labels[v][1]}
        r.update(describe_array(means[v].to_numpy()))
        x = df[v].to_numpy(dtype=float)
        dev = x - g[v].transform("mean").to_numpy(dtype=float)
        r["总体标准差"] = np.nanstd(x, ddof=1)
        r["组间标准差"] = np.nanstd(means[v].to_numpy(dtype=float), ddof=1)
        r["组内标准差"] = np.nanstd(dev, ddof=1)
        rows.append(r)
    return pd.DataFrame(rows)


def module1(pin, dpin, facts: dict) -> None:
    log("模块 1：总体描述统计表")
    specs = [("pin", pin, PIN_VARS, PIN_LABELS, 1), ("dpin", dpin, DPIN_VARS, DPIN_LABELS, 4)]
    for name, df, vs, lab, k in specs:
        t = summary_table(df, vs, lab)
        facts[f"t1_{name}_overall"] = t
        ty = summary_table(df, vs, lab, "Year").rename(columns={"Year": "年份"})
        facts[f"t1_{name}_year"] = ty
        te = summary_table(df, vs, lab, "Exchange").rename(columns={"Exchange": "交易所"})
        facts[f"t1_{name}_exch"] = te
    tp = stock_level_table(pin, PIN_VARS, PIN_LABELS)
    facts["t1_pin_stock"] = tp
    td = stock_level_table(dpin, DPIN_VARS, DPIN_LABELS)
    facts["t1_dpin_stock"] = td


# ----------------------------------------------------------------------------
# 模块 2：分布图
# ----------------------------------------------------------------------------
PIN_HIST = ["B", "S", "NLarge", "NSmall", "N", "buy_ratio", "OI", "absOI", "large_ratio"]
DPIN_HIST = ["NB", "NS", "NT", "Vol", "vol_per_trade", "ClosePx",
             "buy_ratio", "OI", "absOI", "ret_oc", "abs_ret_oc", "ret_cc"]
DPIN_CORR = ["NB", "NS", "NT", "Vol", "vol_per_trade", "ClosePx", "LT",
             "buy_ratio", "OI", "absOI", "ret_oc", "abs_ret_oc", "ret_cc"]


def hist_grid(df, variables, labels, log_vars, title, path, ncols=3) -> None:
    n = len(variables)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.0 * nrows + 0.9))
    axes = np.atleast_1d(axes).ravel()
    clip_notes = []
    for ax, v in zip(axes, variables):
        x = df[v].to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        mean, med = x.mean(), np.median(x)
        title_v = f"{labels[v][0]}（{labels[v][1]}）"
        if v in log_vars:
            pos = x[x > 0]
            nz = x.size - pos.size
            bins = np.logspace(np.log10(pos.min()), np.log10(pos.max()), 61)
            ax.hist(pos, bins=bins, color=C_BAND_IN, edgecolor="white", linewidth=0.3)
            ax.set_xscale("log")
            ax.set_xlabel(f"{labels[v][1]}（log10 轴）")
            if nz:
                ax.text(0.98, 0.95, f"零值 {nz:,} 个未显示", transform=ax.transAxes,
                        ha="right", va="top", fontsize=7.5, color=C_AXIS)
        elif v in DPIN_RET:
            lo, hi = np.percentile(x, [0.5, 99.5])
            ax.hist(x[(x >= lo) & (x <= hi)], bins=81, range=(lo, hi), color=C_BAND_IN,
                    edgecolor="white", linewidth=0.3)
            ax.set_xlim(lo, hi)
            ax.set_xlabel(f"{labels[v][1]}（显示 P0.5–P99.5）")
            clip_notes.append(labels[v][2])
        else:
            ax.hist(x, bins=60, color=C_BAND_IN, edgecolor="white", linewidth=0.3)
            ax.set_xlabel(labels[v][1])
        l1 = ax.axvline(mean, color=C_MEAN, lw=1.4, label="均值")
        l2 = ax.axvline(med, color=C_MEDIAN, lw=1.4, ls="--", label="中位数")
        ax.set_title(title_v, loc="left", fontsize=9.5)
        ax.set_ylabel("观测数")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda val, _: f"{val:,.0f}"))
    for ax in axes[n:]:
        ax.set_visible(False)
    fig.legend(handles=[l1, l2], loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    note = "注：笔数、成交量、笔均成交量、价格类变量用 log10 横轴（零值无法显示）；比例与 OI 类用线性轴。"
    if clip_notes:
        note += f"收益率类（{'、'.join(clip_notes)}）横轴裁剪到 P0.5–P99.5，均值与中位数按全样本计算。"
    fig.text(0.01, -0.005, note, ha="left", va="top", fontsize=8.5, color=C_AXIS, wrap=True)
    fig.tight_layout(rect=(0, 0.0, 1, 0.97))
    save_fig(fig, path)


def box_by_year(df, variables, labels, log_vars, title, path, ncols=3) -> None:
    years = sorted(df["Year"].dropna().unique())
    n = len(variables)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 2.9 * nrows + 0.9))
    axes = np.atleast_1d(axes).ravel()
    gb = {y: sub for y, sub in df.groupby("Year")}
    for ax, v in zip(axes, variables):
        bstats = []
        for y in years:
            x = gb[y][v].to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            p5, p25, p50, p75, p95 = np.percentile(x, [5, 25, 50, 75, 95])
            bstats.append({"label": str(int(y)), "whislo": p5, "q1": p25, "med": p50, "q3": p75,
                           "whishi": p95, "mean": x.mean(), "fliers": []})
        bp = ax.bxp(bstats, showfliers=False, showmeans=True, patch_artist=True, widths=0.55,
                    medianprops={"color": C_MEDIAN, "lw": 1.5},
                    meanprops={"marker": "D", "markerfacecolor": C_MEAN, "markeredgecolor": C_MEAN, "markersize": 4},
                    whiskerprops={"color": C_AXIS, "lw": 1.0}, capprops={"color": C_AXIS, "lw": 1.0},
                    boxprops={"edgecolor": C_AXIS, "lw": 0.8})
        for patch, c in zip(bp["boxes"], CAT_COLORS):
            patch.set_facecolor(c)
            patch.set_alpha(0.45)
        if v in log_vars:
            ax.set_yscale("log")
        ax.set_title(f"{labels[v][0]}（{labels[v][1]}）", loc="left", fontsize=9.5)
        ax.grid(axis="x", visible=False)
    for ax in axes[n:]:
        ax.set_visible(False)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="#bbbbbb", edgecolor=C_AXIS, label="箱体 P25–P75，须 P5–P95"),
               Line2D([0], [0], color=C_MEDIAN, lw=1.5, label="中位数"),
               Line2D([0], [0], marker="D", color="none", markerfacecolor=C_MEAN, markeredgecolor=C_MEAN, label="均值")]
    fig.legend(handles=handles, loc="upper right", ncol=3, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.text(0.01, -0.005, "注：不画离群点；笔数/成交量/价格类变量用对数纵轴。" + YEAR_NOTE.removeprefix("注："),
             ha="left", va="top", fontsize=8.5, color=C_AXIS)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save_fig(fig, path)


def corr_heatmap(mat: pd.DataFrame, labels, title, note, path) -> None:
    n = len(mat)
    fig, ax = plt.subplots(figsize=(0.62 * n + 2.6, 0.55 * n + 1.6))
    im = ax.imshow(mat.to_numpy(), cmap=CMAP_DIV, vmin=-1, vmax=1)
    short = [labels[v][2] for v in mat.index]
    ax.set_xticks(range(n), short, rotation=45, ha="right")
    ax.set_yticks(range(n), short)
    ax.grid(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_visible(False)
    for i in range(n):
        for j in range(n):
            r = mat.iat[i, j]
            ax.text(j, i, f"{r:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(r) > 0.6 else "#2b2b2b")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("相关系数")
    ax.set_title(title, loc="left", fontsize=11)
    fig.text(0.01, -0.005, note, ha="left", va="top", fontsize=8, color=C_AXIS)
    fig.tight_layout()
    save_fig(fig, path)


def correlations(df, variables):
    d = df[variables].dropna()
    pear = d.corr(method="pearson")
    spear = d.rank(method="average").corr(method="pearson")
    return pear, spear, len(d)


def module2(pin, dpin, facts: dict) -> None:
    log("模块 2：分布图")
    hist_grid(pin, PIN_HIST, PIN_LABELS, PIN_LOG, "图 2-1  PIN 日频变量的分布（股票 × 交易日）",
              "fig2_1")
    hist_grid(dpin, DPIN_HIST, DPIN_LABELS, DPIN_LOG, "图 2-2  DPIN 15 分钟 bar 变量的分布（股票 × 交易日 × bar）",
              "fig2_2")
    box_by_year(pin, PIN_HIST, PIN_LABELS, PIN_LOG, "图 2-3  PIN 日频变量分年箱线图",
                "fig2_3")
    box_by_year(dpin, DPIN_HIST, DPIN_LABELS, DPIN_LOG, "图 2-4  DPIN bar 变量分年箱线图",
                "fig2_4")

    fig_k = 5
    for name, df, vs, lab in [("pin", pin, PIN_HIST, PIN_LABELS), ("dpin", dpin, DPIN_CORR, DPIN_LABELS)]:
        pear, spear, n = correlations(df, vs)
        facts[f"corr_n_{name}"] = n
        for meth, mat, cn in [("pearson", pear, "Pearson"), ("spearman", spear, "Spearman")]:
            facts[f"corr_{name}_{meth}"] = mat
            ds = "PIN 日频" if name == "pin" else "DPIN bar"
            corr_heatmap(mat, lab, f"图 2-{fig_k}  {ds}变量 {cn} 相关系数矩阵",
                         f"注：基于所列变量均非缺失的观测（N = {n:,}）计算。" +
                         ("Spearman 为秩相关。" if meth == "spearman" else ""),
                         f"fig2_{fig_k}")
            fig_k += 1

    # 图 2-9：B 对 S 的 log-log hexbin
    m = (pin["B"] > 0) & (pin["S"] > 0)
    x, y = pin.loc[m, "B"].to_numpy(float), pin.loc[m, "S"].to_numpy(float)
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    hb = ax.hexbin(x, y, gridsize=70, xscale="log", yscale="log", bins="log", mincnt=1,
                   cmap=CMAP_BLUE, linewidths=0.1)
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    ax.plot([lo, hi], [lo, hi], color=C_MEAN, lw=1.3, ls="--", label="45° 线（B = S）")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("买方发起成交笔数 B（笔，log10 轴）")
    ax.set_ylabel("卖方发起成交笔数 S（笔，log10 轴）")
    ax.set_title("图 2-9  PIN：B 与 S 的联合分布（股票 × 交易日）", loc="left", fontsize=11)
    ax.legend(loc="upper left")
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label("每格观测数（对数色标）")
    fig.text(0.01, -0.005, f"注：剔除 B=0 或 S=0 的 {int((~m).sum())} 个观测（对数轴无法显示）。",
             ha="left", va="top", fontsize=8.5, color=C_AXIS)
    fig.tight_layout()
    save_fig(fig, "fig2_9")


# ----------------------------------------------------------------------------
# 模块 3：时间序列
# ----------------------------------------------------------------------------
def cross_section_long(df, keys, variables) -> pd.DataFrame:
    """按 keys 分组计算每个变量的截面统计量，返回长表。"""
    g = df.groupby(keys, observed=True, sort=True)[variables]
    cnt = g.count()
    mean = g.mean()
    q = g.quantile(TS_QS)
    q.index = q.index.set_names(list(keys) + ["_q"])
    out = []
    for v in variables:
        d = pd.DataFrame({"变量": v, "观测数": cnt[v], "均值": mean[v]})
        qv = q[v].unstack("_q")
        qv.columns = TS_QNAMES
        d = d.join(qv)
        out.append(d.reset_index())
    res = pd.concat(out, ignore_index=True)
    return res[list(keys) + ["变量", "观测数", "均值"] + TS_QNAMES]


def fan_chart(ts, variables, labels, log_vars, title, path, note="") -> None:
    n = len(variables)
    fig, axes = plt.subplots(n, 1, figsize=(13, 2.35 * n + 1.0), sharex=True)
    axes = np.atleast_1d(axes)
    nonpos_notes = []
    for ax, v in zip(axes, variables):
        d = ts[ts["变量"] == v].sort_values("日期").copy()
        x = pd.to_datetime(d["日期"])
        if v in log_vars:
            # 对数轴无法显示 ≤0 的分位数：置为缺失使色带在该日断开，并在图注中列出日期
            for c in ["P5", "P10", "P25", "中位数", "P75", "P90", "P95", "均值"]:
                bad = d[c] <= 0
                if bad.any():
                    nonpos_notes.append(f"{labels[v][2]} 的 {c} 在 {'、'.join(d.loc[bad, '日期'])} 为 0")
                d.loc[bad, c] = np.nan
        h1 = ax.fill_between(x, d["P5"], d["P95"], color=C_BAND_OUT, lw=0, label="P5–P95")
        h2 = ax.fill_between(x, d["P25"], d["P75"], color=C_BAND_IN, lw=0, label="P25–P75")
        h3, = ax.plot(x, d["中位数"], color=C_MEDIAN, lw=1.3, label="中位数")
        h4, = ax.plot(x, d["均值"], color=C_MEAN, lw=1.2, label="均值")
        if v in log_vars:
            ax.set_yscale("log")
        ax.set_title(f"{labels[v][0]}（{labels[v][1]}）", loc="left", fontsize=10)
        ax.margins(x=0.005)
    date_axis(axes[-1])
    fig.legend(handles=[h1, h2, h3, h4], loc="upper right", ncol=4, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    if nonpos_notes:
        note += "对数纵轴无法显示 0，以下日期色带断开：" + "；".join(nonpos_notes) + "。"
    import textwrap
    full_note = "\n".join(textwrap.wrap("注：每个交易日计算一次截面统计量。" + note, width=95))
    fig.text(0.01, -0.003, full_note, ha="left", va="top", fontsize=8.5, color=C_AXIS)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save_fig(fig, path)


PIN_TS = PIN_VARS
DPIN_TS = ["NB", "NS", "NT", "Vol", "vol_per_trade", "ClosePx", "LT", "buy_ratio", "OI", "absOI",
           "ret_oc", "abs_ret_oc", "ret_cc", "ret_cc_intra", "ret_cc_open"]


def module3(pin, dpin, facts: dict) -> None:
    log("模块 3：时间序列")
    log("  PIN 日度截面")
    pin_daily = cross_section_long(pin, ["Date"], PIN_TS).rename(columns={"Date": "日期"})
    pin_daily["日期"] = pin_daily["日期"].dt.strftime("%Y-%m-%d")
    log("  DPIN 日度截面（当日全部股票 × bar 合并）")
    dpin_daily = cross_section_long(dpin, ["Date"], DPIN_TS).rename(columns={"Date": "日期"})
    dpin_daily["日期"] = dpin_daily["日期"].dt.strftime("%Y-%m-%d")
    facts["pin_daily"] = pin_daily
    facts["dpin_daily"] = dpin_daily

    log("  扇形图")
    fan_chart(pin_daily, ["B", "S", "NLarge", "NSmall", "N"], PIN_LABELS, PIN_LOG,
              "图 3-1  PIN 规模类变量的日度截面分布（对数纵轴）", "fig3_1",
              "截面单位为股票。")
    fan_chart(pin_daily, ["buy_ratio", "OI", "absOI", "large_ratio"], PIN_LABELS, PIN_LOG,
              "图 3-2  PIN 比例类变量的日度截面分布", "fig3_2",
              "截面单位为股票。")
    fan_chart(dpin_daily, ["NB", "NS", "NT", "Vol", "vol_per_trade"], DPIN_LABELS, DPIN_LOG,
              "图 3-3  DPIN 规模类变量的日度截面分布（对数纵轴）", "fig3_3",
              "截面为当日全部股票 × 15 分钟 bar 观测合并。")
    fan_chart(dpin_daily, ["buy_ratio", "OI", "absOI"], DPIN_LABELS, DPIN_LOG,
              "图 3-4  DPIN 比例类变量的日度截面分布", "fig3_4",
              "截面为当日全部股票 × 15 分钟 bar 观测合并。")
    fan_chart(dpin_daily, ["ret_oc", "abs_ret_oc", "ret_cc"], DPIN_LABELS, DPIN_LOG,
              "图 3-5  DPIN 收益率类变量的日度截面分布", "fig3_5",
              "截面为当日全部股票 × 15 分钟 bar 观测合并；ret_cc 含每日首 bar 的隔夜收益。")


# ----------------------------------------------------------------------------
# 模块 4：日内与星期模式（仅 DPIN）
# ----------------------------------------------------------------------------
M4_VARS = ["NT", "Vol", "buy_ratio", "absOI", "abs_ret_oc", "ret_cc", "LT"]
M4_LOG = {"NT", "Vol"}


def pattern_table(df, key, variables, order, labels) -> pd.DataFrame:
    g = df.groupby(key, observed=True)
    rows = []
    for k in order:
        if k not in g.groups:
            continue
        sub = g.get_group(k)
        for v in variables:
            x = sub[v].to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            p25, p50, p75 = np.percentile(x, [25, 50, 75])
            rows.append({key: k, "变量": v, "含义": labels[v][0], "N": x.size, "均值": x.mean(),
                         "中位数": p50, "P25": p25, "P75": p75})
    return pd.DataFrame(rows)


def pattern_figure(tab, key, order, xpos, xlabels, title, path, note, lunch=None, segments=None) -> None:
    """segments：把横轴拆成几段分别连线（日内图上午 / 下午分开，不跨午休连线）。"""
    fig, axes = plt.subplots(4, 2, figsize=(12, 12))
    axes = axes.ravel()
    xpos = np.asarray(xpos, dtype=float)
    segs = segments or [slice(0, len(order))]
    for ax, v in zip(axes, M4_VARS):
        d = tab[tab["变量"] == v].set_index(key).reindex(order)
        for sg in segs:
            xs = xpos[sg]
            if v != "LT":  # LT 为 0/1 变量，中位数与四分位数退化为 0/1，只画均值（= LT=1 的比例）
                h1 = ax.fill_between(xs, d["P25"].to_numpy()[sg], d["P75"].to_numpy()[sg],
                                     color=C_BAND_IN, lw=0, alpha=0.8, label="P25–P75")
                h2, = ax.plot(xs, d["中位数"].to_numpy()[sg], color=C_MEDIAN, lw=1.4, marker="o", ms=3, label="中位数")
            h3, = ax.plot(xs, d["均值"].to_numpy()[sg], color=C_MEAN, lw=1.3, marker="s", ms=3, label="均值")
        if v == "LT":
            ax.set_ylim(0, 1.05)
        if v in M4_LOG:
            ax.set_yscale("log")
        if lunch is not None:
            ax.axvline(lunch, color=C_AXIS, lw=0.9, ls=":")
            ax.text(lunch, 1.0, "午休", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=8, color=C_AXIS)
        ax.set_xticks(xpos, xlabels, rotation=45 if len(order) > 5 else 0)
        t = f"{DPIN_LABELS[v][0]}（{DPIN_LABELS[v][1]}）"
        if v == "LT":
            t = "大成交量 bar 指示 LT：均值 = LT=1 的比例（0–1）"
        ax.set_title(t, loc="left", fontsize=10, pad=12)
    axes[-1].axis("off")
    axes[-1].legend(handles=[h1, h2, h3], loc="center", fontsize=11)
    axes[-1].text(0.5, 0.15, note, transform=axes[-1].transAxes, ha="center", va="center",
                  fontsize=8.5, color=C_AXIS, wrap=True)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save_fig(fig, path)


def module4(dpin, facts: dict) -> None:
    log("模块 4：日内与星期模式")
    tb = pattern_table(dpin, "BarTime", M4_VARS, BAR_ORDER, DPIN_LABELS)
    facts["t4_bar"] = tb
    dw = dpin.assign(星期=np.asarray(WEEKDAY_CN, dtype=object)[dpin["Weekday"].to_numpy()])
    wd_order = [w for w in WEEKDAY_CN if w in set(dw["星期"].unique())]
    tw = pattern_table(dw, "星期", M4_VARS, wd_order, DPIN_LABELS)
    facts["t4_wd"] = tw

    xpos = np.arange(N_BARS) + np.where(np.arange(N_BARS) >= 8, 0.8, 0.0)
    pattern_figure(tb, "BarTime", BAR_ORDER, xpos, [b.rstrip("m") for b in BAR_ORDER],
                   "图 4-1  DPIN 日内模式：按 15 分钟 bar 统计（全样本）", "fig4_1",
                   "横轴为 bar 起始时间，上午、下午分段连线；\n09:30 bar 的 ret_cc 含隔夜收益。\n"
                   "LT 为 0/1 变量，分位数退化，只画均值。",
                   lunch=7.9, segments=[slice(0, 8), slice(8, 16)])
    pattern_figure(tw, "星期", wd_order, np.arange(len(wd_order)), wd_order,
                   "图 4-2  DPIN 星期模式：按星期几统计（全部 bar 观测）", "fig4_2",
                   "每个星期几合并该日全部股票 × bar 观测。\nLT 为 0/1 变量，分位数退化，只画均值。")


# ----------------------------------------------------------------------------
# HTML 报告：单个自包含文件（样式内联，图片以 base64 PNG 内嵌，不另存任何表或图）
# ----------------------------------------------------------------------------
CSS = """
:root{--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--line:#e1e0d9;--page:#f9f9f7;--surface:#fcfcfb;
--head:#f3f2ee;--hover:#f6f5f1;--warn:#c98500}
*{box-sizing:border-box}
html{color-scheme:light;scroll-behavior:smooth}
body{margin:0;background:var(--page);color:var(--ink);
font:15px/1.65 system-ui,-apple-system,"Segoe UI","Microsoft YaHei","PingFang SC",sans-serif}
.layout{display:grid;grid-template-columns:210px minmax(0,1fr);max-width:1320px;margin:0 auto}
nav{position:sticky;top:0;align-self:start;height:100vh;overflow:auto;padding:36px 12px 36px 20px;font-size:13.5px}
nav .nt{font-size:12px;color:var(--muted);margin:0 8px 8px}
nav a{display:block;color:var(--ink2);text-decoration:none;padding:4px 8px;border-radius:6px}
nav a:hover{background:#efeee9;color:var(--ink)}
main{padding:36px 40px 96px;min-width:0}
h1{font-size:26px;line-height:1.3;margin:0 0 6px;font-weight:650}
.meta{color:var(--ink2);font-size:13px;margin-bottom:24px}
h2{font-size:20px;margin:52px 0 12px;padding-top:16px;border-top:1px solid var(--line);font-weight:650;scroll-margin-top:12px}
h3{font-size:16px;margin:30px 0 8px;font-weight:600}
p{margin:8px 0}
.note{color:var(--ink2);font-size:13px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:12px 0 16px}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tl{font-size:12.5px;color:var(--ink2)}
.tv{font-size:26px;font-weight:600;margin:2px 0}
.ts{font-size:12px;color:var(--muted)}
.callout{background:var(--surface);border:1px solid var(--line);border-left:3px solid var(--warn);
border-radius:8px;padding:12px 18px;margin:16px 0}
.callout .ct{font-weight:600;margin-bottom:4px}
.callout ul{margin:0;padding-left:20px}
.callout li.sub{list-style:circle;margin-left:20px;color:var(--ink2)}
.tbl{overflow-x:auto;width:fit-content;max-width:100%;margin:10px 0 14px;border:1px solid var(--line);
border-radius:8px;background:var(--surface)}
table{border-collapse:collapse;font-size:12.5px}
th,td{padding:5px 12px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{background:var(--head);font-weight:600;color:var(--ink2)}
td.n{text-align:right;font-variant-numeric:tabular-nums}
td.w{white-space:normal;min-width:220px}
.cap{font-size:13px;font-weight:600;color:var(--ink2);margin:16px 0 -4px}
tbody tr:last-child td{border-bottom:none}
tbody tr:hover td{background:var(--hover)}
figure{margin:14px 0 22px;background:#fff;border:1px solid var(--line);border-radius:8px;padding:10px}
figure img{display:block;width:100%;height:auto}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:12px}
.grid2 figure{margin:0}
.narrow{max-width:680px}
.mid{max-width:900px}
details{margin:10px 0;border:1px solid var(--line);border-radius:8px;background:var(--surface);padding:0 12px}
summary{cursor:pointer;padding:9px 0;color:var(--ink2);font-size:13.5px}
details .tbl{border:none;background:none;margin:0 0 8px}
code{font-family:ui-monospace,Consolas,monospace;font-size:12.5px;background:#efeee9;padding:1px 5px;border-radius:4px}
@media (max-width:900px){.layout{grid-template-columns:1fr}nav{display:none}main{padding:20px}}
@media print{nav{display:none}.layout{display:block}figure{break-inside:avoid}}
"""


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def html_table(df: pd.DataFrame, pct_cols=(), int_cols=(), raw_cols=("年份",), wrap_cols=()) -> str:
    """DataFrame -> HTML 表格；数值列右对齐、等宽数字；wrap_cols 中的长文本列允许换行。"""
    cols = list(df.columns)
    head = "".join(f"<th>{esc(c)}</th>" for c in cols)
    rows = []
    for rec in df.itertuples(index=False):
        tds = []
        for c, v in zip(cols, rec):
            is_num = isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
            if c in raw_cols and is_num and np.isfinite(v):
                s = str(int(v))
            elif c in pct_cols:
                s = fmt_num(v, "pct")
            elif c in int_cols:
                s = fmt_num(v, "int")
            else:
                s = fmt_num(v)
            cls = ' class="n"' if is_num else (' class="w"' if c in wrap_cols else "")
            tds.append(f"<td{cls}>{esc(s)}</td>")
        rows.append("<tr>" + "".join(tds) + "</tr>")
    return (f'<div class="tbl"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def fig_html(key: str, alt: str, cls: str = "") -> str:
    if key not in FIGS:
        return ""
    c = f' class="{cls}"' if cls else ""
    return f'<figure{c}><img alt="{esc(alt)}" src="data:image/png;base64,{FIGS[key]}"></figure>'


def fold(summary: str, inner: str) -> str:
    """默认折叠的明细块。"""
    return f"<details><summary>{esc(summary)}</summary>{inner}</details>"


def write_html(path: Path, facts: dict, cmd: str, elapsed: float) -> None:
    log("生成 HTML 报告")
    S, toc = [], []
    w = S.append

    def h2(id_, title):
        toc.append((id_, title))
        w(f'<h2 id="{id_}">{esc(title)}</h2>')

    def h3(title):
        w(f"<h3>{esc(title)}</h3>")

    def p(text, note=False):
        w(f'<p class="note">{esc(text)}</p>' if note else f"<p>{esc(text)}</p>")

    def cap(text):
        w(f'<div class="cap">{esc(text)}</div>')

    pin_n, dpin_n = facts["pin_n"], facts["dpin_n"]

    # ---------------- 概览 ----------------
    h2("overview", "概览")
    same_stocks = facts["pin_stocks"] == facts["dpin_stocks"]
    same_days = facts["pin_days"] == facts["dpin_days"]
    tiles = [
        ("股票数", f"{facts['pin_stocks']}" if same_stocks else f"{facts['pin_stocks']} / {facts['dpin_stocks']}",
         "只，成分股随指数调整变化（非平衡面板）"),
        ("交易日", f"{facts['pin_days']}" if same_days else f"{facts['pin_days']} / {facts['dpin_days']}",
         f"{facts['pin_start']} 至 {facts['pin_end']}"),
        ("PIN 观测", f"{pin_n:,}", "股票 × 交易日"),
        ("DPIN 观测", f"{dpin_n:,}", "股票 × 交易日 × 15 分钟 bar"),
    ]
    w('<div class="tiles">' + "".join(
        f'<div class="tile"><div class="tl">{esc(a)}</div><div class="tv">{esc(b)}</div>'
        f'<div class="ts">{esc(c)}</div></div>' for a, b, c in tiles) + "</div>")
    p(f"每个交易日覆盖 {facts['pin_daily_min']}–{facts['pin_daily_max']} 只股票（中位数 {facts['pin_daily_med']:.0f}）。"
      + YEAR_NOTE.removeprefix("注："))
    items = []
    for it in facts["issues"]:
        sub = it.startswith("　")
        items.append(f'<li class="sub">{esc(it.strip("　"))}</li>' if sub else f"<li>{esc(it)}</li>")
    w('<div class="callout"><div class="ct">数据质量问题（检查结果不为 0 的项）</div><ul>'
      + "".join(items) + "</ul></div>")

    # ---------------- 1 数据质量 ----------------
    h2("quality", "1 数据质量与覆盖")
    h3("1.1 缺 bar 的交易日")
    p(f"每个股票-日理论上有 16 个 bar。{facts['n_stockday_dpin']:,} 个股票-日中，不足 16 个的有 "
      f"{facts['n_short_stockday']:,} 个，超过 16 个的有 {facts['n_long_stockday']:,} 个。")
    t07 = facts["t07"].rename(columns={"PIN当日N与前后5日中位数之比_中位数": "PIN 当日 N ÷ 前后 5 日中位数",
                                       "典型现存BarTime": "现存 BarTime（众数）"})
    if len(t07):
        t07["现存 BarTime（众数）"] = t07["现存 BarTime（众数）"].str.replace(",", ", ")
        w(html_table(t07, int_cols=("涉及股票数", "当日该交易所股票数", "典型bar数", "最少bar数", "最多bar数"),
                     wrap_cols=("现存 BarTime（众数）",)))
        p("最后一列：受影响股票当日 PIN 的 N=B+S 除以该股前后各 5 个交易日 N 的中位数，再对受影响股票取中位数。"
          "该值远低于 1 时，PIN 当日的 B、S 同样只覆盖了现存时段。", note=True)
    w(html_table(facts["t06"], pct_cols=("占比",), int_cols=("每股票日bar数", "股票日数")))
    t08 = facts["t08"]
    if len(t08):
        w(fold(f"bar 覆盖异常明细：某 bar 的股票数不到当日该交易所的 90%（{len(t08)} 个单元）",
               html_table(t08, int_cols=("该bar股票数", "当日该交易所股票数"))))

    h3("1.2 单边成交为 0 的观测")
    one = facts["pin_one_side"]
    t05 = facts["t05"]
    p(f"PIN 中 B=0 的 {int((one['B'] == 0).sum())} 行、S=0 的 {int((one['S'] == 0).sum())} 行，"
      f"涉及 {one['Date'].nunique()} 个交易日、{one['SecurityID'].nunique()} 只股票。"
      f"DPIN 中 NB 或 NS 为 0 的 bar 共 {int(t05['NB或NS为0的bar数'].sum()):,} 个，按年份 × 交易所分布如下。")
    w(html_table(t05, int_cols=("NB为0", "NS为0", "NB或NS为0的bar数", "涉及股票日")))
    if len(one):
        w(fold(f"PIN 中 B 或 S 为 0 的全部 {len(one)} 行", html_table(one, int_cols=("B", "S", "NLarge", "NSmall"))))

    h3("1.3 两套数据交叉核对")
    p("按股票-日把 DPIN 各 bar 的 NB、NS、NT 加总，与 PIN 的 B、S、B+S 比较。")
    t09 = facts["t09"].copy()
    t09["数值"] = [fmt_num(v, "pct") if "比例" in it else fmt_num(v) for it, v in zip(t09["项目"], t09["数值"])]
    sub16 = t09["项目"].str.startswith("[其中")
    w(html_table(t09.loc[~sub16, ["项目", "数值"]]))
    w(fold("16 个 bar 齐全的股票-日子样本，以及加总值与 PIN 之比的分位数",
           html_table(t09.loc[sub16, ["项目", "数值"]])
           + html_table(facts["t010"], int_cols=("N", "分母为0剔除"))))

    h3("1.4 LT 指示变量")
    p("LT 在每个股票-日内的均值：16 个 bar 齐全且成交量无并列时应恰为 0.5。")
    t012 = facts["t012"][["样本", "N", "均值", "标准差", "最小值", "P1", "P50", "P99", "最大值", "等于0.5的比例"]]
    w(html_table(t012, pct_cols=("等于0.5的比例",), int_cols=("N",)))
    w(html_table(facts["t013"], pct_cols=("占比",), int_cols=("LT=1 的 bar 数（16 bar 齐全日）", "股票日数")))

    h3("1.5 每日覆盖的股票数")
    w(fig_html("fig0_1", "两套数据每个交易日覆盖的股票数"))

    h3("1.6 完整检查清单")
    t03 = facts["t03"]
    w(fold(f"全部 {len(t03)} 项检查（数量为满足条件的行 / bar 数）", html_table(t03, int_cols=("数量",))))
    w(fold("原始文件概览", html_table(facts["t01"], int_cols=("行数", "股票数", "交易日数", "年份"))))

    # ---------------- 2 描述统计 ----------------
    h2("summary", "2 描述统计")
    p("统计量基于原始数据，不缩尾。偏度、峰度为无偏估计，峰度为超额峰度（正态分布 = 0）；零值占比为取值等于 0 的观测占比。",
      note=True)
    cols = ["变量", "含义", "单位", "N", "均值", "标准差", "偏度", "峰度", "最小值",
            "P1", "P5", "P25", "P50", "P75", "P95", "P99", "最大值", "零值占比"]
    h3("2.1 PIN 日频变量（股票 × 交易日）")
    w(html_table(facts["t1_pin_overall"][cols], pct_cols=("零值占比",), int_cols=("N",)))
    h3("2.2 DPIN 15 分钟 bar 变量（股票 × 交易日 × bar）")
    p("ret_cc_intra 与 ret_cc_open 是把 ret_cc 拆成“日内相邻 bar”和“每日首 bar（含隔夜）”两个子样本。", note=True)
    w(html_table(facts["t1_dpin_overall"][cols], pct_cols=("零值占比",), int_cols=("N",)))

    ycols = ["年份", "变量", "N", "均值", "标准差", "偏度", "峰度", "P5", "P25", "P50", "P75", "P95", "零值占比"]
    ecols = ["交易所"] + ycols[1:]
    for key, title, grp, gcols in [("year", "2.3 分年中位数", "年份", ycols), ("exch", "2.4 分交易所中位数", "交易所", ecols)]:
        h3(title)
        if key == "year":
            p(YEAR_NOTE, note=True)
        for name, ds in [("pin", "PIN"), ("dpin", "DPIN")]:
            t = facts[f"t1_{name}_{key}"]
            pv = t.pivot(index="变量", columns=grp, values="P50")
            pv = pv.reindex(facts[f"t1_{name}_overall"]["变量"]).reset_index()
            pv.columns = [str(c) for c in pv.columns]
            cap(ds)
            w(html_table(pv))
        full = pd.concat([facts[f"t1_{n}_{key}"][gcols].assign(数据=d) for n, d in [("pin", "PIN"), ("dpin", "DPIN")]])
        full = full[["数据"] + gcols]
        w(fold(f"完整{'分年' if key == 'year' else '分交易所'}统计表",
               html_table(full, pct_cols=("零值占比",), int_cols=("N",))))

    h3("2.5 个股层面：组间与组内变异")
    p("先对每只股票求时间均值，再看这些均值的截面分布。组间标准差 = 个股均值的标准差；"
      "组内标准差 = 观测值减去所属股票均值后的标准差。")
    sc = ["变量", "N", "均值", "P5", "P50", "P95", "总体标准差", "组间标准差", "组内标准差"]
    cap("PIN")
    w(html_table(facts["t1_pin_stock"][sc], int_cols=("N",)))
    cap("DPIN")
    w(html_table(facts["t1_dpin_stock"][sc], int_cols=("N",)))

    # ---------------- 3 分布 ----------------
    h2("dist", "3 分布")
    h3("3.1 直方图")
    p("笔数、成交量、笔均成交量、价格用 log10 横轴；比例与 OI 用线性轴；收益率横轴裁剪到 P0.5–P99.5，"
      "均值、中位数按全样本计算。DPIN 未画 OpenPx（与 ClosePx 几乎相同）和 LT（0/1 变量）。", note=True)
    w(fig_html("fig2_1", "PIN 日频变量的分布"))
    w(fig_html("fig2_2", "DPIN bar 变量的分布"))
    h3("3.2 分年箱线图")
    p("箱体 P25–P75，须 P5–P95，不画离群点。" + YEAR_NOTE.removeprefix("注："), note=True)
    w(fig_html("fig2_3", "PIN 分年箱线图"))
    w(fig_html("fig2_4", "DPIN 分年箱线图"))
    h3("3.3 相关系数矩阵")
    p(f"基于所列变量均非缺失的观测：PIN N = {facts['corr_n_pin']:,}，DPIN N = {facts['corr_n_dpin']:,}。"
      "PIN 左为 Pearson、右为 Spearman 秩相关；DPIN 依次为 Pearson、Spearman。", note=True)
    w('<div class="grid2">' + fig_html("fig2_5", "PIN Pearson") + fig_html("fig2_6", "PIN Spearman") + "</div>")
    w(fig_html("fig2_7", "DPIN Pearson", cls="mid"))  # DPIN 变量多（13 个），单独占一行才看得清
    w(fig_html("fig2_8", "DPIN Spearman", cls="mid"))
    h3("3.4 B 与 S 的联合分布")
    cpb = facts["corr_pin_pearson"].loc["B", "S"]
    csb = facts["corr_pin_spearman"].loc["B", "S"]
    p(f"B 与 S 的 Pearson 相关 {cpb:.3f}，Spearman 相关 {csb:.3f}。")
    w(fig_html("fig2_9", "B 与 S 的联合分布", cls="narrow"))

    # ---------------- 4 时间序列 ----------------
    h2("ts", "4 时间序列")
    p("每个交易日计算一次截面统计量：浅色带 P5–P95，深色带 P25–P75，深蓝线中位数，橙线均值。"
      "PIN 的截面单位是股票；DPIN 把当日全部股票 × bar 观测合在一起。")
    for k, alt in [("fig3_1", "PIN 规模类"), ("fig3_2", "PIN 比例类"), ("fig3_3", "DPIN 规模类"),
                   ("fig3_4", "DPIN 比例类"), ("fig3_5", "DPIN 收益率类")]:
        w(fig_html(k, alt))
    rows = []
    for name, ts, lab in [("PIN", facts["pin_daily"], PIN_LABELS), ("DPIN", facts["dpin_daily"], DPIN_LABELS)]:
        for v, d in ts.groupby("变量", sort=False):
            s = d["中位数"]
            rows.append({"数据": name, "变量": v, "含义": lab[v][0],
                         "日中位数最小值": s.min(), "日期(最小)": d.loc[s.idxmin(), "日期"],
                         "日中位数中位值": s.median(),
                         "日中位数最大值": s.max(), "日期(最大)": d.loc[s.idxmax(), "日期"]})
    w(fold("各变量日度截面中位数的极值与出现日期", html_table(pd.DataFrame(rows))))

    # ---------------- 5 日内与星期 ----------------
    h2("intraday", "5 日内与星期模式（DPIN）")
    p("对应 DPIN 回归中的日内时段哑变量与星期哑变量。")
    w(fig_html("fig4_1", "DPIN 日内模式"))
    tb = facts["t4_bar"].pivot(index="BarTime", columns="变量", values="中位数").reindex(BAR_ORDER)[M4_VARS]
    tbm = facts["t4_bar"].pivot(index="BarTime", columns="变量", values="均值").reindex(BAR_ORDER)[M4_VARS]
    comb = pd.DataFrame({"BarTime": [b.rstrip("m") for b in BAR_ORDER]})
    for v in ["NT", "Vol", "buy_ratio", "absOI", "abs_ret_oc"]:
        comb[f"{DPIN_LABELS[v][2]} 中位数"] = tb[v].to_numpy()
    comb["ret_cc 均值"] = tbm["ret_cc"].to_numpy()
    comb["LT 均值"] = tbm["LT"].to_numpy()
    w(fold("按 BarTime 的数值", html_table(comb)))
    wd = facts["t4_wd"]
    wd_order = list(dict.fromkeys(wd["星期"]))
    p_med = wd.pivot(index="星期", columns="变量", values="中位数").reindex(wd_order)
    p_mean = wd.pivot(index="星期", columns="变量", values="均值").reindex(wd_order)
    cw = pd.DataFrame({"星期": wd_order})
    cw["bar 观测数"] = wd[wd["变量"] == "NT"].set_index("星期").reindex(wd_order)["N"].to_numpy()
    for v in ["NT", "Vol", "buy_ratio", "absOI", "abs_ret_oc"]:
        cw[f"{DPIN_LABELS[v][2]} 中位数"] = p_med[v].to_numpy()
    cw["ret_cc 均值"] = p_mean["ret_cc"].to_numpy()
    cw["LT 均值"] = p_mean["LT"].to_numpy()
    w(html_table(cw, int_cols=("bar 观测数",)))
    w(fig_html("fig4_2", "DPIN 星期模式"))

    # ---------------- 附录 ----------------
    h2("appendix", "附录：变量定义与口径")
    vd = pd.DataFrame([{"数据": "PIN", "变量": v, "含义": PIN_LABELS[v][0], "单位": PIN_LABELS[v][1]} for v in PIN_VARS]
                      + [{"数据": "DPIN", "变量": v, "含义": DPIN_LABELS[v][0], "单位": DPIN_LABELS[v][1]}
                         for v in DPIN_VARS])
    w(html_table(vd))
    p("ret_cc 的构造：同一股票按（日期，bar）排序后取相邻两条观测的 ln(ClosePx) 之差。上一条观测是同一交易日的上一个 bar 时"
      "记为日内（11:15→13:00 视为相邻）；本 bar 为 09:30 且上一条观测是上一交易日的 14:45 时记为“首 bar 含隔夜”；"
      "其他情形（停牌、缺 bar、样本首条）置为缺失。交易日历取两套数据日期的并集。", note=True)

    nav = "".join(f'<a href="#{i}">{esc(t)}</a>' for i, t in toc)
    title = "沪深300成分股 PIN / DPIN 输入数据描述统计"
    doc = (
        '<!DOCTYPE html>\n<html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{esc(title)}</title><style>{CSS}</style></head><body>"
        f'<div class="layout"><nav><div class="nt">目录</div>{nav}</nav><main>'
        f"<h1>{esc(title)}</h1>"
        f'<div class="meta">生成于 {time.strftime("%Y-%m-%d %H:%M")}，耗时约 {elapsed:.0f} 秒 · '
        f"命令 <code>{esc(cmd)}</code> · 所有数字由脚本从 data/ 直接计算，不含经济学解读</div>"
        + "".join(S) + "</main></div></body></html>"
    )
    path.write_text(doc, encoding="utf-8")
    log(f"  HTML 已写入：{path}（{path.stat().st_size / 1024 / 1024:.1f} MB，内嵌 {len(FIGS)} 张图）")


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main() -> None:
    # Windows 控制台 / 管道默认编码可能不是 UTF-8，统一改为 UTF-8 以免中文进度信息报错
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="PIN / DPIN 输入数据描述统计（输出单个 HTML 报告）")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "descriptive_stats.html",
                    help="输出的 HTML 报告路径")
    args = ap.parse_args()
    data_dir, out = args.data_dir.resolve(), args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    setup_matplotlib()
    log(f"数据目录：{data_dir}")
    log(f"输出文件：{out}")

    log("读入 PIN 数据")
    pin = load_dataset(list_files(data_dir, "pin", "pin_bs"), ["SecurityID", "Exchange", "Date"])
    log("读入 DPIN 数据")
    dpin = load_dataset(list_files(data_dir, "dpin", "dpin_bar"), ["SecurityID", "Exchange", "Date", "BarTime"])

    # 原始列缺失值（日期解析失败也计为缺失）
    miss = []
    for ds, df, cols in [("PIN", pin, ["SecurityID", "Exchange", "Date", "B", "S", "NLarge", "NSmall"]),
                         ("DPIN", dpin, ["SecurityID", "Exchange", "Date", "BarTime", "NB", "NS", "NT", "Vol",
                                         "OpenPx", "ClosePx", "LT"])]:
        for c in cols:
            miss.append({"数据集": ds, "列": c, "行数": len(df), "缺失数": int(df[c].isna().sum())})
    raw_missing = pd.DataFrame(miss)
    if raw_missing["缺失数"].sum():
        log(f"  警告：存在缺失值 {raw_missing['缺失数'].sum()} 个")

    # 主键重复
    dup_info = {"PIN": int(pin.duplicated(["SecurityID", "Date"]).sum()),
                "DPIN": int(dpin.duplicated(["SecurityID", "Date", "BarTime"]).sum())}
    for k, v in dup_info.items():
        if v:
            log(f"  警告：{k} 主键重复 {v} 行，分析中保留首条")
    pin = pin.drop_duplicates(["SecurityID", "Date"]).reset_index(drop=True)
    dpin = dpin.drop_duplicates(["SecurityID", "Date", "BarTime"]).reset_index(drop=True)
    pin = pin[pin["Date"].notna()].reset_index(drop=True)
    dpin = dpin[dpin["Date"].notna()].reset_index(drop=True)

    pin["SecurityID"] = pin["SecurityID"].astype("category")
    dpin["SecurityID"] = dpin["SecurityID"].astype("category")
    pin["Exchange"] = pin["Exchange"].astype(str)
    dpin["Exchange"] = dpin["Exchange"].astype(str)

    log("构造衍生变量")
    calendar = np.sort(pd.concat([pin["Date"], dpin["Date"]]).drop_duplicates().to_numpy())
    pin = add_pin_derived(pin)
    dpin = add_dpin_derived(dpin, calendar)
    log(f"  PIN {len(pin):,} 行；DPIN {len(dpin):,} 行；交易日历 {len(calendar)} 天")

    facts = {
        "pin_n": len(pin), "dpin_n": len(dpin),
        "pin_stocks": pin["SecurityID"].nunique(), "dpin_stocks": dpin["SecurityID"].nunique(),
        "pin_days": pin["Date"].nunique(), "dpin_days": dpin["Date"].nunique(),
        "pin_start": pin["Date"].min().strftime("%Y-%m-%d"), "pin_end": pin["Date"].max().strftime("%Y-%m-%d"),
        "dpin_start": dpin["Date"].min().strftime("%Y-%m-%d"), "dpin_end": dpin["Date"].max().strftime("%Y-%m-%d"),
    }
    pc = pin.groupby("Date")["SecurityID"].nunique()
    dc = dpin.groupby("Date")["SecurityID"].nunique()
    facts.update(pin_daily_min=int(pc.min()), pin_daily_max=int(pc.max()), pin_daily_med=float(pc.median()),
                 dpin_daily_min=int(dc.min()), dpin_daily_max=int(dc.max()), dpin_daily_med=float(dc.median()))

    module0(pin, dpin, raw_missing, dup_info, facts)

    # 汇总问题清单（数量 > 0 且属于异常的检查项）
    normal_items = {"B+S = NLarge+NSmall", "NB+NS = NT", "全部列缺失值合计",
                    "ret_cc 缺失：股票在样本中的首条观测"}
    issues = []
    for _, r in facts["t03"].iterrows():
        if r["数量"] > 0 and r["检查项"] not in normal_items and not r["检查项"].startswith("列 "):
            issues.append(f"{r['数据集']}：{r['检查项']} —— {r['数量']:,}" + (f"（{r['说明']}）" if r["说明"] else ""))
        elif r["数量"] > 0 and r["检查项"].startswith("列 "):
            issues.append(f"{r['数据集']}：{r['检查项']} —— {r['数量']:,}")
    issues.append(f"DPIN：不足 16 个 bar 的股票-日 —— {facts['n_short_stockday']:,}"
                  f"（分布在 {len(facts['t07'])} 个日期-交易所组合）")
    for _, r in facts["t07"].iterrows():
        issues.append(f"　其中 {r['日期']} {r['交易所']}：{r['涉及股票数']} 只股票（当日该交易所共 {r['当日该交易所股票数']} 只），"
                      f"典型 bar 数 {r['典型bar数']}；这些股票当日 PIN 的 N 约为前后 5 日中位数的 "
                      f"{r['PIN当日N与前后5日中位数之比_中位数']:.2f} 倍（中位数）")
    if facts["n_long_stockday"]:
        issues.append(f"DPIN：超过 16 个 bar 的股票-日 —— {facts['n_long_stockday']:,}")
    issues.append(f"DPIN：bar 覆盖异常单元（某 bar 股票数 < 当日 90%） —— {len(facts['t08']):,}")
    t09 = facts["t09"].set_index("项目")["数值"]
    issues.append(f"交叉核对：只在 PIN 出现的股票-日 {int(t09['只在 PIN 出现的股票-日数']):,}，"
                  f"只在 DPIN 出现的股票-日 {int(t09['只在 DPIN 出现的股票-日数']):,}；"
                  f"共同股票-日中 ΣNB=B 且 ΣNS=S 的比例 {t09['[全部共同股票-日] ΣNB = B 且 ΣNS = S 的比例'] * 100:.2f}%")
    facts["issues"] = issues

    module1(pin, dpin, facts)
    module2(pin, dpin, facts)
    module3(pin, dpin, facts)
    module4(dpin, facts)

    cmd = "python " + " ".join([Path(sys.argv[0]).as_posix()] + sys.argv[1:])
    write_html(out, facts, cmd, time.time() - T0)
    log("全部完成")


if __name__ == "__main__":
    main()
