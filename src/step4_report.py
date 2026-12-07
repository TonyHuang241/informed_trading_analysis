# -*- coding: utf-8 -*-
"""
第 4 步：汇总统计与 HTML 报告。

运行（项目根目录）：
    .venv\\Scripts\\python.exe src\\step4_report.py

输入：output/factor_analysis/<factor>.parquet（第 3 步）、output/factor_correlation*.csv（第 2 步）、
      data/pin/pin_bs_*.csv（经 common.load_pin_data 读取，用于“CPIE 示例”一节：对 CPIE_CODE 在 CPIE_YEAR
      全年的 (B, S) 现场做一次 GPIN 估计和一次带曝光项的 DY 估计，不缓存）、
      cache/count_forecast.parquet（第 1 步去趋势版第一阶段的正常总笔数 m，用于“CPIE 示例”中 APIN（去趋势）
      的曝光 x_t = m_t / 全年 m 的均值；缺失时该部分退回只画 GPIN）、
      cache/pin_params.parquet（第 1 步的 EKOP / DY 逐股票-日估计结果，用于“PIN 模型诊断”一节，
      该节默认关闭，见 SHOW_PIN_DIAGNOSTICS）、
      cache/gpin_params.parquet（第 1 步的 GPIN 逐股票-日估计结果，用于“GPIN 模型诊断”一节，
      该节默认关闭，见 SHOW_GPIN_DIAGNOSTICS；若存在 cache/pin_params_w60.parquet、
      cache/pin_w60_factor.parquet，则与 60 日旧版 EKOP 对比）
输出：output/factor_report.html —— 自包含（样式内联、图片 base64 PNG 内嵌、无外部 CDN）。
      各节（编号在 main() 中按实际输出的节依次生成，关闭某节后编号仍连续）：
          一、跨因子汇总
          二、CPIE 示例（CPIE_CODE 在 CPIE_YEAR 年：GPIN 与 APIN（去趋势）各做一次全年估计，画逐日知情交易后验）
          三、因子相关系数矩阵
          四、单因子详细结果（按钮切换）
          （PIN 模型诊断：SHOW_PIN_DIAGNOSTICS = False 时不输出，默认关闭）
          （GPIN 模型诊断：SHOW_GPIN_DIAGNOSTICS = False 时不输出，默认关闭）
      报告中 adjpin 因子显示为 “APIN”、dpin_base 显示为 “DPIN”（内部键名不变）；报告只包含 common.FACTORS 中的 12 个因子
      （psos、psos_dt、dpin_disp、dpin_size 不参与评估）。

统计口径：
    IC 均值、IC 标准差、ICIR = 均值 / 标准差（日度），年化 ICIR = ICIR × √252，
    IC>0 比例，t 值 = 均值 / (标准差 / √N)；RankIC 同理。
    G1~G5 与多空（G5−G1）：年化收益 = (∏(1+r))^(252/N) − 1（几何），年化波动 = 日标准差 × √252，
    Sharpe = 日均收益 / 日标准差 × √252（无风险利率取 0），最大回撤基于累计净值。
    收益口径：因子_t 对应 open(t+1) → open(t+2) 的后复权开盘价收益（见 common.load_forward_returns）。
    换手率：单边权重换手 0.5 × Σ|w_target,t − w_drift,t−1|（第 3 步计算），日均值与年化值（× 252）；
    多空换手 = (G5 + G1) / 2。
    扣费示意：每条腿每日交易额（买 + 卖）= 2 × 单边换手，按单边 10bp 计费，
    多空日净收益 = ls − 0.001 × 2 × (to_g5 + to_g1)，再按几何方式年化；回测首日建仓成本忽略。
"""
from __future__ import annotations

import base64
import html
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ANALYSIS_DIR, BACKTEST_MIN_COVERAGE, BACKTEST_START, CACHE_DIR, DPIN_REG_WINDOW, DPIN_SMOOTH, FACTOR_LABELS, FACTORS,
    GPIN_MIN_OBS, GPIN_WINDOW, OUTPUT_DIR, PIN_DT_MIN_OBS, PIN_DT_WINDOW, PIN_MIN_OBS, PIN_WINDOW, TRADING_DAYS,
    VPIN_BUCKETS_PER_DAY, VPIN_MIN_OBS, VPIN_N_BUCKETS, VPIN_SMOOTH, VPIN_WINDOW, load_pin_data, log,
)
from gpin_mle import (  # noqa: E402
    estimate_gpin_window, gp_bound_flags, gp_cpie, gp_loglik, gp_start_pool, gpin_of, gpin_scale,
)
from pin_mle import (  # noqa: E402
    dy_bound_flags, dy_cpie, dy_loglik, dy_measures, dy_scale, dy_start_pool, ekop_loglik, estimate_dy_window,
    estimate_pin_window,
)

# ----------------------------------------------------------------------------
# 报告各节的开关与参数（只改这里即可增删节，编号在 main() 中自动连续）
# ----------------------------------------------------------------------------
SHOW_PIN_DIAGNOSTICS = False     # “PIN 模型诊断”（EKOP / DY 逐股票-日估计诊断）；函数 pin_diagnostics 保留
SHOW_GPIN_DIAGNOSTICS = False    # “GPIN 模型诊断”（GPIN 逐股票-日估计诊断）；函数 gpin_diagnostics 保留
SHOW_CPIE_EXAMPLE = True         # “CPIE 示例”：单只股票、一个自然年，GPIN 与 APIN（去趋势）各一次估计的逐日后验
CPIE_CODE = "600660"             # CPIE 示例的股票代码（6 位字符串）
CPIE_YEAR = 2025                 # CPIE 示例的年份（用该年全部交易日的 (B, S) 做一次估计）
CN_NUM = "一二三四五六七八九十"     # 节编号用的中文数字

GROUPS = ["g1", "g2", "g3", "g4", "g5"]
PORTS = GROUPS + ["ls"]
PORT_LABELS = {"g1": "G1（最低）", "g2": "G2", "g3": "G3", "g4": "G4", "g5": "G5（最高）", "ls": "多空 G5−G1"}

# 配色（与 descriptive_stats.py 一致）
C_GRID = "#e1e0d9"
C_AXIS = "#52514e"
C_MID = "#f0efec"
C_IC = "#2a78d6"
C_RIC = "#eb6834"
C_LS = "#eb6834"
GROUP_COLORS = ["#b8d3f5", "#86b6ef", "#5b95dc", "#2a78d6", "#184f95"]
COST_ONE_WAY = 0.001        # 扣费示意：单边 10bp
CMAP_DIV = LinearSegmentedColormap.from_list(
    "blue_red", ["#184f95", "#5b95dc", C_MID, "#e8826a", "#b3261e"])
FIG_DPI = 130

# 仅用于报告展示的因子顺序：知情交易因子（PIN / APIN / GPIN / DPIN / VPIN）在前，其余因子保持 FACTORS 中的相对顺序。
# 注意不改 common.FACTORS 的顺序（第 2、3 步按其输出）；本脚本内凡按因子遍历/排序之处均使用 REPORT_ORDER。
# adjpin 的显示名为 APIN、dpin_base 的显示名为 DPIN；adjpin_dt 为去趋势版（120 日、带曝光项），见 common.FACTOR_LABELS。
KEY_FACTORS = ["pin", "adjpin", "adjpin_dt", "gpin", "dpin_base", "vpin"]
REPORT_ORDER = [f for f in KEY_FACTORS if f in FACTORS] + [f for f in FACTORS if f not in KEY_FACTORS]
KEY_SET = set(KEY_FACTORS)
KEY_LABELS = {FACTOR_LABELS[f] for f in KEY_FACTORS}


# ----------------------------------------------------------------------------
# 绘图工具
# ----------------------------------------------------------------------------
def setup_matplotlib() -> None:
    have = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC"] if f in have]
    plt.rcParams.update({
        "font.sans-serif": fonts + ["DejaVu Sans"],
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
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "lines.linewidth": 1.3,
    })


def fig_b64(fig) -> str:
    """把图渲染成 base64 PNG（不落盘）。"""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def date_axis(ax) -> None:
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))


# ----------------------------------------------------------------------------
# 统计量
# ----------------------------------------------------------------------------
def ic_stats(s: pd.Series) -> dict:
    s = s.dropna()
    n = len(s)
    m, sd = s.mean(), s.std()
    return {"均值": m, "标准差": sd, "ICIR(日)": m / sd, "ICIR(年化)": m / sd * np.sqrt(TRADING_DAYS),
            "IC>0比例": (s > 0).mean(), "t值": m / (sd / np.sqrt(n)), "天数": n}


def max_drawdown(r: pd.Series) -> float:
    nav = (1 + r.fillna(0)).cumprod()
    return float((nav / nav.cummax() - 1).min())


def port_stats(r: pd.Series) -> dict:
    r = r.dropna()
    n = len(r)
    ann_ret = (1 + r).prod() ** (TRADING_DAYS / n) - 1
    ann_vol = r.std() * np.sqrt(TRADING_DAYS)
    sharpe = r.mean() / r.std() * np.sqrt(TRADING_DAYS)
    return {"年化收益": ann_ret, "年化波动": ann_vol, "Sharpe": sharpe, "最大回撤": max_drawdown(r)}


def ls_net_of_cost(df: pd.DataFrame, cost: float = COST_ONE_WAY) -> pd.Series:
    """多空日收益扣除交易成本（示意）：每条腿交易额 = 2 × 单边换手，单边费率 cost；首日换手缺失按 0 计。"""
    trade = 2 * (df["to_g5"].fillna(0) + df["to_g1"].fillna(0))
    return df["ls"] - cost * trade.where(df["ls"].notna())


# ----------------------------------------------------------------------------
# 单因子的图
# ----------------------------------------------------------------------------
def plot_cum_ic(df: pd.DataFrame, name: str) -> str:
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.plot(df.index, df["ic"].fillna(0).cumsum(), color=C_IC, label="累计 IC")
    ax.plot(df.index, df["rank_ic"].fillna(0).cumsum(), color=C_RIC, label="累计 RankIC")
    ax.axhline(0, color=C_AXIS, lw=0.8)
    ax.set_title(f"{FACTOR_LABELS[name]}：累计 IC / RankIC")
    ax.legend(loc="best")
    date_axis(ax)
    return fig_b64(fig)


def plot_daily_ic(df: pd.DataFrame, name: str) -> str:
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ic = df["ic"]
    ax.bar(df.index, ic, width=1.0, color=np.where(ic >= 0, C_IC, "#e8826a"), alpha=0.75, label="日度 IC")
    ax.plot(df.index, ic.rolling(20, min_periods=10).mean(), color="#0b2a55", lw=1.2, label="IC 20日均值")
    ax.axhline(0, color=C_AXIS, lw=0.8)
    ax.set_title(f"{FACTOR_LABELS[name]}：日度 IC")
    ax.legend(loc="upper left")
    date_axis(ax)
    return fig_b64(fig)


def plot_cum_ret(df: pd.DataFrame, name: str) -> str:
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for g, c in zip(GROUPS, GROUP_COLORS):
        ax.plot(df["sell_date"], df[f"cum_{g}"], color=c, label=PORT_LABELS[g])
    ax.plot(df["sell_date"], df["cum_ls"], color=C_LS, lw=1.6, ls="--", label=PORT_LABELS["ls"])
    ax.axhline(1, color=C_AXIS, lw=0.8)
    ax.set_title(f"{FACTOR_LABELS[name]}：五分组与多空累计净值（t+1 开盘买入、t+2 开盘卖出，等权）")
    ax.set_ylabel("累计净值")
    ax.legend(loc="upper left", ncol=3)
    date_axis(ax)
    return fig_b64(fig)


def plot_group_bar(stats: pd.DataFrame, name: str) -> str:
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    vals = stats.loc[PORTS, "年化收益"].to_numpy() * 100
    colors = GROUP_COLORS + [C_LS]
    bars = ax.bar([PORT_LABELS[p] for p in PORTS], vals, color=colors, width=0.62)
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.1f}%", (b.get_x() + b.get_width() / 2, v), ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8.5, color=C_AXIS,
                    xytext=(0, 2 if v >= 0 else -2), textcoords="offset points")
    ax.axhline(0, color=C_AXIS, lw=0.8)
    ax.set_ylabel("年化收益（%）")
    ax.set_title(f"{FACTOR_LABELS[name]}：各组年化收益")
    ax.grid(axis="x", visible=False)
    return fig_b64(fig)


def plot_corr(corr: pd.DataFrame, title: str, bold=()) -> str:
    n = len(corr)
    fig, ax = plt.subplots(figsize=(8.2, 7.0))   # 行列标签为中文显示名（较长），画布略放大
    im = ax.imshow(corr.to_numpy(), cmap=CMAP_DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(n), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(n), corr.index)
    ax.grid(False)
    for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        if t.get_text() in bold:
            t.set_fontweight("bold")
    for i in range(n):
        for j in range(n):
            v = corr.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 else "#0b0b0b")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
    return fig_b64(fig)


# ----------------------------------------------------------------------------
# HTML
# ----------------------------------------------------------------------------
CSS = """
:root{--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--line:#e1e0d9;--page:#f9f9f7;--surface:#fcfcfb;
--head:#f3f2ee;--hover:#f6f5f1;--accent:#2a78d6;--warn:#c98500}
*{box-sizing:border-box}
html{color-scheme:light}
body{margin:0;background:var(--page);color:var(--ink);
font:15px/1.65 system-ui,-apple-system,"Segoe UI","Microsoft YaHei","PingFang SC",sans-serif}
main{max-width:1240px;margin:0 auto;padding:36px 40px 96px}
h1{font-size:26px;line-height:1.3;margin:0 0 6px;font-weight:650}
.meta{color:var(--ink2);font-size:13px;margin-bottom:20px}
h2{font-size:20px;margin:44px 0 12px;padding-top:16px;border-top:1px solid var(--line);font-weight:650}
h3{font-size:16px;margin:26px 0 8px;font-weight:600}
p{margin:8px 0}
.note{color:var(--ink2);font-size:13px}
.callout{background:var(--surface);border:1px solid var(--line);border-left:3px solid var(--warn);
border-radius:8px;padding:12px 18px;margin:16px 0;font-size:14px}
.callout ul{margin:4px 0 0;padding-left:20px}
.tbl{overflow-x:auto;width:fit-content;max-width:100%;margin:10px 0 14px;border:1px solid var(--line);
border-radius:8px;background:var(--surface)}
table{border-collapse:collapse;font-size:12.5px}
th,td{padding:5px 12px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{background:var(--head);font-weight:600;color:var(--ink2)}
td.n{text-align:right;font-variant-numeric:tabular-nums}
td.pos{color:#1d6b3a}td.neg{color:#b3261e}
tbody tr:last-child td{border-bottom:none}
tbody tr:hover td{background:var(--hover)}
tbody tr.key td{font-weight:650;background:#f3f6fb}
tbody tr.key:hover td{background:#eaf0f8}
th.key{color:var(--ink);font-weight:700}
.keymark{font-weight:700;color:var(--ink)}
figure{margin:0;background:#fff;border:1px solid var(--line);border-radius:8px;padding:10px}
figure img{display:block;width:100%;height:auto}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:12px;margin:12px 0}
.mid{max-width:760px}
.row{display:flex;flex-wrap:wrap;gap:16px;align-items:flex-start}
.tabs{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0 6px;position:sticky;top:0;background:var(--page);
padding:10px 0;z-index:5;border-bottom:1px solid var(--line)}
.tabs button{font:inherit;font-size:13.5px;border:1px solid var(--line);background:var(--surface);color:var(--ink2);
padding:5px 12px;border-radius:999px;cursor:pointer}
.tabs button:hover{background:#efeee9;color:var(--ink)}
.tabs button.key{font-weight:700;color:var(--ink)}
.tabs button.on{background:var(--accent);border-color:var(--accent);color:#fff}
h3.key{font-weight:700}
.tag{display:inline-block;font-size:11.5px;font-weight:600;color:var(--accent);border:1px solid #b8d3f5;
background:#f3f6fb;border-radius:999px;padding:0 8px;margin-left:6px;vertical-align:2px}
.panel{display:none}.panel.on{display:block}
code{font-family:ui-monospace,Consolas,monospace;font-size:12.5px;background:#efeee9;padding:1px 5px;border-radius:4px}
@media (max-width:700px){main{padding:20px 16px}.grid2{grid-template-columns:1fr}}
"""

JS = """
function showFactor(name){
  document.querySelectorAll('.panel').forEach(p=>p.classList.toggle('on',p.id==='f-'+name));
  document.querySelectorAll('.tabs button').forEach(b=>b.classList.toggle('on',b.dataset.f===name));
  try{history.replaceState(null,'','#'+name)}catch(e){}
}
document.querySelectorAll('.tabs button').forEach(b=>b.addEventListener('click',()=>showFactor(b.dataset.f)));
var h=location.hash.slice(1); showFactor(document.getElementById('f-'+h)?h:document.querySelector('.tabs button').dataset.f);
"""


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def fmt(v, kind: str) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    if kind == "pct":
        return f"{v * 100:.2f}%"
    if kind == "int":
        return f"{int(v):,}"
    if kind == "f2":
        return f"{v:.2f}"
    return f"{v:.4f}"


def html_table(df: pd.DataFrame, kinds: dict[str, str], sign_cols=(), key_rows=(), key_cols=()) -> str:
    """df 的索引作为第一列；kinds 指定各列格式（pct / int / f2 / f4 / txt）。
    key_rows / key_cols：需要加粗强调的行索引值 / 列名（仅影响样式，不改数值）。"""
    head = f"<th>{esc(df.index.name or '')}</th>" + "".join(
        f'<th class="key">{esc(c)}</th>' if c in key_cols else f"<th>{esc(c)}</th>" for c in df.columns)
    rows = []
    for idx, rec in df.iterrows():
        is_key = idx in key_rows
        tds = [f"<td>{esc(idx)}</td>"]
        for c, v in rec.items():
            k = kinds.get(c, "f4")
            if k == "txt":
                tds.append(f"<td>{esc(v)}</td>")
                continue
            cls = "n"
            if c in sign_cols and isinstance(v, (float, int)) and np.isfinite(v):
                cls += " pos" if v > 0 else " neg" if v < 0 else ""
            tds.append(f'<td class="{cls}">{fmt(v, k)}</td>')
        rows.append(('<tr class="key">' if is_key else "<tr>") + "".join(tds) + "</tr>")
    return (f'<div class="tbl"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def fig_html(b64: str, alt: str, cls: str = "") -> str:
    c = f' class="{cls}"' if cls else ""
    return f'<figure{c}><img alt="{esc(alt)}" src="data:image/png;base64,{b64}"></figure>'


# ----------------------------------------------------------------------------
# PIN 模型诊断（EKOP 与 Duarte–Young 的逐股票-日估计结果）
# ----------------------------------------------------------------------------
EK_PROB = [("alpha", "EKOP α"), ("delta", "EKOP δ")]
EK_RATE = [("mu", "EKOP μ"), ("eps_b", "EKOP εb"), ("eps_s", "EKOP εs")]
DY_PROB = [("dy_alpha", "DY α"), ("dy_delta", "DY δ"), ("dy_theta", "DY θ")]
DY_RATE = [("dy_eps_b", "DY εb"), ("dy_eps_s", "DY εs"), ("dy_mu_b", "DY μb"), ("dy_mu_s", "DY μs"),
           ("dy_d_b", "DY Δb"), ("dy_d_s", "DY Δs")]
MEASURES = [("pin", "PIN"), ("adjpin", "APIN"), ("psos", "PSOS")]   # 本节默认不输出（SHOW_PIN_DIAGNOSTICS）
BOUND_LABELS = {"alpha": "α", "delta": "δ", "theta": "θ", "eps_b": "εb", "eps_s": "εs", "mu_b": "μb",
                "mu_s": "μs", "d_b": "Δb", "d_s": "Δs", "mu": "μ"}
QS = [0.05, 0.25, 0.5, 0.75, 0.95]


def _quant_table(a: pd.DataFrame, cols, index_name="参数") -> pd.DataFrame:
    rows = {}
    for c, lab in cols:
        v = a[c].dropna()
        rows[lab] = {"均值": v.mean(), **{f"P{int(q * 100)}": v.quantile(q) for q in QS}}
    df = pd.DataFrame(rows).T
    df.index.name = index_name
    return df


def _bound_counts(flags: pd.Series, n: int) -> dict:
    """flags 为逗号分隔的贴边界参数名（如 "theta_hi,d_b_lo"），返回各标记的占比。"""
    s = flags[flags != ""].str.split(",").explode()
    return (s.value_counts() / n).to_dict()


def plot_lr_bic(a: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3))
    lr = a["lr_stat"].clip(lower=1e-3)
    axes[0].hist(np.log10(lr), bins=60, color=C_IC, alpha=0.85)
    axes[0].axvline(np.log10(13.28), color=C_LS, ls="--", lw=1.1, label="χ²(4) 1% 临界值 13.28")
    axes[0].set_xlabel("log10[2(ℓ_DY − ℓ_EKOP)]")
    axes[0].set_ylabel("股票-日数")
    axes[0].set_title("似然比统计量分布")
    axes[0].legend(loc="upper left")
    dbic = a["lr_stat"] - 4 * np.log(a["n_obs"])
    sgn = np.sign(dbic) * np.log10(1 + dbic.abs())
    axes[1].hist(sgn, bins=60, color=GROUP_COLORS[2], alpha=0.85)
    axes[1].axvline(0, color=C_AXIS, lw=0.9)
    axes[1].set_xlabel("sign(ΔBIC)·log10(1+|ΔBIC|)，ΔBIC = BIC_EKOP − BIC_DY")
    axes[1].set_title("BIC 改善分布（> 0 表示 DY 更优）")
    fig.tight_layout()
    return fig_b64(fig)


def plot_corr_implied(a: pd.DataFrame) -> str:
    smp = a.sample(min(len(a), 6000), random_state=0)
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4))
    axes[0].hist([a["corr_bs"], a["corr_ekop"], a["corr_dy"]], bins=50, range=(-0.2, 1.0),
                 color=[C_AXIS, C_IC, C_LS], label=["实际", "EKOP 隐含", "DY 隐含"], histtype="step", lw=1.4)
    axes[0].set_xlabel("窗口内 corr(B, S)")
    axes[0].set_ylabel("股票-日数")
    axes[0].set_title("实际与模型隐含 corr(B,S) 的分布")
    axes[0].legend(loc="upper left")
    for ax, col, lab, c in [(axes[1], "corr_ekop", "EKOP", C_IC), (axes[2], "corr_dy", "DY", C_LS)]:
        ax.scatter(smp["corr_bs"], smp[col], s=3, alpha=0.25, color=c, linewidths=0)
        ax.plot([-0.2, 1], [-0.2, 1], color=C_AXIS, lw=0.8, ls="--")
        ax.set_xlim(-0.2, 1)
        ax.set_ylim(-0.2, 1)
        ax.set_xlabel("实际 corr(B, S)")
        ax.set_ylabel(f"{lab} 隐含 corr(B, S)")
        ax.set_title(f"{lab}：隐含 vs 实际（抽样 {len(smp)} 个）")
    fig.tight_layout()
    return fig_b64(fig)


def plot_measure_ts(a: pd.DataFrame) -> str:
    med = a.groupby("date")[["pin", "adjpin", "psos"]].median()
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    for c, col, lab in [("pin", C_AXIS, "PIN（EKOP）"), ("adjpin", C_IC, "APIN"), ("psos", C_LS, "PSOS")]:
        ax.plot(med.index, med[c], color=col, label=lab)
    ax.set_title("截面中位数的时间序列")
    ax.legend(loc="best")
    date_axis(ax)
    return fig_b64(fig)


def pin_diagnostics() -> str:
    """“PIN 模型诊断”一节的正文（不含 <h2> 标题，标题与编号由 main() 统一生成）。
    默认不输出（SHOW_PIN_DIAGNOSTICS = False）；本节含 DY 模型的 PSOS 分布，重新打开时请留意。"""
    path = CACHE_DIR / "pin_params.parquet"
    if not path.exists():
        return '<p class="note">缺少 cache/pin_params.parquet，跳过 PIN 模型诊断。</p>'
    a = pd.read_parquet(path)
    if "adjpin" not in a.columns:
        return '<p class="note">cache/pin_params.parquet 中没有 DY 估计结果，跳过 PIN 模型诊断。</p>'
    n = len(a)
    d_ll = a["dy_loglik"] - a["loglik"]
    dbic = a["lr_stat"] - 4 * np.log(a["n_obs"])
    overview = pd.DataFrame({"值": {
        "股票-日数": n, "股票数": a["code"].nunique(),
        "EKOP 收敛率": a["converged"].mean(), "EKOP 触发全网格重估": a["full_grid_refit"].mean(),
        "EKOP 贴边界解占比": (a["ekop_bound"] != "").mean(),
        "DY 收敛率": a["dy_converged"].mean(), "DY 使用完整初值集合": a["dy_full"].mean(),
        "DY 其中由保护机制触发": a["dy_guard"].mean(),
        "DY 贴边界解占比": (a["dy_bound"] != "").mean(),
        "ℓ_DY ≥ ℓ_EKOP 的比例": (d_ll >= 0).mean(),
        "ΔBIC > 0（DY 更优）的比例": (dbic > 0).mean(),
    }})
    overview.index.name = "项目"
    ov_fmt = overview["值"].copy().astype(object)
    for k in ov_fmt.index:
        ov_fmt[k] = f"{int(ov_fmt[k]):,}" if k in ("股票-日数", "股票数") else f"{ov_fmt[k] * 100:.2f}%"
    ov_html = html_table(pd.DataFrame({"值": ov_fmt}).rename_axis("项目"), {"值": "txt"})

    qk = {"均值": "f4", **{f"P{int(q * 100)}": "f4" for q in QS}}
    qk_int = {k: "int" for k in qk}
    t_meas = _quant_table(a, MEASURES, "指标")
    t_prob = _quant_table(a, EK_PROB + DY_PROB)
    t_rate = _quant_table(a, EK_RATE + DY_RATE)

    bd_dy = _bound_counts(a["dy_bound"], n)
    bd_ek = _bound_counts(a["ekop_bound"], n)
    brow = {}
    for key, v in sorted({**{("DY", k): v for k, v in bd_dy.items()},
                          **{("EKOP", k): v for k, v in bd_ek.items()}}.items(), key=lambda x: -x[1]):
        model, flag = key
        base, side = flag.rsplit("_", 1)
        brow[f"{model} {BOUND_LABELS.get(base, base)} {'下界' if side == 'lo' else '上界'}"] = {"占比": v}
    t_bound = pd.DataFrame(brow).T if brow else pd.DataFrame({"占比": []})
    t_bound.index.name = "参数贴边界"

    lr_q = pd.DataFrame({
        "2(ℓ_DY − ℓ_EKOP)": {"均值": a["lr_stat"].mean(), **{f"P{int(q * 100)}": a["lr_stat"].quantile(q) for q in QS}},
        "ΔBIC = BIC_EKOP − BIC_DY": {"均值": dbic.mean(), **{f"P{int(q * 100)}": dbic.quantile(q) for q in QS}},
    }).T
    lr_q.index.name = "统计量"

    corr_q = _quant_table(a, [("corr_bs", "实际 corr(B,S)"), ("corr_ekop", "EKOP 隐含"), ("corr_dy", "DY 隐含")], "相关系数")
    corr_q["与实际的平均绝对差"] = [0.0, (a["corr_ekop"] - a["corr_bs"]).abs().mean(),
                            (a["corr_dy"] - a["corr_bs"]).abs().mean()]
    corr_q["与实际的相关"] = [1.0, a[["corr_ekop", "corr_bs"]].corr().iat[0, 1], a[["corr_dy", "corr_bs"]].corr().iat[0, 1]]

    return f"""
<p class="note">EKOP 与 Duarte–Young（DY）模型均在每只股票每个交易日、用过去 {PIN_WINDOW} 个交易日（至少 {PIN_MIN_OBS} 个有效日）的买/卖笔数估计；
下表统计全部 {n:,} 个股票-日（包括回测区间之前的估计日）。贴边界：概率参数 &lt; 1e-6 或 &gt; 1−1e-6，强度参数 &lt; 1e-4 × 窗口平均笔数；边界解保留数值，未剔除。</p>
<h3>估计概况</h3>
{ov_html}
<h3>参数分布</h3>
{html_table(t_meas, qk)}
{html_table(t_prob, qk)}
<p class="note">强度参数（笔/日）：</p>
{html_table(t_rate, qk_int)}
<div class="grid2">{fig_html(plot_measure_ts(a), "PIN APIN PSOS 截面中位数")}</div>
<h3>边界解</h3>
{html_table(t_bound, {"占比": "pct"})}
<p class="note">一个股票-日可能同时有多个参数贴边界。θ 贴上界且 Δ 很大时，"冲击"几乎每天发生，相当于把一部分成交量并入基准强度；Δ 贴下界时 θ 不可识别。</p>
<h3>DY 相对 EKOP 的似然比与 BIC 改善</h3>
{html_table(lr_q, {"均值": "f2", **{f"P{int(q * 100)}": "f2" for q in QS}})}
<p class="note">DY 嵌套 EKOP（μb = μs、θ = 0 或 Δ = 0），多 4 个参数；ΔBIC = 2(ℓ_DY − ℓ_EKOP) − 4 ln n。
零假设下参数落在边界且 θ 不可识别，似然比不服从标准 χ²(4)，图中的临界值仅作量级参照。</p>
<div class="grid2">{fig_html(plot_lr_bic(a), "似然比与 BIC 改善分布")}</div>
<h3>模型隐含 corr(B, S) 与实际值</h3>
{html_table(corr_q, {**qk, "与实际的平均绝对差": "f4", "与实际的相关": "f4"})}
<p class="note">隐含相关按各状态内 B、S 条件独立的泊松混合计算：Cov = Σ w_j λB_j λS_j − E[B]E[S]，Var(B) = Σ w_j (λB_j + λB_j²) − E[B]²。
实际值为同一窗口内日度 B 与 S 的样本相关系数。EKOP 中买卖单只能此消彼长，隐含相关通常为负；DY 的对称冲击使买卖单同时放大，可以产生正相关。</p>
<div class="grid2">{fig_html(plot_corr_implied(a), "隐含与实际 corr(B,S)")}</div>
"""


# ----------------------------------------------------------------------------
# GPIN 模型诊断（Duarte, Hu & Young 2020 的逐股票-日估计结果）
# ----------------------------------------------------------------------------
GP_PROB = [("alpha", "α（信息日概率）"), ("delta", "δ（利好概率）"), ("theta", "θ（无信息日买单占比）"),
           ("eta", "η（信息日成交量增幅）"), ("r", "r（Gamma 形状）"), ("one_minus_p", "1 − p")]
GP_MEAS = [("gpin", "gpin"), ("cpie", "当日 CPIE"), ("cpie_mean", "窗口内 CPIE 均值")]
GP_BOUND_LABELS = {"alpha": "α", "delta": "δ", "theta": "θ", "eta": "η", "m": "m", "r": "r"}


def plot_gpin_ts(g: pd.DataFrame) -> str:
    med = g.groupby("date")["gpin"].median()
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.plot(med.index, med, color=C_LS, label=f"GPIN（{GPIN_WINDOW} 日）")
    pp = CACHE_DIR / "pin_params.parquet"
    if pp.exists():
        pin = pd.read_parquet(pp, columns=["date", "pin"]).groupby("date")["pin"].median()
        ax.plot(pin.index, pin, color=C_AXIS, label=f"PIN（EKOP，{PIN_WINDOW} 日）")
    p60 = CACHE_DIR / "pin_w60_factor.parquet"
    if p60.exists():
        e60 = pd.read_parquet(p60).groupby("date")["value"].median()
        ax.plot(e60.index, e60, color=C_IC, lw=1.0, label="PIN（EKOP，60 日旧版）")
    ax.set_title("截面中位数的时间序列")
    ax.legend(loc="best")
    date_axis(ax)
    return fig_b64(fig)


def plot_gpin_lr(m: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    lr = m["lr"]
    ax.hist(np.sign(lr) * np.log10(1 + lr.abs()), bins=60, color=C_IC, alpha=0.85)
    ax.axvline(0, color=C_AXIS, lw=0.9)
    ax.set_xlabel("sign·log10(1 + |2(ℓ_GPIN − ℓ_EKOP60)|)")
    ax.set_ylabel("股票-日数")
    ax.set_title("GPIN 相对 60 日 EKOP 的似然比统计量")
    return fig_b64(fig)


def plot_gpin_corr(g: pd.DataFrame) -> str:
    smp = g.sample(min(len(g), 6000), random_state=0)
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4))
    axes[0].hist([g["corr_bs"], g["corr_gpin"]], bins=50, range=(-0.2, 1.0), color=[C_AXIS, C_LS],
                 label=["实际", "GPIN 隐含"], histtype="step", lw=1.4)
    axes[0].set_xlabel("窗口内 corr(B, S)")
    axes[0].set_ylabel("股票-日数")
    axes[0].set_title("实际与 GPIN 隐含 corr(B,S)")
    axes[0].legend(loc="upper left")
    axes[1].scatter(smp["corr_bs"], smp["corr_gpin"], s=3, alpha=0.25, color=C_LS, linewidths=0)
    axes[1].plot([-0.2, 1], [-0.2, 1], color=C_AXIS, lw=0.8, ls="--")
    axes[1].set_xlim(-0.2, 1)
    axes[1].set_ylim(-0.2, 1)
    axes[1].set_xlabel("实际 corr(B, S)")
    axes[1].set_ylabel("GPIN 隐含 corr(B, S)")
    axes[1].set_title(f"隐含 vs 实际（抽样 {len(smp)} 个）")
    ratio = np.log10(g["var_n_gpin"] / g["var_n"])
    axes[2].hist(ratio.clip(-1.5, 1.5), bins=60, color=GROUP_COLORS[2], alpha=0.85)
    axes[2].axvline(0, color=C_AXIS, lw=0.9)
    axes[2].set_xlabel("log10(隐含 Var(N) / 实际 Var(N))")
    axes[2].set_title("成交总量方差：隐含 / 实际")
    fig.tight_layout()
    return fig_b64(fig)


def plot_cpie(g: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3))
    axes[0].hist(g["cpie"], bins=50, range=(0, 1), color=C_LS, alpha=0.85)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("当日 CPIE")
    axes[0].set_ylabel("股票-日数（对数轴）")
    axes[0].set_title("当日 CPIE 的分布")
    axes[1].scatter(g["alpha"].sample(min(len(g), 6000), random_state=1),
                    g["cpie_mean"].sample(min(len(g), 6000), random_state=1), s=3, alpha=0.25, color=C_IC,
                    linewidths=0)
    axes[1].plot([0, 1], [0, 1], color=C_AXIS, lw=0.8, ls="--")
    axes[1].set_xlabel("α")
    axes[1].set_ylabel("窗口内 CPIE 均值")
    axes[1].set_title("窗口内 CPIE 均值 vs α")
    fig.tight_layout()
    return fig_b64(fig)


def gpin_diagnostics() -> str:
    """“GPIN 模型诊断”一节的正文（不含 <h2> 标题，标题与编号由 main() 统一生成）。"""
    path = CACHE_DIR / "gpin_params.parquet"
    if not path.exists():
        return '<p class="note">缺少 cache/gpin_params.parquet，跳过 GPIN 模型诊断。</p>'
    g = pd.read_parquet(path)
    g["one_minus_p"] = 1 - g["p"]
    n = len(g)
    cp = g["cpie"]
    overview = {
        "股票-日数": f"{n:,}", "股票数": f"{g['code'].nunique():,}",
        "收敛率（含 Newton 判据）": f"{g['converged'].mean():.2%}",
        "收敛率（仅 _converged 判据）": f"{g['conv_strict'].mean():.2%}",
        "贴边界解占比": f"{(g['bound'] != '').mean():.2%}",
        "使用完整初值集合": f"{g['multistart'].mean():.2%}",
        "平均初值个数": f"{g['n_starts'].mean():.1f}",
        "当日 CPIE ∈ [0.01, 0.99] 的比例": f"{cp.between(0.01, 0.99).mean():.2%}",
        "当日 CPIE < 0.01 / > 0.99 的比例": f"{(cp < 0.01).mean():.2%} / {(cp > 0.99).mean():.2%}",
    }
    ov_html = html_table(pd.DataFrame({"值": overview}).rename_axis("项目"), {"值": "txt"})

    qk = {"均值": "f4", **{f"P{int(q * 100)}": "f4" for q in QS}}
    t_meas = _quant_table(g, GP_MEAS, "指标")
    t_prob = _quant_table(g, GP_PROB)
    t_rate = _quant_table(g, [("m", "m = E[λ]（笔/日）"), ("mean_n", "窗口平均 N（笔/日）")])

    bd = _bound_counts(g["bound"], n)
    brow = {}
    for flag, v in sorted(bd.items(), key=lambda x: -x[1]):
        base, side = flag.rsplit("_", 1)
        brow[f"{GP_BOUND_LABELS.get(base, base)} {'下界' if side == 'lo' else '上界'}"] = {"占比": v}
    t_bound = pd.DataFrame(brow).T if brow else pd.DataFrame({"占比": []})
    t_bound.index.name = "参数贴边界"
    bound_html = (html_table(t_bound, {"占比": "pct"}) if brow else '<p class="note">没有参数贴边界的解。</p>')

    # 与 60 日 EKOP 的似然比（同一窗口、同一观测；两边都是含 −ln B! − ln S! 的完整对数似然）
    lr_html = '<p class="note">缺少 cache/pin_params_w60.parquet，跳过与 60 日 EKOP 的似然比比较。</p>'
    e_path = CACHE_DIR / "pin_params_w60.parquet"
    if e_path.exists():
        e = pd.read_parquet(e_path, columns=["date", "code", "loglik", "n_obs"])
        m = g[["date", "code", "loglik", "n_obs"]].merge(e, on=["date", "code"], suffixes=("_g", "_e"))
        same = m["n_obs_g"] == m["n_obs_e"]
        m = m[same].copy()
        m["lr"] = 2 * (m["loglik_g"] - m["loglik_e"])
        m["dbic"] = m["lr"] - 1 * np.log(m["n_obs_g"])
        lr_q = pd.DataFrame({
            "2(ℓ_GPIN − ℓ_EKOP60)": {"均值": m["lr"].mean(), **{f"P{int(q * 100)}": m["lr"].quantile(q) for q in QS}},
            "每日平均 (ℓ_GPIN − ℓ_EKOP60)/n": {"均值": (m["lr"] / 2 / m["n_obs_g"]).mean(),
                                         **{f"P{int(q * 100)}": (m["lr"] / 2 / m["n_obs_g"]).quantile(q) for q in QS}},
            "ΔBIC = BIC_EKOP − BIC_GPIN": {"均值": m["dbic"].mean(), **{f"P{int(q * 100)}": m["dbic"].quantile(q) for q in QS}},
        }).T
        lr_q.index.name = "统计量"
        lr_html = f"""<p class="note">按 (date, code) 与 cache/pin_params_w60.parquet 合并：共 {len(same):,} 个股票-日，其中两边 n_obs 一致的
{same.mean():.2%}（只用这些）。两边的 loglik 都是含 −ln B! − ln S! 的完整对数似然（verify_gpin_mle.py 第 5 项按存储参数重算核对）。
ℓ_GPIN ≥ ℓ_EKOP60 的比例 <b>{(m['lr'] >= 0).mean():.2%}</b>；ΔBIC &gt; 0 的比例 {(m['dbic'] > 0).mean():.2%}。</p>
{html_table(lr_q, {"均值": "f2", **{f"P{int(q * 100)}": "f2" for q in QS}})}
<p class="note">GPIN 在 r → ∞ 时退化为 EKOP（多 1 个参数），ΔBIC = 2(ℓ_GPIN − ℓ_EKOP) − ln n。嵌套点在参数空间边界上，似然比不服从标准 χ²(1)，只作拟合改善的量级参照。</p>
<div class="grid2">{fig_html(plot_gpin_lr(m), "GPIN 与 60 日 EKOP 的似然比")}</div>"""

    corr_q = _quant_table(g, [("corr_bs", "实际 corr(B,S)"), ("corr_gpin", "GPIN 隐含 corr(B,S)")], "相关系数")
    corr_q["与实际的平均绝对差"] = [0.0, (g["corr_gpin"] - g["corr_bs"]).abs().mean()]
    corr_q["与实际的相关"] = [1.0, g[["corr_gpin", "corr_bs"]].corr().iat[0, 1]]
    vr = g["var_n_gpin"] / g["var_n"]
    mr = g["mean_n_gpin"] / g["mean_n"]
    mom_q = pd.DataFrame({
        "隐含 Var(N) / 实际 Var(N)": {"均值": vr.mean(), **{f"P{int(q * 100)}": vr.quantile(q) for q in QS}},
        "隐含 E[N] / 实际 mean(N)": {"均值": mr.mean(), **{f"P{int(q * 100)}": mr.quantile(q) for q in QS}},
    }).T
    mom_q.index.name = "矩"

    return f"""
<p class="note">GPIN（Duarte, Hu &amp; Young 2020）在每只股票每个交易日、用过去 {GPIN_WINDOW} 个交易日（至少 {GPIN_MIN_OBS} 个有效日）的买/卖笔数估计，
窗口比 PIN / APIN（{PIN_WINDOW} 日）短。下表统计全部 {n:,} 个股票-日（包括回测区间之前的估计日）。
δ 为<b>利好</b>概率。贴边界：概率参数 &lt; 1e-6 或 &gt; 1−1e-6，η &lt; 1e-4 或接近上界 100，m、r 距边界 &lt; 1e-6（相对）。
收敛判据：L-BFGS-B 报告收敛或投影梯度 &lt; 1e-3（与 PIN 相同）；不满足时若 Hessian 正定且 Newton 预测的对数似然改进 &lt; 1e-4，也视为收敛
（θ 方向曲率达 10⁵~10⁶，浮点噪声使大笔数股票的投影梯度达不到 1e-3）。</p>
<h3>估计概况</h3>
{ov_html}
<h3>参数与指标分布</h3>
{html_table(t_meas, qk)}
{html_table(t_prob, qk)}
{html_table(t_rate, {k: "int" for k in qk})}
<p class="note">p = m/(m+r) 非常接近 1，因此表中给出 1 − p。r 越大，噪声交易强度越稳定；r → ∞ 时退化为 EKOP。</p>
<div class="grid2">{fig_html(plot_gpin_ts(g), "GPIN 与 PIN 截面中位数")}</div>
<h3>边界解</h3>
{bound_html}
<p class="note">贴边界的解多为“退化成两簇”的情形：α 贴上界时无信息状态不再使用；θ 贴 0 或 1 时，无信息状态专门用来容纳少数 B/N 极端的日子
（例如 B 或 S 为 0 的一字涨跌停日），其余日子由一个信息状态覆盖，此时 gpin ≈ η/(1+η) 明显偏高（贴边界解的 gpin 中位数
{g.loc[g["bound"] != "", "gpin"].median() if (g["bound"] != "").any() else float("nan"):.3f}）。</p>
<h3>GPIN 相对 60 日 EKOP 的似然比</h3>
{lr_html}
<h3>模型隐含矩与实际值</h3>
{html_table(corr_q, {**qk, "与实际的平均绝对差": "f4", "与实际的相关": "f4"})}
{html_table(mom_q, qk)}
<p class="note">隐含矩：E[λ] = m，Var(λ) = m²/r；各状态内给定 λ，B、S 为条件独立泊松，因此共同的 λ 使买卖单同涨同跌，隐含 corr(B,S) 为正。
实际值为同一窗口内日度 B、S 的样本相关系数与 N 的样本方差。</p>
<div class="grid2">{fig_html(plot_gpin_corr(g), "GPIN 隐含与实际矩")}</div>
<h3>CPIE 的退化程度</h3>
<p class="note">CPIE_t 为利好与利空两个状态的后验概率之和。本数据日成交笔数在万笔量级，给定状态时 B/N 的二项标准差中位数只有约 0.003，
而 60 日窗口内 B/N 的标准差中位数约 0.07，因此后验几乎非 0 即 1：当日 CPIE 落在 [0.01, 0.99] 之外的比例为 {1 - cp.between(0.01, 0.99).mean():.2%}，
模型实际上是在按 B/N 给交易日分类，窗口内 CPIE 均值几乎等于 α。</p>
<div class="grid2">{fig_html(plot_cpie(g), "CPIE 分布")}</div>
"""


# ----------------------------------------------------------------------------
# CPIE 示例：单只股票用一个自然年的全部交易日做一次 GPIN 估计（论文的 firm-year 口径），
# 另做一次带曝光项的 DY 估计，画 APIN（去趋势）的逐日知情交易后验
# ----------------------------------------------------------------------------
def _year_bs(pin: pd.DataFrame, code: str, year: int) -> tuple[pd.DataFrame, int]:
    """code 在 year 年的 (date, B, S)，按日期排序并剔除 N = B + S = 0 的日子；返回 (数据, 剔除前天数)。"""
    x = pin[(pin["code"] == code) & (pin["date"].dt.year == year)][["date", "B", "S"]].dropna()
    x = x.sort_values("date")
    return x[(x["B"] + x["S"]) > 0], len(x)


def estimate_apin_dt_year(code: str, year: int, pin: pd.DataFrame | None = None) -> dict:
    """APIN（去趋势）的全年一次估计：取 code 在 year 年全部交易日的 (B, S)（口径同 estimate_cpie_year），
    并上 cache/count_forecast.parquet 的正常总笔数 m，只保留 m 有限且 > 0 的日子；曝光 x_t = m_t / 这些日子 m 的均值。
    先估带曝光的 EKOP（全网格），再用完整初值集合（不带热启动）估带曝光的 DY，最后计算每天的知情交易后验
    （利好 + 利空状态的后验之和，对有无对称订单流冲击求和）。数据不足或结果非有限时抛出 ValueError。"""
    pin = load_pin_data() if pin is None else pin
    x, _ = _year_bs(pin, code, year)
    path = CACHE_DIR / "count_forecast.parquet"
    if not path.exists():
        raise ValueError("缺少 cache/count_forecast.parquet")
    cf = pd.read_parquet(path, columns=["date", "code", "m"])
    cf = cf[cf["code"] == code][["date", "m"]]
    cf["date"] = pd.to_datetime(cf["date"]).astype(x["date"].dtype)
    x = x.merge(cf, on="date", how="left")
    x = x[np.isfinite(x["m"]) & (x["m"] > 0)]
    if len(x) < PIN_DT_MIN_OBS:
        raise ValueError(f"{code} 在 {year} 年只有 {len(x)} 个同时有 B、S 和 m 的交易日（少于 {PIN_DT_MIN_OBS}）")
    B, S, m = x["B"].to_numpy(float), x["S"].to_numpy(float), x["m"].to_numpy(float)
    ex = m / m.mean()
    ek_par, _, ek_ok, _ = estimate_pin_window(B, S, full_grid=True, x=ex)
    sc = dy_scale(B, S)
    pool, _ = dy_start_pool(B, S, sc, ek_par, None, x=ex)
    par, _, ok, q = estimate_dy_window(B, S, pool, sc, x=ex)
    post = dy_cpie(par, B, S, ex)
    if not np.all(np.isfinite(par)) or not np.all(np.isfinite(post)):
        raise ValueError("DY 估计结果含非有限值")
    adj, psos = dy_measures(par)
    return {
        "dates": pd.DatetimeIndex(x["date"]), "post": post, "params": par, "adjpin": adj, "psos": psos,
        "ok": bool(ok), "bound": dy_bound_flags(q), "loglik": dy_loglik(par, B, S, ex),
        "ekop_params": ek_par, "ekop_ok": bool(ek_ok), "ekop_loglik": ekop_loglik(ek_par, B, S, ex),
        "n_starts": len(pool), "n": len(x),
    }


def estimate_cpie_year(code: str, year: int, pin: pd.DataFrame | None = None) -> dict:
    """取 code 在 year 年全部交易日的 (B, S)，用完整初值集合（不带热启动）做一次 GPIN 极大似然估计，
    再用估计出的参数计算每天的 CPIE（利好 + 利空两个状态的后验概率之和）。
    数据不足时抛出 ValueError，由调用方转成说明文字。pin 为 load_pin_data() 的结果（不传则现场读取）。"""
    pin = load_pin_data() if pin is None else pin
    # N = B + S = 0 的日子 B/N 无定义（聚类初值要用 B/N），剔除；本数据中通常没有
    x, n_raw = _year_bs(pin, code, year)
    if len(x) < GPIN_MIN_OBS:
        raise ValueError(f"{code} 在 {year} 年只有 {len(x)} 个有效交易日（少于 {GPIN_MIN_OBS}），不做估计")
    B, S = x["B"].to_numpy(float), x["S"].to_numpy(float)
    sc = gpin_scale(B, S)
    starts = gp_start_pool(B, S, sc)                 # 完整初值集合：网格 + 聚类，不带热启动
    par, _, ok, q, strict = estimate_gpin_window(B, S, starts, sc)
    cp = gp_cpie(par, B, S)
    if not np.all(np.isfinite(par)) or not np.all(np.isfinite(cp)):
        raise ValueError("估计结果含非有限值")
    N = B + S
    th = par[2]
    return {
        "dates": pd.DatetimeIndex(x["date"]), "B": B, "S": S, "cpie": cp, "params": par,
        "gpin": gpin_of(par), "ok": bool(ok), "strict": bool(strict), "bound": gp_bound_flags(q),
        "loglik": gp_loglik(par, B, S), "n_starts": len(starts), "n": len(x), "n_dropped": n_raw - len(x),
        "mean_n": float(N.mean()),
        # 给定无信息状态时 B/N 的二项标准差 √(θ(1−θ)/N_t) 的中位数，与全年 B/N 的实际标准差对比
        "binom_sd": float(np.median(np.sqrt(th * (1 - th) / N))),
        "actual_sd": float(np.std(B / N, ddof=1)),
    }


def make_cpie_year_fig(res: dict, code: str, year: int, apin: dict | None = None):
    """逐日后验：细线 + 小圆点（后验基本非 0 即 1，像方波，照实画、不做平滑）。
    上图为 GPIN 的 CPIE；apin 不为 None 时下方再画 APIN（去趋势）的逐日知情交易后验，两幅共用横轴。"""
    if apin is None:
        fig, ax = plt.subplots(figsize=(10.0, 3.2))
        axes = [ax]
    else:
        fig, axes = plt.subplots(2, 1, figsize=(10.0, 6.0), sharex=True)
    panels = [(axes[0], res["dates"], res["cpie"], C_LS, "CPIE（知情交易后验概率）",
               f"{code}：{year} 年逐日 CPIE（GPIN 用全年 {res['n']} 个交易日一次估计，样本内）")]
    if apin is not None:
        panels.append((axes[1], apin["dates"], apin["post"], C_IC, "知情交易后验概率",
                       f"{code}：{year} 年逐日知情交易后验（APIN（去趋势），带曝光项的 DY 用全年 {apin['n']} 个交易日"
                       "一次估计，样本内）"))
    for ax, d, v, c, ylab, title in panels:
        ax.plot(d, v, color=c, lw=0.6, marker="o", ms=2.6, mew=0)
        ax.axhline(0.5, color=C_AXIS, lw=0.7, ls="--")
        ax.set_ylim(-0.04, 1.04)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_ylabel(ylab)
        ax.set_title(title)
    date_axis(axes[-1])
    axes[-1].xaxis.set_minor_locator(mdates.MonthLocator())   # 只有一年数据，补上逐月的次刻度
    if apin is not None:
        axes[0].tick_params(labelbottom=True)                 # 上图也显示日期刻度标签
        fig.tight_layout()
    return fig


def plot_cpie_year(res: dict, code: str, year: int, apin: dict | None = None) -> str:
    return fig_b64(make_cpie_year_fig(res, code, year, apin))


def apin_dt_note(ap: dict) -> str:
    """CPIE 示例图下方关于 APIN（去趋势）逐日后验的一段说明（数字均由 ap 算出）。"""
    p = ap["post"]
    n_hi = int((p > 0.5).sum())
    out = 1 - ((p >= 0.01) & (p <= 0.99)).mean()
    return f"""<p class="note">上图下半幅为 APIN（去趋势）的逐日知情交易后验：对同一只股票、同一年，用全年 {ap['n']} 个交易日的 (B, S)
做<b>一次</b>带曝光项的 DY 估计（曝光 x_t = m_t / 全年 m 的均值，m 为第一阶段样本外预测的正常总笔数；先估带曝光的 EKOP 作嵌套初值，
完整初值集合 {ap['n_starts']} 组、不带热启动），每天的后验为利好与利空状态的后验概率之和（对有无对称订单流冲击求和）。
估计得 α = {ap['params'][0]:.4f}、AdjPIN = {ap['adjpin']:.4f}，{'已收敛' if ap['ok'] else '未收敛'}；后验 &gt; 0.5 的有 {n_hi} 天
（{n_hi / ap['n']:.2%}），落在 [0.01, 0.99] 之外的比例为 {out:.2%}，全年均值 {p.mean():.4f}。
同样是样本内结果，与因子 adjpin_dt（每天用过去 {PIN_DT_WINDOW} 个交易日滚动估计）不是同一口径。</p>"""


def cpie_example(code: str = CPIE_CODE, year: int = CPIE_YEAR) -> str:
    """“CPIE 示例”一节的正文（不含 <h2> 标题）。数据缺失或估计失败时只输出一句说明，不中断报告。
    APIN（去趋势）后验部分单独失败时，退回只画 GPIN 的单幅图，并用一句话说明原因。"""
    try:
        pin = load_pin_data()
        res = estimate_cpie_year(code, year, pin)
    except Exception as e:  # noqa: BLE001  —— 本节失败不应让整个报告失败
        log(f"  CPIE 示例失败：{e!r}")
        return f'<p class="note">CPIE 示例未生成：{esc(code)} 在 {year} 年的数据缺失或 GPIN 估计失败（{esc(e)}）。</p>'
    try:
        apin = estimate_apin_dt_year(code, year, pin)
        img = plot_cpie_year(res, code, year, apin)
        apin_note = apin_dt_note(apin)
    except Exception as e:  # noqa: BLE001  —— APIN 部分失败不影响 GPIN 例子
        log(f"  CPIE 示例中 APIN（去趋势）后验失败：{e!r}")
        try:
            img = plot_cpie_year(res, code, year)
        except Exception as e2:  # noqa: BLE001
            log(f"  CPIE 示例失败：{e2!r}")
            return f'<p class="note">CPIE 示例未生成：绘图失败（{esc(e2)}）。</p>'
        apin_note = f'<p class="note">APIN（去趋势）的逐日后验未生成：{esc(e)}。</p>'
    a, d, th, eta, m, r = res["params"]
    cp = res["cpie"]
    n = res["n"]
    params = pd.DataFrame({"估计值": {
        "α（信息日概率）": a, "δ（利好概率）": d, "θ（无信息日买单占比）": th,
        "η（信息日成交量增幅）": eta, "r（Gamma 形状）": r, "m = E[λ]（笔/日）": m,
    }})
    params.index.name = "参数"
    params_fmt = params["估计值"].map(lambda v: f"{v:,.1f}" if v >= 100 else f"{v:.4f}")
    if res["ok"]:
        conv = "是" + ("（L-BFGS-B / 投影梯度判据）" if res["strict"] else "（Newton 预测改进判据）")
    else:
        conv = "否"
    hi, mid = (cp > 0.5).mean(), ((cp >= 0.01) & (cp <= 0.99)).mean()
    stats = {
        "样本天数": f"{n}（{res['dates'].min():%Y-%m-%d} ~ {res['dates'].max():%Y-%m-%d}）"
                    + (f"，另剔除 N = 0 的 {res['n_dropped']} 天" if res["n_dropped"] else ""),
        "gpin = αη/(1+αη)": f"{res['gpin']:.4f}",
        "是否收敛": conv,
        "贴边界参数": res["bound"] or "无",
        "对数似然（含 −ln B! − ln S!）": f"{res['loglik']:,.2f}",
        "初值个数": f"{res['n_starts']}",
        "CPIE > 0.5 的天数占比": f"{hi:.2%}（{int((cp > 0.5).sum())} 天）",
        "CPIE ∉ [0.01, 0.99] 的比例": f"{1 - mid:.2%}",
        "CPIE 全年均值": f"{cp.mean():.4f}",
    }
    ratio = res["actual_sd"] / res["binom_sd"] if res["binom_sd"] > 0 else float("nan")
    return f"""
<p class="note">对股票 {esc(code)}，用 {year} 年全年全部 {n} 个交易日的日度买/卖方发起成交笔数 (B, S) 做<b>一次</b> GPIN 极大似然估计
（论文的 firm-year 做法；完整初值集合 {res['n_starts']} 组、不带热启动，批量投影 BFGS 后 L-BFGS-B 精修），再用这组参数计算每天的
CPIE_t = P(利好 | B_t, S_t) + P(利空 | B_t, S_t)，即当天为信息日的后验概率。</p>
{fig_html(img, f"{code} {year} 年逐日 CPIE")}
{apin_note}
<div class="row">
{html_table(pd.DataFrame({"估计值": params_fmt}).rename_axis("参数"), {"估计值": "txt"})}
{html_table(pd.DataFrame({"值": stats}).rename_axis("项目"), {"值": "txt"})}
</div>
<p class="note">说明：(1) 这是用全年数据一次估计、再在同一样本上计算后验的<b>样本内</b>结果（第 t 天的 CPIE 用到了 t 之后的数据），
与因子 gpin（每天用截至当日的过去 {GPIN_WINDOW} 个交易日滚动估计，只用当日及以前的数据）不是同一口径，数值不可直接比较。
GPIN 中 <b>δ 为利好概率</b>。
(2) CPIE 几乎非 0 即 1（图形像方波）：该股全年日均成交 {res['mean_n']:,.0f} 笔，给定状态时 B/N 的二项标准差
√(θ(1−θ)/N) 中位数只有约 {res['binom_sd']:.4f}，而全年 B/N 的实际标准差为 {res['actual_sd']:.4f}（约 {ratio:.0f} 倍）。
B/N 只要偏离无信息状态的 θ 几个二项标准差，似然比就压倒先验，后验被推到 0 或 1——模型实际上是在按 B/N 给交易日分类
（偏高归为利好、偏低归为利空、居中归为无信息），因此 CPIE 的全年均值（{cp.mean():.3f}）与 α（{a:.3f}）接近。</p>
"""


def main() -> None:
    setup_matplotlib()
    data = {}
    for name in FACTORS:
        p = ANALYSIS_DIR / f"{name}.parquet"
        if not p.exists():
            raise SystemExit(f"缺少 {p}，请先运行第 3 步")
        data[name] = pd.read_parquet(p)
    any_df = data[FACTORS[0]]
    start, end = any_df.index.min(), any_df.index.max()
    log(f"读取 {len(data)} 个因子的回测结果：{start:%Y-%m-%d} ~ {end:%Y-%m-%d}")

    corr_sp = pd.read_csv(OUTPUT_DIR / "factor_correlation.csv", index_col=0, encoding="utf-8-sig")
    corr_pe_path = OUTPUT_DIR / "factor_correlation_pearson.csv"
    corr_pe = pd.read_csv(corr_pe_path, index_col=0, encoding="utf-8-sig") if corr_pe_path.exists() else None

    # 相关矩阵仅按展示顺序重排行列（不重算）
    corr_sp = corr_sp.reindex(index=REPORT_ORDER, columns=REPORT_ORDER)
    if corr_pe is not None:
        corr_pe = corr_pe.reindex(index=REPORT_ORDER, columns=REPORT_ORDER)

    summary_rows, to_rows, panels = [], [], []
    for name in REPORT_ORDER:
        df = data[name]
        ics = pd.DataFrame({"IC": ic_stats(df["ic"]), "RankIC": ic_stats(df["rank_ic"])}).T
        ics.index.name = "指标"
        ps = pd.DataFrame({PORT_LABELS[p]: port_stats(df[p]) for p in PORTS}).T
        to_mean = pd.Series({PORT_LABELS[p]: df[f"to_{p}"].mean() for p in PORTS})
        ps["日均换手率"] = to_mean
        ps["年化换手率"] = to_mean * TRADING_DAYS
        ps.index.name = "组合"
        ps_key = ps.copy()
        ps_key.index = PORTS
        g_ret = ps_key.loc[GROUPS, "年化收益"].to_numpy()
        mono = pd.Series(g_ret).corr(pd.Series(range(1, 6)), method="spearman")
        ls_net = port_stats(ls_net_of_cost(df))["年化收益"]
        to_rows.append({"因子": FACTOR_LABELS[name],
                        **{f"{PORT_LABELS[p]} 日均": df[f"to_{p}"].mean() for p in PORTS},
                        **{f"{PORT_LABELS[p]} 年化": df[f"to_{p}"].mean() * TRADING_DAYS for p in PORTS}})
        summary_rows.append({
            "因子": FACTOR_LABELS[name],
            "IC均值": ics.loc["IC", "均值"], "IC t值": ics.loc["IC", "t值"],
            "RankIC均值": ics.loc["RankIC", "均值"], "RankIC年化ICIR": ics.loc["RankIC", "ICIR(年化)"],
            "RankIC t值": ics.loc["RankIC", "t值"], "RankIC>0比例": ics.loc["RankIC", "IC>0比例"],
            "多空年化收益": ps_key.loc["ls", "年化收益"], "多空Sharpe": ps_key.loc["ls", "Sharpe"],
            "多空最大回撤": ps_key.loc["ls", "最大回撤"], "分组单调性": mono,
            "G1日均换手": df["to_g1"].mean(), "G5日均换手": df["to_g5"].mean(),
            "多空日均换手": df["to_ls"].mean(),
            "多空年化收益(扣10bp单边成本,示意)": ls_net,
            "平均截面数": df["n"].mean(),
        })
        figs = [plot_cum_ic(df, name), plot_daily_ic(df, name), plot_cum_ret(df, name),
                plot_group_bar(ps_key, name)]
        alts = ["累计IC与RankIC", "日度IC", "分组累计净值", "各组年化收益"]
        panel = [f'<section class="panel" id="f-{name}">',
                 (f'<h3 class="key">{esc(FACTOR_LABELS[name])} <code>{esc(name)}</code>'
                  '<span class="tag">知情交易因子</span></h3>' if name in KEY_SET else
                  f"<h3>{esc(FACTOR_LABELS[name])} <code>{esc(name)}</code></h3>"),
                 '<p class="note">IC 统计（因子_t 对 open(t+1)→open(t+2) 收益，'
                 f'有效交易日 {int(ics.loc["IC", "天数"])} 天，平均截面 {df["n"].mean():.0f} 只）</p>',
                 html_table(ics.drop(columns="天数"),
                            {"均值": "f4", "标准差": "f4", "ICIR(日)": "f4", "ICIR(年化)": "f2",
                             "IC>0比例": "pct", "t值": "f2"}, sign_cols=("均值", "t值")),
                 '<p class="note">分组组合表现（每日开盘调仓、组内等权、无交易成本，无风险利率取 0；'
                 '换手率为单边权重换手，多空 = (G5 + G1) / 2，年化 = 日均 × 252）</p>',
                 html_table(ps, {"年化收益": "pct", "年化波动": "pct", "Sharpe": "f2", "最大回撤": "pct",
                                 "日均换手率": "pct", "年化换手率": "f2"},
                            sign_cols=("年化收益", "Sharpe")),
                 f'<p class="note">多空年化收益扣除单边 10bp 交易成本后（示意）：{fmt(ls_net, "pct")}</p>',
                 '<div class="grid2">' + "".join(fig_html(b, a) for b, a in zip(figs, alts)) + "</div>",
                 "</section>"]
        panels.append("\n".join(panel))
        log(f"  {name} 图表完成")

    summary = pd.DataFrame(summary_rows).set_index("因子")
    to_table = pd.DataFrame(to_rows).set_index("因子")
    # CSV：主汇总 + 各组日均 / 年化换手率（列名加“换手_”前缀）
    summary.join(to_table.add_prefix("换手_")).to_csv(OUTPUT_DIR / "factor_summary.csv", encoding="utf-8-sig")
    sum_kinds = {"IC均值": "f4", "IC t值": "f2", "RankIC均值": "f4", "RankIC年化ICIR": "f2",
                 "RankIC t值": "f2", "RankIC>0比例": "pct", "多空年化收益": "pct", "多空Sharpe": "f2",
                 "多空最大回撤": "pct", "分组单调性": "f2", "G1日均换手": "pct", "G5日均换手": "pct",
                 "多空日均换手": "pct", "多空年化收益(扣10bp单边成本,示意)": "pct", "平均截面数": "f2"}
    to_kinds = {c: ("pct" if c.endswith("日均") else "f2") for c in to_table.columns}

    # 相关矩阵 csv 的行列为内部键名（如 adjpin）；报告中的热力图与表格改用显示名（如 APIN），
    # 避免内部键名出现在面向读者的文字里。加粗判断相应改用 KEY_LABELS。
    corr_sp = corr_sp.rename(index=FACTOR_LABELS, columns=FACTOR_LABELS)
    corr_sp.index.name = "因子"
    corr_kinds = {c: "f2" for c in corr_sp.columns}
    corr_block = [fig_html(plot_corr(corr_sp, "因子截面 Spearman 相关系数（逐日计算后平均）", bold=KEY_LABELS),
                           "相关系数热力图", "mid"),
                  "<details><summary>Spearman 相关系数表</summary>"
                  + html_table(corr_sp, corr_kinds, key_rows=KEY_LABELS, key_cols=KEY_LABELS) + "</details>"]
    if corr_pe is not None:
        corr_pe = corr_pe.rename(index=FACTOR_LABELS, columns=FACTOR_LABELS)
        corr_pe.index.name = "因子"
        corr_block.append("<details><summary>Pearson 相关系数表（规模取对数）</summary>"
                          + html_table(corr_pe, corr_kinds, key_rows=KEY_LABELS, key_cols=KEY_LABELS) + "</details>")

    # ---- 各节：按输出顺序列出 (键, 标题, 是否输出)，编号按实际输出的节依次生成 ----
    sections = [
        ("summary", "跨因子汇总", True),
        ("cpie", f"CPIE 示例：{CPIE_CODE}（{CPIE_YEAR} 年）", SHOW_CPIE_EXAMPLE),
        ("corr", "因子相关系数矩阵", True),
        ("detail", "单因子详细结果", True),
        ("pin_diag", "PIN 模型诊断", SHOW_PIN_DIAGNOSTICS),
        ("gpin_diag", "GPIN 模型诊断", SHOW_GPIN_DIAGNOSTICS),
    ]
    sections = [(k, t) for k, t, on in sections if on]
    sec_no = {k: CN_NUM[i] for i, (k, _) in enumerate(sections)}

    def h2(key: str) -> str:
        """某节的 <h2> 标题（含自动编号）；该节关闭时返回空串。"""
        if key not in sec_no:
            return ""
        return f"<h2>{sec_no[key]}、{esc(dict(sections)[key])}</h2>"

    def see(key: str) -> str:
        """方法说明里“见第 X 节”的交叉引用；该节关闭时返回空串。"""
        return f"估计诊断见第{sec_no[key]}节。" if key in sec_no else ""

    cpie_html = ""
    if SHOW_CPIE_EXAMPLE:
        cpie_html = h2("cpie") + cpie_example(CPIE_CODE, CPIE_YEAR)
        log("  CPIE 示例完成")
    diag_html = ""
    if SHOW_PIN_DIAGNOSTICS:
        diag_html = h2("pin_diag") + pin_diagnostics()
        log("  PIN 模型诊断完成")
    gdiag_html = ""
    if SHOW_GPIN_DIAGNOSTICS:
        gdiag_html = h2("gpin_diag") + gpin_diagnostics()
        log("  GPIN 模型诊断完成")
    KEY_BTN_ATTR = ' class="key"'
    # JS 默认激活 .tabs 中第一个按钮（无 hash 时），即 REPORT_ORDER[0] = pin
    tabs = "".join(f'<button data-f="{n}"{KEY_BTN_ATTR if n in KEY_SET else ""}>{esc(FACTOR_LABELS[n])}</button>'
                   for n in REPORT_ORDER)
    body = f"""
<main>
<h1>题目六 知情交易分析：因子检验报告</h1>
<div class="meta">样本：沪深 300 成分股（逐日成分，取自 PIN 数据）｜回测区间（因子日期）{start:%Y-%m-%d} ~ {end:%Y-%m-%d}，
共 {len(any_df)} 个交易日｜t+1 开盘买入、t+2 开盘卖出，日度调仓、等权、五分组</div>
<div class="callout"><b>方法要点</b><ul>
<li>时序：t 日收盘可得的因子值，在 t+1 日开盘买入、持有至 t+2 日开盘卖出（因子_t 与 open(t+1)→open(t+2) 收益配对），无未来信息；IC、RankIC、分组与多空收益均用此口径，不再使用收盘价收益。</li>
<li>收益：后复权开盘价计算（经核对 open / adj_factor 与 09:30 bar 开盘价一致，除权除息日前后连续），ret = open(t+2) / open(t+1) − 1。</li>
<li>可交易性：t+1 日停牌或开盘价无效的股票无法买入，当日从截面中剔除；已持有股票若 t+2 日停牌，收益记到其后第一个有效开盘价（仍计入 t 日组合收益）。</li>
<li>换手率：单边权重换手 = 0.5 × Σ|目标等权权重 − 上一期权重经持有期收益漂移并归一化后的权重|，调出的股票全额计入；回测首日不计；多空换手取 G5 与 G1 两腿的平均。扣费示意按单边 10bp、每腿交易额 = 2 × 单边换手计算，仅供参考。</li>
<li>回测区间：起点固定为 {BACKTEST_START}，即交易日历上不早于该日期的第一个交易日（2025 年第一个交易日）；终点为存在 t+2 日开盘价的最后一个因子日期；所有因子使用同一区间。起点当天各因子在股票池中的覆盖率应 ≥ {BACKTEST_MIN_COVERAGE:.0%}，仅作一致性检查（低于时第 2、3 步打印警告），不用于决定起点。</li>
<li>PIN：EKOP 模型，每只股票每天用过去 {PIN_WINDOW} 个交易日（至少 {PIN_MIN_OBS} 个有效日）的买/卖笔数做极大似然估计（εb≠εs；每天 25 个 Yan–Zhang 网格冷启动 + 前日热启动，批量投影 BFGS 后 L-BFGS-B 精修；PIN 日变动 &gt;0.02 或未收敛时全网格重估）。</li>
<li>APIN：Duarte &amp; Young (2009) 模型（9 参数，θ = θ′）。该模型在 PIN 的基础上加入买卖单同时放大的“对称订单流冲击”状态，
APIN 只把方向性的知情成交计入分子、不把对称冲击带来的成交算作知情交易；同一窗口紧接 EKOP 估计。
APIN = α[(1−δ)μb + δμs] / D，D = α[(1−δ)μb + δμs] + θ(Δb+Δs) + εb + εs。
初值为 Ersan &amp; Ghachem (2025) 聚类初值 + EKOP 嵌套初值 + 矩初值 + 前日最优解：首个窗口、此后每 20 个估计日以及保护机制触发时（未收敛、APIN 日变动 &gt;0.02、或 DY 似然低于 EKOP）用全部初值，其余日子用热启动 + 嵌套初值 + 初始似然最好的 8 组；同样是批量投影 BFGS 后 L-BFGS-B 精修。{see("pin_diag")}</li>
<li>GPIN：Duarte, Hu &amp; Young (2020) 的 Generalized PIN 模型。噪声交易强度 λ_t 服从 Gamma 分布（均值 m、形状 r），无信息日 B ~ Pois(θλ)、S ~ Pois((1−θ)λ)；
以概率 αδ 利好（买单强度加 ηλ）、α(1−δ) 利空（卖单强度加 ηλ），<b>δ 为利好概率</b>（与 PIN/DY 中 δ 为坏消息概率相反）。
因子 gpin = αη / (1 + αη)，即知情成交期望占总成交期望的比例。窗口为过去 {GPIN_WINDOW} 个交易日（至少 {GPIN_MIN_OBS} 个有效日）；
每天用完整初值集合（矩/网格初值 + B/N 分位数聚类初值 + 前日最优解），批量投影 BFGS 后 L-BFGS-B 精修。{see("gpin_diag")}</li>
<li>DPIN：每天用过去 {DPIN_REG_WINDOW} 个交易日的 15 分钟 bar 滚动回归取 t 日未预期收益；因子为日度值的 {DPIN_SMOOTH} 日均值。</li>
<li>VPIN：Easley, López de Prado &amp; O'Hara (2012)。用 1 分钟 bar，按批量成交量分类（BVC）把每根 bar 的成交量按 Φ(ΔP/σ) 拆成买量和卖量
（ΔP 为相邻 bar 后复权收盘价之差，每天第一根含隔夜变动；σ 为过去 {VPIN_WINDOW} 个交易日全部 ΔP 的标准差）；
桶大小 = 过去 {VPIN_WINDOW} 个交易日（不含当日，至少 {VPIN_MIN_OBS} 个有效日）日均成交量的 1/{VPIN_BUCKETS_PER_DAY}，桶跨日连续；
VPIN = 最近 n = {VPIN_N_BUCKETS} 个桶的 |V<sup>S</sup> − V<sup>B</sup>| / V 的均值；日度值取截至 t 日收盘最后一个已完成桶的 VPIN（日末值），因子为日度值的 {VPIN_SMOOTH} 日均值。</li>
<li>size 为 252 日平均总市值；Pearson IC 中取对数。分组单调性 = G1~G5 年化收益与组号的 Spearman 相关。</li>
</ul></div>

{h2("summary")}
<p class="note"><span class="keymark">加粗</span>为本次作业关注的知情交易因子（PIN / APIN / GPIN / DPIN / VPIN，APIN 含去趋势版），排在最前；其余为对照因子。</p>
{html_table(summary, sum_kinds, sign_cols=("IC均值", "RankIC均值", "多空年化收益", "多空Sharpe"), key_rows=KEY_LABELS)}
<p class="note">ICIR(年化) = 日度 IC 均值 / 标准差 × √252；t 值 = 均值 / (标准差/√N)。多空 = G5 − G1（因子值最高组减最低组），
负值表示因子方向为“低值组跑赢”。G1/G5/多空日均换手为单边权重换手的日均值；
“扣10bp单边成本”一列仅为示意（多空日净收益 = G5−G1 − 0.001 × 2 × (G5换手 + G1换手)，首日建仓成本忽略）。</p>
<h3>各组平均换手率</h3>
{html_table(to_table, to_kinds, key_rows=KEY_LABELS)}
<p class="note">日均 = 单边权重换手率的日度均值；年化 = 日均 × 252（倍数，例如 25 表示一年内组合约被完整换仓 25 次）。</p>

{cpie_html}

{h2("corr")}
<p class="note">每个交易日在股票池内计算截面相关，再对回测区间内所有交易日取平均。</p>
{"".join(corr_block)}

{h2("detail")}
<div class="tabs">{tabs}</div>
{"".join(panels)}
{diag_html}
{gdiag_html}
</main>
"""
    page = (f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>因子检验报告</title><style>{CSS}</style></head><body>{body}"
            f"<script>{JS}</script></body></html>")
    out = OUTPUT_DIR / "factor_report.html"
    out.write_text(page, encoding="utf-8")
    log(f"报告已写入 {out}（{out.stat().st_size / 1024 / 1024:.1f} MB）")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(summary.round(4))


if __name__ == "__main__":
    main()
