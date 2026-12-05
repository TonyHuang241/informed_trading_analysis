# -*- coding: utf-8 -*-
"""
第 4 步：汇总统计与 HTML 报告。

运行（项目根目录）：
    .venv\\Scripts\\python.exe src\\step4_report.py

输入：output/factor_analysis/<factor>.parquet（第 3 步）、output/factor_correlation*.csv（第 2 步）
输出：output/factor_report.html —— 自包含（样式内联、图片 base64 PNG 内嵌、无外部 CDN），
      顶部为跨因子汇总表与相关系数矩阵，下方用按钮切换各因子的详细结果。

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
    ANALYSIS_DIR, BACKTEST_MIN_COVERAGE, DPIN_REG_WINDOW, DPIN_SMOOTH, FACTOR_LABELS, FACTORS,
    OUTPUT_DIR, PIN_WINDOW, TRADING_DAYS, log,
)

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

# 仅用于报告展示的因子顺序：知情交易因子（PIN / DPIN）在前，其余因子保持 FACTORS 中的相对顺序。
# 注意不改 common.FACTORS（第 1~3 步依赖其顺序）；本脚本内凡按因子遍历/排序之处均使用 REPORT_ORDER。
KEY_FACTORS = ["pin", "dpin_base", "dpin_disp", "dpin_size"]
REPORT_ORDER = KEY_FACTORS + [f for f in FACTORS if f not in KEY_FACTORS]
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
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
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

    corr_sp.index.name = "因子"
    corr_kinds = {c: "f2" for c in corr_sp.columns}
    corr_block = [fig_html(plot_corr(corr_sp, "因子截面 Spearman 相关系数（逐日计算后平均）", bold=KEY_SET),
                           "相关系数热力图", "mid"),
                  "<details><summary>Spearman 相关系数表</summary>"
                  + html_table(corr_sp, corr_kinds, key_rows=KEY_SET, key_cols=KEY_SET) + "</details>"]
    if corr_pe is not None:
        corr_pe.index.name = "因子"
        corr_block.append("<details><summary>Pearson 相关系数表（规模取对数）</summary>"
                          + html_table(corr_pe, corr_kinds, key_rows=KEY_SET, key_cols=KEY_SET) + "</details>")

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
<li>回测区间：起点为所有因子在股票池中的覆盖率均 ≥ {BACKTEST_MIN_COVERAGE:.0%} 的第一个交易日；终点为存在 t+2 日开盘价的最后一个因子日期；所有因子使用同一区间。</li>
<li>PIN：EKOP 模型，每只股票每天用过去 {PIN_WINDOW} 个交易日的买/卖笔数做极大似然估计（εb≠εs；每天 25 个 Yan–Zhang 网格冷启动 + 前日热启动，批量投影 BFGS 后 L-BFGS-B 精修；PIN 日变动 &gt;0.02 或未收敛时全网格重估）。</li>
<li>DPIN：每天用过去 {DPIN_REG_WINDOW} 个交易日的 15 分钟 bar 滚动回归取 t 日未预期收益；因子为日度值的 {DPIN_SMOOTH} 日均值。</li>
<li>size 为 252 日平均总市值；Pearson IC 中取对数。分组单调性 = G1~G5 年化收益与组号的 Spearman 相关。</li>
</ul></div>

<h2>一、跨因子汇总</h2>
<p class="note"><span class="keymark">加粗</span>为本次作业关注的知情交易因子（PIN / DPIN），排在最前；其余为对照因子。</p>
{html_table(summary, sum_kinds, sign_cols=("IC均值", "RankIC均值", "多空年化收益", "多空Sharpe"), key_rows=KEY_LABELS)}
<p class="note">ICIR(年化) = 日度 IC 均值 / 标准差 × √252；t 值 = 均值 / (标准差/√N)。多空 = G5 − G1（因子值最高组减最低组），
负值表示因子方向为“低值组跑赢”。G1/G5/多空日均换手为单边权重换手的日均值；
“扣10bp单边成本”一列仅为示意（多空日净收益 = G5−G1 − 0.001 × 2 × (G5换手 + G1换手)，首日建仓成本忽略）。</p>
<h3>各组平均换手率</h3>
{html_table(to_table, to_kinds, key_rows=KEY_LABELS)}
<p class="note">日均 = 单边权重换手率的日度均值；年化 = 日均 × 252（倍数，例如 25 表示一年内组合约被完整换仓 25 次）。</p>

<h2>二、因子相关系数矩阵</h2>
<p class="note">每个交易日在股票池内计算截面相关，再对回测区间内所有交易日取平均。</p>
{"".join(corr_block)}

<h2>三、单因子详细结果</h2>
<div class="tabs">{tabs}</div>
{"".join(panels)}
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
