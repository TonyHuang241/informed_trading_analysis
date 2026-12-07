# -*- coding: utf-8 -*-
"""
第 3 步：单因子检验（IC / RankIC / 五分组回测 / 换手率）。

运行（项目根目录）：
    .venv\\Scripts\\python.exe src\\step3_factor_analysis.py

输出：output/factor_analysis/<factor>.parquet，每个因子一个文件，以因子日期 t 为索引，列为
    buy_date             买入日 t+1（以开盘价买入）
    sell_date            卖出日 t+2（以开盘价卖出；个股停牌时顺延，见下）
    ic, rank_ic          因子_t 与 远期收益 ret_oo[t] = open(t+2)/open(t+1) − 1 的截面 Pearson / Spearman 相关
    g1 … g5              五分组（G1 因子值最低，G5 最高）等权组合在 open(t+1) → open(t+2) 的收益
    ls                   多空组合 G5 − G1 的收益
    n                    当日有效截面股票数
    to_g1 … to_g5        各组单边换手率（定义见下），回测首日为 NaN
    to_ls                多空换手率 = (to_g5 + to_g1) / 2（两条腿的平均）
    cum_g1 … cum_g5, cum_ls   累计净值（cumprod(1 + 日收益)）

时序（关键，防止未来函数）：
    t 日收盘时已知的因子值 factor_t，在 t+1 日开盘买入、持有至 t+2 日开盘卖出，
    获得后复权开盘价收益 ret_oo[t] = open_adj(t+2) / open_adj(t+1) − 1。
    实现见 common.load_forward_returns：对开盘价宽表做显式平移（买入价 O.shift(-1)、
    卖出价 O.bfill().shift(-2)），使得同一行 t 上配对的是 factor_t 与 ret_oo[t]。
    回测中不再使用任何收盘价收益。每日调仓，组内等权。

可交易性：
    * t+1 日无有效开盘价（停牌或开盘价 ≤ 0）的股票无法买入，从 t 日截面中剔除（IC 与分组同样剔除）；
    * 已买入的股票若 t+2 日停牌，收益记到其后第一个有效开盘价，仍计入 t 日组合收益。

换手率（单边、按权重）：
    turnover_t = 0.5 × Σ_i |w_target,i,t − w_drift,i,t−1|
    w_target,i,t 为 t 日目标组合的等权权重；w_drift,i,t−1 为 t−1 日的等权组合经过上一个持有期
    （open(t) → open(t+1)，即 ret_oo[t−1]）各股票实际收益漂移后、重新归一化到和为 1 的权重。
    调出组合的股票按全部权重计入；回测首日（无上一期组合）为 NaN。

样本：
    * 股票池 = 当日出现在 PIN 数据中的股票（≈ 当日沪深 300 成分股，逐日成分）；
    * 剔除 factor_t 缺失或 ret_oo[t] 缺失的股票，IC 与分组使用同一批股票；
    * 回测区间对所有因子相同：起点固定为交易日历上不早于 2025-01-01 的第一个交易日
      （即 2025 年第一个交易日，见 common.BACKTEST_START），终点为存在 t+2 日开盘价的
      最后一个因子日期 t；
    * size 为原始总市值，Pearson IC 中先取对数（秩统计不受影响）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ANALYSIS_DIR, FACTORS, backtest_window, load_all_factors, load_forward_returns, load_universe, log,
)

N_GROUPS = 5
MIN_CROSS_SECTION = 50     # 当日有效股票少于该数则不计算


def _corr_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """逐行 Pearson 相关（x、y 已按同一掩码置 NaN）。"""
    xm = x - np.nanmean(x, axis=1, keepdims=True)
    ym = y - np.nanmean(y, axis=1, keepdims=True)
    num = np.nansum(xm * ym, axis=1)
    den = np.sqrt(np.nansum(xm ** 2, axis=1) * np.nansum(ym ** 2, axis=1))
    return num / den


def group_turnover(member: pd.DataFrame, R: pd.DataFrame) -> pd.Series:
    """单个分组的逐日单边换手率。

    member：布尔宽表（t × 股票），t 日是否属于该组（行全 False 表示当日不计算）；
    R：与 member 对齐的远期收益 ret_oo（t 行 = open(t+1) → open(t+2)）。
    w_target,t = 组内等权；w_drift,t−1 = t−1 日等权权重 × (1 + ret_oo[t−1])，再归一化。
    turnover_t = 0.5 × Σ|w_target,t − w_drift,t−1|（调出的股票 w_target = 0，全额计入）。
    """
    n_g = member.sum(axis=1)
    w_tgt = member.astype(float).div(n_g.where(n_g > 0), axis=0)          # t 日目标权重
    # t−1 日组合在上一个持有期按个股实际收益漂移（shift(1)：t 行放 t−1 行的权重与收益）
    grown = w_tgt.shift(1) * (1.0 + R.shift(1))
    tot = grown.sum(axis=1, min_count=1)
    w_drift = grown.div(tot.where(tot > 0), axis=0)
    to = 0.5 * (w_tgt.fillna(0.0) - w_drift.fillna(0.0)).abs().sum(axis=1)
    ok = (n_g > 0) & (tot > 0)                                            # 首日 / 上一日无组合 → NaN
    return to.where(ok)


def analyze_factor(name: str, fac: pd.DataFrame, fwd_ret: pd.DataFrame) -> pd.DataFrame:
    """fac 与 fwd_ret（ret_oo，t 行 = open(t+1) → open(t+2)）已对齐到同一 (日期 t × 股票) 网格，
    且已限定在股票池内；fwd_ret 缺失（t+1 日不可买入）的股票不进入当日截面。"""
    if name == "size":
        fac = np.log(fac)
    mask = fac.notna() & fwd_ret.notna()
    F = fac.where(mask)
    R = fwd_ret.where(mask)
    n = mask.sum(axis=1)

    ic = _corr_rows(F.to_numpy(), R.to_numpy())
    rank_ic = _corr_rows(F.rank(axis=1).to_numpy(), R.rank(axis=1).to_numpy())

    # 五分组：按截面排名等分（method="first" 处理并列），G1 最低、G5 最高
    rk = F.rank(axis=1, method="first")
    grp = np.ceil(rk.div(n, axis=0) * N_GROUPS)
    out = pd.DataFrame(index=fac.index)
    out["ic"] = ic
    out["rank_ic"] = rank_ic
    for g in range(1, N_GROUPS + 1):
        out[f"g{g}"] = R.where(grp == g).mean(axis=1)
    out["ls"] = out[f"g{N_GROUPS}"] - out["g1"]
    out["n"] = n.astype(int)

    small = out["n"] < MIN_CROSS_SECTION
    out.loc[small, [c for c in out.columns if c != "n"]] = np.nan

    # 换手率：截面不足的日期不建仓（成员置空），其后一日的换手率随之为 NaN
    for g in range(1, N_GROUPS + 1):
        member = (grp == g) & ~small.to_numpy()[:, None]
        out[f"to_g{g}"] = group_turnover(member, R)
    out["to_ls"] = (out[f"to_g{N_GROUPS}"] + out["to_g1"]) / 2
    for c in [f"g{g}" for g in range(1, N_GROUPS + 1)] + ["ls"]:
        out[f"cum_{c}"] = (1 + out[c].fillna(0)).cumprod()
    return out


def main() -> None:
    log("读取因子、股票池与远期收益（open(t+1) → open(t+2)）...")
    factors = load_all_factors()
    universe = load_universe()
    fwd = load_forward_returns(universe)
    start, end = backtest_window(factors, universe, fwd["ret"], fwd["sell_date"])
    log(f"回测区间：{start:%Y-%m-%d} ~ {end:%Y-%m-%d}（因子日期 t；t+1 开盘买入、t+2 开盘卖出）")

    dates = universe.index[(universe.index >= start) & (universe.index <= end)]
    u = universe.loc[dates]
    # 时序：fwd["ret"] 第 t 行 = open(t+2)/open(t+1) − 1（见 common.load_forward_returns 的显式平移）
    R = fwd["ret"].reindex(index=dates, columns=u.columns).where(u)
    # 买入日 t+1、卖出日 t+2：行情交易日历中 t 之后的第 1、2 个交易日
    buy = fwd["buy_date"].reindex(dates)
    sell = fwd["sell_date"].reindex(dates)

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in FACTORS:
        F = factors[name].reindex(index=dates, columns=u.columns).where(u)
        res = analyze_factor(name, F, R)
        res.insert(0, "buy_date", buy)
        res.insert(1, "sell_date", sell)
        res.index.name = "date"
        res.to_parquet(ANALYSIS_DIR / f"{name}.parquet")
        rows.append((name, res["ic"].mean(), res["rank_ic"].mean(),
                     res["ls"].mean() / res["ls"].std() * np.sqrt(252), res["n"].mean()))
        log(f"  {name:<11s} IC={res['ic'].mean():+.4f}  RankIC={res['rank_ic'].mean():+.4f}  "
            f"多空年化Sharpe={rows[-1][3]:+.2f}  平均截面={res['n'].mean():.0f}  "
            f"日均换手 G1={res['to_g1'].mean():.1%} G5={res['to_g5'].mean():.1%}")
    log(f"已写入 {ANALYSIS_DIR}（{len(FACTORS)} 个文件）")


if __name__ == "__main__":
    main()
