# -*- coding: utf-8 -*-
"""
第 2 步：因子相关系数矩阵。

运行（项目根目录）：
    .venv\\Scripts\\python.exe src\\step2_correlation.py

方法：每个交易日在当日股票池（≈沪深 300 成分股）内计算各因子两两之间的截面相关系数，
再对所有交易日取平均。样本区间与第 3 步回测区间相同（起点固定为 2025-01-01 之后的第一个交易日，
即 2025 年第一个交易日，见 common.BACKTEST_START；终点 = 存在 t+2 日开盘价的最后一个因子日期 t）。
    * Spearman（秩相关）：output/factor_correlation.csv（主结果）
    * Pearson：            output/factor_correlation_pearson.csv（规模取对数后计算）
两两相关只用两个因子都不缺失的股票（pairwise）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    FACTORS, OUTPUT_DIR, backtest_window, load_all_factors, load_forward_returns, load_universe, log,
)


def stack_panel(factors: dict[str, pd.DataFrame], universe: pd.DataFrame,
                start, end) -> pd.DataFrame:
    """把各因子宽表合并为 (date, code) × 因子 的长表，只保留股票池内、回测区间内的观测。"""
    dates = universe.index[(universe.index >= start) & (universe.index <= end)]
    u = universe.loc[dates]
    cols = {}
    for name, f in factors.items():
        fv = f.reindex(index=dates, columns=u.columns).where(u)
        cols[name] = fv.stack()
    return pd.DataFrame(cols)


def mean_cs_corr(panel: pd.DataFrame, method: str) -> tuple[pd.DataFrame, int]:
    """逐日截面相关系数，再对日期平均。"""
    mats = []
    for _, g in panel.groupby(level=0):
        if method == "spearman":
            g = g.rank()          # 截面秩（NaN 保持缺失）；对秩做 Pearson 即 Spearman
        c = g.corr(method="pearson", min_periods=30)
        mats.append(c.to_numpy())
    arr = np.stack(mats)
    m = np.nanmean(arr, axis=0)
    return pd.DataFrame(m, index=panel.columns, columns=panel.columns), len(mats)


def main() -> None:
    log("读取因子与股票池 ...")
    factors = load_all_factors()
    universe = load_universe()
    fwd = load_forward_returns(universe)       # 只用于确定与第 3 步一致的样本区间
    start, end = backtest_window(factors, universe, fwd["ret"], fwd["sell_date"])
    log(f"样本区间（与回测一致）：{start:%Y-%m-%d} ~ {end:%Y-%m-%d}")

    panel = stack_panel(factors, universe, start, end)[FACTORS]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sp, n = mean_cs_corr(panel, "spearman")
    sp.round(4).to_csv(OUTPUT_DIR / "factor_correlation.csv", encoding="utf-8-sig")
    log(f"Spearman 截面相关（{n} 个交易日平均）已写入 output/factor_correlation.csv")

    pear_panel = panel.copy()
    pear_panel["size"] = np.log(pear_panel["size"])     # Pearson 版本中规模取对数
    pe, _ = mean_cs_corr(pear_panel, "pearson")
    pe.round(4).to_csv(OUTPUT_DIR / "factor_correlation_pearson.csv", encoding="utf-8-sig")
    log("Pearson 截面相关已写入 output/factor_correlation_pearson.csv")

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(sp.round(2))


if __name__ == "__main__":
    main()
