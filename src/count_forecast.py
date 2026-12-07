# -*- coding: utf-8 -*-
"""
去趋势版 DY 的第一阶段：预测每只股票每个交易日的“正常总笔数” m（docs/成交笔数去趋势流程.md 第 3 节）。

被 step1_build_factors.py（build_pin_dt）与 verify_pin_dt.py 调用；也可单独运行查看逐月系数与样本外拟合：
    .venv\\Scripts\\python.exe src\\count_forecast.py

记号（t 为全局交易日历 = PIN 数据中出现的全部日期）：
    N = B + S，n = ln N（N = 0 的行剔除；本数据没有）
    a^(k)_t = 截至 t−1 日的过去 k 个交易日中该股有数据日子的 n 的均值（不含 t），
              k = 60 / 20 / 5 时分别至少 40 / 15 / 4 天，否则缺失（common.COUNT_BASE_WINDOWS）
    y_t   = n_t − a^(60)_t
    d1_t  = n_{t−1} − a^(60)_t（t−1 为上一交易日；该股当日无数据则缺失）
    d5_t  = a^(5)_t − a^(60)_t，d20_t = a^(20)_t − a^(60)_t
    f_t   = 当日除本股以外有 y 的股票的 y 截面均值（留一法；本股当日无 y 时即全部有 y 股票的均值）
    f_lag = 本股在上一交易日的 f
回归：y = β0 + β1 d1 + β5 d5 + β20 d20 + γ0 f + γ1 f_lag + u，全部股票共用系数（混合 OLS）。
估计：每个自然月 M 的第一个交易日 t_M 之前、变量齐全的全部股票-日做训练样本（扩展窗口），
      训练样本的交易日数不足 common.COUNT_MIN_TRAIN_DAYS 的月份不预测；M 月内各日用该组系数做样本外预测。
输出：ŷ = x'β̂^(M(t))，m = exp(a^(60) + ŷ)。
缓存：cache/count_forecast.parquet       每个股票-日的 n、a60、y、d1、d5、d20、f、f_lag、yhat、m（无预测时 NaN）
      cache/count_forecast_coef.parquet  逐月系数表（month、t_M、训练天数、训练样本数、6 个系数）
第一阶段只需几秒，每次调用都重算并覆盖缓存；第二阶段的签名包含 m，m 变化会触发第二阶段重估。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE_DIR, COUNT_BASE_WINDOWS, COUNT_MIN_TRAIN_DAYS, load_pin_data, log  # noqa: E402

FEATURES = ["d1", "d5", "d20", "f", "f_lag"]
COEF_NAMES = ["beta0", "beta1", "beta5", "beta20", "gamma0", "gamma1"]
PANEL_PATH = CACHE_DIR / "count_forecast.parquet"
COEF_PATH = CACHE_DIR / "count_forecast_coef.parquet"


def build_panel(pin: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """构造 y 与解释变量（长表：每个有 B、S 的股票-日一行）。只用 t−1 及以前的自身数据与 t 日的他股数据。"""
    d = pin[["date", "code", "B", "S"]].copy()
    d["N"] = d["B"].astype(float) + d["S"].astype(float)
    d = d[d["N"] > 0]
    nw = np.log(d.pivot(index="date", columns="code", values="N")).reindex(calendar)
    prev = nw.shift(1)                                   # 第 t 行 = 上一交易日的 n（该日无数据则 NaN）
    a = {k: prev.rolling(k, min_periods=mp).mean() for k, mp in COUNT_BASE_WINDOWS.items()}
    a60 = a[60]
    y = nw - a60
    var = {"n": nw, "a60": a60, "y": y, "d1": prev - a60, "d5": a[5] - a60, "d20": a[20] - a60}
    # 留一法市场因子：f_i,t = (Σ_{j∈U_t} y_j,t − y_i,t·1[i∈U_t]) / (J_t − 1[i∈U_t])
    has = y.notna()
    sy = y.sum(axis=1, min_count=1).to_numpy()[:, None]
    J = has.sum(axis=1).to_numpy()[:, None].astype(float)
    hi = has.to_numpy().astype(float)
    den = J - hi
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(den >= 1, (sy - y.fillna(0.0).to_numpy()) / den, np.nan)
    f = pd.DataFrame(f, index=y.index, columns=y.columns)
    var["f"] = f
    var["f_lag"] = f.shift(1)                            # 本股在上一交易日的留一市场因子
    ri, ci = np.nonzero(nw.notna().to_numpy())           # 有数据的股票-日（行优先：按日期、再按代码）
    panel = pd.DataFrame({"date": nw.index[ri], "code": nw.columns[ci].astype(str)})
    for k, v in var.items():
        panel[k] = v.to_numpy()[ri, ci]
    return panel


def fit_monthly(panel: pd.DataFrame, calendar: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """逐月扩展窗口 OLS 与样本外预测。返回 (加上 yhat、m 列的 panel, 逐月系数表)。"""
    X_all = np.column_stack([np.ones(len(panel))] + [panel[c].to_numpy() for c in FEATURES])
    y_all = panel["y"].to_numpy()
    x_ok = np.isfinite(X_all).all(axis=1)
    train_ok = x_ok & np.isfinite(y_all)
    dates = panel["date"].to_numpy()
    month = panel["date"].dt.to_period("M").to_numpy()
    yhat = np.full(len(panel), np.nan)
    cal_month = calendar.to_period("M")
    rows = []
    for M in pd.unique(cal_month):
        tM = calendar[cal_month == M][0]                 # 该月第一个交易日
        tr = train_ok & (dates < tM.to_datetime64())
        n_days = len(np.unique(dates[tr]))
        rec = {"month": str(M), "t_M": tM, "n_train_days": n_days, "n_train_obs": int(tr.sum())}
        if n_days < COUNT_MIN_TRAIN_DAYS:
            rows.append({**rec, **{k: np.nan for k in COEF_NAMES}, "predicted": False})
            continue
        beta, *_ = np.linalg.lstsq(X_all[tr], y_all[tr], rcond=None)
        sel = x_ok & (month == M)
        yhat[sel] = X_all[sel] @ beta
        rows.append({**rec, **dict(zip(COEF_NAMES, beta)), "predicted": True, "n_pred": int(sel.sum())})
    out = panel.copy()
    out["yhat"] = yhat
    out["m"] = np.exp(out["a60"] + out["yhat"])
    return out, pd.DataFrame(rows)


def build_count_forecast(pin: pd.DataFrame, calendar: pd.DatetimeIndex, save: bool = True):
    """第一阶段全流程；save=True 时写缓存。返回 (panel, coef)。"""
    panel = build_panel(pin, calendar)
    panel, coef = fit_monthly(panel, calendar)
    if save:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(PANEL_PATH, index=False)
        coef.to_parquet(COEF_PATH, index=False)
    return panel, coef


def oos_stats(panel: pd.DataFrame, start=None) -> dict:
    """样本外拟合：R² 以 ŷ = 0（预测值等于自身 60 日均值）为基准，残差标准差，股票-日数。"""
    p = panel[panel["yhat"].notna() & panel["y"].notna()]
    if start is not None:
        p = p[p["date"] >= pd.Timestamp(start)]
    e = p["y"] - p["yhat"]
    return {"n": len(p), "r2": 1 - float((e ** 2).sum() / (p["y"] ** 2).sum()),
            "resid_sd": float(e.std()), "y_sd": float(p["y"].std()),
            "first": p["date"].min(), "last": p["date"].max()}


def main() -> None:
    log("读取 PIN 日度买卖笔数 ...")
    pin = load_pin_data()
    calendar = pd.DatetimeIndex(sorted(pin["date"].unique()))
    panel, coef = build_count_forecast(pin, calendar)
    log(f"第一阶段完成：{len(panel):,} 个股票-日，首个有 y 的日期 {panel.loc[panel['y'].notna(), 'date'].min():%Y-%m-%d}，"
        f"有 m 的 {int(panel['m'].notna().sum()):,} 个")
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.4f}".format):
        print(coef.to_string(index=False))
    for lab, st in [("全部样本外", None), ("回测期（2025 年起）", "2025-01-01")]:
        s = oos_stats(panel, st)
        log(f"  {lab}：{s['n']:,} 个股票-日（{s['first']:%Y-%m-%d} ~ {s['last']:%Y-%m-%d}），"
            f"R² = {s['r2']:.4f}，残差标准差 {s['resid_sd']:.4f}（y 标准差 {s['y_sd']:.4f}）")


if __name__ == "__main__":
    main()
