# -*- coding: utf-8 -*-
"""
去趋势版 DY（带曝光项的 EKOP / DY，第一阶段正常笔数预测）的验证脚本（可重复运行）。

运行（项目根目录）：
    .venv\\Scripts\\python.exe src\\verify_pin_dt.py [--parts 1,2,3,4] [--workers N]

四项验证：
    1. 带曝光的似然：
       (a) 不传曝光与曝光全为 1 时，EKOP / DY 的目标值与梯度一致；
       (b) 随机曝光下，完整对数似然与用 scipy.stats.poisson 逐状态直接计算的结果一致；
       (c) 随机曝光下，EKOP 与 DY 的解析梯度与中心有限差分一致；
       (d) 用已知参数和随机曝光模拟 120 日数据，按生产设置（带曝光的初值与估计）恢复参数。
    2. 原代码路径（不传曝光）回归：对几只股票按 250 日设置从头滚动估计前若干个估计日，与 cache/pin_w250/ 逐列比较。
    3. 第一阶段与 docs/成交笔数去趋势流程.md 第 7、8 节对照：逐月系数、样本外 R²、残差标准差、首个样本外预测日、
       曝光分位数、去趋势前后的窗口买卖相关与总笔数变异系数、2025-01-02 的可估计覆盖率。
    4. 第二阶段全量结果汇总（需先跑完 step1 的去趋势版 DY）：股票-日数、未收敛、贴边界、保护机制触发、
       ℓ_DY ≥ ℓ_EKOP、2025-01-02 覆盖率、因子分布。
结果打印到控制台，明细写入 cache/pin_dt_verify/。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pin_mle as pm  # noqa: E402
from common import (  # noqa: E402
    BACKTEST_START, CACHE_DIR, PIN_DT_MIN_OBS, PIN_DT_WINDOW, PIN_MIN_OBS, PIN_WINDOW, load_pin_data, log,
)
from count_forecast import COEF_NAMES, build_count_forecast, oos_stats  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT = CACHE_DIR / "pin_dt_verify"
SAMPLE_CODES = ["000001", "600000", "600519", "300750", "601318"]


def _window(p, code, n=PIN_DT_WINDOW):
    g = p[p["code"] == code].sort_values("date").iloc[-n:]
    return g["B"].to_numpy(float), g["S"].to_numpy(float)


def _rand_x(rng, n, sd=0.35):
    x = np.exp(rng.normal(0, sd, n))
    return x / x.mean()


def _random_dy(rng, B, S, sc, k):
    EB, ES = B.mean() / sc, S.mean() / sc
    return np.column_stack([
        rng.uniform(0.02, 0.98, k), rng.uniform(0.02, 0.98, k), rng.uniform(0.02, 0.98, k),
        EB * rng.uniform(0.2, 1.2, k), ES * rng.uniform(0.2, 1.2, k),
        rng.uniform(0.02, 1.5, k), rng.uniform(0.02, 1.5, k), rng.uniform(0.02, 1.5, k), rng.uniform(0.02, 1.5, k)])


def _random_ekop(rng, B, S, sc, k):
    EB, ES = B.mean() / sc, S.mean() / sc
    return np.column_stack([rng.uniform(0.02, 0.98, k), rng.uniform(0.02, 0.98, k), rng.uniform(0.02, 1.5, k),
                            EB * rng.uniform(0.2, 1.2, k), ES * rng.uniform(0.2, 1.2, k)])


def ref_dy(params, B, S, x):
    a, d, th, eb, es, mb, ms, db, ds = params
    w = np.array([(1 - a) * (1 - th), (1 - a) * th, a * (1 - d) * (1 - th), a * (1 - d) * th, a * d * (1 - th), a * d * th])
    lb = [eb, eb + db, eb + mb, eb + mb + db, eb, eb + db]
    ls = [es, es + ds, es, es + ds, es + ms, es + ms + ds]
    t = np.stack([np.log(w[j]) + poisson.logpmf(B, x * lb[j]) + poisson.logpmf(S, x * ls[j]) for j in range(6)])
    return float(logsumexp(t, axis=0).sum())


def ref_ekop(params, B, S, x):
    a, d, mu, eb, es = params
    w = np.array([1 - a, a * (1 - d), a * d])
    lb, ls = [eb, eb + mu, eb], [es, es, es + mu]
    t = np.stack([np.log(w[j]) + poisson.logpmf(B, x * lb[j]) + poisson.logpmf(S, x * ls[j]) for j in range(3)])
    return float(logsumexp(t, axis=0).sum())


def _fd(fun, q, lb, ub, nprob):
    num = np.zeros(len(q))
    for i in range(len(q)):
        h = 1e-5 * max(abs(q[i]), 1e-3) if i < nprob else 1e-6 * q[i]
        if i < nprob:
            h = min(h, 0.5 * min(q[i] - lb[i], ub[i] - q[i]))
        e = np.zeros(len(q))
        e[i] = h
        num[i] = (fun(q + e) - fun(q - e)) / (2 * h)
    return num


# ----------------------------------------------------------------------------
def part1abc(p):
    log("【1a】不传曝光 vs 曝光全为 1：目标值与梯度")
    rng = np.random.default_rng(11)
    d_obj, d_grad = 0.0, 0.0
    for code in SAMPLE_CODES:
        B, S = _window(p, code)
        sc = pm.dy_scale(B, S)
        one = np.ones(len(B))
        c0, c1 = pm.ll_const(B, S), pm.ll_const(B, S, one)
        d_obj = max(d_obj, abs(c0 - c1))
        Q = _random_dy(rng, B, S, sc, 10)
        f0, g0 = pm.dy_fg_batch(Q, B, S, sc, c0)
        f1, g1 = pm.dy_fg_batch(Q, B, S, sc, c1, x=one)
        d_obj, d_grad = max(d_obj, np.abs(f0 - f1).max()), max(d_grad, np.abs(g0 - g1).max())
        QE = _random_ekop(rng, B, S, sc, 10)
        f0, g0 = pm._fg_batch(QE, B, S, sc, c0)
        f1, g1 = pm._fg_batch(QE, B, S, sc, c1, one)
        d_obj, d_grad = max(d_obj, np.abs(f0 - f1).max()), max(d_grad, np.abs(g0 - g1).max())
        for q in QE:
            f0, g0 = pm._nll_scaled(q, B, S, sc, c0)
            f1, g1 = pm._nll_scaled(q, B, S, sc, c1, one)
            d_obj, d_grad = max(d_obj, abs(f0 - f1)), max(d_grad, np.abs(g0 - g1).max())
        fg0 = pm._nll_grid(QE, B[None], S[None], sc)
        fg1 = pm._nll_grid(QE, B[None], S[None], sc, one[None])
        d_obj = max(d_obj, np.abs(fg0 - fg1).max())
    log(f"  {len(SAMPLE_CODES)} 只股票 × (10 组 DY + 10 组 EKOP)：目标值最大绝对差 {d_obj:.2e}，梯度最大绝对差 {d_grad:.2e}"
        f"（目标值为 O(10) 的平均负对数似然；差异来自浮点运算顺序）")

    log("【1b】随机曝光下的完整对数似然 vs scipy.stats.poisson 逐状态直接计算")
    rel_dy, rel_ek, abs_dy, abs_ek = [], [], [], []
    for code in SAMPLE_CODES:
        B, S = _window(p, code)
        sc = pm.dy_scale(B, S)
        x = _rand_x(rng, len(B))
        for q in _random_dy(rng, B, S, sc, 10):
            par = np.concatenate([q[:3], q[3:] * sc])
            fast, ref = pm.dy_loglik(par, B, S, x), ref_dy(par, B, S, x)
            abs_dy.append(abs(fast - ref))
            rel_dy.append(abs(fast - ref) / abs(ref))
        for q in _random_ekop(rng, B, S, sc, 10):
            par = np.concatenate([q[:2], q[2:] * sc])
            fast, ref = pm.ekop_loglik(par, B, S, x), ref_ekop(par, B, S, x)
            abs_ek.append(abs(fast - ref))
            rel_ek.append(abs(fast - ref) / abs(ref))
    log(f"  DY {len(abs_dy)} 组：总对数似然绝对差最大 {max(abs_dy):.2e}（相对 {max(rel_dy):.2e}）；"
        f"EKOP {len(abs_ek)} 组：绝对差最大 {max(abs_ek):.2e}（相对 {max(rel_ek):.2e}）")

    log("【1c】随机曝光下解析梯度 vs 中心有限差分")
    rels = {"EKOP": [], "DY": []}
    bat = 0.0
    for code in SAMPLE_CODES:
        B, S = _window(p, code)
        sc = pm.dy_scale(B, S)
        x = _rand_x(rng, len(B))
        c = pm.ll_const(B, S, x)
        Q = _random_dy(rng, B, S, sc, 10)
        Fb, Gb = pm.dy_fg_batch(Q, B, S, sc, c, x=x)
        for k, q in enumerate(Q):
            f, g = pm.dy_nll(q, B, S, sc, c, x)
            bat = max(bat, abs(f - Fb[k]), np.abs(g - Gb[k]).max())
            num = _fd(lambda v: pm.dy_nll(v, B, S, sc, c, x)[0], q, pm.DY_LB, pm.DY_UB, 3)
            rels["DY"].append(np.abs(g - num) / np.maximum(np.abs(num), 1.0))
        QE = _random_ekop(rng, B, S, sc, 10)
        Fb, Gb = pm._fg_batch(QE, B, S, sc, c, x)
        for k, q in enumerate(QE):
            f, g = pm._nll_scaled(q, B, S, sc, c, x)
            bat = max(bat, abs(f - Fb[k]), np.abs(g - Gb[k]).max())
            num = _fd(lambda v: pm._nll_scaled(v, B, S, sc, c, x)[0], q, pm.PIN_LB, pm._UB_FINITE, 2)
            rels["EKOP"].append(np.abs(g - num) / np.maximum(np.abs(num), 1.0))
    for k, v in rels.items():
        v = np.array(v)
        log(f"  {k}：{v.shape[0]} 组 × {v.shape[1]} 个分量，相对误差 |g−g_fd|/max(|g_fd|,1) 中位数 {np.median(v):.2e}、"
            f"最大 {v.max():.2e}")
    log(f"  批量版 vs 单组版最大差 {bat:.2e}")


SIM_SETS = {   # 与 verify_pin_mle.py 相同的四组真实参数（原始尺度）
    "A": [0.30, 0.50, 0.30, 10000, 10000, 4000, 4000, 6000, 6000],
    "B": [0.20, 0.40, 0.50, 8000, 9000, 3000, 5000, 4000, 3000],
    "C": [0.45, 0.60, 0.15, 15000, 14000, 6000, 7000, 10000, 9000],
    "D": [0.30, 0.50, 0.40, 12000, 12000, 800, 800, 3000, 3000],
}


def _sim_one(args):
    name, true, seed, n = args
    rng = np.random.default_rng(seed)
    a, d, th, eb, es, mb, ms, db, ds = true
    w = np.array([(1 - a) * (1 - th), (1 - a) * th, a * (1 - d) * (1 - th), a * (1 - d) * th, a * d * (1 - th), a * d * th])
    lb = np.array([eb, eb + db, eb + mb, eb + mb + db, eb, eb + db])
    ls = np.array([es, es + ds, es, es + ds, es + ms, es + ms + ds])
    x = _rand_x(rng, n, 0.35)                       # 曝光：对数正态，归一到均值 1（与实际曝光的分散程度相近）
    st = rng.choice(6, size=n, p=w)
    B = rng.poisson(x * lb[st]).astype(float)
    S = rng.poisson(x * ls[st]).astype(float)
    sc = pm.dy_scale(B, S)
    c = pm.ll_const(B, S, x)
    ep, _, _, _ = pm.estimate_pin_window(B, S, x=x)
    pool, _ = pm.dy_start_pool(B, S, sc, ep, x=x)
    est, f, ok, _ = pm.estimate_dy_window(B, S, pool, sc, c, x=x)
    # 对照：忽略曝光（原模型）估计同一组数据
    ep0, _, _, _ = pm.estimate_pin_window(B, S)
    pool0, _ = pm.dy_start_pool(B, S, sc, ep0)
    est0, _, _, _ = pm.estimate_dy_window(B, S, pool0, sc)
    cnt = np.bincount(st, minlength=6)
    real = np.array([cnt[2:].sum() / n, cnt[4:].sum() / max(cnt[2:].sum(), 1), cnt[[1, 3, 5]].sum() / n])
    ll_true = pm.dy_loglik(np.array(true, float), B, S, x)
    ll_est = -(f + c) * n
    return name, seed, est, est0, ok, real, ll_est - ll_true


def part1d(workers, reps=25, n=PIN_DT_WINDOW):
    log(f"【1d】模拟恢复：{len(SIM_SETS)} 组真实参数 × {reps} 次，每次 {n} 日，随机曝光（对数正态 sd 0.35）")
    tasks = [(nm, tr, 5000 + 1000 * i + r, n) for i, (nm, tr) in enumerate(SIM_SETS.items()) for r in range(reps)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_sim_one, tasks))
    rows = []
    for nm, seed, est, est0, ok, real, dll in res:
        true = np.array(SIM_SETS[nm], float)
        rec = {"set": nm, "seed": seed, "converged": ok, "ll_est_minus_true": dll}
        rec["adjpin_true"], rec["psos_true"] = pm.dy_measures(true)
        rec["adjpin_est"], rec["psos_est"] = pm.dy_measures(est)
        rec["adjpin_noexp"], rec["psos_noexp"] = pm.dy_measures(est0)
        for i, k in enumerate(pm.DY_NAMES):
            rec[k + "_true"], rec[k + "_est"] = true[i], est[i]
        rec["alpha_real"], rec["delta_real"], rec["theta_real"] = real
        rows.append(rec)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "sim_recovery.parquet", index=False)
    summ = []
    for nm, g in df.groupby("set"):
        r = {"set": nm, "收敛率": g["converged"].mean(), "ℓ_est≥ℓ_true比例": (g["ll_est_minus_true"] >= -1e-6).mean()}
        for k in pm.DY_NAMES:
            e = g[k + "_est"] - g[k + "_true"]
            r[k] = np.abs(e).mean() if k in ("alpha", "delta", "theta") else (np.abs(e) / g[k + "_true"]).mean()
        for k in ("alpha", "delta", "theta"):
            r[k + "_vs样本占比"] = np.abs(g[k + "_est"] - g[k + "_real"]).mean()
        r["AdjPIN_true"], r["PSOS_true"] = g["adjpin_true"].iloc[0], g["psos_true"].iloc[0]
        r["AdjPIN_MAE"] = np.abs(g["adjpin_est"] - g["adjpin_true"]).mean()
        r["AdjPIN_bias"] = (g["adjpin_est"] - g["adjpin_true"]).mean()
        r["PSOS_MAE"] = np.abs(g["psos_est"] - g["psos_true"]).mean()
        r["PSOS_bias"] = (g["psos_est"] - g["psos_true"]).mean()
        r["忽略曝光_AdjPIN_MAE"] = np.abs(g["adjpin_noexp"] - g["adjpin_true"]).mean()
        r["忽略曝光_PSOS_MAE"] = np.abs(g["psos_noexp"] - g["psos_true"]).mean()
        summ.append(r)
    summ = pd.DataFrame(summ).set_index("set")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print("  概率参数为平均绝对误差；强度参数为平均相对误差（|估计−真值|/真值）")
        print(summ.T.to_string())
    return summ


# ----------------------------------------------------------------------------
def _rolling_head(args):
    code, pos, B, S, d = args
    return pm.rolling_worker(code, pos, B, S, d, PIN_WINDOW, PIN_MIN_OBS)[1]


def part2(p, workers, codes=("600000", "000001", "600519", "601058", "301236"), n_days=15):
    log(f"【2】原代码路径（不传曝光）回归：{len(codes)} 只股票各从头滚动估计前 {n_days} 个估计日，与 cache/pin_w250/ 比较")
    cal = pd.DatetimeIndex(sorted(p["date"].unique()))
    pos = pd.Series(np.arange(len(cal)), index=cal)
    tasks = []
    for c in codes:
        g = p[p["code"] == c].sort_values("date")
        old = pd.read_parquet(CACHE_DIR / f"pin_w{PIN_WINDOW}" / f"{c}.parquet")
        last = old["date"].iloc[n_days - 1]
        g = g[g["date"] <= last]                        # 只依赖过去数据：截断后前 n_days 个估计日的路径与全量完全相同
        tasks.append((c, pos.loc[g["date"]].to_numpy(), g["B"].to_numpy(), g["S"].to_numpy(), g["date"].to_numpy()))
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
        new = pd.concat(list(ex.map(_rolling_head, tasks)), ignore_index=True)
    old = pd.concat([pd.read_parquet(CACHE_DIR / f"pin_w{PIN_WINDOW}" / f"{c}.parquet") for c in codes], ignore_index=True)
    m = old.merge(new, on=["date", "code"], suffixes=("_old", "_new"))
    num = [c for c in new.columns if c not in ("date", "code") and new[c].dtype.kind in "fbi"]
    txt = [c for c in new.columns if c not in ("date", "code") and c not in num]
    maxdiff = {c: float(np.nanmax(np.abs(m[c + "_old"].astype(float) - m[c + "_new"].astype(float)))) for c in num}
    ident = all(v == 0 for v in maxdiff.values()) and all((m[c + "_old"] == m[c + "_new"]).all() for c in txt)
    log(f"  合并 {len(m)} 个股票-日（{m['date'].min():%Y-%m-%d} ~ {m['date'].max():%Y-%m-%d}）；"
        f"{len(num)} 个数值列与 {len(txt)} 个文本列逐值{'完全相同' if ident else '存在差异'}；"
        f"数值列最大绝对差 {max(maxdiff.values()):.3e}"
        f"（pin {maxdiff['pin']:.1e}、adjpin {maxdiff['adjpin']:.1e}、psos {maxdiff['psos']:.1e}、"
        f"dy_loglik {maxdiff['dy_loglik']:.1e}）")
    return ident, maxdiff


# ----------------------------------------------------------------------------
def _window_stats(code, pos, dates_, B, S, m, start_pos):
    """回测期内每个 120 日窗口：曝光 c、原始与去趋势后的 corr(B,S)、总笔数变异系数。"""
    ok = np.isfinite(m)
    expo, last, rows = [], [], []
    for i in range(len(pos)):
        if pos[i] < start_pos:
            continue
        j0 = np.searchsorted(pos, pos[i] - PIN_DT_WINDOW + 1, side="left")
        sel = ok[j0:i + 1]
        if sel.sum() < PIN_DT_MIN_OBS:
            continue
        b, s, mm = B[j0:i + 1][sel], S[j0:i + 1][sel], m[j0:i + 1][sel]
        c = mm / mm.mean()
        expo.append(c)
        if ok[i]:
            last.append(c[-1])                      # 窗口最后一天（因子日 τ）本身的曝光 c_τ^(τ)
        n_raw, n_dt = b + s, (b + s) / c
        rows.append((np.corrcoef(b, s)[0, 1], np.corrcoef(b / c, s / c)[0, 1],
                     n_raw.std(ddof=1) / n_raw.mean(), n_dt.std(ddof=1) / n_dt.mean()))
    return (np.concatenate(expo) if expo else np.empty(0)), np.array(last), rows


DOC_COEF = {   # 文档 8.1 节
    "2024-05": (58, -0.007, 0.451, 0.212, 0.052, 0.965, -0.534),
    "2025-01": (222, -0.003, 0.513, 0.215, 0.057, 0.949, -0.628),
    "2025-07": (339, -0.000, 0.509, 0.218, 0.065, 0.953, -0.627),
    "2026-01": (465, -0.001, 0.521, 0.226, 0.070, 0.947, -0.647),
    "2026-10": (646, -0.001, 0.529, 0.241, 0.069, 0.942, -0.664),
}


def part3(p):
    log("【3】第一阶段与文档第 7、8 节对照")
    cal = pd.DatetimeIndex(sorted(p["date"].unique()))
    panel, coef = build_count_forecast(p, cal, save=False)
    cf = coef.set_index("month")
    rows = []
    for mth, doc in DOC_COEF.items():
        r = cf.loc[mth]
        rows.append({"月份": mth, "训练天数": f"{int(r['n_train_days'])}（文档 {doc[0]}）",
                     **{k: f"{r[k]:+.4f}（{doc[i + 1]:+.3f}）" for i, k in enumerate(COEF_NAMES)}})
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print("  逐月系数：本实现（文档值）")
        print(pd.DataFrame(rows).set_index("月份").to_string())
    b1, g0 = coef.loc[coef["t_M"] >= pd.Timestamp(BACKTEST_START), "beta1"], coef.loc[coef["t_M"] >= pd.Timestamp(BACKTEST_START), "gamma0"]
    log(f"  回测期内各月 β1 范围 {b1.min():.3f}–{b1.max():.3f}，γ0 范围 {g0.min():.3f}–{g0.max():.3f}；"
        f"逐月重估 {int(coef['predicted'].sum())} 次")
    s_all, s_bt = oos_stats(panel), oos_stats(panel, BACKTEST_START)
    first_y = panel.loc[panel["y"].notna(), "date"].min()
    log(f"  首个有 y 的日期 {first_y:%Y-%m-%d}（文档 2024-01-29）；首个样本外预测日 {s_all['first']:%Y-%m-%d}（文档 2024-05-06）")
    log(f"  全部样本外：{s_all['n']:,} 个股票-日，R² {s_all['r2']:.4f}（文档 0.655），残差标准差 {s_all['resid_sd']:.4f}"
        f"（文档 0.249），ŷ=0 时的标准差 {np.sqrt((panel['y'][panel['yhat'].notna()] ** 2).mean()):.4f}（文档 0.424）")
    log(f"  回测期：{s_bt['n']:,} 个股票-日，R² {s_bt['r2']:.4f}（文档 0.642），残差标准差 {s_bt['resid_sd']:.4f}（文档 0.251）")
    # 残差一阶自相关（逐股，中位数）
    pp = panel[panel["yhat"].notna()].sort_values(["code", "date"]).copy()
    pp["u"] = pp["y"] - pp["yhat"]
    ac = pp.groupby("code")["u"].apply(lambda u: u.autocorr(1) if len(u) > 20 else np.nan)
    log(f"  残差一阶自相关（逐股）中位数 {ac.median():+.3f}（文档 −0.02）")

    # 曝光分位数、去趋势前后的窗口统计、覆盖率
    data = p[["date", "code", "B", "S"]].merge(panel[["date", "code", "m"]], on=["date", "code"], how="left")
    pos_of = pd.Series(np.arange(len(cal)), index=cal)
    start = cal[cal >= pd.Timestamp(BACKTEST_START)][0]
    expo, last, wrows = [], [], []
    for code, g in data.groupby("code"):
        g = g.sort_values("date")
        e, lt, r = _window_stats(code, pos_of.loc[g["date"]].to_numpy(), g["date"].to_numpy(),
                                 g["B"].to_numpy(float), g["S"].to_numpy(float), g["m"].to_numpy(float), pos_of[start])
        expo.append(e)
        last.append(lt)
        wrows += r
    expo, last = np.concatenate(expo), np.concatenate(last)
    w = np.array(wrows)
    qs = [0.01, 0.05, 0.5, 0.95, 0.99]
    log(f"  曝光 c_τ（回测期每个窗口最后一天的曝光，{len(last):,} 个）分位数 "
        + "、".join(f"P{int(q * 100)} {np.quantile(last, q):.2f}" for q in qs)
        + "（文档 0.41、0.54、0.94、1.81、2.50）")
    log(f"  对照：回测期 {len(w):,} 个窗口 × 窗口内各日的曝光（共 {len(expo):,} 个值）分位数 "
        + "、".join(f"P{int(q * 100)} {np.quantile(expo, q):.2f}" for q in qs))
    log(f"  窗口内 corr(B,S) 中位数：原始 {np.nanmedian(w[:, 0]):.2f}、去趋势 {np.nanmedian(w[:, 1]):.2f}（文档 0.77、0.58）；"
        f"总笔数变异系数中位数：原始 {np.nanmedian(w[:, 2]):.2f}、去趋势 {np.nanmedian(w[:, 3]):.2f}（文档 0.41、0.28）")
    # 2025-01-02 的可估计覆盖率（窗口内同时有 B、S、m 的天数 ≥ 100）
    t0 = pos_of[start]
    u0 = data[data["date"] == start]["code"]
    sub = data[data["code"].isin(u0) & data["date"].map(pos_of).between(t0 - PIN_DT_WINDOW + 1, t0) & data["m"].notna()]
    T = sub.groupby("code").size().reindex(u0).fillna(0)
    log(f"  {start:%Y-%m-%d} 可估计覆盖率 {(T >= PIN_DT_MIN_OBS).mean():.1%}（{int((T >= PIN_DT_MIN_OBS).sum())}/{len(u0)}；"
        f"文档 89.0%，266/299）")
    OUT.mkdir(parents=True, exist_ok=True)
    coef.to_csv(OUT / "count_forecast_coef.csv", index=False, encoding="utf-8-sig")


# ----------------------------------------------------------------------------
def part4(p):
    log("【4】第二阶段全量结果汇总")
    a = pd.read_parquet(CACHE_DIR / "pin_dt_params.parquet")
    n = len(a)
    d_ll = a["dy_loglik"] - a["loglik"]
    log(f"  {n:,} 个股票-日、{a['code'].nunique()} 只股票（{a['date'].min():%Y-%m-%d} ~ {a['date'].max():%Y-%m-%d}）；"
        f"窗口有效天数中位数 {a['n_obs'].median():.0f}")
    log(f"  EKOP（带曝光）：未收敛 {1 - a['converged'].mean():.2%}，全网格重估 {a['full_grid_refit'].mean():.2%}，"
        f"贴边界 {(a['ekop_bound'] != '').mean():.2%}")
    log(f"  DY（带曝光）：未收敛 {1 - a['dy_converged'].mean():.2%}，贴边界 {(a['dy_bound'] != '').mean():.2%}，"
        f"完整初值重估 {a['dy_full'].mean():.2%}，保护机制触发 {a['dy_guard'].mean():.2%}")
    flags = a.loc[a["dy_bound"] != "", "dy_bound"].str.split(",").explode().value_counts() / n
    log("  DY 贴边界明细（占全部股票-日）：" + "、".join(f"{k} {v:.2%}" for k, v in flags.head(8).items()))
    log(f"  ℓ_DY ≥ ℓ_EKOP 的比例 {(d_ll >= 0).mean():.4%}，ℓ_DY < ℓ_EKOP − 1e-4 的 {(d_ll < -1e-4).sum()} 个；"
        f"似然比 2(ℓ_DY−ℓ_EKOP) 中位数 {a['lr_stat'].median():.1f}")
    cal = pd.DatetimeIndex(sorted(p["date"].unique()))
    start = cal[cal >= pd.Timestamp(BACKTEST_START)][0]
    u0 = set(p.loc[p["date"] == start, "code"])
    have = set(a.loc[(a["date"] == start) & a["adjpin"].notna(), "code"])
    log(f"  {start:%Y-%m-%d} 覆盖率 {len(have & u0) / len(u0):.1%}（{len(have & u0)}/{len(u0)}；文档预期约 89%）")
    bt = a[a["date"] >= start]
    univ = p[p["date"] >= start].groupby("date").size()
    cov = bt.groupby("date").size().reindex(univ.index).fillna(0) / univ
    log(f"  回测期覆盖率：最低 {cov.min():.1%}、中位数 {cov.median():.1%}（文档 87.7%、93.3%）")
    for col in ["pin", "adjpin", "psos"]:
        v = a[col]
        log(f"  {col}_dt 全部股票-日：中位数 {v.median():.4f}，P5–P95 {v.quantile(.05):.4f}–{v.quantile(.95):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="1,2,3,4")
    ap.add_argument("--workers", type=int, default=max(1, min(60, (os.cpu_count() or 2) - 2)))
    args = ap.parse_args()
    parts = {int(x) for x in args.parts.split(",")}
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = load_pin_data()
    if 1 in parts:
        part1abc(p)
        part1d(args.workers)
    if 2 in parts:
        part2(p, args.workers)
    if 3 in parts:
        part3(p)
    if 4 in parts:
        part4(p)
    log(f"验证完成，用时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
