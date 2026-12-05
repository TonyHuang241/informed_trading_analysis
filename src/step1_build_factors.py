# -*- coding: utf-8 -*-
"""
第 1 步：因子构造。

运行（项目根目录）：
    .venv\\Scripts\\python.exe src\\step1_build_factors.py [--workers N] [--force-pin] [--force-dpin]

输出（factors/ 下每个因子一个 parquet，长表 date, code, value）：
    volatility, size, mom_1m, mom_3m, mom_12m, pin, dpin_base, dpin_disp, dpin_size
中间结果（cache/ 下）：
    cache/pin/<code>.parquet     每只股票逐日的 EKOP 参数 α, δ, μ, εb, εs、PIN、对数似然等（断点续算缓存）
    cache/pin_params.parquet     全部股票的 PIN 参数汇总（诊断用，不作为因子）
    cache/dpin_daily.parquet     DPIN 三个指标的**日度原始值**（未做 20 日平滑）
    cache/universe.parquet       每日股票池

时序原则：t 日的因子值只使用 t 日收盘时已知的信息。
    * 行情类因子：窗口为截至 t 日（含）的过去 N 个交易日；
    * PIN：用截至 t 日（含）的过去 60 个交易日的 (B, S) 做极大似然估计，每天重估；
    * DPIN：t 日的未预期收益来自用截至 t 日（含）过去 60 个交易日的 bar 拟合的回归，
      只取 t 日 16 个 bar 的残差；不做全样本回归。
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CACHE_DIR, DPIN_CR_BARS, DPIN_N_LAGS, DPIN_REG_MIN_OBS, DPIN_REG_WINDOW,
    DPIN_SMOOTH, DPIN_SMOOTH_MINP, FACTOR_DIR, MOM_MINP_RATIO, MOM_WINDOWS, N_BARS,
    PIN_MIN_OBS, PIN_WINDOW, SIZE_MINP, SIZE_WINDOW, VOL_MINP, VOL_WINDOW,
    load_daily_prices, load_dpin_data, load_pin_data, log, price_panels, save_factor,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

PIN_CACHE_VERSION = "v2"


# ============================================================================
# 一、行情类因子：波动率、规模、动量
# ============================================================================
def build_price_factors(codes, first_date: pd.Timestamp) -> None:
    log("行情类因子：读取日度行情 ...")
    # 需要 t 之前 252 个交易日的历史：从 first_date 往前约 1.5 年开始读
    start = (first_date - pd.Timedelta(days=550)).strftime("%Y%m%d")
    px = load_daily_prices(codes, start=start)
    pan = price_panels(px)
    ret, mkcap = pan["ret"], pan["mkcap"]
    log(f"  行情宽表：{ret.shape[0]} 个交易日 × {ret.shape[1]} 只股票，"
        f"{ret.index.min():%Y-%m-%d} ~ {ret.index.max():%Y-%m-%d}")

    out = {}
    # 1. 波动率：过去 252 个交易日（含 t）日收益率的标准差；停牌日收益为 NaN 不计入
    out["volatility"] = ret.rolling(VOL_WINDOW, min_periods=VOL_MINP).std()
    # 2. 规模：过去 252 个交易日（含 t）总市值的均值（原始值，分析时可取对数）
    out["size"] = mkcap.rolling(SIZE_WINDOW, min_periods=SIZE_MINP).mean()
    # 3. 动量：过去 N 个交易日（截至 t 日收盘）的累计复权收益 = exp(Σ ln(1+r)) − 1
    #    停牌日收益为 NaN 跳过；复牌首日收益已包含停牌期间涨跌，故累计收益不缺失
    lr = np.log1p(ret)
    for name, n in MOM_WINDOWS.items():
        out[name] = np.expm1(lr.rolling(n, min_periods=int(np.ceil(n * MOM_MINP_RATIO))).sum())

    for name, wide in out.items():
        wide = wide.loc[wide.index >= first_date]
        p = save_factor(name, wide)
        log(f"  已保存 {p.name}：非缺失 {int(wide.notna().sum().sum()):,} 个")


# ============================================================================
# 二、PIN：EKOP 模型滚动极大似然估计
# ============================================================================
#
# 模型（Easley, Kiefer, O'Hara & Paperman 1996；εb ≠ εs 依 Easley, Hvidkjaer & O'Hara 2002）：
#   以概率 1−α 无信息事件：B ~ Pois(εb), S ~ Pois(εs)
#   以概率 α(1−δ) 利好：   B ~ Pois(εb+μ), S ~ Pois(εs)
#   以概率 αδ    利空：    B ~ Pois(εb),   S ~ Pois(εs+μ)
#   PIN = αμ / (αμ + εb + εs)
#
# 数值稳定的对数似然（与 Lin & Ke 2011 的思路一致，用 log-sum-exp）：
#   记 base_t = −εb − εs + B_t ln εb + S_t ln εs（略去与参数无关的 −ln B_t! − ln S_t!）
#   l0 = ln(1−α)     + base_t
#   lg = ln(α(1−δ))  + base_t − μ + B_t [ln(εb+μ) − ln εb]
#   lb = ln(αδ)      + base_t − μ + S_t [ln(εs+μ) − ln εs]
#   ln L_t = logsumexp(l0, lg, lb)
# 成交笔数在数千量级，直接算 Poisson 概率会上溢/下溢，取对数后全部在安全范围内。
#
# 优化（似然面高度多峰：笔数数千时每天的后验几乎非 0 即 1，不同的“日分类”对应不同局部极值，
#   单一起点或热启动极易停在局部极值，并把局部极值逐日向后传递）：
#   参数 q = (α, δ, μ/s, εb/s, εs/s)，s = 窗口内 (B+S)/2 的均值作尺度化；
#   边界 α, δ ∈ [1e-8, 1−1e-8]，μ, εb, εs ≥ 1e-6·s；解析梯度。
#   初值：Yan & Zhang (2012) 网格（α, δ, γ ∈ {0.1, …, 0.9}，可行者 ≤125 组），先向量化计算各网格点似然，
#     **每天**都取似然最好的 N_GRID_TOP 组作冷启动初值，另加前一交易日最优解（热启动），全部分别优化。
#   第一阶段：所有初值**同时**做带边界的投影 BFGS（拟牛顿 + 投影 Armijo 线搜索，与 L-BFGS-B 同在 q 空间），
#     以 numpy 批量向量化计算，比逐个调用 scipy 快约 4 倍；抽样核对显示其找到的最优值与
#     “scipy L-BFGS-B 从全部网格点出发”一致。
#   第二阶段：对似然最好的 N_POLISH 个不同解用 scipy L-BFGS-B 精修并确认收敛，取似然最大者。
#   保护机制：若结果未收敛，或 PIN 与前一交易日相差超过 PIN_JUMP_TOL，则用**全部**网格点重估一次，
#     取似然更大者（缓存中 full_grid_refit 列标记是否触发）。
#   目标函数中加回 −ln B! − ln S!（常数），使平均负对数似然为 O(10) 量级，收敛判据更合理；
#   缓存中的 loglik 为完整对数似然。

PIN_LB = np.array([1e-8, 1e-8, 1e-6, 1e-6, 1e-6])
PIN_UB = np.array([1 - 1e-8, 1 - 1e-8, np.inf, np.inf, np.inf])
_UB_FINITE = np.where(np.isinf(PIN_UB), 1e6, PIN_UB)
_BOUNDS = list(zip(PIN_LB, [None if np.isinf(u) else u for u in PIN_UB]))
_YZ = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
N_GRID_TOP = 25         # 每天冷启动的网格初值个数（按初始似然排序取前 25）
N_GRID_TOP_COLD = None  # 若设为整数则覆盖 N_GRID_TOP（如 125 = 全部网格点；供核查脚本使用）
N_POLISH = 2            # 第二阶段精修的候选解个数
PIN_JUMP_TOL = 0.02     # 与前一日 PIN 相差超过该值则触发全网格重估
BQN_MAX_ITER, BQN_PGTOL = 300, 1e-8
LBFGS_OPTS = {"maxiter": 500, "ftol": 1e-13, "gtol": 1e-9}


def _nll_scaled(q, B, S, sc, c=0.0):
    """q = (α, δ, μ/sc, εb/sc, εs/sc)；返回平均负对数似然（+常数 c）与对 q 的梯度。

    以无信息事件为基准改写：ln L_t = l0_t + ln(1 + e^{u_g,t} + e^{u_b,t})，
      u_g = ln(α(1−δ)/(1−α)) − μ + B_t ln(1+μ/εb)，u_b = ln(αδ/(1−α)) − μ + S_t ln(1+μ/εs)，
      Σ_t l0_t = n ln(1−α) − n(εb+εs) + ln εb ΣB + ln εs ΣS（只需标量运算）。
    """
    a, d = float(q[0]), float(q[1])
    mu, eb, es = float(q[2]) * sc, float(q[3]) * sc, float(q[4]) * sc
    n = B.shape[0]
    sB, sS = B.sum(), S.sum()
    ln1a = math.log1p(-a)
    lrb, lrs = math.log1p(mu / eb), math.log1p(mu / es)
    ug = (math.log(a) + math.log1p(-d) - ln1a - mu) + B * lrb
    ub = (math.log(a) + math.log(d) - ln1a - mu) + S * lrs
    m = np.maximum(np.maximum(ug, ub), 0.0)
    e0, eg, ebb = np.exp(-m), np.exp(ug - m), np.exp(ub - m)
    tot = e0 + eg + ebb
    ll = (n * ln1a - n * (eb + es) + math.log(eb) * sB + math.log(es) * sS
          + m.sum() + np.log(tot).sum())
    wg, wb = eg / tot, ebb / tot                     # 利好 / 利空事件的后验概率
    swg, swb = wg.sum(), wb.sum()
    sw0 = n - swg - swb
    swgB, swbS = wg @ B, wb @ S
    g = np.array([
        -sw0 / (1 - a) + (swg + swb) / a,
        swb / d - swg / (1 - d),
        (swgB / (eb + mu) - swg + swbS / (es + mu) - swb) * sc,
        ((sB - swgB) / eb + swgB / (eb + mu) - n) * sc,
        ((sS - swbS) / es + swbS / (es + mu) - n) * sc,
    ])
    return -ll / n + c, -g / n


def _nll_grid(Q, B, S, sc):
    """在多组参数 Q (K×5) 上向量化计算平均负对数似然（用于挑选初值）。"""
    a, d = Q[:, 0:1], Q[:, 1:2]
    mu, eb, es = Q[:, 2:3] * sc, Q[:, 3:4] * sc, Q[:, 4:5] * sc
    lnb, lns = np.log(eb), np.log(es)
    base = -eb - es + B * lnb + S * lns
    l0 = np.log1p(-a) + base
    lg = np.log(a * (1 - d)) + base - mu + B * (np.log(eb + mu) - lnb)
    lb = np.log(a * d) + base - mu + S * (np.log(es + mu) - lns)
    m = np.maximum(np.maximum(l0, lg), lb)
    ll = m + np.log(np.exp(l0 - m) + np.exp(lg - m) + np.exp(lb - m))
    return -ll.mean(axis=1)


def _yz_grid(B, S, sc):
    """Yan & Zhang (2012) 初值网格：给定 α, δ, γ，
    εb = γ·E[B]，μ = (E[B] − εb) / (α(1−δ))，εs = E[S] − αδμ，要求 εs > 0。"""
    EB, ES = B.mean(), S.mean()
    rows = []
    for a in _YZ:
        for d in _YZ:
            for g in _YZ:
                eb = g * EB
                mu = (EB - eb) / (a * (1 - d))
                es = ES - a * d * mu
                if es > 0 and mu > 0:
                    rows.append((a, d, mu / sc, eb / sc, es / sc))
    if not rows:   # 极端情形下的兜底初值
        rows.append((0.5, 0.5, 0.5 * (EB + ES) / sc / 2, 0.75 * EB / sc, 0.75 * ES / sc))
    return np.clip(np.array(rows), PIN_LB, _UB_FINITE)


def _fg_batch(Q, B, S, sc, c):
    """_nll_scaled 的批量版本：Q 为 K×5（尺度化参数），返回 (K,) 目标值与 K×5 梯度。"""
    n = B.shape[0]
    a, d = Q[:, 0], Q[:, 1]
    mu, eb, es = Q[:, 2] * sc, Q[:, 3] * sc, Q[:, 4] * sc
    sB, sS = B.sum(), S.sum()
    ln1a = np.log1p(-a)
    lrb, lrs = np.log1p(mu / eb), np.log1p(mu / es)
    ug = (np.log(a) + np.log1p(-d) - ln1a - mu)[:, None] + B[None, :] * lrb[:, None]
    ub = (np.log(a) + np.log(d) - ln1a - mu)[:, None] + S[None, :] * lrs[:, None]
    m = np.maximum(np.maximum(ug, ub), 0.0)
    e0, eg, ebb = np.exp(-m), np.exp(ug - m), np.exp(ub - m)
    tot = e0 + eg + ebb
    ll = (n * ln1a - n * (eb + es) + np.log(eb) * sB + np.log(es) * sS
          + m.sum(axis=1) + np.log(tot).sum(axis=1))
    wg, wb = eg / tot, ebb / tot
    swg, swb = wg.sum(axis=1), wb.sum(axis=1)
    sw0 = n - swg - swb
    swgB, swbS = wg @ B, wb @ S
    g = np.stack([
        -sw0 / (1 - a) + (swg + swb) / a,
        swb / d - swg / (1 - d),
        (swgB / (eb + mu) - swg + swbS / (es + mu) - swb) * sc,
        ((sB - swgB) / eb + swgB / (eb + mu) - n) * sc,
        ((sS - swbS) / es + swbS / (es + mu) - n) * sc,
    ], axis=1)
    return -ll / n + c, -g / n


def _proj_grad(Q, G):
    """投影梯度：处于边界且梯度指向可行域外的分量置 0；同时返回这些“固定”分量的掩码。"""
    fixed = ((Q <= PIN_LB * (1 + 1e-9)) & (G > 0)) | ((Q >= _UB_FINITE - 1e-12) & (G < 0))
    return np.where(fixed, 0.0, G), fixed


def _bqn_batch(Q0, B, S, sc, c):
    """K 组初值同时做带边界的投影 BFGS（逆 Hessian 近似 + 投影回溯 Armijo 线搜索）。

    首步沿负投影梯度、步长使位移为单位长度（与 L-BFGS-B 的首步一致）；首次更新前按
    sᵀy / yᵀy 缩放初始逆 Hessian（Nocedal & Wright 式 6.20）。返回各初值的终点与目标值。
    """
    Q = np.clip(np.array(Q0, dtype=float), PIN_LB, _UB_FINITE)
    K = len(Q)
    F, G = _fg_batch(Q, B, S, sc, c)
    Hinv = np.repeat(np.eye(5)[None], K, axis=0)
    eye = np.eye(5)[None]
    active = np.ones(K, bool)
    first = np.ones(K, bool)
    stall = np.zeros(K, int)
    for _ in range(BQN_MAX_ITER):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        pg, fixed = _proj_grad(Q[idx], G[idx])
        conv = np.abs(pg).max(axis=1) < BQN_PGTOL
        active[idx[conv]] = False
        idx, pg, fixed = idx[~conv], pg[~conv], fixed[~conv]
        if idx.size == 0:
            break
        q, f, g, H = Q[idx], F[idx], G[idx], Hinv[idx]
        free = ~fixed
        p = -np.einsum("kij,kj->ki", H * free[:, :, None] * free[:, None, :], pg)
        bad = np.einsum("ki,ki->k", p, pg) >= 0          # 非下降方向：重置为最速下降
        if bad.any():
            p[bad] = -pg[bad]
            H[bad] = np.eye(5)
        t = np.ones(len(idx))
        fi = first[idx]
        t[fi] = 1.0 / np.maximum(np.linalg.norm(p[fi], axis=1), 1e-12)
        done = np.zeros(len(idx), bool)
        qn, fn, gn = q.copy(), f.copy(), g.copy()
        for _ls in range(40):                              # 投影回溯线搜索
            todo = np.flatnonzero(~done)
            if todo.size == 0:
                break
            trial = np.clip(q[todo] + t[todo, None] * p[todo], PIN_LB, _UB_FINITE)
            ft, gt = _fg_batch(trial, B, S, sc, c)
            dec = np.einsum("ki,ki->k", g[todo], trial - q[todo])
            okk = np.isfinite(ft) & (ft <= f[todo] + 1e-4 * dec)
            sel = todo[okk]
            qn[sel], fn[sel], gn[sel] = trial[okk], ft[okk], gt[okk]
            done[sel] = True
            t[todo[~okk]] *= 0.5
        s, y = qn - q, gn - g
        sy = np.einsum("ki,ki->k", s, y)
        upd = done & (sy > 1e-14)
        if upd.any():
            Hu, su, yu, syu = H[upd], s[upd], y[upd], sy[upd]
            f1 = first[idx][upd]
            if f1.any():
                gam = syu[f1] / np.einsum("ki,ki->k", yu[f1], yu[f1])
                Hu[f1] = eye * gam[:, None, None]
            rho = 1.0 / syu
            V = eye - rho[:, None, None] * su[:, :, None] * yu[:, None, :]
            Hu = np.einsum("kij,kjl,kml->kim", V, Hu, V) + rho[:, None, None] * su[:, :, None] * su[:, None, :]
            H[upd] = Hu
        rel = (f - fn) / np.maximum(np.maximum(np.abs(f), np.abs(fn)), 1.0)
        stall[idx] = np.where(rel < 1e-14, stall[idx] + 1, 0)
        Q[idx], F[idx], G[idx], Hinv[idx] = qn, fn, gn, H
        first[idx[done]] = False
        active[idx[~done]] = False                         # 线搜索失败：停止该初值
        active[idx[stall[idx] >= 3]] = False               # 连续 3 步无下降：停止
    return Q, F


def estimate_pin_window(B, S, warm=None, full_grid=False, extra=None):
    """对一个窗口做多起点 MLE。

    返回 (参数原始尺度 [α,δ,μ,εb,εs], 平均负对数似然（与 _nll_scaled 默认口径一致，不含常数）,
          是否收敛, 尺度化最优解 q)。
    full_grid=True 时用全部网格点作初值；extra 为额外初值列表（尺度化 q）。
    """
    sc = max((B.mean() + S.mean()) / 2.0, 1.0)
    c = float(np.mean(gammaln(B + 1) + gammaln(S + 1)))
    grid = _yz_grid(B, S, sc)
    f_grid = _nll_grid(grid, B[None, :], S[None, :], sc)
    k = len(grid) if full_grid else (N_GRID_TOP_COLD or N_GRID_TOP)
    starts = [grid[i] for i in np.argsort(f_grid)[:k]]
    starts += ([warm] if warm is not None else []) + list(extra or [])
    # 第一阶段：全部初值批量投影 BFGS
    Qend, Fend = _bqn_batch(np.array(starts), B, S, sc, c)
    # 第二阶段：取最好的 N_POLISH 个不同解，scipy L-BFGS-B 精修
    cand, seen = [], []
    for i in np.argsort(np.where(np.isfinite(Fend), Fend, np.inf)):
        if not np.isfinite(Fend[i]) or any(abs(Fend[i] - f) < 1e-10 for f in seen):
            continue
        cand.append(Qend[i])
        seen.append(Fend[i])
        if len(cand) >= N_POLISH:
            break
    best = None
    for x0 in cand:
        res = minimize(_nll_scaled, np.clip(x0, PIN_LB, _UB_FINITE), args=(B, S, sc, c), jac=True,
                       method="L-BFGS-B", bounds=_BOUNDS, options=LBFGS_OPTS)
        if np.isfinite(res.fun) and (best is None or res.fun < best.fun):
            best = res
    q = best.x
    # 收敛判据：L-BFGS-B 报告收敛，或投影梯度足够小。起点已在最优点时 L-BFGS-B 的线搜索会因
    # 浮点精度报 ABNORMAL；笔数数千时似然曲率很大（∂²/∂q² ~ 10³），梯度的数值噪声底约 1e-5，
    # 投影梯度 < 1e-3 对应的似然损失 < 1e-9，可视为已收敛。
    gq = best.jac
    pg = np.where(((q <= PIN_LB * (1 + 1e-6)) & (gq > 0)) | ((q >= _UB_FINITE - 1e-9) & (gq < 0)), 0.0, gq)
    ok = bool(best.success) or float(np.abs(pg).max()) < 1e-3
    params = np.array([q[0], q[1], q[2] * sc, q[3] * sc, q[4] * sc])
    return params, best.fun - c, ok, q


def _pin_of(params) -> float:
    a, d, mu, eb, es = params
    return a * mu / (a * mu + eb + es)


def pin_worker(code: str, pos: np.ndarray, B: np.ndarray, S: np.ndarray, dates: np.ndarray):
    """单只股票逐日滚动估计。pos 为该股各观测在全局交易日历中的序号（升序）。"""
    out = []
    warm, prev_pin = None, None
    Bf, Sf = B.astype(float), S.astype(float)
    for i in range(len(pos)):
        lo = pos[i] - PIN_WINDOW + 1                     # 窗口：[t−59, t]（含 t）
        j0 = np.searchsorted(pos, lo, side="left")
        n = i + 1 - j0
        if n < PIN_MIN_OBS:
            continue
        b, s = Bf[j0:i + 1], Sf[j0:i + 1]
        params, fval, ok, q = estimate_pin_window(b, s, warm)
        pin = _pin_of(params)
        refit = (not ok) or (prev_pin is not None and abs(pin - prev_pin) > PIN_JUMP_TOL)
        if refit:
            # 保护机制：用全部网格点重估（当前解作为额外初值），取似然更大者
            p2, f2, ok2, q2 = estimate_pin_window(b, s, warm, full_grid=True, extra=[q])
            if f2 < fval:
                params, fval, ok, q = p2, f2, ok2, q2
            else:
                ok = ok or ok2
            pin = _pin_of(params)
        warm, prev_pin = q, pin
        c = float(np.mean(gammaln(b + 1) + gammaln(s + 1)))
        a, d, mu, eb, es = params
        out.append((dates[i], a, d, mu, eb, es, pin, -(fval + c) * n, n, ok, refit))
    df = pd.DataFrame(out, columns=["date", "alpha", "delta", "mu", "eps_b", "eps_s",
                                    "pin", "loglik", "n_obs", "converged", "full_grid_refit"])
    df.insert(1, "code", code)
    return code, df


def build_pin(pin_data: pd.DataFrame, calendar: pd.DatetimeIndex, workers: int, force: bool) -> None:
    cache = CACHE_DIR / "pin"
    cache.mkdir(parents=True, exist_ok=True)
    cal_pos = pd.Series(np.arange(len(calendar)), index=calendar)
    tasks, results = [], []
    for code, g in pin_data.groupby("code", sort=True):
        g = g.sort_values("date")
        sig = (f"{PIN_CACHE_VERSION}_{PIN_WINDOW}_{PIN_MIN_OBS}_{len(g)}_"
               f"{g['date'].iloc[-1]:%Y%m%d}_{int(g['B'].sum())}_{int(g['S'].sum())}")
        f = cache / f"{code}.parquet"
        fsig = f.with_suffix(".sig")      # 旁路签名文件：输入数据或参数变化时自动重估
        if not force and f.exists() and fsig.exists() and fsig.read_text() == sig:
            results.append(pd.read_parquet(f))
            continue
        tasks.append((code, cal_pos.loc[g["date"]].to_numpy(), g["B"].to_numpy(),
                      g["S"].to_numpy(), g["date"].to_numpy(), sig, f))
    log(f"PIN：{len(results)} 只股票命中缓存，{len(tasks)} 只待估计（进程数 {workers}）")
    t0 = time.time()
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(pin_worker, c, p, b, s, d): (sig, f)
                    for c, p, b, s, d, sig, f in tasks}
            for k, fu in enumerate(as_completed(futs), 1):
                sig, f = futs[fu]
                code, df = fu.result()
                df.to_parquet(f, index=False)
                f.with_suffix(".sig").write_text(sig)
                results.append(df)
                if k % 25 == 0 or k == len(tasks):
                    log(f"  PIN 估计进度 {k}/{len(tasks)}（{time.time() - t0:.0f}s）")
    allp = pd.concat(results, ignore_index=True).sort_values(["date", "code"])
    allp.to_parquet(CACHE_DIR / "pin_params.parquet", index=False)
    wide = allp.pivot(index="date", columns="code", values="pin")
    p = save_factor("pin", wide)
    log(f"  已保存 {p.name}：{len(allp):,} 个股票-日；未收敛比例 {1 - allp['converged'].mean():.2%}；"
        f"触发全网格重估比例 {allp['full_grid_refit'].mean():.2%}；"
        f"PIN 中位数 {allp['pin'].median():.3f}，P5–P95 {allp['pin'].quantile(.05):.3f}–"
        f"{allp['pin'].quantile(.95):.3f}")


# ============================================================================
# 三、DPIN：滚动回归取未预期收益
# ============================================================================
#
# bar 收益：R_j = ln ClosePx_j − ln ClosePx_{j−1}（无报价数据，用 bar 末笔成交价代替中间价）；
#   每日第一个 bar 用 ln(ClosePx/OpenPx)，即只取开盘后 15 分钟内的变动，**剔除隔夜跳空**
#   （隔夜收益包含大量非交易时段信息，若计入会使首 bar 的残差被隔夜跳空主导）。
#   若当日前一个 bar 缺失，则 R_j 记为缺失。
# 回归：R_j = γ0 + Σ γ1k·周二~周五哑变量 + Σ γ2k·第 2~16 个 bar 哑变量（去掉第 1 个，避免与截距共线）
#            + Σ_{k=1..12} γ3k·R_{j−k} + ε_j     （滞后项可跨日，均为历史 bar）
# 无未来函数：对每个交易日 t，只用 [t−59, t] 这 60 个交易日的 bar 拟合，取 t 日 16 个 bar 的残差。
#   实现上按日累积 X'X 与 X'y，再用累计和做 60 日滚动，逐日解 32×32 的正规方程（批量求解）。
# 指标：
#   DPIN_BASE_j = NB/NT·1(ε<0) + NS/NT·1(ε>0)，NT=0 记缺失；
#   DPIN_DISP_j = DPIN_BASE_j·1(CR_j<0)，CR_j = 前 10 个 bar（j−10..j−1）R 之和（需 10 个均有效）；
#   DPIN_SIZE_j = DPIN_BASE_j·LT_j。
#   日度值 = 当日有效 bar 的均值；最终因子 = 日度值的 20 日滚动均值（至少 15 个有效日）。

N_REG = 1 + 4 + (N_BARS - 1) + DPIN_N_LAGS     # 32 个回归系数


def dpin_worker(code: str, day_pos: np.ndarray, bar: np.ndarray, weekday_cal: np.ndarray,
                cols: dict[str, np.ndarray]):
    """单只股票：返回逐日 (day_pos, base, disp, size, n_bars_valid)。"""
    D = len(weekday_cal)
    grid = {k: np.full((D, N_BARS), np.nan) for k in cols}
    for k, v in cols.items():
        grid[k][day_pos, bar] = v
    C = np.where(grid["ClosePx"] > 0, grid["ClosePx"], np.nan)
    O = np.where(grid["OpenPx"] > 0, grid["OpenPx"], np.nan)
    lnC = np.log(C)
    R = np.full((D, N_BARS), np.nan)
    R[:, 0] = lnC[:, 0] - np.log(O[:, 0])          # 首 bar：剔除隔夜跳空
    R[:, 1:] = lnC[:, 1:] - lnC[:, :-1]
    r = R.reshape(-1)                                # 按时间顺序展开（跨日连续）
    T = r.shape[0]

    # 设计矩阵 X（T × 32）
    X = np.zeros((T, N_REG))
    X[:, 0] = 1.0
    wd = np.repeat(weekday_cal, N_BARS)              # 0=周一 … 4=周五
    for k in range(1, 5):
        X[:, k] = (wd == k)
    bidx = np.tile(np.arange(N_BARS), D)
    for k in range(1, N_BARS):
        X[:, 4 + k] = (bidx == k)
    for k in range(1, DPIN_N_LAGS + 1):
        X[k:, 4 + N_BARS - 1 + k] = r[:-k]
        X[:k, 4 + N_BARS - 1 + k] = np.nan
    valid = np.isfinite(r) & np.isfinite(X).all(axis=1)
    Xv = np.where(valid[:, None], X, 0.0)
    yv = np.where(valid, r, 0.0)

    # 按日累积 X'X、X'y，60 日滚动和
    Xd = Xv.reshape(D, N_BARS, N_REG)
    yd = yv.reshape(D, N_BARS)
    XtX = np.einsum("dbi,dbj->dij", Xd, Xd)
    Xty = np.einsum("dbi,db->di", Xd, yd)
    cnt = valid.reshape(D, N_BARS).sum(axis=1)
    cXtX = np.concatenate([np.zeros((1, N_REG, N_REG)), np.cumsum(XtX, axis=0)])
    cXty = np.concatenate([np.zeros((1, N_REG)), np.cumsum(Xty, axis=0)])
    ccnt = np.concatenate([[0], np.cumsum(cnt)])
    t_idx = np.arange(D)
    lo = np.maximum(t_idx - DPIN_REG_WINDOW + 1, 0)
    wXtX = cXtX[t_idx + 1] - cXtX[lo]                # 窗口 [t−59, t]
    wXty = cXty[t_idx + 1] - cXty[lo]
    wcnt = ccnt[t_idx + 1] - ccnt[lo]

    has_today = np.zeros(D, bool)
    has_today[np.unique(day_pos)] = True
    fit = (wcnt >= DPIN_REG_MIN_OBS) & has_today & (cnt > 0)
    eps = np.full((D, N_BARS), np.nan)
    if fit.any():
        A = wXtX[fit]
        ridge = 1e-10 * np.trace(A, axis1=1, axis2=2)[:, None, None] * np.eye(N_REG)
        beta = np.linalg.solve(A + ridge, wXty[fit][..., None])[..., 0]   # (n_fit, 32)
        Xt = X.reshape(D, N_BARS, N_REG)[fit]
        e = R[fit] - np.einsum("dbi,di->db", np.nan_to_num(Xt), beta)
        e[~valid.reshape(D, N_BARS)[fit]] = np.nan
        eps[fit] = e

    NT = np.where(grid["NT"] > 0, grid["NT"], np.nan)
    base = grid["NB"] / NT * (eps < 0) + grid["NS"] / NT * (eps > 0)
    base[~np.isfinite(eps) | ~np.isfinite(NT)] = np.nan
    CR = pd.Series(r).rolling(DPIN_CR_BARS, min_periods=DPIN_CR_BARS).sum().shift(1).to_numpy()
    CR = CR.reshape(D, N_BARS)
    disp = base * (CR < 0)
    disp[~np.isfinite(CR)] = np.nan
    size = base * grid["LT"]

    def dmean(a):
        n = np.isfinite(a).sum(axis=1)
        return np.where(n > 0, np.nansum(a, axis=1) / np.maximum(n, 1), np.nan), n

    b_d, nb = dmean(base)
    d_d, _ = dmean(disp)
    s_d, _ = dmean(size)
    keep = np.isfinite(b_d)
    return code, pd.DataFrame({"day": t_idx[keep], "dpin_base": b_d[keep], "dpin_disp": d_d[keep],
                               "dpin_size": s_d[keep], "n_bars": nb[keep]})


def universe_mask(calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """当日出现在 DPIN bar 数据中的股票-日（布尔宽表）。"""
    u = pd.read_parquet(CACHE_DIR / "dpin_present.parquet")
    u = u.assign(v=True).pivot(index="date", columns="code", values="v")
    return u.reindex(calendar).fillna(False).astype(bool)


def build_dpin(calendar: pd.DatetimeIndex, workers: int, force: bool) -> None:
    daily_path = CACHE_DIR / "dpin_daily.parquet"
    if daily_path.exists() and not force:
        log("DPIN：使用缓存的日度值 cache/dpin_daily.parquet（--force-dpin 可重算）")
        daily = pd.read_parquet(daily_path)
    else:
        log("DPIN：读取 15 分钟 bar ...")
        bars = load_dpin_data()
        log(f"  共 {len(bars):,} 行，{bars['code'].nunique()} 只股票")
        bars[["date", "code"]].drop_duplicates().to_parquet(CACHE_DIR / "dpin_present.parquet", index=False)
        # 核对 LT：Vol > 当日该股各 bar 成交量中位数（按实际存在的 bar）
        med = bars.groupby(["code", "date"])["Vol"].transform("median")
        lt_re = (bars["Vol"] > med).astype(int)
        n_bad = int((lt_re != bars["LT"]).sum())
        if n_bad:
            log(f"  LT 与定义不一致 {n_bad} 行，改用重算值")
            bars["LT"] = lt_re
        else:
            log("  LT 与定义（Vol > 当日 bar 成交量中位数）完全一致")
        cal_pos = pd.Series(np.arange(len(calendar)), index=calendar)
        bars["day"] = cal_pos.reindex(bars["date"]).to_numpy()
        if bars["day"].isna().any():
            raise SystemExit("DPIN 数据中存在不在交易日历内的日期")
        weekday_cal = calendar.day_of_week.to_numpy()
        cols = ["NB", "NS", "NT", "Vol", "OpenPx", "ClosePx", "LT"]
        res = []
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = []
            for code, g in bars.groupby("code", sort=True):
                futs.append(ex.submit(dpin_worker, code, g["day"].to_numpy().astype(int),
                                      g["bar_idx"].to_numpy(), weekday_cal,
                                      {c: g[c].to_numpy(dtype=float) for c in cols}))
            for fu in as_completed(futs):
                code, df = fu.result()
                df.insert(0, "code", code)
                res.append(df)
        daily = pd.concat(res, ignore_index=True)
        daily["date"] = calendar[daily["day"].to_numpy()]
        daily = daily.drop(columns="day")[["date", "code", "dpin_base", "dpin_disp", "dpin_size", "n_bars"]]
        daily = daily.sort_values(["date", "code"]).reset_index(drop=True)
        daily.to_parquet(daily_path, index=False)
        log(f"  DPIN 日度值完成：{len(daily):,} 个股票-日（{time.time() - t0:.0f}s）")

    # 只在当日有 bar 数据（当日在股票池内）的股票-日输出因子值，避免停牌/调出后沿用旧值
    present = universe_mask(calendar)
    for name in ["dpin_base", "dpin_disp", "dpin_size"]:
        w = daily.pivot(index="date", columns="code", values=name).reindex(calendar)
        # 最终因子：截至 t 日（含）20 个交易日的日度值滚动均值
        f = w.rolling(DPIN_SMOOTH, min_periods=DPIN_SMOOTH_MINP).mean()
        f = f.where(present.reindex(index=f.index, columns=f.columns, fill_value=False))
        p = save_factor(name, f)
        v = f.stack().dropna()
        log(f"  已保存 {p.name}：非缺失 {len(v):,}；范围 [{v.min():.3f}, {v.max():.3f}]，中位数 {v.median():.3f}")


# ============================================================================
# 主程序
# ============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="第 1 步：因子构造")
    ap.add_argument("--workers", type=int, default=max(1, min(60, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--force-pin", action="store_true", help="忽略 PIN 缓存，全部重估")
    ap.add_argument("--force-dpin", action="store_true", help="忽略 DPIN 日度缓存，全部重算")
    args = ap.parse_args()
    t_start = time.time()
    FACTOR_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    log("读取 PIN 日度买卖笔数 ...")
    pin = load_pin_data()
    calendar = pd.DatetimeIndex(sorted(pin["date"].unique()))
    codes = sorted(pin["code"].unique())
    log(f"  {len(pin):,} 行，{len(codes)} 只股票，{len(calendar)} 个交易日 "
        f"({calendar[0]:%Y-%m-%d} ~ {calendar[-1]:%Y-%m-%d})")
    pin[["date", "code"]].to_parquet(CACHE_DIR / "universe.parquet", index=False)

    build_price_factors(codes, calendar[0])
    build_pin(pin, calendar, args.workers, args.force_pin)
    build_dpin(calendar, args.workers, args.force_dpin)
    log(f"第 1 步完成，总耗时 {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
