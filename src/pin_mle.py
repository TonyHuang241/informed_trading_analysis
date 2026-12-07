# -*- coding: utf-8 -*-
"""
PIN 类模型的极大似然估计：EKOP（PIN）与 Duarte & Young (2009)（AdjPIN / PSOS）。

被 step1_build_factors.py（滚动估计）与 verify_pin_mle.py（验证脚本）共用。内容：
    一、通用的批量投影 BFGS 优化器（任意维度，目标/梯度以回调传入）
    二、EKOP 模型：似然、解析梯度、Yan–Zhang 网格初值、estimate_pin_window、60 日旧版滚动
        （ekop_rolling，逐行为与重构前 step1 的 pin_worker 完全一致，供回归验证）
    三、DY 模型（9 参数，θ = θ′）：似然、解析梯度（单组 / 批量）、Ersan & Ghachem (2025)
        聚类初值、EKOP 嵌套初值、矩初值、estimate_dy_window、AdjPIN / PSOS、各日状态后验、模型隐含 corr(B,S)
    四、生产用的逐股滚动 worker（同一窗口先估 EKOP、再估 DY）

参数尺度化：强度类参数除以 sc = 窗口内 (B+S)/2 的均值（至少 1）；笔数 B、S 本身不做缩放。
目标函数为平均负对数似然；EKOP 与 DY 均在目标中加回常数 c = mean(ln B! + ln S!)，
使目标为 O(10) 量级，收敛判据（相对下降、投影梯度）更合理。

曝光项（去趋势版，docs/成交笔数去趋势流程.md 第 4.1、5 节）：似然、梯度、初值与估计函数都接受可选参数
x（长度 n 的正数数组，x_t = m_t / 窗口内 m 的均值）。传入时每个状态的买、卖强度都乘 x_t：
    ln Pois(B; xλ) = −xλ + B ln λ + B ln x − ln B!，
后两项与参数无关，并入常数 c = mean(ln B! + ln S! − (B+S) ln x)（见 ll_const），报告的对数似然仍是完整的。
梯度中强度参数的 Σ_t p_jt 换成 Σ_t p_jt·x_t，α、δ、θ 的梯度不变。初值用 B/x、S/x 计算。
不传 x（默认）时走原来的代码路径，数值结果与加入曝光项之前完全一致。
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import minimize
from scipy.special import gammaln

BQN_MAX_ITER, BQN_PGTOL = 300, 1e-8
LBFGS_OPTS = {"maxiter": 500, "ftol": 1e-13, "gtol": 1e-9}


# ============================================================================
# 一、通用批量投影 BFGS
# ============================================================================
def proj_grad(Q, G, lb, ub):
    """投影梯度：处于边界且梯度指向可行域外的分量置 0；同时返回这些“固定”分量的掩码。"""
    fixed = ((Q <= lb * (1 + 1e-9)) & (G > 0)) | ((Q >= ub - 1e-12) & (G < 0))
    return np.where(fixed, 0.0, G), fixed


def bqn_batch(Q0, fg, lb, ub, max_iter=BQN_MAX_ITER, pgtol=BQN_PGTOL):
    """K 组初值同时做带边界的投影 BFGS（逆 Hessian 近似 + 投影回溯 Armijo 线搜索）。

    Q0：K×p 初值；fg(Q) → (F (K,), G (K×p))；lb、ub：长度 p 的上下界（须有限）。
    首步沿负投影梯度、步长使位移为单位长度（与 L-BFGS-B 的首步一致）；首次更新前按
    sᵀy / yᵀy 缩放初始逆 Hessian（Nocedal & Wright 式 6.20）。返回各初值的终点与目标值。
    （由重构前 step1 中写死 5 维的 _bqn_batch 泛化而来，算法与停止规则不变。）
    """
    Q = np.clip(np.array(Q0, dtype=float), lb, ub)
    K, p_dim = Q.shape
    F, G = fg(Q)
    eye = np.eye(p_dim)[None]
    Hinv = np.repeat(eye, K, axis=0)
    active = np.ones(K, bool)
    first = np.ones(K, bool)
    stall = np.zeros(K, int)
    for _ in range(max_iter):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        pg, fixed = proj_grad(Q[idx], G[idx], lb, ub)
        conv = np.abs(pg).max(axis=1) < pgtol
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
            H[bad] = np.eye(p_dim)
        t = np.ones(len(idx))
        fi = first[idx]
        t[fi] = 1.0 / np.maximum(np.linalg.norm(p[fi], axis=1), 1e-12)
        done = np.zeros(len(idx), bool)
        qn, fn, gn = q.copy(), f.copy(), g.copy()
        for _ls in range(40):                              # 投影回溯线搜索
            todo = np.flatnonzero(~done)
            if todo.size == 0:
                break
            trial = np.clip(q[todo] + t[todo, None] * p[todo], lb, ub)
            ft, gt = fg(trial)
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


def _polish(starts_end, f_end, fun, lb, ub, bounds, n_polish):
    """第二阶段：取第一阶段目标值最好的 n_polish 个不同解，scipy L-BFGS-B 精修，返回最优 OptimizeResult。"""
    cand, seen = [], []
    for i in np.argsort(np.where(np.isfinite(f_end), f_end, np.inf)):
        if not np.isfinite(f_end[i]) or any(abs(f_end[i] - f) < 1e-10 for f in seen):
            continue
        cand.append(starts_end[i])
        seen.append(f_end[i])
        if len(cand) >= n_polish:
            break
    best = None
    for x0 in cand:
        res = minimize(fun, np.clip(x0, lb, ub), jac=True, method="L-BFGS-B", bounds=bounds,
                       options=LBFGS_OPTS)
        if np.isfinite(res.fun) and (best is None or res.fun < best.fun):
            best = res
    return best


def _converged(best, lb, ub):
    """收敛判据：L-BFGS-B 报告收敛，或投影梯度足够小。起点已在最优点时 L-BFGS-B 的线搜索会因
    浮点精度报 ABNORMAL；笔数数千时似然曲率很大（∂²/∂q² ~ 10³），梯度的数值噪声底约 1e-5，
    投影梯度 < 1e-3 对应的似然损失 < 1e-9，可视为已收敛。"""
    q, gq = best.x, best.jac
    pg = np.where(((q <= lb * (1 + 1e-6)) & (gq > 0)) | ((q >= ub - 1e-9) & (gq < 0)), 0.0, gq)
    return bool(best.success) or float(np.abs(pg).max()) < 1e-3


# ============================================================================
# 二、EKOP 模型
# ============================================================================
#
# 模型（Easley, Kiefer, O'Hara & Paperman 1996；εb ≠ εs 依 Easley, Hvidkjaer & O'Hara 2002）：
#   以概率 1−α 无信息事件：B ~ Pois(εb), S ~ Pois(εs)
#   以概率 α(1−δ) 利好：   B ~ Pois(εb+μ), S ~ Pois(εs)
#   以概率 αδ    利空：    B ~ Pois(εb),   S ~ Pois(εs+μ)
#   PIN = αμ / (αμ + εb + εs)
# 对数似然以无信息状态为基准做 log-sum-exp；参数 q = (α, δ, μ/sc, εb/sc, εs/sc)；
# 初值为 Yan & Zhang (2012) 网格中初始似然最好的 N_GRID_TOP 组 + 前日热启动；
# 第一阶段批量投影 BFGS，第二阶段 L-BFGS-B 精修最好的 N_POLISH 个不同解。

PIN_LB = np.array([1e-8, 1e-8, 1e-6, 1e-6, 1e-6])
PIN_UB = np.array([1 - 1e-8, 1 - 1e-8, np.inf, np.inf, np.inf])
_UB_FINITE = np.where(np.isinf(PIN_UB), 1e6, PIN_UB)
_BOUNDS = list(zip(PIN_LB, [None if np.isinf(u) else u for u in PIN_UB]))
_YZ = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
N_GRID_TOP = 25         # 每天冷启动的网格初值个数（按初始似然排序取前 25）
N_POLISH = 2            # 第二阶段精修的候选解个数
PIN_JUMP_TOL = 0.02     # 与前一日 PIN 相差超过该值则触发全网格重估


def ll_const(B, S, x=None) -> float:
    """似然中与参数无关的常数 c = mean(ln B! + ln S!)；带曝光 x 时为 mean(ln B! + ln S! − (B+S) ln x)。
    完整对数似然 = −(目标值（不含 c） + c)·n。"""
    if x is None:
        return float(np.mean(gammaln(B + 1) + gammaln(S + 1)))
    return float(np.mean(gammaln(B + 1) + gammaln(S + 1) - (B + S) * np.log(x)))


def _nll_scaled(q, B, S, sc, c=0.0, x=None):
    """q = (α, δ, μ/sc, εb/sc, εs/sc)；返回平均负对数似然（+常数 c）与对 q 的梯度。

    以无信息事件为基准改写：ln L_t = l0_t + ln(1 + e^{u_g,t} + e^{u_b,t})，
      u_g = ln(α(1−δ)/(1−α)) − μ + B_t ln(1+μ/εb)，u_b = ln(αδ/(1−α)) − μ + S_t ln(1+μ/εs)，
      Σ_t l0_t = n ln(1−α) − n(εb+εs) + ln εb ΣB + ln εs ΣS（只需标量运算）。
    带曝光 x 时 u 中的 −μ 换成 −x_t μ，Σ_t l0_t 中的 n(εb+εs) 换成 Σx·(εb+εs)。
    """
    a, d = float(q[0]), float(q[1])
    mu, eb, es = float(q[2]) * sc, float(q[3]) * sc, float(q[4]) * sc
    n = B.shape[0]
    sB, sS = B.sum(), S.sum()
    ln1a = math.log1p(-a)
    lrb, lrs = math.log1p(mu / eb), math.log1p(mu / es)
    if x is None:
        ug = (math.log(a) + math.log1p(-d) - ln1a - mu) + B * lrb
        ub = (math.log(a) + math.log(d) - ln1a - mu) + S * lrs
        sx = n
    else:
        ug = (math.log(a) + math.log1p(-d) - ln1a) - mu * x + B * lrb
        ub = (math.log(a) + math.log(d) - ln1a) - mu * x + S * lrs
        sx = x.sum()
    m = np.maximum(np.maximum(ug, ub), 0.0)
    e0, eg, ebb = np.exp(-m), np.exp(ug - m), np.exp(ub - m)
    tot = e0 + eg + ebb
    ll = (n * ln1a - sx * (eb + es) + math.log(eb) * sB + math.log(es) * sS
          + m.sum() + np.log(tot).sum())
    wg, wb = eg / tot, ebb / tot                     # 利好 / 利空事件的后验概率
    swg, swb = wg.sum(), wb.sum()
    sw0 = n - swg - swb
    swgB, swbS = wg @ B, wb @ S
    swgx, swbx = (swg, swb) if x is None else (wg @ x, wb @ x)
    g = np.array([
        -sw0 / (1 - a) + (swg + swb) / a,
        swb / d - swg / (1 - d),
        (swgB / (eb + mu) - swgx + swbS / (es + mu) - swbx) * sc,
        ((sB - swgB) / eb + swgB / (eb + mu) - sx) * sc,
        ((sS - swbS) / es + swbS / (es + mu) - sx) * sc,
    ])
    return -ll / n + c, -g / n


def _nll_grid(Q, B, S, sc, x=None):
    """在多组参数 Q (K×5) 上向量化计算平均负对数似然（用于挑选初值）。B、S（及曝光 x）为 1×n 行向量。"""
    a, d = Q[:, 0:1], Q[:, 1:2]
    mu, eb, es = Q[:, 2:3] * sc, Q[:, 3:4] * sc, Q[:, 4:5] * sc
    lnb, lns = np.log(eb), np.log(es)
    if x is None:
        base = -eb - es + B * lnb + S * lns
        mux = mu
    else:
        base = -(eb + es) * x + B * lnb + S * lns
        mux = mu * x
    l0 = np.log1p(-a) + base
    lg = np.log(a * (1 - d)) + base - mux + B * (np.log(eb + mu) - lnb)
    lb = np.log(a * d) + base - mux + S * (np.log(es + mu) - lns)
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


def _fg_batch(Q, B, S, sc, c, x=None):
    """_nll_scaled 的批量版本：Q 为 K×5（尺度化参数），返回 (K,) 目标值与 K×5 梯度。"""
    n = B.shape[0]
    a, d = Q[:, 0], Q[:, 1]
    mu, eb, es = Q[:, 2] * sc, Q[:, 3] * sc, Q[:, 4] * sc
    sB, sS = B.sum(), S.sum()
    ln1a = np.log1p(-a)
    lrb, lrs = np.log1p(mu / eb), np.log1p(mu / es)
    if x is None:
        ug = (np.log(a) + np.log1p(-d) - ln1a - mu)[:, None] + B[None, :] * lrb[:, None]
        ub = (np.log(a) + np.log(d) - ln1a - mu)[:, None] + S[None, :] * lrs[:, None]
        sx = n
    else:
        mux = mu[:, None] * x[None, :]
        ug = (np.log(a) + np.log1p(-d) - ln1a)[:, None] - mux + B[None, :] * lrb[:, None]
        ub = (np.log(a) + np.log(d) - ln1a)[:, None] - mux + S[None, :] * lrs[:, None]
        sx = x.sum()
    m = np.maximum(np.maximum(ug, ub), 0.0)
    e0, eg, ebb = np.exp(-m), np.exp(ug - m), np.exp(ub - m)
    tot = e0 + eg + ebb
    ll = (n * ln1a - sx * (eb + es) + np.log(eb) * sB + np.log(es) * sS
          + m.sum(axis=1) + np.log(tot).sum(axis=1))
    wg, wb = eg / tot, ebb / tot
    swg, swb = wg.sum(axis=1), wb.sum(axis=1)
    sw0 = n - swg - swb
    swgB, swbS = wg @ B, wb @ S
    swgx, swbx = (swg, swb) if x is None else (wg @ x, wb @ x)
    g = np.stack([
        -sw0 / (1 - a) + (swg + swb) / a,
        swb / d - swg / (1 - d),
        (swgB / (eb + mu) - swgx + swbS / (es + mu) - swbx) * sc,
        ((sB - swgB) / eb + swgB / (eb + mu) - sx) * sc,
        ((sS - swbS) / es + swbS / (es + mu) - sx) * sc,
    ], axis=1)
    return -ll / n + c, -g / n


def estimate_pin_window(B, S, warm=None, full_grid=False, extra=None, n_top=N_GRID_TOP, x=None):
    """对一个窗口做 EKOP 多起点 MLE（行为与重构前 step1 的同名函数一致）。

    返回 (参数原始尺度 [α,δ,μ,εb,εs], 平均负对数似然（不含常数 c）, 是否收敛, 尺度化最优解 q)。
    full_grid=True 时用全部网格点作初值；extra 为额外初值列表（尺度化 q）。
    x 为曝光（可选）：Yan–Zhang 网格用 B/x、S/x 的均值构造，网格排序与优化均用带曝光的似然；
    此时常数 c = ll_const(B, S, x)。
    """
    sc = max((B.mean() + S.mean()) / 2.0, 1.0)
    c = ll_const(B, S, x)
    if x is None:
        grid = _yz_grid(B, S, sc)
        f_grid = _nll_grid(grid, B[None, :], S[None, :], sc)
    else:
        grid = _yz_grid(B / x, S / x, sc)
        f_grid = _nll_grid(grid, B[None, :], S[None, :], sc, x[None, :])
    k = len(grid) if full_grid else n_top
    starts = [grid[i] for i in np.argsort(f_grid)[:k]]
    starts += ([warm] if warm is not None else []) + list(extra or [])
    Qend, Fend = bqn_batch(np.array(starts), lambda Q: _fg_batch(Q, B, S, sc, c, x), PIN_LB, _UB_FINITE)
    best = _polish(Qend, Fend, lambda q: _nll_scaled(q, B, S, sc, c, x), PIN_LB, _UB_FINITE, _BOUNDS, N_POLISH)
    q = best.x
    ok = _converged(best, PIN_LB, _UB_FINITE)
    params = np.array([q[0], q[1], q[2] * sc, q[3] * sc, q[4] * sc])
    return params, best.fun - c, ok, q


def pin_of(params) -> float:
    a, d, mu, eb, es = params
    return a * mu / (a * mu + eb + es)


def ekop_rolling(code, pos, B, S, dates, window, min_obs):
    """EKOP 单独滚动估计（逐行为与重构前 step1 的 pin_worker 完全一致；用于 60 日旧结果的回归验证）。"""
    out = []
    warm, prev_pin = None, None
    Bf, Sf = B.astype(float), S.astype(float)
    for i in range(len(pos)):
        lo = pos[i] - window + 1
        j0 = np.searchsorted(pos, lo, side="left")
        n = i + 1 - j0
        if n < min_obs:
            continue
        b, s = Bf[j0:i + 1], Sf[j0:i + 1]
        params, fval, ok, q = estimate_pin_window(b, s, warm)
        pin = pin_of(params)
        refit = (not ok) or (prev_pin is not None and abs(pin - prev_pin) > PIN_JUMP_TOL)
        if refit:
            p2, f2, ok2, q2 = estimate_pin_window(b, s, warm, full_grid=True, extra=[q])
            if f2 < fval:
                params, fval, ok, q = p2, f2, ok2, q2
            else:
                ok = ok or ok2
            pin = pin_of(params)
        warm, prev_pin = q, pin
        c = float(np.mean(gammaln(b + 1) + gammaln(s + 1)))
        a, d, mu, eb, es = params
        out.append((dates[i], a, d, mu, eb, es, pin, -(fval + c) * n, n, ok, refit))
    df = pd.DataFrame(out, columns=["date", "alpha", "delta", "mu", "eps_b", "eps_s",
                                    "pin", "loglik", "n_obs", "converged", "full_grid_refit"])
    df.insert(1, "code", code)
    return df


# ============================================================================
# 三、Duarte & Young (2009) 模型（AdjPIN / PSOS，θ = θ′ 的 9 参数版本）
# ============================================================================
#
# 参数 (α, δ, θ, εb, εs, μb, μs, Δb, Δs)，δ = 坏消息概率。六种日状态（j = 0..5）：
#   j  状态          概率              买单强度          卖单强度
#   0  无信息无冲击  (1−α)(1−θ)        εb                εs
#   1  无信息有冲击  (1−α)θ            εb+Δb             εs+Δs
#   2  利好无冲击    α(1−δ)(1−θ)       εb+μb             εs
#   3  利好有冲击    α(1−δ)θ           εb+μb+Δb          εs+Δs
#   4  利空无冲击    αδ(1−θ)           εb                εs+μs
#   5  利空有冲击    αδθ               εb+Δb             εs+μs+Δs
# 单日对数似然以状态 0 为基准做 log-sum-exp：
#   ln L_t = [B ln εb + S ln εs − εb − εs − ln B! − ln S!] + logsumexp_j (ln w_j + e_j,t)，
#   e0 = 0；e1 = −(Δb+Δs) + B·log1p(Δb/εb) + S·log1p(Δs/εs)；e2 = −μb + B·log1p(μb/εb)；
#   e3 = −(μb+Δb+Δs) + B·log1p((Δb+μb)/εb) + S·log1p(Δs/εs)；e4 = −μs + S·log1p(μs/εs)；
#   e5 = −(μs+Δb+Δs) + B·log1p(Δb/εb) + S·log1p((Δs+μs)/εs)。
# 解析梯度：∂ln L_t/∂x = Σ_j p_j,t ∂[ln Pois(B|λB_j) + ln Pois(S|λS_j)]/∂x，p_j,t 为状态后验。
# D = α[(1−δ)μb + δμs] + θ(Δb+Δs) + εb + εs；AdjPIN = α[(1−δ)μb + δμs]/D；PSOS = θ(Δb+Δs)/D。
# 尺度化参数 q = (α, δ, θ, εb/sc, εs/sc, μb/sc, μs/sc, Δb/sc, Δs/sc)。

DY_NAMES = ["alpha", "delta", "theta", "eps_b", "eps_s", "mu_b", "mu_s", "d_b", "d_s"]
DY_LB = np.array([1e-8, 1e-8, 1e-8, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6])
DY_UB = np.array([1 - 1e-8, 1 - 1e-8, 1 - 1e-8, 1e6, 1e6, 1e6, 1e6, 1e6, 1e6])
DY_BOUNDS = [(l, u) for l, u in zip(DY_LB, [1 - 1e-8] * 3 + [None] * 6)]
DY_N_POLISH = 3          # 第二阶段精修的候选解个数
DY_N_DAILY_TOP = 8       # 日常模式：从完整初值集合中取初始似然最好的若干组
DY_FULL_EVERY = 20       # 每隔若干个交易日用完整初值集合重估一次
DY_JUMP_TOL = 0.02       # AdjPIN 与前一日相差超过该值则触发完整重估
DY_LL_TOL = 1e-4         # DY 总对数似然低于 EKOP 超过该值则触发完整重估
EG_TARGET, EG_MAX = 20, 35   # Ersan–Ghachem 聚类初值：凑够约 20 组即停，最多 35 组


def _dy_core(Q, B, S, sc, c, need_grad=True, x=None):
    """DY 批量目标：Q 为 K×9（尺度化参数）；返回 (K,) 平均负对数似然（+常数 c）与 K×9 梯度。
    x 为曝光（可选）：e_j,t 中的 −(强度增量) 乘 x_t，基准项 n(εb+εs) 换成 Σx·(εb+εs)，
    强度参数梯度中的 Σ_t p_j,t 换成 Σ_t p_j,t x_t。"""
    n = B.shape[0]
    a, d, th = Q[:, 0], Q[:, 1], Q[:, 2]
    eb, es, mb, ms, db, ds = (Q[:, 3:9] * sc).T
    sB, sS = B.sum(), S.sum()
    la, l1a, ld, l1d, lt, l1t = (np.log(a), np.log1p(-a), np.log(d), np.log1p(-d),
                                 np.log(th), np.log1p(-th))
    lw = np.stack([l1a + l1t, l1a + lt, la + l1d + l1t, la + l1d + lt, la + ld + l1t, la + ld + lt], axis=1)
    rb_d, rb_m, rb_md = np.log1p(db / eb), np.log1p(mb / eb), np.log1p((mb + db) / eb)
    rs_d, rs_m, rs_md = np.log1p(ds / es), np.log1p(ms / es), np.log1p((ms + ds) / es)
    Bn, Sn = B[None, :], S[None, :]
    col = lambda v: v[:, None]  # noqa: E731
    E = np.empty((Q.shape[0], 6, n))
    E[:, 0] = col(lw[:, 0])
    if x is None:
        E[:, 1] = col(lw[:, 1] - (db + ds)) + Bn * col(rb_d) + Sn * col(rs_d)
        E[:, 2] = col(lw[:, 2] - mb) + Bn * col(rb_m)
        E[:, 3] = col(lw[:, 3] - (mb + db + ds)) + Bn * col(rb_md) + Sn * col(rs_d)
        E[:, 4] = col(lw[:, 4] - ms) + Sn * col(rs_m)
        E[:, 5] = col(lw[:, 5] - (ms + db + ds)) + Bn * col(rb_d) + Sn * col(rs_md)
        sx = n
    else:
        xn = x[None, :]
        E[:, 1] = col(lw[:, 1]) - col(db + ds) * xn + Bn * col(rb_d) + Sn * col(rs_d)
        E[:, 2] = col(lw[:, 2]) - col(mb) * xn + Bn * col(rb_m)
        E[:, 3] = col(lw[:, 3]) - col(mb + db + ds) * xn + Bn * col(rb_md) + Sn * col(rs_d)
        E[:, 4] = col(lw[:, 4]) - col(ms) * xn + Sn * col(rs_m)
        E[:, 5] = col(lw[:, 5]) - col(ms + db + ds) * xn + Bn * col(rb_d) + Sn * col(rs_md)
        sx = x.sum()
    m = E.max(axis=1)
    P = np.exp(E - m[:, None, :])
    tot = P.sum(axis=1)
    ll = (-sx * (eb + es) + np.log(eb) * sB + np.log(es) * sS + m.sum(axis=1) + np.log(tot).sum(axis=1))
    f = -ll / n + c
    if not need_grad:
        return f, None
    P /= tot[:, None, :]                                  # 状态后验 p_j,t
    Ps = P.sum(axis=2)                                    # K×6
    PB = P @ B                                            # K×6：Σ_t p_j,t B_t
    PS = P @ S
    Px = Ps if x is None else P @ x                       # K×6：Σ_t p_j,t x_t（无曝光时即 Σ_t p_j,t）
    # 买单强度分组：εb {0,4}、εb+Δb {1,5}、εb+μb {2}、εb+μb+Δb {3}
    T0 = (PB[:, 0] + PB[:, 4]) / eb - (Px[:, 0] + Px[:, 4])
    T1 = (PB[:, 1] + PB[:, 5]) / (eb + db) - (Px[:, 1] + Px[:, 5])
    T2 = PB[:, 2] / (eb + mb) - Px[:, 2]
    T3 = PB[:, 3] / (eb + mb + db) - Px[:, 3]
    # 卖单强度分组：εs {0,2}、εs+Δs {1,3}、εs+μs {4}、εs+μs+Δs {5}
    U0 = (PS[:, 0] + PS[:, 2]) / es - (Px[:, 0] + Px[:, 2])
    U1 = (PS[:, 1] + PS[:, 3]) / (es + ds) - (Px[:, 1] + Px[:, 3])
    U2 = PS[:, 4] / (es + ms) - Px[:, 4]
    U3 = PS[:, 5] / (es + ms + ds) - Px[:, 5]
    g = np.stack([
        -(Ps[:, 0] + Ps[:, 1]) / (1 - a) + (Ps[:, 2] + Ps[:, 3] + Ps[:, 4] + Ps[:, 5]) / a,
        -(Ps[:, 2] + Ps[:, 3]) / (1 - d) + (Ps[:, 4] + Ps[:, 5]) / d,
        -(Ps[:, 0] + Ps[:, 2] + Ps[:, 4]) / (1 - th) + (Ps[:, 1] + Ps[:, 3] + Ps[:, 5]) / th,
        (T0 + T1 + T2 + T3) * sc,
        (U0 + U1 + U2 + U3) * sc,
        (T2 + T3) * sc,
        (U2 + U3) * sc,
        (T1 + T3) * sc,
        (U1 + U3) * sc,
    ], axis=1)
    return f, -g / n


def dy_fg_batch(Q, B, S, sc, c=0.0, x=None):
    """DY 批量版：K 组尺度化参数同时计算目标与梯度。"""
    return _dy_core(np.atleast_2d(Q), B, S, sc, c, x=x)


def dy_nll(q, B, S, sc, c=0.0, x=None):
    """DY 单组参数版（供 scipy L-BFGS-B）：返回标量目标与长度 9 的梯度。"""
    f, g = _dy_core(np.asarray(q, float)[None, :], B, S, sc, c, x=x)
    return float(f[0]), g[0]


def dy_loglik(params, B, S, x=None):
    """原始尺度参数下的完整对数似然（含 −ln B! − ln S!；带曝光时含 (B+S) ln x）。"""
    sc = 1.0
    c = ll_const(B, S, x)
    f, _ = _dy_core(np.asarray(params, float)[None, :], B, S, sc, c, need_grad=False, x=x)
    return -float(f[0]) * len(B)


def ekop_loglik(params, B, S, x=None):
    """EKOP 原始尺度参数下的完整对数似然（含 −ln B! − ln S!；带曝光时含 (B+S) ln x）。"""
    a, d, mu, eb, es = params
    f, _ = _nll_scaled(np.array([a, d, mu, eb, es], float), B, S, 1.0, ll_const(B, S, x), x)
    return -f * len(B)


def dy_measures(params):
    """返回 (AdjPIN, PSOS)。params 为原始尺度的 9 个参数。"""
    a, d, th, eb, es, mb, ms, db, ds = params
    info = a * ((1 - d) * mb + d * ms)
    sos = th * (db + ds)
    D = info + sos + eb + es
    return info / D, sos / D


def dy_state_posterior(params, B, S, x=None):
    """各日 6 个状态的后验概率（n×6，状态顺序同上表 j = 0..5）。params 为原始尺度的 9 个参数，x 为可选曝光。
    在对数域计算（以状态 0 为基准，与参数无关的 −ln B! − ln S!、B ln x、S ln x 在归一化时约去）：
      e_j,t = ln w_j − x_t[(λB_j − εb) + (λS_j − εs)] + B_t·log1p((λB_j − εb)/εb) + S_t·log1p((λS_j − εs)/εs)，
    后验 p_j,t = exp(e_j,t − logsumexp_k e_k,t)。独立实现，不经过 _dy_core（不改动估计热路径）。"""
    a, d, th, eb, es, mb, ms, db, ds = (float(v) for v in params)
    B, S = np.asarray(B, float), np.asarray(S, float)
    xt = np.ones_like(B) if x is None else np.asarray(x, float)
    lw = np.array([math.log1p(-a) + math.log1p(-th), math.log1p(-a) + math.log(th),
                   math.log(a) + math.log1p(-d) + math.log1p(-th), math.log(a) + math.log1p(-d) + math.log(th),
                   math.log(a) + math.log(d) + math.log1p(-th), math.log(a) + math.log(d) + math.log(th)])
    inc_b = np.array([0.0, db, mb, mb + db, 0.0, db])      # 买单强度相对 εb 的增量
    inc_s = np.array([0.0, ds, 0.0, ds, ms, ms + ds])      # 卖单强度相对 εs 的增量
    E = (lw[None, :] - xt[:, None] * (inc_b + inc_s)[None, :]
         + B[:, None] * np.log1p(inc_b / eb)[None, :] + S[:, None] * np.log1p(inc_s / es)[None, :])
    m = E.max(axis=1, keepdims=True)
    P = np.exp(E - m)
    return P / P.sum(axis=1, keepdims=True)


def dy_cpie(params, B, S, x=None):
    """各日的知情交易后验概率（利好 + 利空状态的后验之和，对有无对称订单流冲击求和，即状态 2~5），长度 n。"""
    return dy_state_posterior(params, B, S, x)[:, 2:].sum(axis=1)


def _mix_corr(w, lb, ls):
    """泊松混合分布（各状态内 B、S 条件独立）的隐含 corr(B,S)。"""
    EB, ES = w @ lb, w @ ls
    VB = w @ (lb + lb ** 2) - EB ** 2
    VS = w @ (ls + ls ** 2) - ES ** 2
    cov = w @ (lb * ls) - EB * ES
    return cov / math.sqrt(max(VB * VS, 1e-300))


def dy_implied_corr(params):
    a, d, th, eb, es, mb, ms, db, ds = params
    w = np.array([(1 - a) * (1 - th), (1 - a) * th, a * (1 - d) * (1 - th), a * (1 - d) * th,
                  a * d * (1 - th), a * d * th])
    lb = np.array([eb, eb + db, eb + mb, eb + mb + db, eb, eb + db])
    ls = np.array([es, es + ds, es, es + ds, es + ms, es + ms + ds])
    return _mix_corr(w, lb, ls)


def ekop_implied_corr(params):
    a, d, mu, eb, es = params
    w = np.array([1 - a, a * (1 - d), a * d])
    return _mix_corr(w, np.array([eb, eb + mu, eb]), np.array([es, es, es + mu]))


def dy_bound_flags(q):
    """贴边界的参数名（逗号分隔；空串表示内点解）。概率 < 1e-6 或 > 1−1e-6；强度 < 1e-4·sc（尺度化）。"""
    names = []
    for i, nm in enumerate(DY_NAMES):
        if i < 3:
            if q[i] < 1e-6:
                names.append(nm + "_lo")
            elif q[i] > 1 - 1e-6:
                names.append(nm + "_hi")
        elif q[i] < 1e-4:
            names.append(nm + "_lo")
    return ",".join(names)


def ekop_bound_flags(q):
    names = []
    for i, nm in enumerate(["alpha", "delta", "mu", "eps_b", "eps_s"]):
        if i < 2:
            if q[i] < 1e-6:
                names.append(nm + "_lo")
            elif q[i] > 1 - 1e-6:
                names.append(nm + "_hi")
        elif q[i] < 1e-4:
            names.append(nm + "_lo")
    return ",".join(names)


# ---------------------------------------------------------------------------
# DY 初值
# ---------------------------------------------------------------------------
def _ordered_clusters(Z, x, m):
    """从层次聚类树 Z 切出 m 个簇，按簇均值从小到大编号为 0..m'−1（并列时 m' 可能 < m）。"""
    lab = fcluster(Z, m, criterion="maxclust")
    u, inv = np.unique(lab, return_inverse=True)
    means = np.bincount(inv, weights=x) / np.bincount(inv)
    rank = np.empty(len(u), int)
    rank[np.argsort(means, kind="stable")] = np.arange(len(u))
    return rank[inv], len(u)


def _eg_sets_for_k(B, S, Zb, Zs, k):
    """Ersan & Ghachem (2025) 聚类初值（PINstimation initials_adjpin 的移植，xtraclusters = k）。
    返回 θ、θ′ 未合并的 10 参数原始尺度初值数组 (α, δ, θ, θ′, εb, εs, μb, μs, Δb, Δs)，已剔除无效者。"""
    m = 4 + k
    cb, mb_ = _ordered_clusters(Zb, B, m)
    cs, ms_ = _ordered_clusters(Zs, S, m)
    if mb_ < 4 or ms_ < 4:
        return np.empty((0, 10))
    n = len(B)
    # 各簇的天数、B 之和、S 之和（买方聚类与卖方聚类分别统计）
    stat_b = np.stack([np.bincount(cb, minlength=mb_), np.bincount(cb, B, mb_), np.bincount(cb, S, mb_)], 1)
    stat_s = np.stack([np.bincount(cs, minlength=ms_), np.bincount(cs, B, ms_), np.bincount(cs, S, ms_)], 1)
    centers = []
    # 4+k 个有序簇划分为 4 个连续层：切点 c1<c2<c3 ∈ [1, m−1]，共 C(m−1, 3) 种
    # （买卖簇数因并列不同时按较少者划分，余下的簇并入最高层）
    for cuts in combinations(range(1, min(mb_, ms_)), 3):
        edges_b = (0,) + cuts + (mb_,)
        edges_s = (0,) + cuts + (ms_,)
        lb = np.array([stat_b[edges_b[i]:edges_b[i + 1]].sum(0) for i in range(4)])  # 4 层 × (天数, ΣB, ΣS)
        ls = np.array([stat_s[edges_s[i]:edges_s[i + 1]].sum(0) for i in range(4)])
        lbB, lbS = lb[:, 1] / lb[:, 0], lb[:, 2] / lb[:, 0]
        lsB, lsS = ls[:, 1] / ls[:, 0], ls[:, 2] / ls[:, 0]
        ob, os_ = np.argsort(lbB, kind="stable"), np.argsort(lsS, kind="stable")
        lbB, lbS, lsB, lsS = lbB[ob], lbS[ob], lsB[os_], lsS[os_]
        # 买方：中间两层中卖单均值较高者 → b2（εb+Δb），较低者 → b3（εb+μb）
        # （与 R 的 which.max / which.min 一致：并列时都取第一个）
        i2 = 1 if lbS[1] >= lbS[2] else 2
        i3 = 1 if lbS[1] <= lbS[2] else 2
        b = [lbB[0], lbB[i2], lbB[i3], lbB[3]]
        # 卖方：中间两层中买单均值较高者 → s2（εs+Δs），较低者 → s3（εs+μs）
        j2 = 1 if lsB[1] >= lsB[2] else 2
        j3 = 1 if lsB[1] <= lsB[2] else 2
        s = [lsS[0], lsS[j2], lsS[j3], lsS[3]]
        # 六个假想簇中心 C1..C6
        centers.append([(b[0], s[0]), (b[1], s[1]), (b[2], s[0]), (b[3], s[1]), (b[0], s[2]), (b[1], s[3])])
    if not centers:
        return np.empty((0, 10))
    C = np.array(centers)                               # P × 6 × 2
    dist = (C[:, None, :, 0] - B[None, :, None]) ** 2 + (C[:, None, :, 1] - S[None, :, None]) ** 2
    pos = dist.argmin(axis=2)                           # P × n：最近的假想簇（并列取编号小者）
    onehot = (pos[:, :, None] == np.arange(6)[None, None, :]).astype(float)
    days = onehot.sum(1)                                # P × 6
    sb = np.einsum("pnj,n->pj", onehot, B)
    ss = np.einsum("pnj,n->pj", onehot, S)
    with np.errstate(invalid="ignore", divide="ignore"):
        avb = np.where(days > 0, sb / np.maximum(days, 1), 0.0)
        avs = np.where(days > 0, ss / np.maximum(days, 1), 0.0)
        n36 = days[:, 2:6].sum(1)
        a = n36 / n
        dlt = (days[:, 4] + days[:, 5]) / n36
        t = days[:, 1] / (days[:, 0] + days[:, 1])
        tp = (days[:, 3] + days[:, 5]) / n36
    out = []
    for p in range(len(C)):
        pr = np.array([a[p], dlt[p], t[p], tp[p]])
        pr[np.isnan(pr)] = 0.0
        b1, s1 = C[p, 0, 0], C[p, 0, 1]
        eb = max(avb[p, 0], avb[p, 4], 0.0)
        if eb == 0:
            eb = b1
        es = max(avs[p, 0], avs[p, 2], 0.0)
        if es == 0:
            es = s1
        dB = max(avb[p, 1] - eb, avb[p, 5] - eb, 0.0)
        dS = max(avs[p, 1] - es, avs[p, 3] - es, 0.0)
        muB = max(avb[p, 2] - eb, avb[p, 3] - eb - dB, 0.0)
        muS = max(avs[p, 4] - es, avs[p, 5] - es - dS, 0.0)
        x = np.array([*pr, eb, es, muB, muS, dB, dS])
        x[np.isnan(x)] = 0.0
        invalid = (np.any(x[0:4] < 0) or np.any(x[4:6] == 0)
                   or (math.floor(x[6]) == 0 and x[1] != 1)
                   or (math.floor(x[7]) == 0 and x[1] != 0)
                   or (min(math.floor(x[8]), math.floor(x[9])) == 0 and (x[2] + x[3]) != 0))
        if invalid:
            continue
        if x[0] == 1:
            x[2] = 0.5
        out.append(x)
    return np.array(out) if out else np.empty((0, 10))


def eg_initials(B, S, sc, target=EG_TARGET, max_sets=EG_MAX, k_max=8, x=None):
    """Ersan–Ghachem 聚类初值（9 参数尺度化 q）。k = xtraclusters 从 0 起递增累积，去重后凑够 target 组即停；
    超过 max_sets 组时保留之前各 k 的全部初值，最后一个 k 中按初始似然补足到 max_sets 组。
    x 为曝光（可选）：聚类在 B/x、S/x 上做，按初始似然排序时用带曝光的似然。"""
    Bc, Sc = (B, S) if x is None else (B / x, S / x)
    Zb = linkage(Bc.reshape(-1, 1), method="complete")
    Zs = linkage(Sc.reshape(-1, 1), method="complete")
    acc = np.empty((0, 9))
    for k in range(0, k_max + 1):
        raw = _eg_sets_for_k(Bc, Sc, Zb, Zs, k)
        if len(raw):
            a = raw[:, 0]
            th = (1 - a) * raw[:, 2] + a * raw[:, 3]     # θ = θ′ 约束：冲击日的无条件占比
            q = np.column_stack([raw[:, 0], raw[:, 1], th, raw[:, 4:10] / sc])
            # 等于 0 或 1 的概率分量向内平移 1e-4
            pr = q[:, :3]
            pr[pr <= 0] = 1e-4
            pr[pr >= 1] = 1 - 1e-4
            q = np.clip(q, DY_LB, DY_UB)
            new = np.vstack([acc, q])
            _, ui = np.unique(np.round(new, 10), axis=0, return_index=True)
            new = new[np.sort(ui)]
            if len(new) > max_sets:
                add = new[len(acc):]
                f, _ = _dy_core(add, B, S, sc, 0.0, need_grad=False, x=x)
                add = add[np.argsort(f)[:max_sets - len(acc)]]
                new = np.vstack([acc, add])
            acc = new
        if len(acc) >= target:
            break
    return acc


def moment_initial(B, S, sc, x=None):
    """矩初值：α=δ=θ=0.5；(B,S) 二均值聚类，低簇中心作 ε，两簇中心之差作 Δ，mean|B−S| 作 μb=μs。
    x 为曝光（可选）：改用 B/x、S/x 计算。"""
    if x is not None:
        B, S = B / x, S / x
    X = np.column_stack([B, S])
    tot = B + S
    up = tot > np.median(tot)                     # 以总笔数中位数分组作为二均值聚类的起点
    lo = X[~up].mean(0)
    hi = X[up].mean(0) if up.any() else X.mean(0)
    for _ in range(20):
        lab = ((X - hi) ** 2).sum(1) < ((X - lo) ** 2).sum(1)
        if lab.all() or (~lab).all():
            break
        lo2, hi2 = X[~lab].mean(0), X[lab].mean(0)
        if np.allclose(lo2, lo) and np.allclose(hi2, hi):
            break
        lo, hi = lo2, hi2
    if lo.sum() > hi.sum():
        lo, hi = hi, lo
    mu = np.abs(B - S).mean()
    q = np.array([0.5, 0.5, 0.5, lo[0] / sc, lo[1] / sc, mu / sc, mu / sc,
                  max(hi[0] - lo[0], 0) / sc, max(hi[1] - lo[1], 0) / sc])
    return np.clip(q, DY_LB, DY_UB)


def nested_initial(ekop_params, sc):
    """EKOP 嵌套初值：μb = μs = μ，θ = 0.5，Δb、Δs 取下界（DY 似然与 EKOP 似然几乎相等）。"""
    a, d, mu, eb, es = ekop_params
    q = np.array([a, d, 0.5, eb / sc, es / sc, mu / sc, mu / sc, DY_LB[7], DY_LB[8]])
    return np.clip(q, DY_LB, DY_UB)


def dy_scale(B, S):
    return max((B.mean() + S.mean()) / 2.0, 1.0)


def estimate_dy_window(B, S, starts, sc=None, c=None, n_polish=DY_N_POLISH, x=None):
    """给定一组尺度化初值做 DY 两阶段 MLE（x 为可选曝光；不传 c 时 c = ll_const(B, S, x)）。
    返回 (原始尺度参数 9 个, 平均负对数似然（不含常数 c）, 是否收敛, 尺度化最优解 q)。"""
    sc = dy_scale(B, S) if sc is None else sc
    c = ll_const(B, S, x) if c is None else c
    Q0 = np.clip(np.array(starts, float), DY_LB, DY_UB)
    Qend, Fend = bqn_batch(Q0, lambda Q: _dy_core(Q, B, S, sc, c, x=x), DY_LB, DY_UB)
    best = _polish(Qend, Fend, lambda q: dy_nll(q, B, S, sc, c, x), DY_LB, DY_UB, DY_BOUNDS, n_polish)
    q = best.x
    ok = _converged(best, DY_LB, DY_UB)
    params = np.concatenate([q[:3], q[3:] * sc])
    return params, best.fun - c, ok, q


def dy_start_pool(B, S, sc, ekop_params, warm_params=None, x=None):
    """完整初值集合：EG 聚类初值 + 矩初值 + EKOP 嵌套初值 + 前一交易日最优解（原始尺度，按当前 sc 换算）。
    返回 (pool, n_eg)；pool 的前 n_eg 行为 EG 初值，其后依次为矩初值、嵌套初值、（热启动）。
    x 为曝光（可选），传给 EG 聚类初值与矩初值。"""
    eg = eg_initials(B, S, sc, x=x)
    rows = [eg, moment_initial(B, S, sc, x)[None], nested_initial(ekop_params, sc)[None]]
    if warm_params is not None:
        w = np.concatenate([warm_params[:3], warm_params[3:] / sc])
        rows.append(np.clip(w, DY_LB, DY_UB)[None])
    return np.vstack(rows), len(eg)


# ============================================================================
# 四、生产用滚动 worker：同一窗口先估 EKOP，再估 DY
# ============================================================================
def rolling_worker(code, pos, B, S, dates, window, min_obs, full_every=DY_FULL_EVERY,
                   n_daily_top=DY_N_DAILY_TOP, m=None):
    """单只股票逐日滚动估计。pos 为各观测在全局交易日历中的序号（升序）。

    EKOP：每天 25 个网格初值 + 前日热启动；未收敛或 PIN 日变动 > PIN_JUMP_TOL 时全网格重估。
    DY：第一个窗口、此后每 full_every 个估计日、以及触发保护机制时用完整初值集合；
        其余日子用 热启动 + EKOP 嵌套初值 + 完整集合中初始似然最好的 n_daily_top 组。
        保护机制：未收敛、AdjPIN 日变动 > DY_JUMP_TOL、或 DY 对数似然低于 EKOP 超过 DY_LL_TOL。
    m（可选，去趋势版）：与 B、S 对齐的正常总笔数（缺失为 NaN）。传入时窗口只用 m 有效的日子
        （有效日数即 n_obs，不足 min_obs 不估计），曝光 x = m / 窗口内 m 的均值，EKOP 与 DY 都带曝光项；
        估计日仍是该股有 B、S 的每一天（当日本身没有 m 时窗口不含当日）。
    """
    out = []
    warm, prev_pin = None, None
    dy_prev, prev_adj, since_full = None, None, None
    Bf, Sf = B.astype(float), S.astype(float)
    if m is not None:
        Mf = np.asarray(m, float)
        m_ok = np.isfinite(Mf) & (Mf > 0)
    for i in range(len(pos)):
        lo = pos[i] - window + 1
        j0 = np.searchsorted(pos, lo, side="left")
        if m is None:
            n = i + 1 - j0
            if n < min_obs:
                continue
            b, s = Bf[j0:i + 1], Sf[j0:i + 1]
            x = None
        else:
            sel = m_ok[j0:i + 1]
            n = int(sel.sum())
            if n < min_obs:
                continue
            b, s = Bf[j0:i + 1][sel], Sf[j0:i + 1][sel]
            mw = Mf[j0:i + 1][sel]
            x = mw / mw.mean()
        c = ll_const(b, s, x)
        # ---- EKOP ----
        params, fval, ok, q = estimate_pin_window(b, s, warm, x=x)
        pin = pin_of(params)
        refit = (not ok) or (prev_pin is not None and abs(pin - prev_pin) > PIN_JUMP_TOL)
        if refit:
            p2, f2, ok2, q2 = estimate_pin_window(b, s, warm, full_grid=True, extra=[q], x=x)
            if f2 < fval:
                params, fval, ok, q = p2, f2, ok2, q2
            else:
                ok = ok or ok2
            pin = pin_of(params)
        warm, prev_pin = q, pin
        ll_e = -(fval + c) * n
        # ---- DY ----
        sc = dy_scale(b, s)
        pool, n_eg = dy_start_pool(b, s, sc, params, dy_prev, x=x)
        full = since_full is None or since_full >= full_every - 1
        if full:
            starts = pool
        else:
            f0, _ = _dy_core(pool[:n_eg + 1], b, s, sc, c, need_grad=False, x=x)   # EG + 矩初值按初始似然排序
            top = pool[:n_eg + 1][np.argsort(f0)[:n_daily_top]]
            starts = np.vstack([pool[n_eg + 1:], top])                       # 嵌套 + 热启动 + top
        dpar, dfv, dok, dq = estimate_dy_window(b, s, starts, sc, c, x=x)
        ll_d = -(dfv + c) * n
        adj, psos = dy_measures(dpar)
        guard = ((not dok) or (prev_adj is not None and abs(adj - prev_adj) > DY_JUMP_TOL)
                 or (ll_d < ll_e - DY_LL_TOL))
        if guard and not full:
            p2, f2, ok2, q2 = estimate_dy_window(b, s, np.vstack([pool, dq[None]]), sc, c, x=x)
            if f2 < dfv:
                dpar, dfv, dok, dq = p2, f2, ok2, q2
            else:
                dok = dok or ok2
            ll_d = -(dfv + c) * n
            adj, psos = dy_measures(dpar)
            full = True
        since_full = 0 if full else since_full + 1
        dy_prev, prev_adj = dpar, adj
        corr_bs = float(np.corrcoef(b, s)[0, 1]) if b.std() > 0 and s.std() > 0 else np.nan
        a, d, mu, eb, es = params
        out.append((dates[i], a, d, mu, eb, es, pin, ll_e, ok, refit, ekop_bound_flags(q),
                    *dpar, adj, psos, ll_d, 2 * (ll_d - ll_e), dok, dy_bound_flags(dq), full, guard,
                    n, corr_bs, ekop_implied_corr(params), dy_implied_corr(dpar)))
    cols = (["date", "alpha", "delta", "mu", "eps_b", "eps_s", "pin", "loglik", "converged",
             "full_grid_refit", "ekop_bound"]
            + ["dy_" + x for x in DY_NAMES]
            + ["adjpin", "psos", "dy_loglik", "lr_stat", "dy_converged", "dy_bound", "dy_full", "dy_guard",
               "n_obs", "corr_bs", "corr_ekop", "corr_dy"])
    df = pd.DataFrame(out, columns=cols)
    df.insert(1, "code", code)
    return code, df
