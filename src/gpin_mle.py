# -*- coding: utf-8 -*-
"""
GPIN（Generalized PIN；Duarte, Hu & Young 2020 JFE 第 4.1 节、Fig. 5）的极大似然估计。

被 step1_build_factors.py（滚动估计）与 verify_gpin_mle.py（验证脚本）共用。内容：
    一、模型、似然与解析梯度（单组 / 批量）
    二、GPIN 指标、CPIE、模型隐含矩、贴边界标记
    三、初值：矩/网格初值、B/N 分位数聚类初值（外加前一交易日最优解）
    四、单窗口两阶段估计（复用 pin_mle 的 bqn_batch、_polish、_converged）与逐股滚动 worker

模型（每个交易日 t）：
    噪声交易强度 λ_t ~ Gamma(形状 r, 尺度 p/(1−p))，E[λ] = m = r·p/(1−p)，Var(λ) = m²/r；
    以概率 1−α 无信息：  B ~ Pois(θλ),      S ~ Pois((1−θ)λ)
    以概率 α·δ   利好：  B ~ Pois((θ+η)λ),  S ~ Pois((1−θ)λ)
    以概率 α·(1−δ) 利空：B ~ Pois(θλ),      S ~ Pois((1−θ+η)λ)
    注意：这里 δ 是**利好**概率（按论文 Fig. 5），与 pin_mle.py 中 EKOP / DY 的 δ（坏消息概率）相反。

对 λ 积分（N = B+S）：每个状态都是“成交总量负二项 × 买卖拆分二项”，
    状态 j：N ~ NB(形状 r, 均值 M_j)，B | N ~ Binom(N, π_j)，
    M_0 = m, π_0 = θ；M_g = M_b = m(1+η)，π_g = (θ+η)/(1+η)，π_b = θ/(1+η)。
    ln L_t = lnΓ(N+r) − lnΓ(r) − ln B! − ln S! + r ln(1−p) + N ln p + logsumexp(e0, eg, eb)
    e0 = ln(1−α)       + B ln θ     + S ln(1−θ)
    eg = ln α + ln δ    + B ln(θ+η)  + S ln(1−θ)    − (N+r) ln(1+ηp)
    eb = ln α + ln(1−δ) + B ln θ     + S ln(1−θ+η)  − (N+r) ln(1+ηp)
    （与按 Gamma–Poisson 积分逐项重推的结果一致，verify_gpin_mle.py 第 2 项另用数值积分核对。）
    实现时以无信息状态为基准：
    ln L_t = lnΓ(N+r) − lnΓ(r) − ln B! − ln S! − r·log1p(m/r) − N·log1p(r/m) + ln(1−α) + B ln θ + S ln(1−θ)
             + ln(1 + e^{u_g} + e^{u_b})，
    u_g = ln(αδ/(1−α)) + B·log1p(η/θ) − (N+r)κ，u_b = ln(α(1−δ)/(1−α)) + S·log1p(η/(1−θ)) − (N+r)κ，
    κ = ln(1+ηp) = log1p(ηm/(m+r))。
CPIE_t = 利好与利空两个状态的后验概率之和。
因子 gpin = αη/(1+αη)：知情成交的期望 αη·E[λ] 占总成交期望 (1+αη)·E[λ] 的比例
    （对应 EKOP 的 αμ/(αμ+εb+εs)）。
嵌套：r → ∞（Var(λ) → 0）时退化为 EKOP，θ = εb/(εb+εs)、η = μ/(εb+εs)、m = εb+εs。

参数化（尺度化参数 q，供优化器使用）：
    q = (α, δ, θ, η, m/sc, ln r + R_SHIFT)，sc = 窗口内 N 的均值。
    本数据 p ≈ 0.9997，直接优化 p 病态；(m, r) 是负二项的“均值 + 形状”参数化，二者的 Fisher 信息正交。
    r 取对数并平移 R_SHIFT，使其下界为正（bqn_batch / _converged 的边界判据按正下界书写）。
目标函数为平均负对数似然 + 常数 c = mean(ln B! + ln S!)，即完整平均负对数似然（O(10) 量级）。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.special import digamma, gammaln

from pin_mle import _converged, _polish, bqn_batch

# ----------------------------------------------------------------------------
# 常量
# ----------------------------------------------------------------------------
GPIN_NAMES = ["alpha", "delta", "theta", "eta", "m", "r"]
R_SHIFT = 10.0                     # q5 = ln r + R_SHIFT
R_LO, R_HI = 1e-3, 1e7             # r 的取值范围（r → ∞ 即 EKOP）
ETA_LO, ETA_HI = 1e-8, 100.0       # η 的上下界（η = 100 时利好日 B/N ≈ 0.99）
M_LO, M_HI = 1e-3, 1e2             # m/sc 的上下界
GP_LB = np.array([1e-8, 1e-8, 1e-8, ETA_LO, M_LO, math.log(R_LO) + R_SHIFT])
GP_UB = np.array([1 - 1e-8, 1 - 1e-8, 1 - 1e-8, ETA_HI, M_HI, math.log(R_HI) + R_SHIFT])
GP_BOUNDS = list(zip(GP_LB, GP_UB))
GP_N_POLISH = 3                    # 第二阶段 L-BFGS-B 精修的候选解个数
GP_BQN_MAX_ITER = 50               # 第一阶段批量投影 BFGS 的最大迭代数（之后由 L-BFGS-B 精修，见 estimate_gpin_window）
GRID_ALPHA = (0.1, 0.3, 0.5, 0.7, 0.9)
GRID_DELTA = (0.25, 0.5, 0.75)
GRID_ETA_Q = (0.5, 0.75, 0.9)      # η 由 |B/N − θ| 的这些分位数反解
# 聚类初值的分位数切点 (q_lo, q_hi)：B/N ≤ q_lo 分位为“利空”，≥ q_hi 分位为“利好”，其余为“无信息”；
# q_lo = 0 或 q_hi = 1 表示没有该类日子（δ 取 1 或 0 附近）
CLUSTER_CUTS = ((0.05, 0.95), (0.1, 0.9), (0.15, 0.85), (0.2, 0.8), (0.25, 0.75), (0.3, 0.7),
                (0.35, 0.65), (0.4, 0.6), (0.1, 0.7), (0.3, 0.9), (0.05, 0.8), (0.2, 0.95),
                (0.2, 0.6), (0.4, 0.8), (0.0, 0.7), (0.3, 1.0), (0.0, 0.85), (0.15, 1.0))


def gpin_scale(B, S):
    """尺度：窗口内日成交笔数 N = B+S 的均值（至少 1）。"""
    return max(float(np.mean(B + S)), 1.0)


def q_to_params(q, sc):
    """尺度化 q → 原始参数 (α, δ, θ, η, m, r)。"""
    q = np.asarray(q, float)
    return np.array([q[0], q[1], q[2], q[3], q[4] * sc, math.exp(q[5] - R_SHIFT)])


def params_to_q(params, sc):
    """原始参数 (α, δ, θ, η, m, r) → 尺度化 q（截断到边界内）。"""
    a, d, th, eta, m, r = params
    q = np.array([a, d, th, eta, m / sc, math.log(max(r, 1e-300)) + R_SHIFT])
    return np.clip(q, GP_LB, GP_UB)


# ============================================================================
# 一、似然与解析梯度
# ============================================================================
def _gp_core(Q, B, S, sc, c=0.0, need_grad=True, need_post=False):
    """GPIN 批量目标：Q 为 K×6（尺度化参数），返回 (K,) 平均负对数似然（+常数 c）与 K×6 梯度。

    梯度按状态后验加权（同 pin_mle._dy_core 的写法）：∂ln L_t/∂x = Σ_j w_j,t ∂[ln w_j + ln f_j(B_t,S_t)]/∂x。
    need_post=True 时额外返回利好、利空状态的后验概率 (K×n, K×n)。
    """
    Q = np.atleast_2d(np.asarray(Q, float))
    n = B.shape[0]
    N = B + S
    a, d, th, eta = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3]
    m = Q[:, 4] * sc
    r = np.exp(Q[:, 5] - R_SHIFT)
    col = lambda v: v[:, None]  # noqa: E731
    Nn, Bn, Sn = N[None, :], B[None, :], S[None, :]
    sB, sS, sN = B.sum(), S.sum(), N.sum()
    la, l1a = np.log(a), np.log1p(-a)
    M1 = m * (1 + eta)
    kap = np.log1p(eta * m / (m + r))                       # κ = ln(1+ηp)
    lg_b, lg_s = np.log1p(eta / th), np.log1p(eta / (1 - th))
    Nr = Nn + col(r)                                         # K×n：N_t + r
    ug = col(la + np.log(d) - l1a) + Bn * col(lg_b) - Nr * col(kap)
    ub = col(la + np.log1p(-d) - l1a) + Sn * col(lg_s) - Nr * col(kap)
    mx = np.maximum(np.maximum(ug, ub), 0.0)
    e0, eg, eb = np.exp(-mx), np.exp(ug - mx), np.exp(ub - mx)
    tot = e0 + eg + eb
    lgam = gammaln(Nr)                                       # lnΓ(N_t + r)
    ll = (lgam.sum(axis=1) - n * gammaln(r) - n * r * np.log1p(m / r) - sN * np.log1p(r / m)
          + n * l1a + sB * np.log(th) + sS * np.log1p(-th) + mx.sum(axis=1) + np.log(tot).sum(axis=1))
    f = -ll / n + c
    wg, wb = eg / tot, eb / tot
    if not need_grad:
        return (f, None, wg, wb) if need_post else (f, None)
    wI = wg + wb
    swg, swb = wg.sum(axis=1), wb.sum(axis=1)
    swI = swg + swb
    sw0 = n - swI
    swgB, swbS = wg @ B, wb @ S
    swINr = (wI * Nr).sum(axis=1)                            # Σ_t w_I,t (N_t + r)
    dk_dm = (1 + eta) / (r + M1) - 1 / (r + m)
    dk_de = m / (r + M1)
    dk_dr = 1 / (r + M1) - 1 / (r + m)
    g_a = -sw0 / (1 - a) + swI / a
    g_d = swg / d - swb / (1 - d)
    g_th = sB / th - sS / (1 - th) - swgB * eta / (th * (th + eta)) + swbS * eta / ((1 - th) * (1 - th + eta))
    g_eta = swgB / (th + eta) + swbS / (1 - th + eta) - swINr * dk_de
    g_m = r * (sN - n * m) / (m * (m + r)) - swINr * dk_dm
    g_r = ((digamma(Nr).sum(axis=1) - n * digamma(r)) - n * np.log1p(m / r) + (n * m - sN) / (m + r)
           - swI * kap - swINr * dk_dr)
    g = np.stack([g_a, g_d, g_th, g_eta, g_m * sc, g_r * r], axis=1)
    if need_post:
        return f, -g / n, wg, wb
    return f, -g / n


def gp_fg_batch(Q, B, S, sc, c=0.0):
    """批量版：K 组尺度化参数同时计算目标与梯度。"""
    return _gp_core(Q, B, S, sc, c)


def gp_nll(q, B, S, sc, c=0.0):
    """单组参数版（供 scipy L-BFGS-B）：返回标量目标与长度 6 的梯度。"""
    f, g = _gp_core(np.asarray(q, float)[None, :], B, S, sc, c)
    return float(f[0]), g[0]


def gp_loglik(params, B, S):
    """原始参数 (α, δ, θ, η, m, r) 下的完整对数似然（含 −ln B! − ln S!）。"""
    B, S = np.asarray(B, float), np.asarray(S, float)
    sc = gpin_scale(B, S)
    c = float(np.mean(gammaln(B + 1) + gammaln(S + 1)))
    q = np.asarray(params, float).copy()
    q = np.array([q[0], q[1], q[2], q[3], q[4] / sc, math.log(q[5]) + R_SHIFT])
    f, _ = _gp_core(q[None, :], B, S, sc, c, need_grad=False)
    return -float(f[0]) * len(B)


def gp_cpie(params, B, S):
    """各日的 CPIE（利好 + 利空状态的后验概率），长度 n。"""
    B, S = np.asarray(B, float), np.asarray(S, float)
    sc = gpin_scale(B, S)
    q = np.asarray(params, float)
    q = np.array([q[0], q[1], q[2], q[3], q[4] / sc, math.log(q[5]) + R_SHIFT])
    _, _, wg, wb = _gp_core(q[None, :], B, S, sc, 0.0, need_grad=False, need_post=True)
    return (wg + wb)[0]


# ============================================================================
# 二、指标、隐含矩、边界标记
# ============================================================================
def gpin_of(params) -> float:
    """gpin = αη / (1 + αη)。"""
    a, eta = params[0], params[3]
    return a * eta / (1 + a * eta)


def gp_implied_moments(params) -> dict:
    """模型隐含矩：E[λ] = m，E[λ²] = m²(1 + 1/r)；状态 j 内给定 λ，B ~ Pois(b_j λ)、S ~ Pois(s_j λ) 条件独立。
    E[B] = m Σ w_j b_j，E[B²] = Σ w_j (b_j m + b_j² E[λ²])，E[BS] = Σ w_j b_j s_j E[λ²]，N 同理（t_j = b_j + s_j）。"""
    a, d, th, eta, m, r = params
    w = np.array([1 - a, a * d, a * (1 - d)])
    b = np.array([th, th + eta, th])
    s = np.array([1 - th, 1 - th, 1 - th + eta])
    t = b + s
    El2 = m * m * (1 + 1 / r)
    EB, ES, EN = m * (w @ b), m * (w @ s), m * (w @ t)
    VB = w @ (b * m + b * b * El2) - EB ** 2
    VS = w @ (s * m + s * s * El2) - ES ** 2
    VN = w @ (t * m + t * t * El2) - EN ** 2
    cov = (w @ (b * s)) * El2 - EB * ES
    return {"mean_B": EB, "mean_S": ES, "mean_N": EN, "var_B": VB, "var_S": VS, "var_N": VN,
            "cov_BS": cov, "corr_BS": cov / math.sqrt(max(VB * VS, 1e-300))}


def gp_bound_flags(q):
    """贴边界的参数名（逗号分隔；空串表示内点解）。概率 < 1e-6 或 > 1−1e-6；η < 1e-4 或 > 0.999·上界；
    m/sc、ln r 距边界 < 1e-6（相对）。"""
    names = []
    for i, nm in enumerate(GPIN_NAMES):
        if i < 3:
            if q[i] < 1e-6:
                names.append(nm + "_lo")
            elif q[i] > 1 - 1e-6:
                names.append(nm + "_hi")
        elif i == 3:
            if q[i] < 1e-4:
                names.append(nm + "_lo")
            elif q[i] > 0.999 * ETA_HI:
                names.append(nm + "_hi")
        else:
            if q[i] <= GP_LB[i] * (1 + 1e-6):
                names.append(nm + "_lo")
            elif q[i] >= GP_UB[i] * (1 - 1e-6):
                names.append(nm + "_hi")
    return ",".join(names)


# ============================================================================
# 三、初值
# ============================================================================
def _nb_moments(Nsub):
    """负二项矩估计：m = 均值，r = m² / (方差 − m)（方差不超过均值时取 R_HI）。"""
    mu = float(np.mean(Nsub))
    v = float(np.var(Nsub, ddof=1)) if len(Nsub) > 1 else 0.0
    r = mu * mu / (v - mu) if v > mu else R_HI
    return mu, float(np.clip(r, R_LO, R_HI))


def grid_initials(B, S, sc):
    """矩/网格初值：θ 取 B/N 的中位数与 ΣB/ΣN；α、δ 取网格；η 由 |B/N − θ| 的分位数 d 反解
    （利好日 B/N − θ = η(1−θ)/(1+η)，利空日 θ − B/N = θη/(1+η)，两者取平均）；
    m = mean(N)/(1+αη)（无信息日的均值），r 由 N 的矩给出。"""
    N = B + S
    x = B / N
    mN, r0 = _nb_moments(N)
    rows = []
    for th in sorted({float(np.median(x)), float(B.sum() / N.sum())}):
        th = min(max(th, 0.02), 0.98)
        dev = np.abs(x - th)
        for qd in GRID_ETA_Q:
            dq = float(np.quantile(dev, qd))
            dq = min(max(dq, 1e-4), 0.9 * min(th, 1 - th))
            eta = 0.5 * (dq / (1 - th - dq) + dq / (th - dq))
            for a in GRID_ALPHA:
                for dl in GRID_DELTA:
                    m = mN / (1 + a * eta)
                    rows.append(params_to_q((a, dl, th, eta, m, r0), sc))
    return np.array(rows)


def cluster_initials(B, S, sc, cuts=CLUSTER_CUTS):
    """聚类初值：按 B/N 的分位数把交易日切成“利空 / 无信息 / 利好”三组（多组切点），
    α = 信息日占比，δ = 利好日占信息日比例，θ = 无信息组的 ΣB/ΣN；
    η 由利好组中心 c_g（(θ+η)/(1+η) = c_g）与利空组中心 c_b（θ/(1+η) = c_b）反解后按天数加权；
    m、r 取无信息组 N 的矩。"""
    N = B + S
    x = B / N
    n = len(x)
    rows = []
    for qlo, qhi in cuts:
        lo = np.quantile(x, qlo) if qlo > 0 else -np.inf
        hi = np.quantile(x, qhi) if qhi < 1 else np.inf
        bad, good = x <= lo, x >= hi
        mid = ~(bad | good)
        nb_, ng_, nm_ = int(bad.sum()), int(good.sum()), int(mid.sum())
        if nm_ < 3 or nb_ + ng_ == 0:
            continue
        th = B[mid].sum() / N[mid].sum()
        etas, wts = [], []
        if ng_:
            cg = B[good].sum() / N[good].sum()
            if cg > th and cg < 1:
                etas.append((cg - th) / (1 - cg))
                wts.append(ng_)
        if nb_:
            cb = B[bad].sum() / N[bad].sum()
            if 0 < cb < th:
                etas.append(th / cb - 1)
                wts.append(nb_)
        if not etas:
            continue
        eta = float(np.average(etas, weights=wts))
        a = (nb_ + ng_) / n
        dl = ng_ / (nb_ + ng_)
        dl = min(max(dl, 1e-4), 1 - 1e-4)
        m, r = _nb_moments(N[mid])
        rows.append(params_to_q((a, dl, th, eta, m, r), sc))
    return np.array(rows) if rows else np.empty((0, 6))


def gp_start_pool(B, S, sc, warm_params=None):
    """完整初值集合：网格初值 + 聚类初值 + 前一交易日最优解（原始参数，按当前 sc 换算）。"""
    rows = [grid_initials(B, S, sc), cluster_initials(B, S, sc)]
    if warm_params is not None:
        rows.append(params_to_q(warm_params, sc)[None])
    return np.vstack([r for r in rows if len(r)])


# ============================================================================
# 四、单窗口估计与滚动 worker
# ============================================================================
def newton_decrement(q, B, S, sc, c=0.0):
    """在 q 处用解析梯度的中心差分求 Hessian，返回 (总对数似然的 Newton 预测改进 n·½gᵀH⁻¹g, Hessian 是否正定)。
    只在不贴边界的自由分量上计算（贴边界且梯度指向可行域外的分量视为固定）。"""
    q = np.asarray(q, float)
    n = len(B)
    _, g = gp_nll(q, B, S, sc, c)
    fixed = ((q <= GP_LB * (1 + 1e-6)) & (g > 0)) | ((q >= GP_UB - 1e-9) & (g < 0))
    free = np.flatnonzero(~fixed)
    if free.size == 0:
        return 0.0, True
    H = np.zeros((6, 6))
    for i in free:
        h = 1e-6 * max(abs(q[i]), 1e-3)
        h = min(h, 0.5 * (q[i] - GP_LB[i]), 0.5 * (GP_UB[i] - q[i])) if i < 4 else h
        e = np.zeros(6)
        e[i] = h
        H[:, i] = (gp_nll(q + e, B, S, sc, c)[1] - gp_nll(q - e, B, S, sc, c)[1]) / (2 * h)
    Hf = 0.5 * (H[np.ix_(free, free)] + H[np.ix_(free, free)].T)
    gf = g[free]
    try:
        L = np.linalg.cholesky(Hf)
    except np.linalg.LinAlgError:
        return np.inf, False
    z = np.linalg.solve(L, gf)
    return float(0.5 * z @ z * n), True


NEWTON_TOL = 1e-4      # 总对数似然的 Newton 预测改进低于该值即视为收敛（见 estimate_gpin_window）


def estimate_gpin_window(B, S, starts, sc=None, c=None, n_polish=GP_N_POLISH, max_iter=GP_BQN_MAX_ITER):
    """给定一组尺度化初值做两阶段 MLE（批量投影 BFGS → 最好的 n_polish 个不同解 L-BFGS-B 精修）。
    第一阶段只迭代 max_iter 步：θ、η 方向的曲率约为其余方向的 1e4 倍，大部分初值要 50~100 步才满足
    投影梯度判据，而 50 步后各初值所在的吸引域已基本确定，交给 L-BFGS-B 精修的结果与 300 步相同
    （测试窗口上平均负对数似然差 < 1e-8），耗时约减半。

    收敛判据：先用 pin_mle._converged（L-BFGS-B 报告收敛或投影梯度 < 1e-3）；不满足时再看 Newton 预测改进
    n·½gᵀH⁻¹g < NEWTON_TOL 且 Hessian 正定。原因：θ 方向的曲率 ≈ 4·mean(N)（10⁵~10⁶），目标函数的浮点
    噪声底约 1e-11，对应的梯度噪声底 √(噪声·曲率) ≈ 1e-3~1e-2，大笔数股票达不到 1e-3 的投影梯度阈值，
    但此时剩余可改进的对数似然只有 1e-9~1e-5。
    返回 (原始参数 (α, δ, θ, η, m, r), 平均负对数似然（不含常数 c）, 是否收敛, 尺度化最优解 q, 是否满足 _converged)。"""
    B, S = np.asarray(B, float), np.asarray(S, float)
    sc = gpin_scale(B, S) if sc is None else sc
    c = float(np.mean(gammaln(B + 1) + gammaln(S + 1))) if c is None else c
    Q0 = np.clip(np.array(starts, float), GP_LB, GP_UB)
    Qend, Fend = bqn_batch(Q0, lambda Q: _gp_core(Q, B, S, sc, c), GP_LB, GP_UB, max_iter=max_iter)
    best = _polish(Qend, Fend, lambda q: gp_nll(q, B, S, sc, c), GP_LB, GP_UB, GP_BOUNDS, n_polish)
    q = best.x
    strict = _converged(best, GP_LB, GP_UB)
    ok = strict
    if not ok:
        dec, pd_ok = newton_decrement(q, B, S, sc, c)
        ok = pd_ok and dec < NEWTON_TOL
    return q_to_params(q, sc), best.fun - c, ok, q, strict


def gpin_rolling(code, pos, B, S, dates, window, min_obs):
    """单只股票逐日滚动估计 GPIN。pos 为各观测在全局交易日历中的序号（升序）；
    窗口定义与 pin_mle.rolling_worker 相同（截至 t 的最近 window 个交易日内该股的观测，至少 min_obs 个）。
    每天都用完整初值集合（网格 + 聚类 + 前一交易日最优解）。"""
    out = []
    warm = None
    Bf, Sf = B.astype(float), S.astype(float)
    for i in range(len(pos)):
        lo = pos[i] - window + 1
        j0 = np.searchsorted(pos, lo, side="left")
        n = i + 1 - j0
        if n < min_obs:
            continue
        b, s = Bf[j0:i + 1], Sf[j0:i + 1]
        sc = gpin_scale(b, s)
        c = float(np.mean(gammaln(b + 1) + gammaln(s + 1)))
        starts = gp_start_pool(b, s, sc, warm)
        par, fv, ok, q, strict = estimate_gpin_window(b, s, starts, sc, c)
        warm = par
        ll = -(fv + c) * n
        cp = gp_cpie(par, b, s)
        mom = gp_implied_moments(par)
        N = b + s
        corr_bs = float(np.corrcoef(b, s)[0, 1]) if b.std() > 0 and s.std() > 0 else np.nan
        a, d, th, eta, m, r = par
        out.append((dates[i], a, d, th, eta, m, r, m / (m + r), gpin_of(par), cp[-1], cp.mean(),
                    ll, n, ok, strict, gp_bound_flags(q), True, len(starts), corr_bs, mom["corr_BS"],
                    float(N.var(ddof=0)), mom["var_N"], float(N.mean()), mom["mean_N"]))
    cols = ["date", "alpha", "delta", "theta", "eta", "m", "r", "p", "gpin", "cpie", "cpie_mean",
            "loglik", "n_obs", "converged", "conv_strict", "bound", "multistart", "n_starts", "corr_bs", "corr_gpin",
            "var_n", "var_n_gpin", "mean_n", "mean_n_gpin"]
    df = pd.DataFrame(out, columns=cols)
    df.insert(1, "code", code)
    return code, df
