# -*- coding: utf-8 -*-
"""
GPIN（Duarte, Hu & Young 2020）极大似然估计的验证脚本（可重复运行）。

运行（项目根目录）：
    .venv\\Scripts\\python.exe src\\verify_gpin_mle.py [--parts 1,2,3,4,5] [--workers N]

五项验证：
    1. 解析梯度 vs 五点中心有限差分（真实 60 日窗口 × 随机参数；另核对批量版与单组版一致）
    2. 似然值 vs 两个独立的慢速参考实现：
       (a) 对 λ 做数值积分：对每个交易日、每个状态，在对数域里对 Gamma 密度 × 两个泊松概率的乘积
           在 u = ln λ 的细网格上求和（logsumexp），不使用负二项闭式；
       (b) scipy.stats 的 nbinom.logpmf × binom.logpmf 的三状态混合
    3. 模拟恢复：按模型生成 A 股量级的数据（m = 25,000，r = 7.5，θ = 0.5），η、α 取几组，
       在 60 日与 250 日窗口下用生产设置（完整初值集合）估计，比较 gpin 与各参数的误差；
       另用 EKOP（泊松、无 Gamma 噪声）数据检查嵌套关系（r → ∞ 时 gpin → PIN）
    4. 抽样审计：从全量结果中随机抽 200 个股票-日，用完整初值集合 + 300 组随机初值穷举
       （第一阶段迭代 300 步、精修 6 个候选解），统计生产设置找到全局最优的比例（需先跑完第 1 步）
    5. 与 60 日 EKOP 旧结果的口径核对：cache/pin_params_w60.parquet 的 n_obs 与 GPIN 的 n_obs 是否一致，
       其 loglik 是否为含 −ln B! − ln S! 的完整对数似然（按存储的参数重算核对；需先跑完第 1 步）
结果打印到控制台，并把明细写入 cache/gpin_verify/。
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp
from scipy.stats import binom, nbinom, poisson

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpin_mle as gm  # noqa: E402
from common import CACHE_DIR, GPIN_MIN_OBS, GPIN_WINDOW, load_pin_data, log  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT = CACHE_DIR / "gpin_verify"
SAMPLE_CODES = ["000001", "600000", "600519", "300750", "601318"]


def _window(p, code, end_offset=0, n=GPIN_WINDOW):
    g = p[p["code"] == code].sort_values("date")
    if end_offset:
        g = g.iloc[:-end_offset]
    g = g.iloc[-n:]
    return g["B"].to_numpy(float), g["S"].to_numpy(float)


def random_q(rng, B, S, sc, k):
    """在合理范围内随机生成 k 组尺度化 GPIN 参数（θ 在 B/N 的 10%~90% 分位之间，η、r 取对数均匀）。"""
    x = B / (B + S)
    lo, hi = np.quantile(x, [0.1, 0.9])
    return np.column_stack([
        rng.uniform(0.02, 0.98, k), rng.uniform(0.02, 0.98, k), rng.uniform(lo, hi, k),
        np.exp(rng.uniform(math.log(0.005), math.log(1.5), k)), rng.uniform(0.4, 1.2, k),
        rng.uniform(math.log(0.5), math.log(300), k) + gm.R_SHIFT])


def _states(params):
    a, d, th, eta, m, r = params
    w = np.array([1 - a, a * d, a * (1 - d)])
    b = np.array([th, th + eta, th])                 # 买单强度系数（乘 λ）
    s = np.array([1 - th, 1 - th, 1 - th + eta])     # 卖单强度系数
    return w, b, s


def ref_loglik_integral(params, B, S, du=2e-5):
    """参考实现 (a)：直接对 λ 数值积分（不使用负二项闭式）。
    ln L_t = ln Σ_j w_j ∫ Gamma(λ; r, p/(1−p)) · Pois(B; b_j λ) · Pois(S; s_j λ) dλ，
    变量替换 λ = e^u，在 u ∈ [ln N − 5, ln N + 3] 上以步长 du 求和（对数域 logsumexp）。
    被积函数在 u 上的宽度约 1/√(N+r)，步长 2e-5 时每个标准差内有数百个格点。"""
    a, d, th, eta, m, r = params
    scale = m / r                                     # Gamma 尺度 p/(1−p) = m/r
    w, bb, ss = _states(params)
    tot = 0.0
    for Bt, St in zip(B, S):
        N = Bt + St
        u = np.arange(math.log(N) - 5, math.log(N) + 3, du)
        lam = np.exp(u)
        lg = (r - 1) * u - lam / scale - gammaln(r) - r * math.log(scale) + u   # Gamma 密度 × 雅可比 e^u
        terms = [math.log(w[j]) + logsumexp(lg + poisson.logpmf(Bt, bb[j] * lam) + poisson.logpmf(St, ss[j] * lam))
                 + math.log(du) for j in range(3)]
        tot += float(logsumexp(terms))
    return tot


def ref_loglik_nbbinom(params, B, S):
    """参考实现 (b)：三状态的 nbinom(N; r, 均值 M_j) × binom(B; N, π_j) 混合（scipy.stats）。"""
    a, d, th, eta, m, r = params
    w, bb, ss = _states(params)
    N = (B + S).astype(int)
    Bi = B.astype(int)
    terms = []
    for j in range(3):
        M = m * (bb[j] + ss[j])
        pi = bb[j] / (bb[j] + ss[j])
        terms.append(math.log(w[j]) + nbinom.logpmf(N, r, r / (r + M)) + binom.logpmf(Bi, N, pi))
    return float(logsumexp(np.stack(terms), axis=0).sum())


# ----------------------------------------------------------------------------
def part1(p):
    log("【1】解析梯度 vs 五点中心有限差分")
    rng = np.random.default_rng(1)
    rows, worst_batch = [], 0.0
    for code in SAMPLE_CODES:
        for off in (0, 200):
            B, S = _window(p, code, off)
            sc = gm.gpin_scale(B, S)
            c = float(np.mean(gammaln(B + 1) + gammaln(S + 1)))
            Q = random_q(rng, B, S, sc, 8)
            # 另加该窗口的估计最优点（梯度接近 0，检验绝对误差）
            par, _, _, qopt, _ = gm.estimate_gpin_window(B, S, gm.gp_start_pool(B, S, sc), sc, c)
            Q = np.vstack([Q, qopt[None]])
            Fb, Gb = gm.gp_fg_batch(Q, B, S, sc, c)
            for k, q in enumerate(Q):
                f, g = gm.gp_nll(q, B, S, sc, c)
                worst_batch = max(worst_batch, abs(f - Fb[k]), float(np.abs(g - Gb[k]).max()))
                num = np.zeros(6)
                for i in range(6):
                    # θ 方向的状态后验随 θ 变化很陡（Δu ≈ 4e4·Δθ），五点差分步长须更小
                    h = (1e-5 if i == 2 else 1e-4) * max(abs(q[i]), 1e-2)
                    if i < 4:
                        h = min(h, 0.25 * (q[i] - gm.GP_LB[i]), 0.25 * (gm.GP_UB[i] - q[i]))
                    fs = []
                    for t in (2, 1, -1, -2):
                        e = np.zeros(6)
                        e[i] = t * h
                        fs.append(gm.gp_nll(q + e, B, S, sc, c)[0])
                    num[i] = (-fs[0] + 8 * fs[1] - 8 * fs[2] + fs[3]) / (12 * h)
                rel = np.abs(g - num) / np.maximum(np.abs(num), 1.0)
                rows.append(rel)
    rel = np.array(rows)
    log(f"  {len(rel)} 组参数 × 6 个分量：相对误差 |g−g_fd|/max(|g_fd|,1) 中位数 {np.median(rel):.2e}，"
        f"最大 {rel.max():.2e}（各分量最大：{', '.join(f'{n} {v:.1e}' for n, v in zip(gm.GPIN_NAMES, rel.max(0)))}）；"
        f"批量版 vs 单组版最大差 {worst_batch:.2e}")
    return {"grad_rel_median": float(np.median(rel)), "grad_rel_max": float(rel.max()), "batch_vs_single": worst_batch}


def part2(p):
    log("【2】似然值 vs 独立慢速参考实现（(a) 对 λ 数值积分；(b) scipy nbinom × binom）")
    rng = np.random.default_rng(2)
    rec = []
    for code in SAMPLE_CODES:
        B, S = _window(p, code)
        sc = gm.gpin_scale(B, S)
        Q = random_q(rng, B, S, sc, 3)
        par_list = [gm.q_to_params(q, sc) for q in Q]
        par_list.append(np.array([0.3, 0.6, 0.5, 0.05, B.mean() + S.mean(), 1e4]))   # r 很大（接近 EKOP）
        par_list.append(np.array([0.2, 0.3, 0.45, 0.2, B.mean() + S.mean(), 0.8]))   # r 很小
        for par in par_list:
            fast = gm.gp_loglik(par, B, S)
            ra, rb = ref_loglik_integral(par, B, S), ref_loglik_nbbinom(par, B, S)
            rec.append((abs(fast - ra), abs(fast - ra) / abs(ra), abs(fast - rb), abs(fast - rb) / abs(rb)))
    # 含 B = 0 或 S = 0 的窗口（一字涨跌停日）
    z = p[(p["B"] == 0) | (p["S"] == 0)][["code", "date"]].iloc[0]
    g = p[(p["code"] == z["code"]) & (p["date"] <= z["date"])].sort_values("date").iloc[-GPIN_WINDOW:]
    B, S = g["B"].to_numpy(float), g["S"].to_numpy(float)
    par = np.array([0.3, 0.5, 0.5, 0.1, (B + S).mean(), 5.0])
    fast = gm.gp_loglik(par, B, S)
    ra, rb = ref_loglik_integral(par, B, S), ref_loglik_nbbinom(par, B, S)
    rec.append((abs(fast - ra), abs(fast - ra) / abs(ra), abs(fast - rb), abs(fast - rb) / abs(rb)))
    r = np.array(rec)
    log(f"  {len(r)} 组（窗口 {GPIN_WINDOW} 日，含 1 个带 B 或 S = 0 的窗口）：")
    log(f"    (a) 数值积分：总对数似然绝对差最大 {r[:, 0].max():.2e}（相对 {r[:, 1].max():.2e}），中位数 {np.median(r[:, 0]):.2e}")
    log(f"    (b) nbinom×binom：总对数似然绝对差最大 {r[:, 2].max():.2e}（相对 {r[:, 3].max():.2e}），中位数 {np.median(r[:, 2]):.2e}")
    return {"int_absdiff_max": float(r[:, 0].max()), "int_reldiff_max": float(r[:, 1].max()),
            "nb_absdiff_max": float(r[:, 2].max()), "nb_reldiff_max": float(r[:, 3].max())}


# 模拟参数 (α, δ, θ, η, m, r)；A 股量级：m ≈ 25,000，r ≈ 7.5（N 的变异系数约 0.36），θ ≈ 0.5
SIM_SETS = {
    "A": [0.30, 0.50, 0.50, 0.15, 25000, 7.5],
    "B": [0.50, 0.40, 0.50, 0.08, 25000, 7.5],
    "C": [0.15, 0.60, 0.50, 0.30, 25000, 7.5],
    "D": [0.60, 0.50, 0.50, 0.03, 25000, 7.5],
    "E": [0.30, 0.50, 0.48, 0.01, 25000, 7.5],
}
EKOP_SET = (0.3, 0.6, 3750.0, 12500.0, 12500.0)        # EKOP (α, δ_坏消息, μ, εb, εs)：嵌套检查


def simulate(params, n, rng):
    """按 GPIN 模型模拟 n 天的 (B, S) 与状态（0 无信息、1 利好、2 利空）。"""
    a, d, th, eta, m, r = params
    w, bb, ss = _states(params)
    st = rng.choice(3, size=n, p=w)
    lam = rng.gamma(r, m / r, size=n)
    B = rng.poisson(bb[st] * lam).astype(float)
    S = rng.poisson(ss[st] * lam).astype(float)
    return B, S, st


def _sim_one(args):
    name, true, seed, n = args
    rng = np.random.default_rng(seed)
    if name == "EKOP":
        a, dbad, mu, eb, es = true
        st = rng.choice(3, size=n, p=[1 - a, a * (1 - dbad), a * dbad])
        B = rng.poisson(np.where(st == 1, eb + mu, eb)).astype(float)
        S = rng.poisson(np.where(st == 2, es + mu, es)).astype(float)
    else:
        B, S, st = simulate(true, n, rng)
    sc = gm.gpin_scale(B, S)
    c = float(np.mean(gammaln(B + 1) + gammaln(S + 1)))
    est, f, ok, q, _ = gm.estimate_gpin_window(B, S, gm.gp_start_pool(B, S, sc), sc, c)
    ll_est = -(f + c) * n
    a_real = float((st > 0).mean())
    d_real = float((st == 1).sum() / max((st > 0).sum(), 1))
    if name == "EKOP":
        ll_true = np.nan
    else:
        ll_true = gm.gp_loglik(np.array(true, float), B, S)
    cp = gm.gp_cpie(est, B, S)
    cls_acc = float(((cp > 0.5) == (st > 0)).mean())
    return name, n, seed, est, ok, a_real, d_real, ll_est - ll_true, cls_acc, gm.gp_bound_flags(q)


def part3(workers, reps=40):
    log(f"【3】模拟恢复：{len(SIM_SETS)} 组真实参数 × {{60, 250}} 日 × {reps} 次；另加 EKOP 嵌套检查")
    tasks = [(nm, tr, 1000 * i + rr + 100000 * (n == 250), n) for i, (nm, tr) in enumerate(SIM_SETS.items())
             for n in (60, 250) for rr in range(reps)]
    tasks += [("EKOP", EKOP_SET, 900000 + rr, n) for n in (60, 250) for rr in range(10)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_sim_one, tasks, chunksize=2))
    rows = []
    for nm, n, seed, est, ok, a_real, d_real, dll, acc, bnd in res:
        rec = {"set": nm, "n": n, "seed": seed, "converged": ok, "ll_est_minus_true": dll, "cls_acc": acc,
               "bound": bnd, "alpha_real": a_real, "delta_real": d_real, "gpin_est": gm.gpin_of(est)}
        for i, k in enumerate(gm.GPIN_NAMES):
            rec[k + "_est"] = est[i]
        if nm == "EKOP":
            a, dbad, mu, eb, es = EKOP_SET
            rec["gpin_true"] = a * mu / (a * mu + eb + es)
            rec["gpin_real"] = a_real * mu / (a_real * mu + eb + es)
        else:
            true = np.array(SIM_SETS[nm], float)
            rec["gpin_true"] = gm.gpin_of(true)
            rec["gpin_real"] = a_real * true[3] / (1 + a_real * true[3])   # 以样本内信息日占比代入
            for i, k in enumerate(gm.GPIN_NAMES):
                rec[k + "_true"] = true[i]
        rows.append(rec)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "sim_recovery.parquet", index=False)
    summ = []
    for (nm, n), g in df[df["set"] != "EKOP"].groupby(["set", "n"]):
        r = {"set": nm, "n": n, "gpin_true": g["gpin_true"].iloc[0], "收敛率": g["converged"].mean(),
             "ℓ_est≥ℓ_true": (g["ll_est_minus_true"] >= -1e-6).mean(),
             "gpin_MAE": (g["gpin_est"] - g["gpin_true"]).abs().mean(),
             "gpin_bias": (g["gpin_est"] - g["gpin_true"]).mean(),
             "gpin_MAE_vs样本": (g["gpin_est"] - g["gpin_real"]).abs().mean(),
             "状态分类准确率": g["cls_acc"].mean()}
        for k in gm.GPIN_NAMES:
            e = g[k + "_est"] - g[k + "_true"]
            r[k] = e.abs().mean() if k in ("alpha", "delta", "theta") else (e.abs() / g[k + "_true"]).mean()
        r["alpha_vs样本"] = (g["alpha_est"] - g["alpha_real"]).abs().mean()
        r["贴边界"] = (g["bound"] != "").mean()
        summ.append(r)
    summ = pd.DataFrame(summ).set_index(["set", "n"])
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4f}".format):
        print("  α、δ、θ 为平均绝对误差；η、m、r 为平均相对误差（|估计−真值|/真值）；gpin_MAE_vs样本 为相对“样本内信息日占比代入的 gpin”的误差")
        print(summ.T.to_string())
    ek = df[df["set"] == "EKOP"]
    for n, g in ek.groupby("n"):
        log(f"  EKOP 嵌套检查（{n} 日，{len(g)} 次）：PIN 真值 {g['gpin_true'].iloc[0]:.4f}，gpin 估计均值 "
            f"{g['gpin_est'].mean():.4f}、MAE {(g['gpin_est'] - g['gpin_true']).abs().mean():.4f}；"
            f"r 估计中位数 {g['r_est'].median():.3g}（r 贴上界 {(g['bound'].str.contains('r_hi')).mean():.0%}）；"
            f"θ 估计均值 {g['theta_est'].mean():.4f}（真值 0.5），η 估计均值 {g['eta_est'].mean():.4f}（真值 0.15）")
    return summ


def _audit_one(args):
    code, date, B, S, prod_par, prod_ll, seed = args
    rng = np.random.default_rng(seed)
    sc = gm.gpin_scale(B, S)
    c = float(np.mean(gammaln(B + 1) + gammaln(S + 1)))
    pool = gm.gp_start_pool(B, S, sc)                 # 完整集合（不含热启动、不含生产解）
    starts = np.vstack([pool, random_q(rng, B, S, sc, 300)])
    par, f, ok, _, _ = gm.estimate_gpin_window(B, S, starts, sc, c, n_polish=6, max_iter=300)
    ll = -(f + c) * len(B)
    return code, date, ll, par, prod_ll, prod_par


def part4(p, workers, n=200):
    log(f"【4】抽样审计：随机抽 {n} 个股票-日，完整初值集合 + 300 组随机初值穷举（300 步、精修 6 个）")
    a = pd.read_parquet(CACHE_DIR / "gpin_params.parquet")
    smp = a.sample(n, random_state=20261205)
    cal = pd.DatetimeIndex(sorted(p["date"].unique()))
    pos = pd.Series(np.arange(len(cal)), index=cal)
    by = {c: g.sort_values("date") for c, g in p[p["code"].isin(smp["code"].unique())].groupby("code")}
    tasks = []
    for k, r in enumerate(smp.itertuples(index=False)):
        g = by[r.code]
        ps = pos.loc[g["date"]].to_numpy()
        t = pos[r.date]
        sel = (ps <= t) & (ps > t - GPIN_WINDOW)
        B, S = g["B"].to_numpy(float)[sel], g["S"].to_numpy(float)[sel]
        assert len(B) == r.n_obs >= GPIN_MIN_OBS
        rr = r._asdict()
        prod = np.array([rr[c] for c in gm.GPIN_NAMES])
        tasks.append((r.code, r.date, B, S, prod, rr["loglik"], k))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_audit_one, tasks))
    rows = []
    for code, date, ll, par, pll, ppar in res:
        rows.append({"code": code, "date": date, "ll_exh": ll, "ll_prod": pll, "gap": ll - pll,
                     "gpin_exh": gm.gpin_of(par), "gpin_prod": gm.gpin_of(ppar)})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "audit.parquet", index=False)
    tol = 1e-3
    miss = df[df["gap"] > tol]
    dg = (miss["gpin_exh"] - miss["gpin_prod"]).abs()
    log(f"  生产解 ≥ 穷举解 − {tol}（总对数似然）的比例 {(df['gap'] <= tol).mean():.1%}"
        f"（其中生产解严格更好 {(df['gap'] < -tol).sum()} 个）；未找到最优的 {len(miss)} 个："
        f"似然差中位数 {miss['gap'].median() if len(miss) else 0:.3g}、最大 {miss['gap'].max() if len(miss) else 0:.3g}；"
        f"|Δgpin| 中位数 {dg.median() if len(miss) else 0:.5f}、最大 {dg.max() if len(miss) else 0:.5f}")
    allabs = (df["gpin_exh"] - df["gpin_prod"]).abs()
    log(f"  全部 {len(df)} 个样本 |Δgpin|：均值 {allabs.mean():.2e}，最大 {allabs.max():.2e}")
    return df


def part5(p):
    log("【5】与 60 日 EKOP 旧结果的口径核对（cache/pin_params_w60.parquet）")
    path = CACHE_DIR / "pin_params_w60.parquet"
    if not path.exists():
        log("  缺少 cache/pin_params_w60.parquet，跳过")
        return None
    e = pd.read_parquet(path)
    a = pd.read_parquet(CACHE_DIR / "gpin_params.parquet", columns=["date", "code", "n_obs", "loglik"])
    m = a.merge(e[["date", "code", "n_obs", "loglik"]], on=["date", "code"], suffixes=("_g", "_e"))
    log(f"  GPIN {len(a):,} 个、EKOP60 {len(e):,} 个股票-日，可合并 {len(m):,} 个；n_obs 一致的比例 "
        f"{(m['n_obs_g'] == m['n_obs_e']).mean():.4%}")
    # 按存储的 EKOP 参数重算完整对数似然（含 −ln B! − ln S!），核对口径
    cal = pd.DatetimeIndex(sorted(p["date"].unique()))
    pos = pd.Series(np.arange(len(cal)), index=cal)
    smp = e.sample(20, random_state=7)
    diffs = []
    for r in smp.itertuples(index=False):
        g = p[p["code"] == r.code].sort_values("date")
        ps = pos.loc[g["date"]].to_numpy()
        t = pos[r.date]
        sel = (ps <= t) & (ps > t - GPIN_WINDOW)
        B, S = g["B"].to_numpy(float)[sel], g["S"].to_numpy(float)[sel]
        assert len(B) == r.n_obs
        # EKOP（δ = 坏消息概率）：三状态泊松混合的完整对数似然
        w = [1 - r.alpha, r.alpha * (1 - r.delta), r.alpha * r.delta]
        lb = [r.eps_b, r.eps_b + r.mu, r.eps_b]
        ls = [r.eps_s, r.eps_s, r.eps_s + r.mu]
        terms = np.stack([math.log(max(w[j], 1e-300)) + poisson.logpmf(B, lb[j]) + poisson.logpmf(S, ls[j])
                          for j in range(3)])
        diffs.append(abs(float(logsumexp(terms, axis=0).sum()) - r.loglik))
    log(f"  20 个抽样：按存储参数重算的完整对数似然（含 −ln B! − ln S!）与存储的 loglik 最大绝对差 {max(diffs):.2e}"
        f"（不含阶乘项时两者会相差约 Σ(ln B! + ln S!) ≈ 10⁶ 量级）")
    return {"n_merge": len(m), "n_obs_equal": float((m["n_obs_g"] == m["n_obs_e"]).mean()),
            "ll_recalc_absdiff_max": float(max(diffs))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="1,2,3,4,5")
    ap.add_argument("--workers", type=int, default=max(1, min(60, (os.cpu_count() or 2) - 2)))
    args = ap.parse_args()
    parts = {int(x) for x in args.parts.split(",")}
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = load_pin_data()
    if 1 in parts:
        part1(p)
    if 2 in parts:
        part2(p)
    if 3 in parts:
        part3(args.workers)
    if 4 in parts:
        part4(p, args.workers)
    if 5 in parts:
        part5(p)
    log(f"验证完成，用时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
