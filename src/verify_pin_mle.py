# -*- coding: utf-8 -*-
"""
PIN / DY 极大似然估计的验证脚本（可重复运行）。

运行（项目根目录）：
    .venv\\Scripts\\python.exe src\\verify_pin_mle.py [--parts 1,2,3,4,5,6] [--workers N]

六项验证：
    1. DY 解析梯度 vs 中心有限差分（真实窗口 × 随机参数；另核对批量版与单组版一致）
    2. DY 似然值 vs 独立慢速参考实现（对 6 个 ln w_j + ln Pois(B) + ln Pois(S) 直接做 scipy logsumexp）
    3. 模拟恢复：按 A 股笔数量级模拟 250 日 DY 数据（4 组真实参数 × 若干次），用生产设置（完整初值集合）估计
    4. 重构回归：EKOP 在 60 日窗口下对几只股票重估，与重构前的缓存 cache/pin/<code>.parquet 对比
    5. 嵌套检查：全量结果中 ℓ_DY ≥ ℓ_EKOP 的比例（需先跑完第 1 步）
    6. 抽样审计：随机抽 200 个股票-日，用完整初值集合 + 200 组随机初值穷举，统计生产设置找到同一最优解的比例
       （需先跑完第 1 步）
结果打印到控制台，并把明细写入 cache/pin_verify/。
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
from scipy.special import gammaln, logsumexp
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pin_mle as pm  # noqa: E402
from common import CACHE_DIR, PIN_MIN_OBS, PIN_WINDOW, load_pin_data, log  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT = CACHE_DIR / "pin_verify"
SAMPLE_CODES = ["000001", "600000", "600519", "300750", "601318"]


def _window(p, code, end=None, n=PIN_WINDOW):
    g = p[p["code"] == code].sort_values("date")
    if end is not None:
        g = g[g["date"] <= end]
    g = g.iloc[-n:]
    return g["B"].to_numpy(float), g["S"].to_numpy(float)


def _random_q(rng, B, S, sc, k):
    """在合理范围内随机生成 k 组尺度化 DY 参数。"""
    EB, ES = B.mean() / sc, S.mean() / sc
    return np.column_stack([
        rng.uniform(0.02, 0.98, k), rng.uniform(0.02, 0.98, k), rng.uniform(0.02, 0.98, k),
        EB * rng.uniform(0.2, 1.2, k), ES * rng.uniform(0.2, 1.2, k),
        rng.uniform(0.02, 1.5, k), rng.uniform(0.02, 1.5, k),
        rng.uniform(0.02, 1.5, k), rng.uniform(0.02, 1.5, k)])


def ref_loglik(params, B, S):
    """独立慢速参考实现：逐状态 ln w_j + ln Pois(B|λB_j) + ln Pois(S|λS_j)，scipy logsumexp。"""
    a, d, th, eb, es, mb, ms, db, ds = params
    w = np.array([(1 - a) * (1 - th), (1 - a) * th, a * (1 - d) * (1 - th), a * (1 - d) * th,
                  a * d * (1 - th), a * d * th])
    lb = [eb, eb + db, eb + mb, eb + mb + db, eb, eb + db]
    ls = [es, es + ds, es, es + ds, es + ms, es + ms + ds]
    terms = np.stack([np.log(w[j]) + poisson.logpmf(B, lb[j]) + poisson.logpmf(S, ls[j]) for j in range(6)])
    return float(logsumexp(terms, axis=0).sum())


# ----------------------------------------------------------------------------
def part1(p):
    log("【1】DY 解析梯度 vs 中心有限差分")
    rng = np.random.default_rng(1)
    worst, worst_rel, worst_batch = 0.0, 0.0, 0.0
    rows = []
    for code in SAMPLE_CODES:
        B, S = _window(p, code)
        sc = pm.dy_scale(B, S)
        Q = _random_q(rng, B, S, sc, 10)
        Fb, Gb = pm.dy_fg_batch(Q, B, S, sc)
        for k, q in enumerate(Q):
            f, g = pm.dy_nll(q, B, S, sc)
            worst_batch = max(worst_batch, abs(f - Fb[k]), float(np.abs(g - Gb[k]).max()))
            num = np.zeros(9)
            for i in range(9):
                h = 1e-5 * max(abs(q[i]), 1e-3) if i < 3 else 1e-6 * q[i]
                h = min(h, 0.5 * min(q[i] - pm.DY_LB[i], pm.DY_UB[i] - q[i])) if i < 3 else h
                e = np.zeros(9)
                e[i] = h
                num[i] = (pm.dy_nll(q + e, B, S, sc)[0] - pm.dy_nll(q - e, B, S, sc)[0]) / (2 * h)
            abs_err = np.abs(g - num)
            rel = abs_err / np.maximum(np.abs(num), 1.0)
            worst, worst_rel = max(worst, float(abs_err.max())), max(worst_rel, float(rel.max()))
            rows.append(rel)
    rel = np.array(rows)
    log(f"  {len(rel)} 组参数 × 9 个分量：相对误差 |g−g_fd|/max(|g_fd|,1) 中位数 {np.median(rel):.2e}，"
        f"最大 {worst_rel:.2e}；绝对误差最大 {worst:.2e}；批量版 vs 单组版最大差 {worst_batch:.2e}")
    return {"grad_rel_median": float(np.median(rel)), "grad_rel_max": worst_rel, "batch_vs_single": worst_batch}


def part2(p):
    log("【2】DY 似然值 vs 独立慢速参考实现")
    rng = np.random.default_rng(2)
    diffs, rels = [], []
    for code in SAMPLE_CODES:
        B, S = _window(p, code)
        sc = pm.dy_scale(B, S)
        for q in _random_q(rng, B, S, sc, 10):
            par = np.concatenate([q[:3], q[3:] * sc])
            fast, ref = pm.dy_loglik(par, B, S), ref_loglik(par, B, S)
            diffs.append(abs(fast - ref))
            rels.append(abs(fast - ref) / abs(ref))
        # 也核对一个边界附近的参数（Δ 取下界、θ 接近 0）
        par = np.array([0.3, 0.4, 1e-8, B.mean(), S.mean(), 0.2 * sc, 0.2 * sc, 1e-6 * sc, 1e-6 * sc])
        fast, ref = pm.dy_loglik(par, B, S), ref_loglik(par, B, S)
        diffs.append(abs(fast - ref))
        rels.append(abs(fast - ref) / abs(ref))
    log(f"  {len(diffs)} 组：总对数似然绝对差最大 {max(diffs):.2e}（相对 {max(rels):.2e}），中位数 {np.median(diffs):.2e}")
    return {"ll_absdiff_max": float(max(diffs)), "ll_reldiff_max": float(max(rels))}


SIM_SETS = {
    "A": [0.30, 0.50, 0.30, 10000, 10000, 4000, 4000, 6000, 6000],
    "B": [0.20, 0.40, 0.50, 8000, 9000, 3000, 5000, 4000, 3000],
    "C": [0.45, 0.60, 0.15, 15000, 14000, 6000, 7000, 10000, 9000],
    "D": [0.30, 0.50, 0.40, 12000, 12000, 800, 800, 3000, 3000],
}


def _sim_one(args):
    name, true, seed, n = args
    rng = np.random.default_rng(seed)
    a, d, th, eb, es, mb, ms, db, ds = true
    w = np.array([(1 - a) * (1 - th), (1 - a) * th, a * (1 - d) * (1 - th), a * (1 - d) * th,
                  a * d * (1 - th), a * d * th])
    lb = np.array([eb, eb + db, eb + mb, eb + mb + db, eb, eb + db])
    ls = np.array([es, es + ds, es, es + ds, es + ms, es + ms + ds])
    st = rng.choice(6, size=n, p=w)
    B = rng.poisson(lb[st]).astype(float)
    S = rng.poisson(ls[st]).astype(float)
    sc = pm.dy_scale(B, S)
    ep, _, _, _ = pm.estimate_pin_window(B, S)
    pool, _ = pm.dy_start_pool(B, S, sc, ep)
    est, f, ok, _ = pm.estimate_dy_window(B, S, pool, sc)
    # 样本内实现的状态占比（扣除抽样误差后的“可达”精度参照）
    cnt = np.bincount(st, minlength=6)
    real = np.array([cnt[2:].sum() / n, cnt[4:].sum() / max(cnt[2:].sum(), 1), cnt[[1, 3, 5]].sum() / n])
    ll_true = pm.dy_loglik(np.array(true, float), B, S)
    ll_est = -(f + float(np.mean(gammaln(B + 1) + gammaln(S + 1))) ) * n
    return name, seed, est, ok, real, ll_est - ll_true


def part3(workers, reps=25):
    log(f"【3】模拟恢复：{len(SIM_SETS)} 组真实参数 × {reps} 次，每次 250 日")
    tasks = [(nm, tr, 1000 * i + r, 250) for i, (nm, tr) in enumerate(SIM_SETS.items()) for r in range(reps)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_sim_one, tasks))
    rows = []
    for nm, seed, est, ok, real, dll in res:
        true = np.array(SIM_SETS[nm], float)
        adj_t, psos_t = pm.dy_measures(true)
        adj_e, psos_e = pm.dy_measures(est)
        rec = {"set": nm, "seed": seed, "converged": ok, "ll_est_minus_true": dll,
               "adjpin_true": adj_t, "adjpin_est": adj_e, "psos_true": psos_t, "psos_est": psos_e}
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
            r[k] = (np.abs(e).mean() if k in ("alpha", "delta", "theta") else (np.abs(e) / g[k + "_true"]).mean())
        for k in ("alpha", "delta", "theta"):
            r[k + "_vs样本占比"] = np.abs(g[k + "_est"] - g[k + "_real"]).mean()
        r["AdjPIN_MAE"] = np.abs(g["adjpin_est"] - g["adjpin_true"]).mean()
        r["AdjPIN_bias"] = (g["adjpin_est"] - g["adjpin_true"]).mean()
        r["PSOS_MAE"] = np.abs(g["psos_est"] - g["psos_true"]).mean()
        r["PSOS_bias"] = (g["psos_est"] - g["psos_true"]).mean()
        r["AdjPIN_true"], r["PSOS_true"] = g["adjpin_true"].iloc[0], g["psos_true"].iloc[0]
        summ.append(r)
    summ = pd.DataFrame(summ).set_index("set")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print("  概率参数为平均绝对误差；强度参数为平均相对误差（|估计−真值|/真值）")
        print(summ.T.to_string())
    return summ


def _ekop60(args):
    code, ps, B, S, d = args
    return pm.ekop_rolling(code, ps, B, S, d, 60, 50)


def part4(p, workers):
    log("【4】重构回归：EKOP 60 日窗口 vs 重构前缓存 cache/pin/")
    cal = pd.DatetimeIndex(sorted(p["date"].unique()))
    pos = pd.Series(np.arange(len(cal)), index=cal)
    codes = [c for c in SAMPLE_CODES if (CACHE_DIR / "pin" / f"{c}.parquet").exists()]
    tasks = []
    for c in codes:
        g = p[p["code"] == c].sort_values("date")
        tasks.append((c, pos.loc[g["date"]].to_numpy(), g["B"].to_numpy(), g["S"].to_numpy(), g["date"].to_numpy()))
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
        new = pd.concat(list(ex.map(_ekop60, tasks)), ignore_index=True)
    old = pd.concat([pd.read_parquet(CACHE_DIR / "pin" / f"{c}.parquet") for c in codes], ignore_index=True)
    m = old.merge(new, on=["date", "code"], suffixes=("_old", "_new"))
    dp = (m["pin_old"] - m["pin_new"]).abs()
    dl = (m["loglik_old"] - m["loglik_new"]).abs()
    log(f"  {len(codes)} 只股票、{len(m)} 个股票-日（旧 {len(old)}、新 {len(new)}）：PIN 完全相同 {(dp == 0).mean():.2%}，"
        f"|ΔPIN| 最大 {dp.max():.2e}、> 1e-6 的 {(dp > 1e-6).sum()} 个；|Δloglik| 最大 {dl.max():.2e}；"
        f"全网格重估标记一致 {(m['full_grid_refit_old'] == m['full_grid_refit_new']).mean():.2%}")
    return {"n": len(m), "pin_identical": float((dp == 0).mean()), "pin_absdiff_max": float(dp.max()),
            "ll_absdiff_max": float(dl.max())}


def part5():
    log("【5】嵌套检查：全量结果中 ℓ_DY ≥ ℓ_EKOP 的比例")
    a = pd.read_parquet(CACHE_DIR / "pin_params.parquet")
    d = a["dy_loglik"] - a["loglik"]
    neg = d[d < 0]
    log(f"  {len(a):,} 个股票-日：ℓ_DY ≥ ℓ_EKOP 的比例 {(d >= 0).mean():.4%}；ℓ_DY < ℓ_EKOP 的 {len(neg)} 个，"
        f"差值最小 {neg.min() if len(neg) else 0:.3e}，"
        f"差值 < −1e-4 的 {(d < -1e-4).sum()} 个、< −1e-2 的 {(d < -1e-2).sum()} 个")
    return {"n": len(a), "frac_ge": float((d >= 0).mean()), "n_neg": len(neg),
            "min_diff": float(neg.min()) if len(neg) else 0.0, "n_lt_1e-4": int((d < -1e-4).sum())}


def _audit_one(args):
    code, date, B, S, ekop, prod_par, prod_ll, seed = args
    rng = np.random.default_rng(seed)
    sc = pm.dy_scale(B, S)
    c = float(np.mean(gammaln(B + 1) + gammaln(S + 1)))
    pool, _ = pm.dy_start_pool(B, S, sc, ekop)            # 完整集合（不含热启动、不含生产解）
    starts = np.vstack([pool, _random_q(rng, B, S, sc, 200)])
    par, f, ok, _ = pm.estimate_dy_window(B, S, starts, sc, c, n_polish=6)
    ll = -(f + c) * len(B)
    return code, date, ll, par, prod_ll, prod_par


def part6(p, workers, n=200):
    log(f"【6】抽样审计：随机抽 {n} 个股票-日，完整初值集合 + 200 组随机初值穷举")
    a = pd.read_parquet(CACHE_DIR / "pin_params.parquet")
    smp = a.sample(n, random_state=20261204)
    cal = pd.DatetimeIndex(sorted(p["date"].unique()))
    pos = pd.Series(np.arange(len(cal)), index=cal)
    by = {c: g.sort_values("date") for c, g in p[p["code"].isin(smp["code"].unique())].groupby("code")}
    tasks = []
    dycols = ["dy_" + k for k in pm.DY_NAMES]
    for k, r in enumerate(smp.itertuples(index=False)):
        g = by[r.code]
        ps = pos.loc[g["date"]].to_numpy()
        t = pos[r.date]
        sel = (ps <= t) & (ps > t - PIN_WINDOW)
        B, S = g["B"].to_numpy(float)[sel], g["S"].to_numpy(float)[sel]
        assert len(B) == r.n_obs >= PIN_MIN_OBS
        rr = r._asdict()
        ekop = np.array([rr["alpha"], rr["delta"], rr["mu"], rr["eps_b"], rr["eps_s"]])
        prod = np.array([rr[c] for c in dycols])
        tasks.append((r.code, r.date, B, S, ekop, prod, rr["dy_loglik"], k))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_audit_one, tasks))
    rows = []
    for code, date, ll, par, pll, ppar in res:
        rows.append({"code": code, "date": date, "ll_exh": ll, "ll_prod": pll, "gap": ll - pll,
                     "adjpin_exh": pm.dy_measures(par)[0], "adjpin_prod": pm.dy_measures(ppar)[0],
                     "psos_exh": pm.dy_measures(par)[1], "psos_prod": pm.dy_measures(ppar)[1]})
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "audit.parquet", index=False)
    tol = 1e-3
    miss = df[df["gap"] > tol]
    dadj = (miss["adjpin_exh"] - miss["adjpin_prod"]).abs()
    dpsos = (miss["psos_exh"] - miss["psos_prod"]).abs()
    log(f"  生产解 ≥ 穷举解 − {tol}（总对数似然）的比例 {(df['gap'] <= tol).mean():.1%}"
        f"（其中生产解严格更好 {(df['gap'] < -tol).sum()} 个）；未找到最优的 {len(miss)} 个："
        f"似然差中位数 {miss['gap'].median() if len(miss) else 0:.3g}、最大 {miss['gap'].max() if len(miss) else 0:.3g}；"
        f"|ΔAdjPIN| 中位数 {dadj.median() if len(miss) else 0:.4f}、最大 {dadj.max() if len(miss) else 0:.4f}；"
        f"|ΔPSOS| 中位数 {dpsos.median() if len(miss) else 0:.4f}、最大 {dpsos.max() if len(miss) else 0:.4f}")
    allabs = (df["adjpin_exh"] - df["adjpin_prod"]).abs()
    log(f"  全部 {len(df)} 个样本 |ΔAdjPIN|：均值 {allabs.mean():.5f}，> 0.01 的 {(allabs > 0.01).sum()} 个")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="1,2,3,4,5,6")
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
        part5()
    if 6 in parts:
        part6(p, args.workers)
    log(f"验证完成，用时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
