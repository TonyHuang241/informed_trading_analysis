# -*- coding: utf-8 -*-
"""
VPIN（vpin.py）的验证脚本（可重复运行；需先运行 step1_build_factors.py --only-vpin）。

运行（项目根目录）：
    .venv\\Scripts\\python.exe src\\verify_vpin.py

对 SAMPLE_CODES 中的 3 只股票（000001：样本内有涨停封板日；601995：样本内停牌天数最多；001280：样本期内上市）：
    1. 分钟数据提取抽查：对新、旧格式各 2 个交易日，用与 vpin.py 无关的写法（逐股票 groupby）重新读原始 parquet，
       与 cache/vpin_minutes/ 中的 close、vol 比较。
    2. 朴素实现对照：完全独立、逐 bar 逐桶显式循环（ΔP 逐 bar 前向填充，σ 与日均量逐日按窗口重新拼接计算，
       桶按“剩余容量”一点点填）重算日度 VPIN，与 cache/vpin_daily.parquet 比较 vpin、n_buckets、sigma、bucket_size。
       vpin 最大绝对差应 < 1e-8。
    3. 桶的守恒：朴素实现中每个已完成桶的买量 + 卖量 = 1；向量化实现中分别插值累计买量与累计卖量，B + S = 1。
    4. 已完成桶数 = floor(累计 U)：朴素实现每日收盘时的已完成桶数等于其累计 U 的下取整，
       且等于缓存中 n_buckets 的累计和；最后一个未填满的桶不计入。
    5. 无未来函数：对若干个日子 d，把 d 日及以后的价格、成交量随机改掉后用 vpin.vpin_stock 重算，
       d 日的 σ、桶大小与 d 日之前的全部输出逐位不变（同时确认 d+1 日的 σ 确实变化，说明改动生效）。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vpin as V  # noqa: E402
from common import VPIN_BUCKETS_PER_DAY, VPIN_MIN_OBS, VPIN_N_BUCKETS, VPIN_WINDOW, load_pin_data, log  # noqa: E402

SAMPLE_CODES = ["000001", "601995", "001280"]
TOL_VPIN = 1e-8


def phi(x: float) -> float:
    """标准正态分布函数（用 math.erfc，独立于 scipy.special.ndtr）。"""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


# ----------------------------------------------------------------------------
# 1. 分钟数据提取抽查
# ----------------------------------------------------------------------------
def check_extraction(codes: list[str], days: list[pd.Timestamp]) -> float:
    src = V.minute_sources()
    old = [d for d in days if src[d][1]]
    new = [d for d in days if not src[d][1]]
    test_days = [old[0], old[-1]] + ([new[0], new[-1]] if new else [])
    worst = 0.0
    for d in test_days:
        raw = V.read_minute_raw(*src[d])
        raw = raw[raw["code"].str[:6].isin(SAMPLE_CODES)]
        with np.load(V.MINUTE_CACHE / f"{d:%Y%m%d}.npz") as z:
            cc = list(z["codes"])
            C, Vv = z["close"], z["vol"]
        for code, g in raw.groupby(raw["code"].str[:6]):
            g = g.assign(_t=pd.to_datetime(g["trade_time"])).sort_values("_t")
            hm = g["_t"].dt.strftime("%H:%M")
            g = g[hm <= "15:00"]
            hm = hm[hm <= "15:00"]
            auction_vol = g.loc[hm == "09:30", "vol"].fillna(0).sum()
            g = g[hm != "09:30"]
            exp_v = g["vol"].fillna(0).to_numpy(float).copy()
            exp_v[0] += auction_vol
            exp_c = g["close"].to_numpy(float)
            if src[d][1]:
                exp_c = np.round(exp_c, 3)
            exp_c = np.where(exp_c > 0, exp_c, np.nan)
            assert len(g) == 240, (d, code, len(g))
            j = cc.index(code)
            dv = np.max(np.abs(exp_v - Vv[j]))
            same_nan = np.array_equal(np.isnan(exp_c), np.isnan(C[j]))
            dc = np.nanmax(np.abs(exp_c - C[j])) if np.isfinite(exp_c).any() else 0.0
            worst = max(worst, dv, dc, 0.0 if same_nan else np.inf)
        log(f"  {d:%Y-%m-%d}（{'zip 旧格式' if src[d][1] else '文件夹新格式'}）：已比较 {raw['code'].str[:6].nunique()} 只股票")
    return worst


# ----------------------------------------------------------------------------
# 2~4. 朴素实现
# ----------------------------------------------------------------------------
def naive_vpin(close: np.ndarray, vol: np.ndarray, adj: np.ndarray) -> dict:
    """逐 bar、逐桶显式循环的 VPIN（与 vpin.vpin_stock 独立实现）。返回逐日结果与桶守恒误差。"""
    D = close.shape[0]
    valid = [d for d in range(D)
             if np.nansum(vol[d]) > 0 and math.isfinite(adj[d]) and adj[d] > 0]
    # ΔP：有效日首尾相接，逐 bar 前向填充
    dp, dvol = {}, {}
    prev = None
    for d in valid:
        row = np.empty(V.N_BAR)
        tot = 0.0
        for i in range(V.N_BAR):
            c = close[d, i]
            p = c * adj[d] if (math.isfinite(c) and c > 0) else None
            cur = p if p is not None else prev
            row[i] = (cur - prev) if (cur is not None and prev is not None) else np.nan
            prev = cur
            vv = vol[d, i]
            tot += (vv if math.isfinite(vv) else 0.0) / adj[d]
        dp[d] = row
        dvol[d] = tot
    # σ 与桶大小：逐日按窗口 [d−120, d−1] 重新拼接
    sigma, vb = {}, {}
    for d in valid:
        win = [k for k in valid if d - VPIN_WINDOW <= k <= d - 1]
        if len(win) < VPIN_MIN_OBS:
            continue
        arr = np.concatenate([dp[k] for k in win])
        arr = arr[np.isfinite(arr)]
        s = float(np.std(arr, ddof=1))
        adv = float(np.mean([dvol[k] for k in win]))
        if s > 0 and adv > 0:
            sigma[d], vb[d] = s, adv / VPIN_BUCKETS_PER_DAY
    # 桶：按剩余容量逐 bar 填充
    oi = []
    bs_err = 0.0
    buy = sell = 0.0
    remaining = 1.0
    U = 0.0
    rows = []
    for d in sorted(sigma):
        n_before = len(oi)
        for i in range(V.N_BAR):
            vv = vol[d, i]
            x = (vv if math.isfinite(vv) else 0.0) / adj[d] / vb[d]
            if x <= 0:
                continue
            U += x
            z = phi(dp[d][i] / sigma[d])
            while x > 0:
                if x >= remaining:                    # 填满当前桶
                    take = remaining
                    buy += take * z
                    sell += take * (1.0 - z)
                    x -= take
                    oi.append(abs(buy - sell))
                    bs_err = max(bs_err, abs(buy + sell - 1.0))
                    buy = sell = 0.0
                    remaining = 1.0
                else:
                    buy += x * z
                    sell += x * (1.0 - z)
                    remaining -= x
                    x = 0.0
        k = len(oi)
        rows.append({"d": d, "sigma": sigma[d], "bucket_size": vb[d] * adj[d], "cum": k, "n_buckets": k - n_before,
                     "floorU": math.floor(U), "vpin": (sum(oi[-VPIN_N_BUCKETS:]) / VPIN_N_BUCKETS
                                                       if k >= VPIN_N_BUCKETS else np.nan)})
    return {"daily": pd.DataFrame(rows), "bs_err": bs_err, "n_buckets": len(oi),
            "partial": 1.0 - remaining}


# ----------------------------------------------------------------------------
# 5. 无未来函数
# ----------------------------------------------------------------------------
def check_no_lookahead(close, vol, adj, valid, rng) -> tuple[int, int, int]:
    base = V.vpin_stock(close, vol, adj, valid)
    comp = np.flatnonzero(base["computable"])
    test = comp[np.linspace(0, len(comp) - 2, 6).astype(int)]
    n_ok = n_sens = 0
    for d in test:
        c2, v2 = close.copy(), vol.copy()
        c2[d:] *= rng.uniform(0.7, 1.3, size=c2[d:].shape)
        v2[d:] *= rng.uniform(0.2, 5.0, size=v2[d:].shape)
        r = V.vpin_stock(c2, v2, adj, valid)
        same_d = (r["sigma"][d] == base["sigma"][d]) and (r["bucket_adj"][d] == base["bucket_adj"][d]) \
            and (r["bucket_size"][d] == base["bucket_size"][d])
        same_before = all(np.array_equal(r[k][:d], base[k][:d], equal_nan=True)
                          for k in ["sigma", "bucket_adj", "vpin", "cum_buckets", "n_buckets", "computable"])
        n_ok += int(same_d and same_before)
        nxt = comp[comp > d]
        if len(nxt) and r["sigma"][nxt[0]] != base["sigma"][nxt[0]]:
            n_sens += 1
    return n_ok, n_sens, len(test)


def main() -> None:
    codes = sorted(load_pin_data()["code"].unique())
    days = list(V.minute_sources())
    daily = pd.read_parquet(V.DAILY_PATH)
    log(f"读取分钟缓存（{len(days)} 个交易日）与 cache/vpin_daily.parquet（{len(daily):,} 行）...")
    close, vol, _ = V.load_minute_panel(days, codes)
    adj = V.load_adj_factor(codes, days)
    cal = pd.DatetimeIndex(days)
    rng = np.random.default_rng(0)
    passed = True

    log("1. 分钟数据提取抽查")
    w = check_extraction(codes, days)
    ok = w == 0.0
    passed &= ok
    log(f"  close、vol 与原始文件的最大绝对差 {w:.3g}（NaN 位置一致）→ {'通过' if ok else '未通过'}")

    for code in SAMPLE_CODES:
        j = codes.index(code)
        a = adj[code].to_numpy()
        valid = (vol[j].sum(axis=1) > 0) & np.isfinite(a) & (a > 0)
        log(f"== {code}：有效日 {int(valid.sum())} 天（日历 {len(days)} 天）")

        nv = naive_vpin(close[j], vol[j], a)
        nd = nv["daily"]
        nd["date"] = cal[nd["d"].to_numpy()]
        cd = daily[daily["code"] == code].set_index("date")
        m = pd.merge(nd.set_index("date"), cd, left_index=True, right_index=True, how="outer", suffixes=("", "_c"))
        both_rows = m["sigma"].notna() & m["sigma_c"].notna()
        same_rows = bool(both_rows.all())
        dv = (m["vpin"] - m["vpin_c"]).abs()
        same_nan = bool((m["vpin"].isna() == m["vpin_c"].isna()).all())
        d_vpin = float(dv.max())
        d_sig = float(((m["sigma"] - m["sigma_c"]) / m["sigma_c"]).abs().max())
        d_bs = float(((m["bucket_size"] - m["bucket_size_c"]) / m["bucket_size_c"]).abs().max())
        nb_same = bool((m["n_buckets"] == m["n_buckets_c"]).all())
        ok2 = same_rows and same_nan and d_vpin < TOL_VPIN and nb_same and d_sig < 1e-9 and d_bs < 1e-9
        passed &= ok2
        log(f"  2. 朴素实现 vs 缓存：可计算日 {len(m)} 天（两边一致：{same_rows}），有 VPIN 值 {int(m['vpin'].notna().sum())} 天；"
            f"vpin 最大绝对差 {d_vpin:.3g}，σ 最大相对差 {d_sig:.3g}，桶大小最大相对差 {d_bs:.3g}，"
            f"n_buckets 完全一致：{nb_same} → {'通过' if ok2 else '未通过'}")

        r = V.vpin_stock(close[j], vol[j], a, valid, detail=True)
        e_vec = float(np.abs(r["B"] + r["S"] - 1.0).max())
        ok3 = nv["bs_err"] < 1e-9 and e_vec < 1e-9
        passed &= ok3
        log(f"  3. 买量 + 卖量 = 1：朴素实现 {nv['n_buckets']} 个桶最大误差 {nv['bs_err']:.3g}；"
            f"向量化实现 {len(r['B'])} 个桶最大误差 {e_vec:.3g} → {'通过' if ok3 else '未通过'}")

        cum_cache = cd["n_buckets"].cumsum().to_numpy()
        cum_same = len(cum_cache) == len(nd) and bool((nd["cum"].to_numpy() == cum_cache).all())
        floor_same = bool((nd["cum"] == nd["floorU"]).all())
        ok4 = floor_same and cum_same and int(np.floor(r["U"][-1])) == len(r["B"]) == nv["n_buckets"]
        passed &= ok4
        log(f"  4. 已完成桶数 = floor(累计 U)：逐日一致 {floor_same}，与缓存 n_buckets 累计和一致 {cum_same}；"
            f"样本末累计 U = {r['U'][-1]:.4f}，已完成 {len(r['B'])} 个桶，最后一个桶已填 {nv['partial']:.4f}（未计入）"
            f" → {'通过' if ok4 else '未通过'}")

        n_ok, n_sens, n_test = check_no_lookahead(close[j], vol[j], a, valid, rng)
        ok5 = n_ok == n_test and n_sens == n_test
        passed &= ok5
        log(f"  5. 无未来函数：{n_test} 个测试日中 {n_ok} 个 d 日 σ、桶大小及 d 日之前的全部输出逐位不变，"
            f"{n_sens} 个 d+1 日 σ 随之变化 → {'通过' if ok5 else '未通过'}")

    log("全部通过" if passed else "存在未通过的项目")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
