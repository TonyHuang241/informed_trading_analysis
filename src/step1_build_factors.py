# -*- coding: utf-8 -*-
"""
第 1 步：因子构造。

运行（项目根目录）：
    .venv\\Scripts\\python.exe src\\step1_build_factors.py [--workers N] [--force-pin] [--force-gpin] [--force-dpin]
                                                          [--force-pin-dt] [--only-pin-dt] [--force-vpin] [--only-vpin]
    （--only-pin-dt：只运行去趋势版 DY，不碰其他因子及其缓存；--only-vpin：只运行 VPIN，同样不碰其他因子及其缓存）

输出（factors/ 下每个因子一个 parquet，长表 date, code, value）：
    volatility, size, mom_1m, mom_3m, mom_12m, volume_z, pin, adjpin, psos, adjpin_dt, psos_dt, gpin,
    dpin_base, dpin_disp, dpin_size, vpin
    （psos、psos_dt、dpin_disp、dpin_size 照常生成，但不参与第 2~4 步，见 common.FACTORS）
中间结果（cache/ 下）：
    cache/pin_w120/<code>.parquet  每只股票逐日的 EKOP 参数与 PIN、DY 参数与 AdjPIN/PSOS、对数似然、
                                   似然比、收敛与边界标记等（断点续算缓存；窗口长度见 common.PIN_WINDOW；
                                   旧的 250 日结果保留在 cache/pin_w250/ 与 cache/pin_params_w250.parquet）
    cache/pin_params.parquet     全部股票的 PIN / DY 参数汇总（诊断用）
    cache/count_forecast.parquet、cache/count_forecast_coef.parquet
                                 去趋势版第一阶段：每个股票-日的正常总笔数 m 与逐月系数（count_forecast.py）
    cache/pin_dt_w120/<code>.parquet  去趋势版（带曝光项）EKOP 与 DY 的逐日估计，列与 pin_w120 相同
                                   （其中 pin 列即 pin_dt，只留在缓存中）；窗口见 common.PIN_DT_WINDOW
    cache/pin_dt_params.parquet  去趋势版全部股票的参数汇总（诊断用）
    cache/gpin_w120/<code>.parquet  每只股票逐日的 GPIN 参数、gpin、CPIE、对数似然、收敛与边界标记、
                                   实际与模型隐含 corr(B,S) 等（断点续算缓存；窗口长度见 common.GPIN_WINDOW；
                                   旧的 60 日结果保留在 cache/gpin_w60/ 与 cache/gpin_params_w60.parquet）
    cache/gpin_params.parquet    全部股票的 GPIN 参数汇总（诊断用）
    cache/dpin_daily.parquet     DPIN 三个指标的**日度原始值**（未做 20 日平滑）
    cache/vpin_minutes/<日>.npz  VPIN 用的分钟数据（按交易日提取的本组股票 close、vol，断点续算；见 vpin.py）
    cache/vpin_daily.parquet     VPIN 日末值、当日完成桶数、σ、桶大小（全部可计算的股票-日）
    cache/universe.parquet       每日股票池

时序原则：t 日的因子值只使用 t 日收盘时已知的信息。
    * 行情类因子（含成交量 Z 值）：窗口为截至 t 日（含）的过去 N 个交易日；
    * PIN / AdjPIN / PSOS：用截至 t 日（含）的过去 120 个交易日的 (B, S) 做极大似然估计，每天重估；
    * adjpin_dt / psos_dt：正常总笔数 m 用 t 所在月份月初之前的数据估计的系数做样本外预测（只用 t−1 及以前的
      自身数据与 t 日的他股笔数）；再用截至 t 日（含）的过去 120 个交易日的 (B, S, m) 做带曝光项的极大似然估计；
    * GPIN：用截至 t 日（含）的过去 120 个交易日的 (B, S) 做极大似然估计，每天重估；
    * DPIN：t 日的未预期收益来自用截至 t 日（含）过去 60 个交易日的 bar 拟合的回归，
      只取 t 日 16 个 bar 的残差；不做全样本回归。
    * VPIN：1 分钟 bar 做 BVC 分桶；σ 与桶大小只用 t 之前（不含 t）120 个交易日的数据，
      t 日的日末值为截至 t 日 15:00 最后一个已完成桶的 VPIN，因子为截至 t 日（含）20 个交易日日末值的均值（见 vpin.py）。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CACHE_DIR, DPIN_CR_BARS, DPIN_N_LAGS, DPIN_REG_MIN_OBS, DPIN_REG_WINDOW,
    DPIN_SMOOTH, DPIN_SMOOTH_MINP, FACTOR_DIR, MOM_MINP_RATIO, MOM_WINDOWS, N_BARS,
    GPIN_MIN_OBS, GPIN_WINDOW, PIN_DT_MIN_OBS, PIN_DT_WINDOW, PIN_MIN_OBS, PIN_WINDOW, SIZE_MINP, SIZE_WINDOW,
    VOL_MINP, VOL_WINDOW, VOLZ_MINP, VOLZ_WINDOW, load_daily_prices, load_dpin_data, load_pin_data, log, price_panels, save_factor,
)
from count_forecast import build_count_forecast, oos_stats  # noqa: E402
from pin_mle import DY_FULL_EVERY, DY_N_DAILY_TOP, rolling_worker  # noqa: E402
from gpin_mle import GP_BQN_MAX_ITER, GP_N_POLISH, gpin_rolling  # noqa: E402
from vpin import build_vpin  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ============================================================================
# 一、行情类因子：波动率、规模、动量、成交量 Z 值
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
    # 4. 成交量时序 Z 值：V = volume / adj_factor（复权成交量，送转前后口径连续）；
    #    有效日 = price_panels 的有效交易日（未停牌、收盘价 > 0）且成交量 > 0；
    #    z_t = (V_t − 均值) / 样本标准差，均值与标准差取截至 t 日（含）最近 120 个交易日内的有效日，至少 100 个
    vol = px.pivot(index="date", columns="code", values="volume").reindex_like(ret)
    adj = px.pivot(index="date", columns="code", values="adj_factor").reindex_like(ret)
    V = (vol / adj).where(pan["valid"] & (vol > 0) & (adj > 0))
    roll = V.rolling(VOLZ_WINDOW, min_periods=VOLZ_MINP)
    out["volume_z"] = (V - roll.mean()) / roll.std()

    for name, wide in out.items():
        wide = wide.loc[wide.index >= first_date]
        p = save_factor(name, wide)
        log(f"  已保存 {p.name}：非缺失 {int(wide.notna().sum().sum()):,} 个")


# ============================================================================
# 二、PIN / AdjPIN / PSOS：EKOP 与 Duarte–Young 模型滚动极大似然估计
# ============================================================================
#
# 模型、似然、梯度、初值与优化器均在 pin_mle.py 中（EKOP 部分由原 step1 迁移，行为不变）。
# 每只股票每个交易日 t：窗口为截至 t（含）的最近 PIN_WINDOW 个交易日（全局交易日历位置）内
#   该股的有效观测，至少 PIN_MIN_OBS 个才估计；同一窗口先估 EKOP（得到 pin，同时作为 DY 的
#   嵌套初值与似然比基准），再估 DY（得到 adjpin、psos）。
# 样本中不存在 B = S = 0 的行（停牌日在 PIN 数据中整行缺失，自然不进入窗口）；
#   B、S 中只有一个为 0 的 49 行均为一字涨跌停日，保留在样本中（详见 README）。
# 结果按股票缓存在 cache/pin_w<窗口>/<code>.parquet，旁路 .sig 签名文件记录输入数据与参数，
#   签名不一致或 --force-pin 时重估；旧的 60 日结果 cache/pin/、250 日结果 cache/pin_w250/ 不受影响。

PIN_CACHE_VERSION = "v3dy"


def pin_worker(code: str, pos: np.ndarray, B: np.ndarray, S: np.ndarray, dates: np.ndarray):
    """单只股票逐日滚动估计 EKOP + DY（见 pin_mle.rolling_worker）；同时返回耗时（秒）。"""
    t0 = time.time()
    code, df = rolling_worker(code, pos, B, S, dates, PIN_WINDOW, PIN_MIN_OBS)
    return code, df, time.time() - t0


def build_pin(pin_data: pd.DataFrame, calendar: pd.DatetimeIndex, workers: int, force: bool,
              only_codes: list[str] | None = None) -> None:
    """only_codes 非空时只估计这些股票（测速用）：写入缓存、打印单股耗时，不汇总、不写因子。"""
    cache = CACHE_DIR / f"pin_w{PIN_WINDOW}"
    cache.mkdir(parents=True, exist_ok=True)
    cal_pos = pd.Series(np.arange(len(calendar)), index=calendar)
    tasks, results = [], []
    for code, g in pin_data.groupby("code", sort=True):
        if only_codes and code not in only_codes:
            continue
        g = g.sort_values("date")
        sig = (f"{PIN_CACHE_VERSION}_{PIN_WINDOW}_{PIN_MIN_OBS}_{DY_FULL_EVERY}_{DY_N_DAILY_TOP}_{len(g)}_"
               f"{g['date'].iloc[-1]:%Y%m%d}_{int(g['B'].sum())}_{int(g['S'].sum())}")
        f = cache / f"{code}.parquet"
        fsig = f.with_suffix(".sig")      # 旁路签名文件：输入数据或参数变化时自动重估
        if not force and f.exists() and fsig.exists() and fsig.read_text() == sig:
            results.append(pd.read_parquet(f))
            continue
        tasks.append((code, cal_pos.loc[g["date"]].to_numpy(), g["B"].to_numpy(),
                      g["S"].to_numpy(), g["date"].to_numpy(), sig, f))
    log(f"PIN（窗口 {PIN_WINDOW} 日）：{len(results)} 只股票命中缓存，{len(tasks)} 只待估计（进程数 {workers}）")
    t0 = time.time()
    timing = []
    if tasks:
        # 观测多的股票先提交，减少尾部等待
        tasks.sort(key=lambda x: -len(x[1]))
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(pin_worker, c, p, b, s, d): (sig, f)
                    for c, p, b, s, d, sig, f in tasks}
            for k, fu in enumerate(as_completed(futs), 1):
                sig, f = futs[fu]
                code, df, sec = fu.result()
                df.to_parquet(f, index=False)
                f.with_suffix(".sig").write_text(sig)
                results.append(df)
                timing.append((code, len(df), sec))
                if only_codes:
                    log(f"  {code}：{len(df)} 个股票-日，耗时 {sec:.1f}s（{sec / max(len(df), 1):.3f}s/日），"
                        f"DY 完整重估 {df['dy_full'].mean():.1%}、保护触发 {df['dy_guard'].mean():.1%}、"
                        f"EKOP 全网格重估 {df['full_grid_refit'].mean():.1%}")
                elif k % 10 == 0 or k == len(tasks):
                    log(f"  PIN 估计进度 {k}/{len(tasks)}（{time.time() - t0:.0f}s）")
    if only_codes:
        if timing:
            n_days = sum(t[1] for t in timing)
            sec = sum(t[2] for t in timing)
            log(f"  测速合计：{n_days} 个股票-日，单核 {sec:.0f}s，平均 {sec / n_days:.3f}s/股票-日")
        return
    allp = pd.concat([r for r in results if len(r)], ignore_index=True).sort_values(["date", "code"])
    allp.to_parquet(CACHE_DIR / "pin_params.parquet", index=False)
    for name in ["pin", "adjpin", "psos"]:
        wide = allp.pivot(index="date", columns="code", values=name)
        p = save_factor(name, wide)
        log(f"  已保存 {p.name}：中位数 {allp[name].median():.3f}，P5–P95 {allp[name].quantile(.05):.3f}–"
            f"{allp[name].quantile(.95):.3f}")
    log(f"  共 {len(allp):,} 个股票-日；EKOP 未收敛 {1 - allp['converged'].mean():.2%}、全网格重估 "
        f"{allp['full_grid_refit'].mean():.2%}；DY 未收敛 {1 - allp['dy_converged'].mean():.2%}、"
        f"完整初值重估 {allp['dy_full'].mean():.2%}（其中保护机制触发 {allp['dy_guard'].mean():.2%}）；"
        f"DY 贴边界 {(allp['dy_bound'] != '').mean():.2%}；"
        f"似然比 2(ℓ_DY−ℓ_EKOP) 中位数 {allp['lr_stat'].median():.1f}，"
        f"ℓ_DY ≥ ℓ_EKOP − 1e-4 的比例 {(allp['lr_stat'] >= -2e-4).mean():.4%}")


# ============================================================================
# 二·二、去趋势版 DY：adjpin_dt / psos_dt（docs/成交笔数去趋势流程.md）
# ============================================================================
#
# 第一阶段（count_forecast.py）：逐月扩展窗口的混合 OLS，样本外预测每个股票-日的正常总笔数 m，
#   缓存到 cache/count_forecast.parquet（逐月系数 cache/count_forecast_coef.parquet），每次运行都重算（几秒）。
# 第二阶段：每只股票每个交易日 t，窗口为截至 t（含）的最近 PIN_DT_WINDOW 个交易日（全局交易日历位置）内
#   同时有 B、S 和 m 的日子，至少 PIN_DT_MIN_OBS 个才估计；曝光 x = m / 窗口内 m 的均值。
#   同一窗口先估带曝光的 EKOP（pin_dt，只留在缓存，同时作为 DY 的嵌套初值与似然比基准），
#   再估带曝光的 DY（adjpin_dt、psos_dt，公式与非去趋势版相同）。初值、保护机制与非去趋势版相同（pin_mle.rolling_worker）。
# 结果按股票缓存在 cache/pin_dt_w<窗口>/<code>.parquet，旁路 .sig 签名包含输入 B、S、m 与估计参数，
#   签名不一致或 --force-pin-dt 时重估；与非去趋势版的缓存 cache/pin_w<窗口>/、PIN_CACHE_VERSION 完全独立。

PIN_DT_CACHE_VERSION = "dt1"


def pin_dt_worker(code: str, pos: np.ndarray, B: np.ndarray, S: np.ndarray, M: np.ndarray, dates: np.ndarray):
    """单只股票逐日滚动估计带曝光的 EKOP + DY（见 pin_mle.rolling_worker 的 m 参数）；同时返回耗时（秒）。"""
    t0 = time.time()
    code, df = rolling_worker(code, pos, B, S, dates, PIN_DT_WINDOW, PIN_DT_MIN_OBS, m=M)
    return code, df, time.time() - t0


def build_pin_dt(pin_data: pd.DataFrame, calendar: pd.DatetimeIndex, workers: int, force: bool,
                 only_codes: list[str] | None = None) -> None:
    """only_codes 非空时只估计这些股票（测速用）：写入缓存、打印单股耗时，不汇总、不写因子。"""
    log("去趋势版 DY 第一阶段：预测正常总笔数 m ...")
    panel, coef = build_count_forecast(pin_data, calendar)
    st = oos_stats(panel)
    first = coef.loc[coef["predicted"], "t_M"].min()
    log(f"  已写入 cache/count_forecast.parquet 与 count_forecast_coef.parquet：{int(panel['m'].notna().sum()):,} 个"
        f"股票-日有 m（{first:%Y-%m-%d} 起逐月重估 {int(coef['predicted'].sum())} 次），样本外 R² {st['r2']:.4f}，"
        f"残差标准差 {st['resid_sd']:.4f}")
    mm = panel[["date", "code", "m"]]
    data = pin_data[["date", "code", "B", "S"]].merge(mm, on=["date", "code"], how="left")

    cache = CACHE_DIR / f"pin_dt_w{PIN_DT_WINDOW}"
    cache.mkdir(parents=True, exist_ok=True)
    cal_pos = pd.Series(np.arange(len(calendar)), index=calendar)
    tasks, results = [], []
    for code, g in data.groupby("code", sort=True):
        if only_codes and code not in only_codes:
            continue
        g = g.sort_values("date")
        M = g["m"].to_numpy(float)
        m_hash = hashlib.md5(np.nan_to_num(np.round(M, 6), nan=-1.0).tobytes()).hexdigest()[:12]
        sig = (f"{PIN_DT_CACHE_VERSION}_{PIN_DT_WINDOW}_{PIN_DT_MIN_OBS}_{DY_FULL_EVERY}_{DY_N_DAILY_TOP}_{len(g)}_"
               f"{g['date'].iloc[-1]:%Y%m%d}_{int(g['B'].sum())}_{int(g['S'].sum())}_{int(np.isfinite(M).sum())}_{m_hash}")
        f = cache / f"{code}.parquet"
        fsig = f.with_suffix(".sig")
        if not force and f.exists() and fsig.exists() and fsig.read_text() == sig:
            results.append(pd.read_parquet(f))
            continue
        tasks.append((code, cal_pos.loc[g["date"]].to_numpy(), g["B"].to_numpy(), g["S"].to_numpy(), M,
                      g["date"].to_numpy(), sig, f))
    log(f"去趋势版 DY（窗口 {PIN_DT_WINDOW} 日，至少 {PIN_DT_MIN_OBS} 天）：{len(results)} 只股票命中缓存，"
        f"{len(tasks)} 只待估计（进程数 {workers}）")
    t0 = time.time()
    timing = []
    if tasks:
        tasks.sort(key=lambda x: -len(x[1]))
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(pin_dt_worker, c, p, b, s, m, d): (sig, f)
                    for c, p, b, s, m, d, sig, f in tasks}
            for k, fu in enumerate(as_completed(futs), 1):
                sig, f = futs[fu]
                code, df, sec = fu.result()
                df.to_parquet(f, index=False)
                f.with_suffix(".sig").write_text(sig)
                results.append(df)
                timing.append((code, len(df), sec))
                if only_codes:
                    log(f"  {code}：{len(df)} 个股票-日，耗时 {sec:.1f}s（{sec / max(len(df), 1):.3f}s/日），"
                        f"DY 完整重估 {df['dy_full'].mean():.1%}、保护触发 {df['dy_guard'].mean():.1%}、"
                        f"EKOP 全网格重估 {df['full_grid_refit'].mean():.1%}")
                elif k % 10 == 0 or k == len(tasks):
                    log(f"  去趋势版 DY 估计进度 {k}/{len(tasks)}（{time.time() - t0:.0f}s）")
    if timing:
        n_days = sum(t[1] for t in timing)
        sec = sum(t[2] for t in timing)
        log(f"  去趋势版 DY 本次估计：{len(timing)} 只股票、{n_days:,} 个股票-日，墙钟 {time.time() - t0:.0f}s，"
            f"单核合计 {sec:.0f}s（平均 {sec / max(n_days, 1):.3f}s/股票-日）")
    if only_codes:
        return
    allp = pd.concat([r for r in results if len(r)], ignore_index=True).sort_values(["date", "code"])
    allp.to_parquet(CACHE_DIR / "pin_dt_params.parquet", index=False)
    for col, name in [("adjpin", "adjpin_dt"), ("psos", "psos_dt")]:   # pin_dt 只留在缓存中
        wide = allp.pivot(index="date", columns="code", values=col)
        p = save_factor(name, wide)
        log(f"  已保存 {p.name}：中位数 {allp[col].median():.3f}，P5–P95 {allp[col].quantile(.05):.3f}–"
            f"{allp[col].quantile(.95):.3f}")
    log(f"  共 {len(allp):,} 个股票-日；EKOP 未收敛 {1 - allp['converged'].mean():.2%}、全网格重估 "
        f"{allp['full_grid_refit'].mean():.2%}；DY 未收敛 {1 - allp['dy_converged'].mean():.2%}、"
        f"完整初值重估 {allp['dy_full'].mean():.2%}（其中保护机制触发 {allp['dy_guard'].mean():.2%}）；"
        f"DY 贴边界 {(allp['dy_bound'] != '').mean():.2%}；"
        f"似然比 2(ℓ_DY−ℓ_EKOP) 中位数 {allp['lr_stat'].median():.1f}，"
        f"ℓ_DY ≥ ℓ_EKOP − 1e-4 的比例 {(allp['lr_stat'] >= -2e-4).mean():.4%}")


# ============================================================================
# 二·五、GPIN：Duarte, Hu & Young (2020) 模型滚动极大似然估计
# ============================================================================
#
# 模型、似然、梯度、初值与估计流程在 gpin_mle.py 中（优化器复用 pin_mle 的 bqn_batch / _polish / _converged）。
# 每只股票每个交易日 t：窗口为截至 t（含）的最近 GPIN_WINDOW 个交易日（全局交易日历位置）内该股的有效观测，
#   至少 GPIN_MIN_OBS 个才估计（窗口定义与长度均与 PIN 相同，120 日）；B 或 S 为 0 的一字涨跌停日保留。
#   每天都用完整初值集合（网格 + 聚类 + 前一交易日最优解）。
# 结果按股票缓存在 cache/gpin_w<窗口>/<code>.parquet，旁路 .sig 签名记录输入数据与估计参数，
#   签名不一致或 --force-gpin 时重估；与 PIN 缓存（cache/pin_w<窗口>/、PIN_CACHE_VERSION）完全独立。

GPIN_CACHE_VERSION = "g2"


def gpin_worker(code: str, pos: np.ndarray, B: np.ndarray, S: np.ndarray, dates: np.ndarray):
    """单只股票逐日滚动估计 GPIN（见 gpin_mle.gpin_rolling）；同时返回耗时（秒）。"""
    t0 = time.time()
    code, df = gpin_rolling(code, pos, B, S, dates, GPIN_WINDOW, GPIN_MIN_OBS)
    return code, df, time.time() - t0


def build_gpin(pin_data: pd.DataFrame, calendar: pd.DatetimeIndex, workers: int, force: bool,
               only_codes: list[str] | None = None) -> None:
    """only_codes 非空时只估计这些股票（测速用）：写入缓存、打印单股耗时，不汇总、不写因子。"""
    cache = CACHE_DIR / f"gpin_w{GPIN_WINDOW}"
    cache.mkdir(parents=True, exist_ok=True)
    cal_pos = pd.Series(np.arange(len(calendar)), index=calendar)
    tasks, results = [], []
    for code, g in pin_data.groupby("code", sort=True):
        if only_codes and code not in only_codes:
            continue
        g = g.sort_values("date")
        sig = (f"{GPIN_CACHE_VERSION}_{GPIN_WINDOW}_{GPIN_MIN_OBS}_{GP_BQN_MAX_ITER}_{GP_N_POLISH}_{len(g)}_"
               f"{g['date'].iloc[-1]:%Y%m%d}_{int(g['B'].sum())}_{int(g['S'].sum())}")
        f = cache / f"{code}.parquet"
        fsig = f.with_suffix(".sig")
        if not force and f.exists() and fsig.exists() and fsig.read_text() == sig:
            results.append(pd.read_parquet(f))
            continue
        tasks.append((code, cal_pos.loc[g["date"]].to_numpy(), g["B"].to_numpy(),
                      g["S"].to_numpy(), g["date"].to_numpy(), sig, f))
    log(f"GPIN（窗口 {GPIN_WINDOW} 日）：{len(results)} 只股票命中缓存，{len(tasks)} 只待估计（进程数 {workers}）")
    t0 = time.time()
    timing = []
    if tasks:
        tasks.sort(key=lambda x: -len(x[1]))
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(gpin_worker, c, p, b, s, d): (sig, f)
                    for c, p, b, s, d, sig, f in tasks}
            for k, fu in enumerate(as_completed(futs), 1):
                sig, f = futs[fu]
                code, df, sec = fu.result()
                df.to_parquet(f, index=False)
                f.with_suffix(".sig").write_text(sig)
                results.append(df)
                timing.append((code, len(df), sec))
                if only_codes:
                    log(f"  {code}：{len(df)} 个股票-日，耗时 {sec:.1f}s（{sec / max(len(df), 1):.3f}s/日），"
                        f"未收敛 {1 - df['converged'].mean():.1%}，贴边界 {(df['bound'] != '').mean():.1%}")
                elif k % 20 == 0 or k == len(tasks):
                    log(f"  GPIN 估计进度 {k}/{len(tasks)}（{time.time() - t0:.0f}s）")
    if timing:
        n_days = sum(t[1] for t in timing)
        sec = sum(t[2] for t in timing)
        log(f"  GPIN 本次估计：{len(timing)} 只股票、{n_days:,} 个股票-日，墙钟 {time.time() - t0:.0f}s，"
            f"单核合计 {sec:.0f}s（平均 {sec / max(n_days, 1):.3f}s/股票-日）")
    if only_codes:
        return
    allg = pd.concat([r for r in results if len(r)], ignore_index=True).sort_values(["date", "code"])
    allg.to_parquet(CACHE_DIR / "gpin_params.parquet", index=False)
    wide = allg.pivot(index="date", columns="code", values="gpin")
    p = save_factor("gpin", wide)
    log(f"  已保存 {p.name}：中位数 {allg['gpin'].median():.4f}，P5–P95 {allg['gpin'].quantile(.05):.4f}–"
        f"{allg['gpin'].quantile(.95):.4f}")
    log(f"  共 {len(allg):,} 个股票-日；GPIN 未收敛 {1 - allg['converged'].mean():.2%}、"
        f"贴边界 {(allg['bound'] != '').mean():.2%}；当日 CPIE 落在 [0.01, 0.99] 内的比例 "
        f"{allg['cpie'].between(0.01, 0.99).mean():.2%}")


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
    ap.add_argument("--force-gpin", action="store_true", help="忽略 GPIN 缓存，全部重估")
    ap.add_argument("--force-dpin", action="store_true", help="忽略 DPIN 日度缓存，全部重算")
    ap.add_argument("--force-pin-dt", action="store_true", help="忽略去趋势版 DY 缓存，全部重估")
    ap.add_argument("--only-pin-dt", action="store_true",
                    help="只运行去趋势版 DY（第一阶段 + 第二阶段，写 adjpin_dt / psos_dt），不做其他因子")
    ap.add_argument("--force-vpin", action="store_true", help="忽略 VPIN 的分钟数据缓存，全部重读重算")
    ap.add_argument("--only-vpin", action="store_true", help="只运行 VPIN（写 vpin），不做其他因子")
    ap.add_argument("--pin-codes", default="", help="测速用：只估计这些股票的 PIN（逗号分隔），不做其他步骤")
    ap.add_argument("--pin-dt-codes", default="",
                    help="测速用：只估计这些股票的去趋势版 DY（逗号分隔），不做其他步骤")
    ap.add_argument("--gpin-codes", default="", help="测速用：只估计这些股票的 GPIN（逗号分隔），不做其他步骤")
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
    if args.pin_codes:
        build_pin(pin, calendar, args.workers, args.force_pin, only_codes=args.pin_codes.split(","))
        return
    if args.gpin_codes:
        build_gpin(pin, calendar, args.workers, args.force_gpin, only_codes=args.gpin_codes.split(","))
        return
    if args.pin_dt_codes:
        build_pin_dt(pin, calendar, args.workers, args.force_pin_dt, only_codes=args.pin_dt_codes.split(","))
        return
    if args.only_pin_dt:
        build_pin_dt(pin, calendar, args.workers, args.force_pin_dt)
        log(f"第 1 步（仅去趋势版 DY）完成，总耗时 {time.time() - t_start:.0f}s")
        return
    if args.only_vpin:
        build_vpin(codes, args.workers, args.force_vpin)
        log(f"第 1 步（仅 VPIN）完成，总耗时 {time.time() - t_start:.0f}s")
        return
    pin[["date", "code"]].to_parquet(CACHE_DIR / "universe.parquet", index=False)

    build_price_factors(codes, calendar[0])
    build_pin(pin, calendar, args.workers, args.force_pin)
    build_pin_dt(pin, calendar, args.workers, args.force_pin_dt)
    build_gpin(pin, calendar, args.workers, args.force_gpin)
    build_dpin(calendar, args.workers, args.force_dpin)
    build_vpin(codes, args.workers, args.force_vpin)
    log(f"第 1 步完成，总耗时 {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
