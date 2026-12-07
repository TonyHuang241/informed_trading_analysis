# -*- coding: utf-8 -*-
"""
VPIN（Easley, López de Prado & O'Hara 2012, RFS 第 2 节）：成交量同步的知情交易概率。

被 step1_build_factors.py（build_vpin）与 verify_vpin.py 调用。

数据：common.MINUTE_DIR 下的全市场 1 分钟 bar，每个交易日一个 parquet；优先读 <年>/<YYYYMMDD>.parquet，
      没有再从 <年>.zip 中读成员 <YYYYMMDD>.parquet（zipfile + BytesIO，不解压到磁盘）。按列名区分两种格式：
        旧格式（zip 内）：code（600000.SH）、trade_time（字符串）、close（float32）、vol（股）……
                         每只股票 241 行：09:30（开盘集合竞价）+ 09:31…11:30、13:01…15:00，部分股票另有 15:00 后的盘后行；
        新格式（2026 文件夹）：trade_time（时间戳）、close、volume（股）、code（600000.SS）……
                         每只股票 240 行，开盘集合竞价已并入 09:31。
      价格为未复权原始价；股票代码取前 6 位。复权因子用日度行情的 adj_factor（乘法后复权因子）。

口径（参数见 common.VPIN_*）：
    (1) 时间条：每天 240 根 1 分钟 bar（bar 0…119 = 09:31…11:30，bar 120…239 = 13:01…15:00）。
        09:30 那一根的成交量并入 bar 0，价格用 09:31 自己的收盘价；15:00 之后的行丢弃；
        成交量 NaN 记 0；价格 NaN 或 ≤ 0 为缺失；旧格式价格先 round 到 3 位小数。
    (2) 复权：后复权价 P = close × adj_factor(d)，复权成交量 v = 成交量 / adj_factor(d)；
        adj_factor 缺失时用该股上一个可得值前向填充，仍缺失则该日无效。
    (3) 有效日：当日 240 根 bar 成交量之和 > 0 且 adj_factor 可得；无效日的 bar 不参与任何计算。
    (4) ΔP：该股全部有效日的 bar 首尾相接，缺失价格前向填充，ΔP_i = P_i − P_{i−1}；
        每天第一根 bar 的 ΔP = 当日 09:31 收盘价 − 上一有效日 15:00 收盘价（含隔夜变动）。
    (5) σ 与桶大小：交易日历 = VPIN_DATA_START 起全部有分钟数据的交易日；d 日的窗口为日历上 [d−120, d−1]
        （不含 d）内该股的有效日，少于 100 个则 d 日不可计算。σ_d = 窗口内全部 ΔP 的样本标准差（ddof = 1）；
        ADV_d = 窗口内有效日复权日成交量的均值，桶大小 V_d = ADV_d / 50。
    (6) BVC：z_i = Φ(ΔP_i / σ_d)，买量 = v_i·z_i，卖量 = v_i·(1 − z_i)。
    (7) 成交量桶：u_i = v_i / V_d（桶单位），可计算日的 bar 依次累加 U = Σu，桶 τ 对应累计区间 (τ−1, τ]；
        跨越边界的 bar 按成交量比例拆分（拆出部分沿用该 bar 的 z_i），桶跨日连续。
        桶 τ 的买量 B_τ = CB(τ) − CB(τ−1)（CB 为累计 u·z，在整数点线性插值），OI_τ = |2B_τ − 1|。
    (8) VPIN_τ = 最近 50 个已完成桶 OI 的均值（= Σ|V^S − V^B| / (nV)）。
    (9) 日末值 = 截至 t 日 15:00 最后一个已完成桶的 VPIN_τ（t 日须有效且可计算，且已有 ≥ 50 个已完成桶）。
    (10) 最终因子 = 截至 t 日（含）20 个交易日日末值的滚动均值（与 DPIN 相同），至少 15 个有效日末值，
         且 t 日本身须有日末值（停牌或无值的日子不沿用旧值）；窗口只用 t 日收盘及以前已知的值。

与原文的差别：原文用全样本的日均成交量和 σ_ΔP；这里为避免未来函数，改为只用 t−1 及以前 120 个交易日的
滚动值。因此桶大小逐日变化，跨日的那个桶按两天各自的 V 折算（u = v / V_当日）。

缓存：
    cache/vpin_minutes/<YYYYMMDD>.npz  每个交易日提取后的分钟数据：codes（股票集合）、close、vol（股票 × 240，
                                       未复权原始值；close 缺失为 NaN，vol 缺失为 0）及读取统计；
                                       已存在且股票集合、版本一致则跳过（断点续算）
    cache/vpin_daily.parquet           全部可计算的股票-日：date, code, vpin（日末值，未平滑）, n_buckets（当日完成桶数）, sigma,
                                       bucket_size（当日桶大小，换算回当日原始股数）
"""
from __future__ import annotations

import io
import os
import re
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CACHE_DIR, DAILY_PRICE_FILE, MINUTE_DIR, VPIN_BUCKETS_PER_DAY, VPIN_DATA_START, VPIN_MIN_OBS, VPIN_N_BUCKETS,
    VPIN_SMOOTH, VPIN_SMOOTH_MINP, VPIN_START, VPIN_WINDOW, log, save_factor,
)

N_BAR = 240                                  # 每天 240 根 1 分钟 bar
MINUTE_CACHE = CACHE_DIR / "vpin_minutes"
DAILY_PATH = CACHE_DIR / "vpin_daily.parquet"
MINUTE_CACHE_VERSION = "m1"                  # 提取口径变化时改这里，旧的日缓存自动失效
DAY_RE = re.compile(r"(\d{8})\.parquet$")
STAT_KEYS = ["n_rows", "n_open_auction", "n_after_close", "vol_after_close", "n_offgrid", "n_offgrid_vol",
             "n_nan_vol", "n_bad_price", "n_dup", "n_wrong_date", "n_codes_present"]


# ============================================================================
# 一、分钟数据读取与标准化
# ============================================================================
def minute_sources(start: str = VPIN_DATA_START) -> dict[pd.Timestamp, tuple[str, str]]:
    """不早于 start 的全部交易日 → (文件路径, zip 成员名)；成员名为空串表示文件夹中的独立 parquet。
    同一天文件夹与 zip 都有时用文件夹中的文件。"""
    t0 = pd.Timestamp(start)
    src: dict[pd.Timestamp, tuple[str, str]] = {}
    for zf in sorted(MINUTE_DIR.glob("*.zip")):
        if not zf.stem.isdigit() or int(zf.stem) < t0.year:
            continue
        with zipfile.ZipFile(zf) as z:
            for name in z.namelist():
                m = DAY_RE.search(name)
                if m:
                    src[pd.Timestamp(m.group(1))] = (str(zf), name)
    for yd in sorted(p for p in MINUTE_DIR.iterdir() if p.is_dir() and p.name.isdigit()):
        if int(yd.name) < t0.year:
            continue
        for f in yd.glob("*.parquet"):
            m = DAY_RE.search(f.name)
            if m:
                src[pd.Timestamp(m.group(1))] = (str(f), "")     # 文件夹优先，覆盖 zip
    return {d: s for d, s in sorted(src.items()) if d >= t0}


def read_minute_raw(path: str, member: str) -> pd.DataFrame:
    """读一个交易日的原始分钟 parquet（只取需要的列），并统一列名为 code, trade_time, close, vol。"""
    if member:
        with zipfile.ZipFile(path) as z:
            buf = io.BytesIO(z.read(member))
    else:
        buf = path
    cols = pq.read_schema(buf).names
    if "vol" in cols:                                   # 旧格式
        fmt, vcol = "old", "vol"
    elif "volume" in cols:                              # 新格式
        fmt, vcol = "new", "volume"
    else:
        raise ValueError(f"无法识别的分钟数据格式：{path} {member} 列 {cols}")
    if member:
        buf.seek(0)
    df = pd.read_parquet(buf, columns=["code", "trade_time", "close", vcol])
    df = df.rename(columns={vcol: "vol"})
    df.attrs["fmt"] = fmt
    return df


def standardize_minutes(df: pd.DataFrame, codes: list[str], day: pd.Timestamp):
    """把一天的原始分钟数据整理成 (close, vol) 两个 股票 × 240 的稠密矩阵（未复权原始值）与读取统计。

    close：网格内 bar 的收盘价（旧格式先 round 到 3 位），NaN 或 ≤ 0 记 NaN；09:30 行的价格不用。
    vol  ：成交量，NaN 记 0；09:30 行的成交量加到 bar 0（09:31）。
    15:00 之后的行丢弃；15:00 之前落在网格外的行丢弃并计数（n_offgrid / n_offgrid_vol 为其中成交量 > 0 的行数）。
    """
    fmt = df.attrs["fmt"]
    code6 = df["code"].astype(str).str[:6]
    keep = code6.isin(set(codes)).to_numpy()
    d = df.loc[keep]
    code6 = code6[keep].to_numpy()
    if pd.api.types.is_datetime64_any_dtype(d["trade_time"]):
        tt = d["trade_time"]
    else:
        tt = pd.to_datetime(d["trade_time"].astype(str), format="%Y-%m-%d %H:%M:%S")
    minute = (tt.dt.hour * 60 + tt.dt.minute).to_numpy()
    wrong_date = (tt.dt.normalize() != day).to_numpy()

    close = d["close"].to_numpy(dtype=np.float64)
    if fmt == "old":
        close = np.round(close, 3)                       # float32 → 3 位小数
    close = np.where(np.isfinite(close) & (close > 0), close, np.nan)
    vol_raw = d["vol"].to_numpy(dtype=np.float64)
    nan_vol = ~np.isfinite(vol_raw)
    vol = np.where(nan_vol, 0.0, vol_raw)

    bar = np.full(len(d), -1, dtype=np.int64)
    am = (minute >= 9 * 60 + 31) & (minute <= 11 * 60 + 30)
    pm = (minute >= 13 * 60 + 1) & (minute <= 15 * 60)
    bar[am] = minute[am] - (9 * 60 + 31)
    bar[pm] = minute[pm] - (13 * 60 + 1) + 120
    auction = minute == 9 * 60 + 30
    after = minute > 15 * 60
    offgrid = (bar < 0) & ~auction & ~after

    cidx = {c: i for i, c in enumerate(codes)}
    row = np.array([cidx[c] for c in code6], dtype=np.int64)
    C = np.full((len(codes), N_BAR), np.nan)
    V = np.zeros((len(codes), N_BAR))
    g = bar >= 0
    flat = row[g] * N_BAR + bar[g]
    n_dup = int(len(flat) - len(np.unique(flat)))
    C.reshape(-1)[flat] = close[g]
    np.add.at(V.reshape(-1), flat, vol[g])
    np.add.at(V.reshape(-1), row[auction] * N_BAR, vol[auction])   # 09:30 集合竞价量并入 09:31

    stats = {
        "n_rows": int(len(d)),
        "n_open_auction": int(auction.sum()),
        "n_after_close": int(after.sum()),
        "vol_after_close": float(vol[after].sum()),
        "n_offgrid": int(offgrid.sum()),
        "n_offgrid_vol": int((offgrid & (vol > 0)).sum()),
        "n_nan_vol": int(nan_vol.sum()),
        "n_bad_price": int((g & ~np.isfinite(close)).sum()),
        "n_dup": n_dup,
        "n_wrong_date": int(wrong_date.sum()),
        "n_codes_present": int(len(np.unique(row))),
    }
    return C, V, stats, fmt


def _cache_ok(f: Path, codes: np.ndarray) -> bool:
    if not f.exists():
        return False
    try:
        with np.load(f, allow_pickle=False) as z:
            return str(z["version"]) == MINUTE_CACHE_VERSION and np.array_equal(z["codes"], codes)
    except Exception:  # noqa: BLE001  —— 损坏的缓存文件当作不存在
        return False


def extract_day(day: pd.Timestamp, path: str, member: str, codes: list[str], out: str):
    """进程池 worker：读取并标准化一天的分钟数据，写入 npz 缓存。返回 (day, fmt, 耗时)。"""
    t0 = time.time()
    df = read_minute_raw(path, member)
    C, V, stats, fmt = standardize_minutes(df, codes, day)
    tmp = out + ".tmp.npz"
    np.savez_compressed(tmp, codes=np.array(codes), close=C, vol=V, fmt=np.array(fmt),
                        version=np.array(MINUTE_CACHE_VERSION),
                        **{k: np.array(v) for k, v in stats.items()})
    os.replace(tmp, out)
    return day, fmt, time.time() - t0


def extract_minutes(codes: list[str], workers: int, force: bool) -> list[pd.Timestamp]:
    """按交易日提取这些股票的分钟数据到 cache/vpin_minutes/（已存在且股票集合一致则跳过）。返回交易日列表。"""
    MINUTE_CACHE.mkdir(parents=True, exist_ok=True)
    src = minute_sources(VPIN_DATA_START)
    days = list(src)
    carr = np.array(codes)
    todo = [d for d in days if force or not _cache_ok(MINUTE_CACHE / f"{d:%Y%m%d}.npz", carr)]
    log(f"VPIN 分钟数据：{len(days)} 个交易日（{days[0]:%Y-%m-%d} ~ {days[-1]:%Y-%m-%d}；"
        f"文件夹 {sum(1 for s in src.values() if not s[1])} 天、zip {sum(1 for s in src.values() if s[1])} 天），"
        f"{len(days) - len(todo)} 天命中缓存，{len(todo)} 天待读取（进程数 {workers}）")
    if todo:
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(extract_day, d, *src[d], codes, str(MINUTE_CACHE / f"{d:%Y%m%d}.npz")) for d in todo]
            for k, fu in enumerate(as_completed(futs), 1):
                fu.result()
                if k % 50 == 0 or k == len(todo):
                    log(f"  读取进度 {k}/{len(todo)}（{time.time() - t0:.0f}s）")
    return days


def load_minute_panel(days: list[pd.Timestamp], codes: list[str]):
    """读取 npz 缓存，返回 close、vol（股票 × 日 × 240）与逐日读取统计表。"""
    N, D = len(codes), len(days)
    close = np.empty((N, D, N_BAR))
    vol = np.empty((N, D, N_BAR))
    rows = []
    carr = np.array(codes)
    for j, d in enumerate(days):
        with np.load(MINUTE_CACHE / f"{d:%Y%m%d}.npz", allow_pickle=False) as z:
            if not np.array_equal(z["codes"], carr):
                raise SystemExit(f"cache/vpin_minutes/{d:%Y%m%d}.npz 的股票集合与本次不一致，请用 --force-vpin 重读")
            close[:, j, :] = z["close"]
            vol[:, j, :] = z["vol"]
            rows.append({"date": d, "fmt": str(z["fmt"]), **{k: z[k].item() for k in STAT_KEYS}})
    return close, vol, pd.DataFrame(rows)


def load_adj_factor(codes: list[str], days: list[pd.Timestamp]) -> pd.DataFrame:
    """日度行情中的乘法后复权因子 adj_factor（日 × 股票）；缺失用该股上一个可得值前向填充。"""
    start = (pd.Timestamp(days[0]) - pd.Timedelta(days=400)).strftime("%Y%m%d")
    px = pd.read_parquet(DAILY_PRICE_FILE, columns=["date", "code", "adj_factor"],
                         filters=[("date", ">=", start), ("code", "in", list(codes))])
    px["date"] = pd.to_datetime(px["date"], format="%Y%m%d")
    a = px.pivot(index="date", columns="code", values="adj_factor")
    a = a.where(a > 0)
    idx = a.index.union(pd.DatetimeIndex(days))
    return a.reindex(idx).ffill().reindex(index=pd.DatetimeIndex(days), columns=codes)


# ============================================================================
# 二、单只股票的 VPIN（纯 numpy）
# ============================================================================
def _ffill(x: np.ndarray) -> np.ndarray:
    """一维前向填充 NaN（开头的 NaN 保持 NaN）。"""
    pos = np.where(np.isfinite(x), np.arange(x.size), -1)
    np.maximum.accumulate(pos, out=pos)
    return np.where(pos >= 0, x[np.maximum(pos, 0)], np.nan)


def vpin_stock(close: np.ndarray, vol: np.ndarray, adj: np.ndarray, valid: np.ndarray,
               window: int = VPIN_WINDOW, min_obs: int = VPIN_MIN_OBS,
               buckets_per_day: int = VPIN_BUCKETS_PER_DAY, n_buckets: int = VPIN_N_BUCKETS,
               detail: bool = False) -> dict:
    """单只股票逐日计算 VPIN。

    输入：close、vol 为 日 × 240 的未复权收盘价与成交量（close 缺失为 NaN 或 ≤ 0，vol 缺失为 NaN 或 0），
          adj 为逐日 adj_factor（已前向填充），valid 为有效日标记（成交量之和 > 0 且 adj_factor 可得）。
    输出（长度 D 的数组）：computable（σ、V 可得）、sigma（后复权价 ΔP 的标准差）、bucket_adj（复权股数的桶大小）、
          bucket_size（换算回当日原始股数）、cum_buckets（截至当日收盘的已完成桶数）、n_buckets（当日完成桶数）、
          vpin（日末值，不足 n_buckets 个已完成桶时为 NaN）、n_nan_dp（可计算日中 ΔP 无法计算的 bar 数，应为 0）。
    detail=True 时另返回桶层面的中间结果（供 verify_vpin.py 核对）。
    """
    D = close.shape[0]
    valid = np.asarray(valid, bool)
    out = {"computable": np.zeros(D, bool), "sigma": np.full(D, np.nan), "bucket_adj": np.full(D, np.nan),
           "bucket_size": np.full(D, np.nan), "cum_buckets": np.zeros(D, np.int64),
           "n_buckets": np.zeros(D, np.int64), "vpin": np.full(D, np.nan), "n_nan_dp": 0}
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        return out
    a = adj[idx][:, None]
    c = close[idx]
    P = np.where(np.isfinite(c) & (c > 0), c * a, np.nan).reshape(-1)       # 后复权价，有效日首尾相接
    v = (np.where(np.isfinite(vol[idx]), vol[idx], 0.0) / a)                  # 复权成交量（有效日 × 240）
    Pf = _ffill(P)
    dP = np.full(P.size, np.nan)
    dP[1:] = Pf[1:] - Pf[:-1]                                                # 每天第一根含隔夜变动
    dP = dP.reshape(-1, N_BAR)

    # ---- σ 与桶大小：按日累积，再对日历做 [d−window, d−1] 的滚动和（不含 d）----
    fin = np.isfinite(dP)
    x = np.where(fin, dP, 0.0)
    per_day = np.zeros((4, D))
    per_day[0, idx] = x.sum(axis=1)
    per_day[1, idx] = (x * x).sum(axis=1)
    per_day[2, idx] = fin.sum(axis=1)
    per_day[3, idx] = v.sum(axis=1)
    nvalid = valid.astype(float)
    cs = np.concatenate([np.zeros((5, 1)), np.cumsum(np.vstack([per_day, nvalid]), axis=1)], axis=1)
    t = np.arange(D)
    lo = np.maximum(t - window, 0)
    w = cs[:, t] - cs[:, lo]                                                 # 窗口 [t−window, t−1]
    s1, s2, n, dvol, nv = w
    with np.errstate(invalid="ignore", divide="ignore"):
        var = np.maximum(s2 - s1 * s1 / n, 0.0) / (n - 1)
        sigma = np.sqrt(var)
        adv = dvol / nv
    comp = valid & (nv >= min_obs) & np.isfinite(sigma) & (sigma > 0) & np.isfinite(adv) & (adv > 0)
    out["computable"] = comp
    out["sigma"] = np.where(comp, sigma, np.nan)
    vb = adv / buckets_per_day
    out["bucket_adj"] = np.where(comp, vb, np.nan)
    out["bucket_size"] = np.where(comp, vb * adj, np.nan)
    if not comp.any():
        return out

    # ---- BVC 与成交量桶（只用可计算日的 bar，按时间顺序跨日连续）----
    ck = comp[idx]                                                           # 有效日中哪些可计算
    cday = idx[ck]                                                           # 可计算日在日历上的位置
    dPc = dP[ck]
    nan_dp = ~np.isfinite(dPc)
    out["n_nan_dp"] = int(nan_dp.sum())
    z = ndtr(np.where(nan_dp, 0.0, dPc) / sigma[cday][:, None])              # 买量占比
    u = (v[ck] / vb[cday][:, None]).reshape(-1)                              # 桶单位
    z = z.reshape(-1)
    U = np.cumsum(u)
    CB = np.cumsum(u * z)
    pos = u > 0
    Ux = np.concatenate([[0.0], U[pos]])                                     # 去掉 u = 0 的 bar，严格递增
    CBx = np.concatenate([[0.0], CB[pos]])
    K = int(np.floor(U[-1]))                                                 # 已完成桶数（未填满的不算）
    ks = np.arange(1, K + 1, dtype=float)
    CBk = np.interp(ks, Ux, CBx)                                             # 整数边界上的累计买量
    B = np.diff(np.concatenate([[0.0], CBk]))
    OI = np.abs(2.0 * B - 1.0)
    cOI = np.concatenate([[0.0], np.cumsum(OI)])
    vp = np.full(K + 1, np.nan)                                              # vp[τ]：第 τ 个桶完成时的 VPIN
    if K >= n_buckets:
        tau = np.arange(n_buckets, K + 1)
        vp[tau] = (cOI[tau] - cOI[tau - n_buckets]) / n_buckets

    cum_end = np.floor(U[N_BAR - 1::N_BAR]).astype(np.int64)                 # 截至各可计算日收盘的已完成桶数
    out["cum_buckets"][cday] = cum_end
    out["n_buckets"][cday] = np.diff(np.concatenate([[0], cum_end]))
    vd = np.where(cum_end >= n_buckets, vp[cum_end], np.nan)
    out["vpin"][cday] = vd
    if detail:
        S_cum = np.cumsum(u * (1.0 - z))
        CSk = np.interp(ks, Ux, np.concatenate([[0.0], S_cum[pos]]))
        out.update({"cday": cday, "u": u, "z": z, "U": U, "B": B, "S": np.diff(np.concatenate([[0.0], CSk])),
                    "OI": OI, "vpin_tau": vp, "done_bar": np.searchsorted(U, ks, side="left")})
    return out


# ============================================================================
# 三、全流程
# ============================================================================
def build_vpin(codes: list[str], workers: int, force: bool) -> None:
    """读取分钟数据（带断点续算的日缓存）→ 逐股票计算 VPIN 日末值 → 写 cache/vpin_daily.parquet；
    日末值取 20 日滚动均值后写 factors/vpin.parquet。
    force=True 时忽略分钟数据缓存全部重读；日度值每次都从分钟缓存重算（约十几秒）。"""
    t_start = time.time()
    codes = sorted(codes)
    days = extract_minutes(codes, workers, force)
    log("VPIN：载入分钟缓存 ...")
    close, vol, st = load_minute_panel(days, codes)
    cal = pd.DatetimeIndex(days)

    # 读取异常汇总
    px_dates = pd.read_parquet(DAILY_PRICE_FILE, columns=["date"], filters=[("date", ">=", f"{cal[0]:%Y%m%d}"),
                                                                             ("date", "<=", f"{cal[-1]:%Y%m%d}")])
    px_cal = pd.DatetimeIndex(pd.to_datetime(px_dates["date"].unique(), format="%Y%m%d")).sort_values()
    miss = px_cal.difference(cal)
    extra = cal.difference(px_cal)
    log(f"  日度行情日历同期 {len(px_cal)} 个交易日；缺分钟数据 {len(miss)} 天"
        f"{'（' + '、'.join(f'{d:%Y-%m-%d}' for d in miss[:20]) + '）' if len(miss) else ''}；"
        f"分钟数据有而日度行情没有的 {len(extra)} 天")
    tot = st[STAT_KEYS].sum()
    log(f"  格式：旧格式 {int((st['fmt'] == 'old').sum())} 天、新格式 {int((st['fmt'] == 'new').sum())} 天；"
        f"本组股票共 {int(tot['n_rows']):,} 行，09:30 集合竞价行 {int(tot['n_open_auction']):,}，"
        f"15:00 后的行 {int(tot['n_after_close']):,}（成交量合计 {tot['vol_after_close']:,.0f} 股，已丢弃）")
    log(f"  15:00 前的网格外行 {int(tot['n_offgrid']):,}（其中成交量 > 0 的 {int(tot['n_offgrid_vol']):,}，已丢弃）；"
        f"成交量 NaN {int(tot['n_nan_vol']):,} 行（记 0）；网格内价格 NaN 或 ≤ 0 {int(tot['n_bad_price']):,} 行（前向填充）；"
        f"同一 bar 重复 {int(tot['n_dup']):,}；日期与文件名不符 {int(tot['n_wrong_date']):,}")
    low = st[st["n_codes_present"] < st["n_codes_present"].median() * 0.9]
    if len(low):
        log(f"  股票数明显偏少的交易日 {len(low)} 天：" + "、".join(
            f"{r.date:%Y-%m-%d}({r.n_codes_present})" for r in low.head(10).itertuples()))

    adj = load_adj_factor(codes, days).to_numpy()
    t0 = time.time()
    res, n_nan_dp, n_valid = [], 0, 0
    for j, code in enumerate(codes):
        a = adj[:, j]
        vsum = vol[j].sum(axis=1)
        valid = (vsum > 0) & np.isfinite(a) & (a > 0)
        n_valid += int(valid.sum())
        r = vpin_stock(close[j], vol[j], a, valid)
        n_nan_dp += r["n_nan_dp"]
        m = r["computable"]
        if m.any():
            res.append(pd.DataFrame({"date": cal[m], "code": code, "vpin": r["vpin"][m],
                                     "n_buckets": r["n_buckets"][m], "sigma": r["sigma"][m],
                                     "bucket_size": r["bucket_size"][m]}))
    daily = pd.concat(res, ignore_index=True).sort_values(["date", "code"]).reset_index(drop=True)
    DAILY_PATH.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(DAILY_PATH, index=False)
    log(f"  VPIN 计算完成（{time.time() - t0:.0f}s）：有效股票-日 {n_valid:,}，可计算 {len(daily):,}，"
        f"有 VPIN 值 {int(daily['vpin'].notna().sum()):,}；可计算日中 ΔP 无法计算的 bar {n_nan_dp}")

    # 最终因子：截至 t 日（含）20 个交易日日末值的滚动均值（与 DPIN 相同）；
    # 用全部日期滚动（VPIN_START 之前的日末值给窗口留出历史），只在 t 日本身有日末值的股票-日输出
    wide = daily.pivot(index="date", columns="code", values="vpin").reindex(index=cal, columns=codes)
    fw = wide.rolling(VPIN_SMOOTH, min_periods=VPIN_SMOOTH_MINP).mean()
    fw = fw.where(wide.notna())
    fw = fw[fw.index >= pd.Timestamp(VPIN_START)]
    p = save_factor("vpin", fw)
    v = fw.stack().dropna()
    vd = v.index.get_level_values(0)
    log(f"  已保存 {p.name}（日末值的 {VPIN_SMOOTH} 日均值，至少 {VPIN_SMOOTH_MINP} 个有效值）：{len(v):,} 个股票-日"
        f"（{vd.min():%Y-%m-%d} ~ {vd.max():%Y-%m-%d}，{v.index.get_level_values(1).nunique()} 只股票）；"
        f"中位数 {v.median():.4f}，P5–P95 {v.quantile(.05):.4f}–{v.quantile(.95):.4f}，"
        f"范围 [{v.min():.4f}, {v.max():.4f}]")
    f = daily[daily["date"] >= pd.Timestamp(VPIN_START)]
    log(f"  每个有效且可计算的股票-日平均完成 {daily['n_buckets'].mean():.2f} 个桶（{VPIN_START} 起 "
        f"{f['n_buckets'].mean():.2f}，中位数 {f['n_buckets'].median():.0f}，P5–P95 {f['n_buckets'].quantile(.05):.0f}–"
        f"{f['n_buckets'].quantile(.95):.0f}）；VPIN 总耗时 {time.time() - t_start:.0f}s")
