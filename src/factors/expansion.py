# =============================================================================
# factors/expansion.py
# 特征扩充因子库（2026-08-18 新建）
#
# 目的：为机器学习面板准备足够宽的特征集（建模块时已有 37 个因子，对 GBRT/RF 偏窄——
# 树模型的价值在于特征间的非线性交互，特征数不足则交互空间撑不起来。
#
# 入选标准（用户 2026-08-18 定）：
#   1. 德国项目（Gu-Kelly-Xiu 德股复现）有清晰构建方法
#   2. 且我们用 Choice 现有字段就能构建
#   3. **不做估值反推**——不从 MV/PE 倒推净利润这类财务水平量。
#      财报数据优先，没有就暂时不做，避免损害数据质量。
#   4. 不做行业中性化的第二套特征（相关性过高，对树模型是冗余噪音）
#
# 因此本模块以**量价 / 成交**衍生特征为主，另含 4 个对已有估值比率的变换（`ep`、`ep_lsy`、`sp`、`pb_chg_12`），
# 不含任何基本面增长类。月度输出统一经 `_pp`：先置空当月无可投资交易日的格子（核对 P5），再 preprocess。
# 缺口清单（约 45 个需财报明细的特征）见 FACTORS.md。
#
# 数据来源标注：
#   [gkx]  对应 Gu-Kelly-Xiu (2020) / JKP 特征库的同名变量
#   [af]   移植自 AF-pricing/Coding/factorcal.py
# =============================================================================

import pandas as pd
import numpy as np
from typing import Optional
import logging
import warnings

from src.data.loader import load_data, to_monthly
from src.data.universe import apply_universe, build_investable_mask, mask_months_without_investable_day
from src.factors.base import preprocess
from src.config.settings import (USE_ADJ_PRICE, WIN_1M, WIN_6M, WIN_12M,
                                 MIN_OBS_1M, MIN_OBS_6M, MIN_OBS_12M)

log = logging.getLogger(__name__)

_CLOSE = "close_adj" if USE_ADJ_PRICE else "close"


# =============================================================================
# 内部工具
# =============================================================================

def _pp(factor, **kw):
    """月度输出：先置空「当月无任何可投资交易日」的格子（P5），再 `preprocess`。"""
    return preprocess(mask_months_without_investable_day(factor), **kw)


def _monthly_close(start: Optional[str], end: Optional[str]) -> pd.DataFrame:
    """月度后复权收盘价（已过滤股票池）。动量族共用。"""
    close = load_data([_CLOSE], start=start, end=end)[_CLOSE]
    mask = build_investable_mask(start=start, end=end, freq="D")
    return to_monthly(apply_universe(close, mask), method="last")


def _daily_ret(start: Optional[str], end: Optional[str]) -> pd.DataFrame:
    """日度收益率（已过滤股票池）。波动族共用。

    2026-12-12（核对 P3 / S3-Q403，hub 裁定）：改用第 1 批 M1 甲类口径——日收益只在有成交日算、分母为上一个
    有成交日收盘、**保留复牌首日**（受 `settings.RESUME_RETURN_MAX_GAP` 敏感性开关控制），再套逐日清洗掩码。
    原为「掩码后 pct_change」，复牌首日（前一日为空）一律为空。
    """
    from src.factors.microstructure import _traded_returns
    close = load_data([_CLOSE], start=start, end=end)[_CLOSE]
    mask = build_investable_mask(start=start, end=end, freq="D")
    return apply_universe(_traded_returns(close, start, end, keep_resume=True), mask)


def _mom(start: Optional[str], end: Optional[str],
         long_m: int, skip_m: int) -> pd.DataFrame:
    """通用动量：P_{t-skip} / P_{t-long} − 1。"""
    c = _monthly_close(start, end)
    return _pp(c.shift(skip_m) / c.shift(long_m) - 1)


# =============================================================================
# 一、动量 / 反转族（对应 GKX 的 ret_*_* 系列）
#
# GKX/JKP 用一整组不同窗口的 ret_j_k 而非单一动量，因为不同持有期的
# 动量-反转结构在截面上并不相同：短端（1月）是反转，中端（6~12月）是动量，
# 长端（36月以上）又转为反转。树模型能自行学出这个期限结构，
# 前提是我们把各个窗口都喂给它。
# =============================================================================

# 2026-12-12（用户定，动量族选 A）：与 JKP 153 个特征一致——保留 ret_1_0（= microstructure.reversal_20）、
# ret_3_1、ret_6_1、ret_9_1、ret_12_1（= microstructure.momentum_12_1）、ret_12_7，新增 ret_60_12 与残差动量
# resff3_6_1 / resff3_12_1（JKP `Cluster Labels.csv:113-121`）；停用 ret_2_1（无参考）、ret_6_0、ret_36_13
# （不在 JKP 153，函数保留、FACTOR_FLAGS 关闭）。
def calc_ret_2_1(start=None, end=None) -> pd.DataFrame:
    """ret_2_1：2 个月前至 1 个月前的收益。2026-12-12 停用（JKP / GKX / CZ / Qlib 均无此信号）。"""
    return _mom(start, end, 2, 1)


def calc_ret_3_1(start=None, end=None) -> pd.DataFrame:
    """[gkx] ret_3_1：3-1 月动量。"""
    return _mom(start, end, 3, 1)


def calc_ret_6_1(start=None, end=None) -> pd.DataFrame:
    """[gkx] ret_6_1：6-1 月动量。GKX 变量重要性里排名很高的一个。"""
    return _mom(start, end, 6, 1)


def calc_ret_6_0(start=None, end=None) -> pd.DataFrame:
    """ret_6_0：含最近 1 月的 6 月收益。2026-12-12 停用（JKP 代码会算但不在 153 个特征里）。"""
    return _mom(start, end, 6, 0)


def calc_ret_9_1(start=None, end=None) -> pd.DataFrame:
    """[gkx] ret_9_1：9-1 月动量。"""
    return _mom(start, end, 9, 1)


def calc_ret_12_7(start=None, end=None) -> pd.DataFrame:
    """[gkx] ret_12_7：12 至 7 月前的收益（中段动量，剔除近半年）。"""
    return _mom(start, end, 12, 7)


def calc_ret_36_13(start=None, end=None) -> pd.DataFrame:
    """长期反转 P_{t−13} / P_{t−36} − 1（只有 23 个月）。2026-12-12 停用，长期反转改用 JKP ret_60_12。"""
    return _mom(start, end, 36, 13)


def calc_ret_60_12(start=None, end=None) -> pd.DataFrame:
    """
    [JKP] ret_60_12：长期反转，P_{t−12} / P_{t−60} − 1（复合 t−59 ~ t−12 共 48 个月；JKP `market_chars.sas:164-169`
    `ret_&from._&to. = lag&to.(ri_x) / lag&from.(ri_x) − 1`，De Bondt-Thaler 1985）。月末价同其余 ret_*_*；
    数据 2005 起，2010 年起才有值。2026-12-12 新增。
    """
    return _mom(start, end, 60, 12)


# ── 残差动量（JKP `residual_momentum`，market_chars.sas:273-353；main.sas:139 __n=36, __min=24）──────
def _resff3(start, end) -> dict:
    """
    JKP 残差动量（Blitz-Huij-Martens 2011）：
      1. 月超额收益 r − Rf（月末价、相邻两月都有价；JKP 剔除 ret = 0 的月份），每月截面 0.1% / 99.9% 缩尾；
      2. 每个组建月 t，用 (t − 36, t] 共 36 个月对月度 FF3（MKT / SMB / HML）回归，个股 ≥ 24 个月；
      3. 取样本内残差，resff3_12_1 = t−11 ~ t−1 月（11 个）残差的 mean / std，resff3_6_1 = t−5 ~ t−1 月（5 个）。
    月度 FF3 取 Database `factors/ff3_monthly.csv`（SMB / HML 2006-07 起，故 2008 年中起才有值；该文件月度 MKT 与
    日度复合不一致的问题见 CLAUDE.md #50，阶段 6 追查）。std 为样本标准差（SAS 默认 ddof = 1）。
    """
    from pathlib import Path
    c = _monthly_close(start, end)
    ret = c / c.shift(1) - 1
    ret = ret.where(ret != 0)
    ff = pd.read_csv(Path("/Users/louis/MyProjects/Database/data/factors/ff3_monthly.csv"),
                     index_col=0, parse_dates=True)
    ff.index = ff.index + pd.offsets.MonthEnd(0)
    ff = ff.reindex(ret.index)
    rex = ret.sub(ff["Rf"], axis=0)
    lo, hi = rex.quantile(0.001, axis=1), rex.quantile(0.999, axis=1)
    rex = rex.clip(lower=lo, upper=hi, axis=0)
    rex = rex.where(ff["MKT"].notna(), axis=0)          # JKP：not missing(mktrf)

    Y_all, F_all = rex.to_numpy(), ff[["MKT", "SMB", "HML"]].to_numpy()
    out = {k: np.full(Y_all.shape, np.nan) for k in ("resff3_12_1", "resff3_6_1")}
    N_WIN, N_MIN = 36, 24
    for i in range(N_WIN - 1, len(rex)):
        F = F_all[i - N_WIN + 1: i + 1]; Y = Y_all[i - N_WIN + 1: i + 1]
        good = ~np.isnan(F).any(axis=1)                  # JKP：not missing(hml) and not missing(smb_ff)
        if good.sum() < N_MIN:
            continue
        F, Y = F[good], Y[good]
        X = np.column_stack([np.ones(len(F)), F])
        M = ~np.isnan(Y); n = M.sum(axis=0); Y0 = np.where(M, Y, 0.0)
        XtX = np.einsum("ti,tj,tn->nij", X, X, M.astype(float))
        ok = n >= N_MIN
        beta = np.full((Y.shape[1], 4), np.nan)
        if ok.any():
            beta[ok] = np.einsum("nij,nj->ni", np.linalg.pinv(XtX[ok]), (X.T @ Y0).T[ok])
        res = np.where(M, Y - X @ beta.T, np.nan)        # 样本内残差（T_good × N）
        months = rex.index[i - N_WIN + 1: i + 1][good]
        for key, incl in (("resff3_12_1", 12), ("resff3_6_1", 6)):
            # 纳入月：eom ∈ (t − incl 个月, t − 1 个月]
            sel = (months > rex.index[i] - pd.offsets.MonthEnd(incl)) & (months <= rex.index[i] - pd.offsets.MonthEnd(1))
            r = res[sel]
            k = (~np.isnan(r)).sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)      # 全空列的 nanmean / nanstd
                mu = np.nanmean(r, axis=0)
                sd = np.nanstd(r, axis=0, ddof=1)
            v = np.where(ok & (k >= 2) & (sd > 0), mu / sd, np.nan)
            out[key][i] = v
    return {k: pd.DataFrame(v, index=rex.index, columns=rex.columns) for k, v in out.items()}


def calc_resff3_12_1(start=None, end=None) -> pd.DataFrame:
    """[JKP] resff3_12_1：FF3 残差动量，t−11 ~ t−1 月残差 mean / std（36 个月回归、≥ 24 个月）。2026-12-12 新增。"""
    return _pp(_resff3(start, end)["resff3_12_1"])


def calc_resff3_6_1(start=None, end=None) -> pd.DataFrame:
    """[JKP] resff3_6_1：FF3 残差动量，t−5 ~ t−1 月残差 mean / std（同上）。2026-12-12 新增。"""
    return _pp(_resff3(start, end)["resff3_6_1"])


def calc_seasonality(start=None, end=None) -> pd.DataFrame:
    """
    [gkx] seas_6_10an：季节性动量（Heston-Sadka 2008；JKP `seas_6_10an` = 同日历月，`na` 才是非同月）。

    取过去第 6~10 年中与**持有月 t+1 同一日历月**的平均收益。A 股有明显的日历效应
    （春节前后、年报季），该特征捕捉「某只股票在某个月份系统性表现好」。

    实现：月度收益按 lag 71/83/.../119 个月取均值（JKP `char_macros.sas:310-312`，lag = 12i − 1），
    **5 年都要有值**（JKP 逐项相加、任一缺失即缺失）。
    2026-12-12（核对 P2 / S3-Q402）：原为 lag 72…120，取的是组建月 t 的同月，错一个月。
    """
    c = _monthly_close(start, end)
    ret_m = c.pct_change(fill_method=None)
    lags = [12 * y - 1 for y in range(6, 11)]      # 71, 83, 95, 107, 119
    stack = [ret_m.shift(l) for l in lags]
    seas = sum(stack) / len(stack)
    return _pp(seas)


def calc_prc_high_252(start=None, end=None) -> pd.DataFrame:
    """
    [gkx] prc_highprc_252d：52 周高点接近度（George-Hwang 2004）。

        当前价 / 过去 240 个交易日最高价（≥ 120 个有效日；2026-12-12 窗口规范，原为 252 日，键名不改）

    越接近 1 说明越靠近一年高点。文献上该值高 → 后续收益高
    （投资者对创新高存在锚定效应，反应不足）。
    """
    close = load_data([_CLOSE], start=start, end=end)[_CLOSE]
    mask = build_investable_mask(start=start, end=end, freq="D")
    close = apply_universe(close, mask)

    high_252 = close.rolling(WIN_12M, min_periods=MIN_OBS_12M).max()
    ratio = close / high_252.where(high_252 > 0)
    return _pp(to_monthly(ratio, method="eom"))


# =============================================================================
# 二、波动 / 极值族
# =============================================================================

def _rvol(start, end, window: int, min_periods: int) -> pd.DataFrame:
    """已实现波动率：日收益滚动标准差，年化；当月最后交易日取值（窗口规范 2026-12-12）。"""
    ret = _daily_ret(start, end)
    vol = ret.rolling(window, min_periods=min_periods).std() * np.sqrt(252)
    return _pp(to_monthly(vol, method="eom"))


def calc_rvol_21(start=None, end=None) -> pd.DataFrame:
    """[gkx] rvol_21d：20 日已实现波动率（≥ 15 日；2026-12-12 窗口规范，原为 21 日 ≥ 10，键名不改）。"""
    return _rvol(start, end, WIN_1M, MIN_OBS_1M)


def calc_rvol_252(start=None, end=None) -> pd.DataFrame:
    """[gkx] rvol_252d：240 日已实现波动率（≥ 120 日；2026-12-12 窗口规范，原为 252 日，键名不改）。"""
    return _rvol(start, end, WIN_12M, MIN_OBS_12M)


def calc_rmax1_21(start=None, end=None) -> pd.DataFrame:
    """
    [gkx] rmax1_21d：MAX effect（Bali-Cakici-Whitelaw 2011）。

    过去 20 个交易日（≥ 15 日；2026-12-12 窗口规范，原为 21 日 ≥ 10）的**单日最大收益**。彩票型偏好——散户追逐有过
    极端上涨的股票，推高其价格，导致后续收益偏低（预期负向）。
    A 股散户占比高，该效应文献上比美股更强。
    """
    ret = _daily_ret(start, end)
    rmax = ret.rolling(WIN_1M, min_periods=MIN_OBS_1M).max()
    return _pp(to_monthly(rmax, method="eom"))


def calc_rmax5_21(start=None, end=None) -> pd.DataFrame:
    """[gkx] rmax5_21d：过去 20 日（≥ 15 日）**前 5 大**单日收益的均值（MAX 的稳健版；2026-12-12 窗口规范）。"""
    ret = _daily_ret(start, end)
    rmax5 = _rolling_topk_mean(ret, window=WIN_1M, k=5, min_periods=MIN_OBS_1M)
    return _pp(to_monthly(rmax5, method="eom"))


def _rolling_topk_mean(df: pd.DataFrame, window: int, k: int,
                       min_periods: int, chunk: int = 250) -> pd.DataFrame:
    """
    滚动窗口内前 k 大值的均值，等价于
    ``df.rolling(window, min_periods).apply(lambda x: mean(sort(x[~nan])[-k:]))``
    （要求 min_periods ≥ k）。

    原实现逐「日 × 股票」调用 Python lambda（约 3000 万次，单因子 65 分钟）。
    这里按日分块展开成 (日, 股票, window) 三维视图，NaN 置 −inf 后
    np.partition 取前 k 大：有效数 ≥ min_periods ≥ k 时前 k 大必然都是有限值，
    不足时整格置 NaN，与 rolling 的 min_periods 语义一致。
    顶部补 window−1 行 NaN，复现 rolling 在序列开头的不满窗口。
    """
    from numpy.lib.stride_tricks import sliding_window_view

    vals = df.to_numpy(dtype=float)
    n, m = vals.shape
    padded = np.vstack([np.full((window - 1, m), np.nan), vals])
    win = sliding_window_view(padded, window, axis=0)       # (n, m, window)，只读视图
    out = np.full((n, m), np.nan)
    for s in range(0, n, chunk):
        w = win[s:s + chunk]
        valid = (~np.isnan(w)).sum(axis=-1)
        top = np.partition(np.where(np.isnan(w), -np.inf, w), window - k, axis=-1)[..., window - k:]
        with np.errstate(invalid="ignore"):
            res = top.mean(axis=-1)
        res[valid < min_periods] = np.nan
        out[s:s + chunk] = res
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def _rolling_skew(df: pd.DataFrame, window: int, min_periods: int, chunk: int = 250) -> pd.DataFrame:
    """
    滚动样本偏度（与 pandas `rolling().skew()` 同一公式：调整的 Fisher-Pearson G1 =
    √(n(n−1)) / (n−2) · m3 / m2^1.5，m_k 为窗口内非空值的 k 阶中心矩，n ≥ min_periods 且 m2 > 0 才出值），
    **逐窗口无状态计算**。

    为什么不用 pandas：pandas 3.0.3 的 `rolling().skew()` 用增量状态，某列一旦出现连续 ≥ window−1 个 NaN
    （停牌 ≥ 19 日等），此后该列偏度**永久为 NaN**（核对 P1 / S3-A401；`kurt` / `std` 无此问题）。
    """
    from numpy.lib.stride_tricks import sliding_window_view
    vals = df.to_numpy(dtype=float)
    n, m = vals.shape
    padded = np.vstack([np.full((window - 1, m), np.nan), vals])
    win = sliding_window_view(padded, window, axis=0)          # (n, m, window)
    out = np.full((n, m), np.nan)
    for s in range(0, n, chunk):
        w = win[s:s + chunk]
        ok = ~np.isnan(w)
        cnt = ok.sum(axis=-1).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = np.where(ok, w, 0.0).sum(axis=-1) / cnt
            d = np.where(ok, w - mu[..., None], 0.0)
            m2 = (d ** 2).sum(axis=-1) / cnt
            m3 = (d ** 3).sum(axis=-1) / cnt
            g1 = np.sqrt(cnt * (cnt - 1)) / (cnt - 2) * m3 / m2 ** 1.5
        g1[(cnt < min_periods) | ~(m2 > 0)] = np.nan
        out[s:s + chunk] = g1
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def calc_skew_21(start=None, end=None) -> pd.DataFrame:
    """
    已实现偏度（20 日、≥ 15 日的**总**日收益偏度，不是 FF3 残差的特质偏度；JKP `rskew_21d`；2026-12-12 窗口规范）。

    负偏度 = 崩盘风险高。文献上高偏度（右偏，彩票型）→ 后续收益低，
    与 MAX effect 同源但度量不同。2026-12-12 起用 `_rolling_skew`（核对 P1）。
    """
    ret = _daily_ret(start, end)
    sk = _rolling_skew(ret, window=WIN_1M, min_periods=MIN_OBS_1M)
    return _pp(to_monthly(sk, method="eom"))


# =============================================================================
# 三、流动性 / 微观结构族
# =============================================================================

def calc_zero_trades_252(start=None, end=None) -> pd.DataFrame:
    """
    [gkx] zero_trades_252d —— Liu (2006) 的标准化换手率调整零成交天数（LM）。

        LM_x = [ #零成交天数 + (1 / 区间累计换手率) / Deflator ] × (21x / NoTD)

    直觉：主排序是「一年里有多少天想交易也交易不了」；**第二项是换手率的
    倒数，唯一作用是在零成交天数相同时打破平局**——两只都是 0 天零成交的
    股票，换手率低的那只流动性更差。Deflator 取 11,000 使该项落在 (0,1)，
    保证它永远不会翻转主排序。末项 21x/NoTD 把不同长度的窗口标准化到可比。

    ── 为什么必须带打破平局项（2026-08-20 修正）────────────────────────────
    初版写成「21 日零成交占比」，**两处都错**：窗口该是 252 日（GKX/JKP 的
    变量就叫 `zero_trades_252d`），且漏了 Liu 的换手率项。后果是截面上几乎
    全是平局，实测各截面：

        构建方式                 2012-12         2018-06         2024-12
        ① 21日占比（初版）    16个取值/96.1%   21个/96.4%      9个/99.7%
        ② 仅改252日窗口      124个/30.5%     202个/66.9%     15个/97.0%
        ③ Liu LM_252（现版）  2274/2278      3150/3152      5191/5192

    **只改窗口不够**——2016 年后监管严打随意停牌，停牌已极罕见，2024 年截面
    众数仍占 97%。换手率打破平局项是必需的。

    初版的退化造成了两个可见后果：`qcut` 分位边界重复导致五分组回测
    `division by zero`（当时误判为「数据的真实性质」而关闭了该因子）；
    以及树模型在薄样本窗口上拿它切出一小撮停牌股，产生 45.68% 的虚假重要性。

    ── 计算顺序的坑 ────────────────────────────────────────────────────────
    ⚠️ **必须在应用股票池掩码之前统计**。`build_investable_mask` 要求
    `trade_status == 1`（当日有成交），先套掩码会把所有停牌日抹成 NaN，
    于是投资域内零成交天数恒为 0、截面标准差为 0、标准化除零 → 整张表 NaN。
    正确做法是用原始序列统计，最后只在**输出的月度截面**上套掩码。
    """
    W = WIN_12M                 # 240 交易日（2026-12-12 窗口规范，原为 252，键名不改）
    DEFLATOR = 11000.0          # Liu (2006) 月频口径取值，使平局项 ∈ (0,1)
    MIN_D = MIN_OBS_12M         # 至少 120 个上市交易日才给值

    d = load_data(["trade_status", "turn"], start=start, end=end)
    st, turn = d.get("trade_status"), d.get("turn")
    if st is None or turn is None:
        log.warning("[zero_trades_252] 缺少 trade_status 或 turn 数据")
        return pd.DataFrame()

    # trade_status: 1=有成交, 0=停牌。存档格式为字符串"交易"，此处兼容
    if st.dtypes.astype(str).eq("object").any():
        st = st.replace({"交易": 1, "停牌": 0})
    st = st.apply(pd.to_numeric, errors="coerce")

    not_traded = (st == 0).astype(float).where(st.notna())
    zeros = not_traded.rolling(W, min_periods=MIN_D).sum()
    n_obs = not_traded.rolling(W, min_periods=MIN_D).count()
    tsum  = turn.rolling(W, min_periods=MIN_D).sum()      # 区间累计换手率(%)

    with np.errstate(divide="ignore", invalid="ignore"):
        tiebreak = (1.0 / tsum.where(tsum > 0)) / DEFLATOR
        lm = (zeros + tiebreak) * (W / n_obs.where(n_obs > 0))

    lm_m = to_monthly(lm, method="eom")
    mask_m = to_monthly(build_investable_mask(start=start, end=end, freq="D"),
                        method="eom")
    lm_m = lm_m.where(mask_m.reindex_like(lm_m).fillna(False).astype(bool))
    return _pp(lm_m)


def calc_dolvol_126(start=None, end=None) -> pd.DataFrame:
    """
    [gkx] dolvol_126d：过去 120 个交易日（≥ 60 日）日均成交额的对数（2026-12-12 窗口规范，原为 126 日，键名不改）。

    与 Amihud 的区别：dolvol 是**交易活跃度水平**（越大越流动），
    Amihud 是**价格冲击**（越大越不流动）。两者相关但非同一维度。
    取 log 因为成交额是重尾分布。
    """
    amt = load_data(["amt"], start=start, end=end)["amt"]
    mask = build_investable_mask(start=start, end=end, freq="D")
    amt = apply_universe(amt, mask)

    dv = amt.rolling(WIN_6M, min_periods=MIN_OBS_6M).mean()
    return _pp(to_monthly(np.log(dv.where(dv > 0)), method="eom"))


def calc_turn_std_21(start=None, end=None) -> pd.DataFrame:
    """
    换手率波动（120 个交易日、≥ 60 日的换手率标准差 / 均值，即变异系数；JKP turnover_var_126d，market_chars.sas:818）。
    2026-12-12（用户定）：原为 21 日；键名不改。

    Chordia-Subrahmanyam-Anshuman (2001)：换手率的**波动**本身被定价，
    且与换手率**水平**方向相反。用变异系数而非原始标准差以剥离水平效应。
    """
    turn = load_data(["turn"], start=start, end=end)["turn"]
    mask = build_investable_mask(start=start, end=end, freq="D")
    turn = apply_universe(turn, mask)

    m = turn.rolling(WIN_6M, min_periods=MIN_OBS_6M).mean()
    s = turn.rolling(WIN_6M, min_periods=MIN_OBS_6M).std()
    cv = s / m.where(m > 0)
    return _pp(to_monthly(cv, method="eom"))


def calc_close_vwap_dev(start=None, end=None) -> pd.DataFrame:
    """
    ★ 收盘价相对 VWAP 的偏离度（过去 20 个交易日均值、≥ 15 日，当月最后交易日取值；2026-12-12 窗口规范，原为当月均值）：close / vwap − 1

    **这是我们相对 GKX / JKP 的独有特征**——美国的学术数据库（CRSP）不提供
    日内 VWAP，因此该类特征在英文文献里几乎见不到。Choice 提供
    `vwap.csv`（= AMOUNT / VOLUME，全精度），2005 起全覆盖。

    经济含义：收盘价高于当日成交均价 → 尾盘买压强（资金在收盘前抢筹）；
    低于均价 → 尾盘抛压。是**日内资金流向**的直接代理，
    比隔夜收益（overnight_ret）更贴近真实交易行为。

    用后复权口径：close_adj 与 vwap_adj 同口径，比值消去复权因子，与不复权比值相同。
    2026-10-02 由不复权 close / vwap（均为派生，第③级）改为 close_adj / vwap_adj
    （Choice CLOSE / AVERAGE 直接字段，第①级），见 Database/docs/【登记】指标权威来源.md。
    """
    d = load_data(["close_adj", "vwap_adj"], start=start, end=end)
    close, vwap = d.get("close_adj"), d.get("vwap_adj")
    if close is None or vwap is None:
        log.warning("[close_vwap_dev] 缺少 close_adj 或 vwap_adj 数据")
        return pd.DataFrame()

    mask = build_investable_mask(start=start, end=end, freq="D")
    close = apply_universe(close, mask)
    vwap = apply_universe(vwap, mask)

    dev = close / vwap.where(vwap > 0) - 1
    out = to_monthly(dev.rolling(WIN_1M, min_periods=MIN_OBS_1M).mean(), method="eom")
    return _pp(out)


def calc_amihud_vwap(start=None, end=None) -> pd.DataFrame:
    """
    ★ VWAP 口径的 Amihud 非流动性。

    标准 Amihud 用收盘价算日收益，受尾盘操纵和收盘集合竞价影响。
    改用 VWAP 计算日收益后，价格冲击的度量更贴近**平均成交成本**，
    对小盘股尤其稳健。同样是 Choice 数据的独有优势。
    窗口：过去 20 个交易日、≥ 15 日，当月最后交易日取值（2026-12-12 窗口规范，原为当月、≥ 10）。
    """
    d = load_data(["vwap_adj", "amt"], start=start, end=end)
    vwap, amt = d.get("vwap_adj"), d.get("amt")
    if vwap is None or amt is None:
        log.warning("[amihud_vwap] 缺少 vwap_adj 或 amt 数据")
        return pd.DataFrame()

    from src.factors.microstructure import _traded_returns
    mask = build_investable_mask(start=start, end=end, freq="D")
    # M1 甲类（核对 P3）：VWAP 日收益只在有成交日算、保留复牌首日，再套逐日掩码
    ret = apply_universe(_traded_returns(vwap, start, end, keep_resume=True), mask)
    amt = apply_universe(amt, mask)

    with np.errstate(divide="ignore", invalid="ignore"):
        illiq = (ret.abs() / amt.where(amt > 0)) * 1e5
    m = to_monthly(illiq.rolling(WIN_1M, min_periods=MIN_OBS_1M).mean(), method="eom")
    return _pp(np.log(m.where(m > 0)))


def calc_high_low_range(start=None, end=None) -> pd.DataFrame:
    """
    日内振幅（过去 20 个交易日均值、≥ 15 日，当月最后交易日取值；2026-12-12 窗口规范，原为当月均值）：(high − low) / close

    最朴素的日内波动度量，与 cs_spread（Corwin-Schultz）同源但不做
    价差推断，保留原始振幅信息。A 股涨跌停制度下振幅有上限，
    该特征也隐含了「是否触及涨跌停」的信息。
    """
    d = load_data(["high_adj", "low_adj", _CLOSE], start=start, end=end)
    high, low, close = d.get("high_adj"), d.get("low_adj"), d.get(_CLOSE)
    if high is None or low is None or close is None:
        log.warning("[high_low_range] 缺少 high_adj / low_adj / close 数据")
        return pd.DataFrame()

    mask = build_investable_mask(start=start, end=end, freq="D")
    high, low, close = (apply_universe(x, mask) for x in (high, low, close))

    rng = (high - low) / close.where(close > 0)
    out = to_monthly(rng.rolling(WIN_1M, min_periods=MIN_OBS_1M).mean(), method="eom")
    return _pp(out)


# =============================================================================
# 四、规模 / 股本族
#
# 注：这里**只用原始下载字段**，不做估值反推。
# `chcsho_12m`（总股本变动）需由 MV/close 反推总股本，属反推法，故不做。
# =============================================================================

def calc_age(start=None, end=None) -> pd.DataFrame:
    """
    [gkx] age：上市年限（log(上市**交易日**数)；JKP `age` 为上市月数，单调等价、尺度不同）。

    次新股有明显的估值溢价与高波动。虽然股票池已剔除上市 <60 日的，
    但 1~3 年的次新股仍与老股行为不同，该特征让模型能区分。
    数据直接来自 Choice 的 `listed_days`，无推算。
    """
    ld = load_data(["listing_days"], start=start, end=end).get("listing_days")
    if ld is None:
        log.warning("[age] 缺少 listing_days 数据")
        return pd.DataFrame()

    mask = build_investable_mask(start=start, end=end, freq="D")
    ld = apply_universe(ld, mask)
    return _pp(to_monthly(np.log(ld.where(ld > 0)), method="last"))


# =============================================================================
# 五、估值比率的时序变换
#
# 只对**已有的原始估值比率**做变换（取倒数、算变化率），
# 不反推任何财务水平量。
# =============================================================================

def _inv_ratio(field: str, start, end, name: str) -> pd.DataFrame:
    """估值比率取倒数（收益率口径）。负值置 NaN——亏损公司的 E/P 不可比。"""
    x = load_data([field], start=start, end=end).get(field)
    if x is None:
        log.warning(f"[{name}] 缺少 {field} 数据")
        return pd.DataFrame()
    mask = build_investable_mask(start=start, end=end, freq="D")
    # 先取月末值再过滤（核对 P4 / S3-A404）：原先逐日 x > 0 过滤后取月末，月末那天 ≤ 0 时会回退到
    # 月内更早的正值日；现与 calc_pe_ttm 一致，同日、不回退
    x_m = to_monthly(apply_universe(x, mask), method="last")
    return _pp(1.0 / x_m.where(x_m > 0))


def calc_ep(start=None, end=None) -> pd.DataFrame:
    """
    [gkx] ni_me：盈利收益率 E/P = 1 / PE_TTM。

    与 pe_ttm 因子的区别：取倒数后**单调性更好**。PE 在零附近发散
    （微利公司 PE 极大），E/P 则连续；负值（亏损）置 NaN 而非留在
    分布另一端，避免「亏损公司看起来最便宜」的排序错误。
    """
    return _inv_ratio("pe_ttm", start, end, "ep")


def calc_ep_lsy(start=None, end=None) -> pd.DataFrame:
    """
    LSY（2019）口径的盈利收益率：EP = 1 / 市盈率（TTM、扣除非经常性损益）。

    原文："Earnings equals the most recently reported annualized net profit excluding
    non-recurrent gains/losses"；"We keep negative EP stocks ... and categorize them as
    growth stocks"——**负 EP 保留**（与 `ep` 把亏损置 NaN 不同）。
    数据：财汇 tq_sk_finindic.PETTMNPAAEI。原文「annualized」有歧义：最新报告期年化（PEMRQNPAAEI）
    与官方 VMG 相关 0.921，TTM 扣非 0.961（20 组对比，2026-10-02），故取 TTM（Louis 同意）。
    与 `ep`（Choice PETTM，TTM、含非经常性损益）是并存的相似指标，见 Database/docs/【登记】指标权威来源.md。
    """
    pe = load_data(["pe_ttm_deducted"], start=start, end=end).get("pe_ttm_deducted")
    if pe is None:
        log.warning("[ep_lsy] 缺少 pe_ttm_deducted 数据")
        return pd.DataFrame()
    mask = build_investable_mask(start=start, end=end, freq="D")
    pe_m = to_monthly(apply_universe(pe, mask), method="last")      # 先取月末值再取倒数（P4，统一写法）
    return _pp(1.0 / pe_m.where(pe_m != 0))


def calc_sp(start=None, end=None) -> pd.DataFrame:
    """[gkx] sale_me：营收收益率 S/P = 1 / PS_TTM。ps_ttm 覆盖 100%、无负值。"""
    return _inv_ratio("ps_ttm", start, end, "sp")


def calc_pb_chg_12(start=None, end=None) -> pd.DataFrame:
    """
    PB 的 12 月变化率：估值扩张 / 收缩速度。

    水平（pb）与变化（pb_chg）是两个维度：便宜的股票不一定在变便宜。
    这是对**已有原始字段**的时序变换，不涉及反推。

    数据：pb → 聚源 `PB`（2026-12 起，S1-R01 方案 Z）。分母是**最近一期报告**归母净资产（MRQ），
    所以 12 个月变化里含季度净资产更新，不只是年报间变化；市值 = 总股本（含 H/B）× A 股价。
    两端都要求 PB > 0（2026-12 起；原来只要求 12 个月前 > 0，当期为负时变化率 < −1）。
    """
    pb = load_data(["pb"], start=start, end=end).get("pb")
    if pb is None:
        log.warning("[pb_chg_12] 缺少 pb 数据")
        return pd.DataFrame()
    mask = build_investable_mask(start=start, end=end, freq="D")
    pb_m = to_monthly(apply_universe(pb, mask), method="last")
    pb_m = pb_m.where(pb_m > 0)                      # 当期 PB ≤ 0 置 NaN
    prev = pb_m.shift(12)                            # 12 个月前同样已置 NaN（> 0 才保留）
    return _pp(pb_m / prev - 1)
