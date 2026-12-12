# =============================================================================
# factors/microstructure.py
# 微观结构因子库
#
# 包含所有价格/成交量衍生的市场微观结构信号，分两组：
#
# ── 活跃因子（可直接计算）─────────────────────────────────────────────────
#   reversal_20              短期反转（20日累计收益）
#   momentum_12_1            中期动量（12-1月，跳过最近1月）
#   turnover_20              换手率（20日均值，无中性化）
#   turnover_20_neutral      换手率（20日均值，流通市值中性化）
#   amihud                   Amihud 非流动性（120 日，成交额口径，无中性化；JKP ami_126d）
#   amihud_neutral           Amihud 非流动性（120 日，流通市值中性化）
#   amihud_zero_adj          Amihud 零交易日调整版（log+NT修正，无中性化）
#   amihud_zero_adj_neutral  Amihud 零交易日调整版（log+NT修正，流通市值中性化）
#   cs_spread                Corwin-Schultz 高低价价差（20 日）
#   roll_spread              Roll 价差（相邻收益率协方差，20 日）
#   overnight_ret            隔夜收益率（20 日均值）
#   volatility_30            短期波动率（30日，月末取值）——2026-12-12 停用，合成池改用 expansion.rvol_21
#
# ── 风险 / 流动性风险因子（2026-08-18 全部激活）──────────────────────────
#   ivol             特质波动率（FF3 残差年化标准差，20 日；JKP ivol_ff3_21d）
#   ff3_betas        FF3 市场 Beta（= β_mkt）
#   beta_smb         FF3 规模载荷 ★
#   beta_hml         FF3 价值载荷 ★
#   capm_beta        CAPM 市场 Beta（240日滚动）★
#   ps_gamma         Pastor-Stambaugh Gamma ★
#   ps_liq_beta      PS 流动性 Beta（36月滚动）★
#   ap_beta1~5       Acharya-Pedersen 五个流动性 Beta（36月滚动）★
#
#   ★ = 本轮激活。原「需补 marketrtn_daily.csv」是伪缺口：
#      ff3_daily.csv 的 MKT 是超额市场收益，r_m = MKT + Rf 即所需序列。
#      详见 FACTORS.md「2026-08-18 新增」一节。
#
# 日收益口径（2026-12-11，核对 M1）：见下方 `_traded_returns` 一节——停牌日不再记 0 收益；
#   单股统计量保留复牌首日，对市场回归的因子丢弃复牌首日。
#
# 数据来源标注（[arch] / [db] 为历史标注：2026-08 起全部来自 Database，存档只剩 net_profit）：
#   [af]     移植自 Dissertation/Chapter-1-AF-Pricing/Coding/factorcal.py
#   [iref]   移植自 IREF-sentiment/code/Data Processing.py
#   [orig]   移植自原 因子框架.py
# =============================================================================

import pandas as pd
import numpy as np
from typing import Optional, Dict
import functools
import logging
import warnings
from sklearn.linear_model import LinearRegression

# 模块级 logger。原先各因子的 `log.warning(...)` 错误分支引用了一个从未定义的
# 名字，一旦真的缺数据会抛 NameError 而不是打印警告（2026-08-18 补）。
log = logging.getLogger(__name__)

from src.data.loader import load_data, load_data_hk, to_monthly
from src.data.universe import (apply_universe, build_investable_mask, build_investable_mask_hk,
                               mask_months_without_investable_day)
from src.factors.base import preprocess, winsorize, standardize
from src.config.settings import (
    REVERSAL_WINDOW,
    MOMENTUM_LONG,
    MOMENTUM_SKIP,
    TURNOVER_WINDOW,
    ILLIQ_SCALE,
    VOLATILITY_WINDOW,
    MIN_ROLLING_VALID_DAYS,
    USE_ADJ_PRICE,
    # 待激活因子参数（暂不调用）
    CAPM_BETA_WINDOW,
    FF3_BETA_WINDOW, IVOL_WINDOW,
    WIN_1M, MIN_OBS_1M, WIN_6M, MIN_OBS_6M, REVERSAL_END_MIN_OBS, CS_SPREAD_MIN_EST,
    PS_GAMMA_MIN_OBS,
    PS_BETA_WINDOW_MONTHS,
    AP_BETA_WINDOW_MONTHS,
    AP_C1, AP_C2, AP_C3,
    MIN_STOCK_OBS,
    LIQ_AR_MIN_MONTHS,
)
from src.config import settings as _settings          # 运行时读 RESUME_RETURN_MAX_GAP（敏感性开关）
from src.factors.fundamental import _get_log_mktcap

# 价格字段选择（由 settings.USE_ADJ_PRICE 控制）
# 修改 settings.py 中的 USE_ADJ_PRICE 即可全局切换，无需逐函数修改
_CLOSE = "close_adj" if USE_ADJ_PRICE else "close"
_OPEN  = "open_adj"  if USE_ADJ_PRICE else "open"


# =============================================================================
# 市场路由辅助函数
# =============================================================================

def _pp(factor, **kw):
    """月度输出：先置空「当月无任何可投资交易日」的格子（P5），再 `preprocess`。"""
    return preprocess(mask_months_without_investable_day(factor), **kw)


def _get_market_loaders(market: str):
    """
    根据市场代码返回对应的数据加载函数和股票池掩码构建函数。

    Parameters
    ----------
    market : str
        "A"  → A 股：load_data + build_investable_mask（存档 + Database 合并）
        "HK" → 港股：load_data_hk + build_investable_mask_hk（仅 Database）

    Returns
    -------
    (loader_fn, mask_fn)
        loader_fn(fields, start, end) → dict
        mask_fn(start, end, freq) → pd.DataFrame
    """
    if market == "HK":
        return load_data_hk, build_investable_mask_hk
    return load_data, build_investable_mask


# =============================================================================
# 日收益口径（核对 M1，2026-12-11 hub 裁定）
#
# 停牌日 close_adj 沿用停牌前价格，直接 pct_change 会把停牌日记成 0 收益（假观测），
# 复牌首日再把整段停牌的涨跌压成一天。统一规则：
#   - 日收益只在**有成交日**（trade_status == 1）算，分母 = 上一个有成交日的收盘；停牌日为 NaN。
#     上市期外（status 为空，含退市后）不算停牌。
#   - 甲类·单股统计量（volatility_30 / amihud / amihud_zero_adj / roll_spread / overnight_ret）：
#     **保留复牌首日**（CRSP / JKP 口径；注意它可能是多日累计收益）。
#     settings.RESUME_RETURN_MAX_GAP = N 时，停牌 > N 个交易日后的复牌首日置空（敏感性，默认关）。
#   - 乙类·对市场回归（capm_beta / ivol / ff3_betas / beta_smb / beta_hml / ps_gamma / ap_beta*）：
#     **复牌首日一律丢**——没有同跨度的市场 / SMB / HML 收益与之配对。
# =============================================================================

@functools.lru_cache(maxsize=4)
def _trade_status(start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
    """日度交易状态（1 = 有成交，0 = 停牌，NaN = 不在上市期）。"""
    st = load_data(["trade_status"], start=start, end=end)["trade_status"]
    return st.apply(pd.to_numeric, errors="coerce")


def _gap_days(traded: pd.DataFrame) -> pd.DataFrame:
    """每个格子与上一个有成交日之间隔了几个交易日（0 = 前一交易日有成交；无前一成交日为 NaN）。"""
    pos = np.arange(len(traded), dtype=float)[:, None]
    last = pd.DataFrame(np.where(traded.to_numpy(), pos, np.nan),
                        index=traded.index, columns=traded.columns).ffill().shift(1)
    return pos - last - 1


def _traded_returns(price: pd.DataFrame, start: Optional[str], end: Optional[str],
                    keep_resume: bool, base: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """有成交日的日收益：price_t / 上一个有成交日的 base − 1（base 缺省 = price）。

    overnight_ret 传 price = 开盘价、base = 收盘价。
    keep_resume=True（甲类）：保留复牌首日（受 RESUME_RETURN_MAX_GAP 敏感性开关约束）；
    keep_resume=False（乙类）：复牌首日置 NaN（只保留前一交易日也有成交的收益）。
    """
    base = price if base is None else base
    st = _trade_status(start, end).reindex(index=price.index, columns=price.columns)
    traded = st == 1
    prev = base.where(traded).ffill().shift(1)
    r = price.where(traded) / prev - 1
    gap = _gap_days(traded)
    if not keep_resume:
        r = r.where(gap == 0)
    elif _settings.RESUME_RETURN_MAX_GAP is not None:
        r = r.where(gap <= _settings.RESUME_RETURN_MAX_GAP)
    return r


def _monthly_returns_traded(close: pd.DataFrame, start: Optional[str], end: Optional[str]) -> pd.DataFrame:
    """月收益（收盘到收盘，月末取当月最后可得价）；**当月零成交的股票当月收益置 NaN**（原为 ffill 出的 0）。"""
    close_me = close.resample("ME").last().ffill(limit=1)
    ret_m = close_me / close_me.shift(1) - 1
    st = _trade_status(start, end).reindex(index=close.index, columns=close.columns)
    n_traded = (st == 1).resample("ME").sum().reindex(index=ret_m.index, columns=ret_m.columns)
    return ret_m.where(n_traded > 0)


def _expanding_ar_resid(y: pd.Series, X: pd.DataFrame, min_obs: int = LIQ_AR_MIN_MONTHS) -> pd.Series:
    """扩展窗口 AR 残差：t 月的系数只用 ≤ t 的观测（至少 min_obs 个），残差 = y_t − 拟合值_t。"""
    df = pd.concat([y.rename("_y"), X], axis=1).dropna()
    out = pd.Series(np.nan, index=y.index)
    Xa = np.column_stack([np.ones(len(df)), df.drop(columns="_y").to_numpy()])
    ya = df["_y"].to_numpy()
    for k in range(min_obs - 1, len(df)):
        b, *_ = np.linalg.lstsq(Xa[: k + 1], ya[: k + 1], rcond=None)
        out.loc[df.index[k]] = ya[k] - Xa[k] @ b
    return out


# =============================================================================
# ── 活跃因子 ──────────────────────────────────────────────────────────────
# =============================================================================

# -----------------------------------------------------------------------------
# 1. 短期反转因子（20日累计收益）
#    来源：[orig] 因子框架.py
# -----------------------------------------------------------------------------
def calc_reversal_20(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    短期反转因子：过去 REVERSAL_WINDOW 个交易日的累计简单收益率。

    计算逻辑：
        Ret_t = close_t / close_{t-N} - 1     （简单收益，不是对数收益）
    使用后复权收盘价，应用股票池掩码后，两端价格各自的 20 日窗口要求至少
    REVERSAL_END_MIN_OBS(=10) 个有效交易日（窗口规范例外：两点价格比，不按 20 日统计量的 15 日门槛）。

    输出：当月最后交易日的值（2026-12-12 窗口规范：不回退到月内更早日）
    """
    data = load_data([_CLOSE], start=start, end=end)
    close = data[_CLOSE]

    mask = build_investable_mask(start=start, end=end, freq="D")
    close = apply_universe(close, mask)

    # 滚动窗口有效数据检查
    # min_periods=1：count() 默认 min_periods=window，窗口缺一天即 NaN，「NaN < 10」为 False，
    # 门槛形同虚设（核对 M5 / review S3-R07，2026-12-11 修）
    valid_count = close.rolling(window=REVERSAL_WINDOW, min_periods=1).count()
    close_filtered = close.copy()
    close_filtered[valid_count < REVERSAL_END_MIN_OBS] = np.nan

    # 20日累计收益
    ret20 = close_filtered / close_filtered.shift(REVERSAL_WINDOW) - 1

    # 当月最后交易日采样（窗口规范）
    factor = to_monthly(ret20, method="eom")
    return _pp(factor)


# -----------------------------------------------------------------------------
# 2. 中期动量因子（12-1月，跳过最近1月）
#    来源：[af] factorcal.py FactorMOM
# -----------------------------------------------------------------------------
def calc_momentum_12_1(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    中期动量因子：12个月前至1个月前的累计收益，跳过最近1个月以避免短期反转。

    计算逻辑（月度收盘价）：
        MOM_t = P_{t-1} / P_{t-12} - 1

    输出：月度截面
    """
    data = load_data([_CLOSE], start=start, end=end)
    close = data[_CLOSE]

    mask = build_investable_mask(start=start, end=end, freq="D")
    close = apply_universe(close, mask)

    # 降至月度收盘价
    close_m = to_monthly(close, method="last")

    # 12-1 动量
    factor = close_m.shift(MOMENTUM_SKIP) / close_m.shift(MOMENTUM_LONG) - 1
    return _pp(factor)


# -----------------------------------------------------------------------------
# 3. 换手率因子（20日均值）
#    来源：[orig] 因子框架.py
#
#    两个版本：
#      turnover_20         无中性化（原始信号）
#      turnover_20_neutral 流通市值中性化（neg_market_value，Datayes）
#
#    自由流通口径（2026-09-29 新增，聚源 turn_ff）：
#      turnover_20_ff          无中性化
#      turnover_20_ff_neutral  流通市值中性化
#    与上面两个**只差分母**（自由流通股本 vs 流通股本），构建逻辑共用
#    _calc_turnover_20_raw，窗口 / 投资域 / 月末取值 / 中性化全部一致。
# -----------------------------------------------------------------------------

def _calc_turnover_20_raw(
    start: Optional[str],
    end: Optional[str],
    market: str = "A",
    field: str = "turn",
) -> tuple:
    """内部辅助：返回 (factor_m, mask)，供各版本共用。field 选日度换手字段。"""
    _load, _mask_builder = _get_market_loaders(market)

    data = _load([field], start=start, end=end)
    turn = data.get(field)

    if turn is None:
        warnings.warn("[microstructure] calc_turnover_20: 换手率数据加载失败，跳过")
        return None, None

    mask = _mask_builder(start=start, end=end, freq="D")
    turn = apply_universe(turn, mask)

    # min_periods 必须显式传：rolling 默认 min_periods=window，窗口内一天停牌即整窗 NaN，
    # 门槛形同虚设（待办 #15，2026-10-05 修复）。2026-12-12 窗口规范：20 日 ≥ 15，取当月最后交易日
    turn20   = turn.rolling(window=TURNOVER_WINDOW, min_periods=MIN_OBS_1M).mean()
    factor_m = to_monthly(turn20, method="eom")
    return factor_m, mask


def calc_turnover_20(
    start: Optional[str] = None,
    end: Optional[str] = None,
    market: str = "A",
) -> pd.DataFrame:
    """
    换手率因子（无中性化）：过去 TURNOVER_WINDOW 个交易日的平均换手率，月末取值。
    数据：turn [db]（A股 / 港股均可用）
    market : "A"（默认，A股）或 "HK"（港股）
    """
    factor_m, _ = _calc_turnover_20_raw(start, end, market=market)
    if factor_m is None:
        return pd.DataFrame()
    return _pp(factor_m)


def calc_turnover_20_neutral(
    start: Optional[str] = None,
    end: Optional[str] = None,
    market: str = "A",
) -> pd.DataFrame:
    """
    换手率因子（流通市值中性化）：剔除换手率与 log(流通市值) 的线性相关后取残差。
    中性化变量：neg_market_value（Datayes，2004+，仅 A 股可用）
    数据：turn [db] + neg_market_value [db]
    注意：港股（market="HK"）无 neg_market_value，自动退化为无中性化版本。
    """
    factor_m, mask = _calc_turnover_20_raw(start, end, market=market)
    if factor_m is None:
        return pd.DataFrame()

    log_mktcap = _get_log_mktcap(start, end, mask, use_field="neg_market_value")
    if log_mktcap is None:
        warnings.warn("[microstructure] calc_turnover_20_neutral: 无法获取流通市值，退化为无中性化版本")
        return _pp(factor_m)

    return _pp(factor_m, neutralize="size", log_mktcap=log_mktcap)


def calc_turnover_20_ff(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    自由流通换手率因子（无中性化）：同 turnover_20，日度换手改用自由流通口径。
    数据：turn_ff（聚源，2005+，仅 A 股；停牌日已置 NaN，与 turn 一致）
    """
    factor_m, _ = _calc_turnover_20_raw(start, end, market="A", field="turn_ff")
    if factor_m is None:
        return pd.DataFrame()
    return _pp(factor_m)


def calc_turnover_20_ff_neutral(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    自由流通换手率因子（流通市值中性化）：同 turnover_20_neutral，只换日度换手的分母。
    中性化变量刻意保持 neg_market_value（而非自由流通市值），保证与
    turnover_20_neutral 唯一的差别是换手率本身。
    """
    factor_m, mask = _calc_turnover_20_raw(start, end, market="A", field="turn_ff")
    if factor_m is None:
        return pd.DataFrame()

    log_mktcap = _get_log_mktcap(start, end, mask, use_field="neg_market_value")
    if log_mktcap is None:
        warnings.warn("[microstructure] calc_turnover_20_ff_neutral: 无法获取流通市值，退化为无中性化版本")
        return _pp(factor_m)

    return _pp(factor_m, neutralize="size", log_mktcap=log_mktcap)


# -----------------------------------------------------------------------------
# 4. Amihud 非流动性因子（版本A：3月滚动，成交额口径）
#    来源：[af] factorcal.py FactorAmihud
#
#    两个版本：
#      amihud         无中性化（原始信号）
#      amihud_neutral 流通市值中性化（neg_market_value，Datayes）
# -----------------------------------------------------------------------------

def _calc_amihud_factor(
    start: Optional[str],
    end: Optional[str],
    market: str = "A",
) -> tuple:
    """内部辅助：返回 (factor, mask)，供两个版本共用。"""
    _load, _mask_builder = _get_market_loaders(market)

    data  = _load(["close_adj", "amt"], start=start, end=end)
    close = data.get("close_adj") if data.get("close_adj") is not None else data.get("close")
    amt   = data.get("amt")

    if close is None or amt is None:
        warnings.warn("[microstructure] calc_amihud: 缺少 close 或 amt 数据")
        return None, None

    mask  = _mask_builder(start=start, end=end, freq="D")
    if market == "A":
        # 甲类（M1）：有成交日收益、保留复牌首日；观测日再套逐日清洗掩码
        ret = apply_universe(_traded_returns(close, start, end, keep_resume=True), mask)
    else:   # 港股无交易状态字段，沿用旧口径
        close_m = apply_universe(close, mask)
        ret = close_m / close_m.shift(1) - 1
    amt   = apply_universe(amt, mask)

    abs_ret      = ret.abs()
    amt_millions = (amt / 1e6).replace(0, np.nan)
    daily_illiq  = abs_ret / amt_millions * ILLIQ_SCALE

    daily_illiq.index = pd.to_datetime(daily_illiq.index)

    # 2026-12-12（用户定）：120 交易日、≥ 60、不滞后，当月最后交易日取值（JKP ami_126d）。
    # 原为 3 个日历月 ≥ 10 日、再滞后 1 个月（adapted Amihud，与任何参考都不一致）。
    factor = to_monthly(daily_illiq.rolling(WIN_6M, min_periods=MIN_OBS_6M).mean(), method="eom")
    factor = factor.dropna(how="all")
    if factor.empty:
        return None, None
    return factor, mask


def calc_amihud(
    start: Optional[str] = None,
    end: Optional[str] = None,
    market: str = "A",
) -> pd.DataFrame:
    """
    Amihud (2002) 非流动性因子（无中性化）：
        ILLIQ_{i,t} = mean(|R_{i,d}| / Amount_{i,d}) × ILLIQ_SCALE
    其中 d 取过去 120 个交易日（≥ 60 日）、不滞后，当月最后交易日取值（JKP ami_126d；2026-12-12 起，
    原为 3 个月 + 滞后 1 个月）。
    日收益按 M1 甲类口径（有成交日收益、保留复牌首日；仅 A 股，港股沿用旧口径）。

    数据：close_adj, amt [db]（A股 / 港股均可用）
    因子方向：ILLIQ 越大 = 流动性越差。
    market : "A"（默认，A股）或 "HK"（港股）
    """
    factor, _ = _calc_amihud_factor(start, end, market=market)
    if factor is None:
        return pd.DataFrame()
    return _pp(factor)


def calc_amihud_neutral(
    start: Optional[str] = None,
    end: Optional[str] = None,
    market: str = "A",
) -> pd.DataFrame:
    """
    Amihud 非流动性因子（流通市值中性化）：剔除与 log(流通市值) 的线性相关后取残差。
    中性化变量：neg_market_value（Datayes，2004+，仅 A 股可用）
    数据：close_adj, amt [db] + neg_market_value [db]
    注意：港股（market="HK"）无 neg_market_value，自动退化为无中性化版本。
    """
    factor, mask = _calc_amihud_factor(start, end, market=market)
    if factor is None:
        return pd.DataFrame()

    log_mktcap = _get_log_mktcap(start, end, mask, use_field="neg_market_value")
    if log_mktcap is None:
        warnings.warn("[microstructure] calc_amihud_neutral: 无法获取流通市值，退化为无中性化版本")
        return _pp(factor)

    return _pp(factor, neutralize="size", log_mktcap=log_mktcap)


# -----------------------------------------------------------------------------
# 5. Amihud 零交易日调整版（版本C：log + NT 修正）
#    来源：[iref] IREF-sentiment/code/Data Processing.py
#
#    两个版本：
#      amihud_zero_adj         无中性化（原始信号）
#      amihud_zero_adj_neutral 流通市值中性化（neg_market_value，Datayes）
# -----------------------------------------------------------------------------

def _calc_amihud_zero_adj_factor(
    start: Optional[str],
    end: Optional[str],
) -> tuple:
    """内部辅助：返回 (factor, mask)，供两个版本共用。"""
    data = load_data([_CLOSE, "volume"], start=start, end=end)
    close  = data.get(_CLOSE)
    volume = data.get("volume")

    if close is None or volume is None:
        warnings.warn("[microstructure] calc_amihud_zero_adj: 缺少 close 或 volume 数据")
        return None, None

    mask = build_investable_mask(start=start, end=end, freq="D")
    # ILLIQ 部分：甲类收益（M1），观测日套逐日清洗掩码
    ret    = apply_universe(_traded_returns(close, start, end, keep_resume=True), mask)
    volume_m = apply_universe(volume, mask)

    abs_ret     = ret.abs()
    vol_clean   = volume_m.replace(0, np.nan)
    daily_illiq = (abs_ret / vol_clean).replace([np.inf, -np.inf], np.nan)

    # NT（核对 M3 / S0-17，2026-12-11 修）：必须用**未掩码**的交易状态统计——原实现先套掩码
    # （要求 status == 1）再数 volume == 0，NT 恒为 0，「零交易日调整」从未生效。
    # NT = 窗口内停牌日（status == 0）/ 窗口内上市期交易日（status 非空），与 zero_trades_252 同口径。
    # 2026-12-12 窗口规范：当月 → 过去 20 个交易日、ILLIQ 有效日 ≥ 15，取当月最后交易日（NT 用同一窗口）
    st = _trade_status(start, end).reindex(index=daily_illiq.index, columns=daily_illiq.columns)
    nt_d = ((st == 0).astype(float).rolling(WIN_1M, min_periods=1).sum()
            / st.notna().astype(float).rolling(WIN_1M, min_periods=1).sum().replace(0, np.nan))

    mean_illiq = daily_illiq.rolling(WIN_1M, min_periods=MIN_OBS_1M).mean()
    log_illiq = np.log(mean_illiq.clip(lower=1e-15))
    factor = to_monthly(log_illiq * (nt_d + 1), method="eom")
    factor = factor.dropna(how="all")
    if factor.empty:
        return None, None
    return factor, mask


def calc_amihud_zero_adj(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Amihud 零交易日调整版（无中性化）：
        ILLIQ_ZA = ln(mean(|R| / Volume)) × (NT + 1)
    其中均值与 NT（零交易日占比）都取过去 20 个交易日（ILLIQ 有效日 ≥ 15），当月最后交易日取值
    （2026-12-12 窗口规范，原为当月、≥ 10）。

    数据：close, volume [db]
    """
    factor, _ = _calc_amihud_zero_adj_factor(start, end)
    if factor is None:
        return pd.DataFrame()
    return _pp(factor)


def calc_amihud_zero_adj_neutral(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Amihud 零交易日调整版（流通市值中性化）：剔除与 log(流通市值) 的线性相关后取残差。
    中性化变量：neg_market_value（Datayes，2004+）
    数据：close, volume [db] + neg_market_value [db]
    """
    factor, mask = _calc_amihud_zero_adj_factor(start, end)
    if factor is None:
        return pd.DataFrame()

    log_mktcap = _get_log_mktcap(start, end, mask, use_field="neg_market_value")
    if log_mktcap is None:
        warnings.warn("[microstructure] calc_amihud_zero_adj_neutral: 无法获取流通市值，退化为无中性化版本")
        return _pp(factor)

    return _pp(factor, neutralize="size", log_mktcap=log_mktcap)


# -----------------------------------------------------------------------------
# 6. CS 价差（Corwin-Schultz 高低价价差）
#    来源：[af] factorcal.py FactorCsspread + [iref]
# -----------------------------------------------------------------------------
def _cs_spread_daily(high: pd.DataFrame, low: pd.DataFrame) -> pd.DataFrame:
    """Corwin-Schultz (2012) 两日窗口价差的日度估计，**记在窗口结束日**。

    t 日的值只用 (t−1, t) 两天的高低价（核对 S0-01，2026-12-11 改）：原实现用 (t, t+1)
    并记在 t 日，月末最后一个交易日的估计含 t+1 月首日数据（1 个交易日前视）。
    公式不变，新值 = 旧值整体平移一个交易日。负值截断为 0。
    """
    # 防止 H/L 出现 0 或负数
    high = high.replace(0, np.nan)
    low  = low.replace(0, np.nan)

    h_l_ln   = (np.log(high / low)) ** 2
    h_l_ln_1 = h_l_ln.shift(1)                              # 前一日

    # 跨日高低（前一日与当日）
    high_2d  = pd.concat([high, high.shift(1)]).groupby(level=0).max()
    low_2d   = pd.concat([low,  low.shift(1) ]).groupby(level=0).min()
    gamma    = (np.log(high_2d / low_2d)) ** 2

    beta  = h_l_ln + h_l_ln_1
    k     = 3 - 2 * np.sqrt(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)

    spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return spread.clip(lower=0)   # 负值截断


def calc_cs_spread(
    start: Optional[str] = None,
    end: Optional[str] = None,
    market: str = "A",
) -> pd.DataFrame:
    """
    Corwin-Schultz (2012) 高低价价差估计：
        1. beta  = (ln(H_{t-1}/L_{t-1}))² + (ln(H_t/L_t))²
        2. gamma = (ln(max(H_{t-1},H_t) / min(L_{t-1},L_t)))²
           （两日窗口 (t−1, t)，估计值记在 t 日；2026-12-11 起，原为 (t, t+1)，见 _cs_spread_daily）
        3. alpha = (√(2β) - √β) / (3-2√2) - √(γ/(3-2√2))
        4. spread = 2(e^α-1)/(1+e^α)，负值截断为 0

    过去 20 个交易日的两日估计均值，至少 CS_SPREAD_MIN_EST(=11) 个估计（JKP bidask_hl `count > 10`），
    当月最后交易日取值（2026-12-12 窗口规范，原为当月均值、≥ 10）。

    数据：high_adj, low_adj [db]（A股 / 港股均可用）
        使用后复权高低价，避免除权日前后跨日价格不连续导致
        max(H_{t-1}, H_t) / min(L_{t-1}, L_t) 失真。
    market : "A"（默认，A股）或 "HK"（港股）
    """
    _load, _mask_builder = _get_market_loaders(market)

    data = _load(["high_adj", "low_adj"], start=start, end=end)
    high = data.get("high_adj")
    low  = data.get("low_adj")

    if high is None or low is None:
        warnings.warn("[microstructure] calc_cs_spread: 缺少 high_adj/low_adj 数据")
        return pd.DataFrame()

    mask = _mask_builder(start=start, end=end, freq="D")
    high = apply_universe(high, mask)
    low  = apply_universe(low,  mask)

    spread = _cs_spread_daily(high, low)

    # 20 日滚动均值（窗口规范），当月最后交易日取值
    factor = to_monthly(spread.rolling(WIN_1M, min_periods=CS_SPREAD_MIN_EST).mean(), method="eom")
    return _pp(factor)


# -----------------------------------------------------------------------------
# 7. Roll 价差（相邻收益率协方差）
#    来源：[iref] IREF-sentiment/code/Data Processing.py
# -----------------------------------------------------------------------------
def calc_roll_spread(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Roll (1984) 价差：
        Roll_t = 2 × √|Cov(r_t, r_{t-1})|
    仅使用负协方差；**协方差 ≥ 0 时置 NaN**（不是 0——文献多赋 0，这里为避免大量同值使分组崩溃，
    在可估子集内排序，月末可投资股票约 59% 有值；核对 M10，合成中的缺失处理见阶段 4）。
    日收益按 M1 甲类口径（有成交日收益、保留复牌首日）。
    窗口：过去 20 个交易日、有效收益 ≥ 15（即相邻配对 ≥ 14），当月最后交易日取值
    （2026-12-12 窗口规范，原为当月、配对 ≥ 9）。

    数据：close [arch]/[db]
    """
    data = load_data([_CLOSE], start=start, end=end)
    close = data.get(_CLOSE)

    if close is None:
        warnings.warn("[microstructure] calc_roll_spread: 缺少 close 数据")
        return pd.DataFrame()

    mask = build_investable_mask(start=start, end=end, freq="D")
    # 甲类（M1）：有成交日收益、保留复牌首日；观测日套逐日清洗掩码
    ret = apply_universe(_traded_returns(close, start, end, keep_resume=True), mask)

    frames = []
    dates  = []

    # ── 向量化说明 ────────────────────────────────────────────────
    # 原实现是「月 × 股票」双重循环（260 × 5855 ≈ 150 万次 np.cov）。
    #
    # 关键细节：原来是 `s = group[col].dropna()` 后再配 s[1:] 与 s[:-1]，
    # 即**按非空序列相邻配对**，而不是按日历相邻。若直接用 shift(1) 会
    # 把停牌日也算进去，结果不同。
    #
    # 恰好等价的向量化写法：`ffill().shift(1)` 在每个非空位置上给出的
    # 正是「上一个非空值」——与 dropna 后错位一位完全一致。
    #     Y     = [1, NaN, 3, 4]
    #     ffill = [1,  1,  3, 4]  → shift(1) = [NaN, 1, 1, 3]
    #     有效位 (0,2,3) 上的配对：(3,1)、(4,3)，与 dropna 后的 s 相同。
    #
    # 协方差沿用 np.cov 的 ddof=1，且两侧各自去均值（原实现即如此）。
    # 窗口 = 每月最后交易日往前 20 个交易日（窗口内的配对，不跨出窗口）
    per = ret.index.to_period("M")
    last_pos = pd.Series(np.arange(len(ret)), index=ret.index).groupby(per).max()
    for ym, p in last_pos.items():
        period_end = ym.to_timestamp(how="end").normalize()
        group = ret.iloc[max(0, p + 1 - WIN_1M): p + 1]
        if len(group) < WIN_1M:
            frames.append(pd.Series(np.nan, index=ret.columns))
            dates.append(period_end)
            continue

        prev = group.ffill().shift(1)
        pair = group.notna() & prev.notna()          # 有效配对掩码
        a = group.where(pair)                        # r_t
        b = prev.where(pair)                         # r_{t-1}

        n_pair = pair.sum()                          # = 有效收益数 − 1
        # 有效收益 ≥ MIN_OBS_1M(=15)  ⇔  n_pair ≥ 14
        enough = n_pair >= (MIN_OBS_1M - 1)

        with np.errstate(invalid="ignore", divide="ignore"):
            cov = ((a - a.mean()) * (b - b.mean())).sum() / (n_pair - 1)

        # Cov < 0：bid-ask bounce 可检测，Roll spread 有意义，赋正值
        # Cov ≥ 0：Roll 公式产生虚数，无法估计 spread，置 NaN（不是 0）
        # 理由：Fong(2017) 和 Goyenko(2009) 均指出，正样本自相关
        #   对应真实 serial correlation 接近零的高流动性股票，
        #   Roll 模型对这类股票没有判别力。
        #   文献习惯赋 0（用于流动性水平比较），但在截面因子排序中，
        #   大量 0 值聚集会导致 pd.qcut 分组崩溃（57% 数据同值）。
        #   改为 NaN：明确区分"无法估计"与"流动性充分"，
        #   在 Cov<0 的子集（约 43% 股票-月份）内部排序，经济含义清晰。
        row = 2 * np.sqrt((-cov).where(cov < 0))
        row[~enough] = np.nan

        frames.append(row)
        dates.append(period_end)

    if not frames:
        return pd.DataFrame()

    factor = pd.DataFrame(frames, index=pd.DatetimeIndex(dates))

    return _pp(factor)


# -----------------------------------------------------------------------------
# 8. 隔夜收益率（月均）
#    来源：[iref] IREF-sentiment/code/Data Processing.py
# -----------------------------------------------------------------------------
def calc_overnight_ret(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    隔夜收益率：当日开盘价 / 前日收盘价 - 1 的过去 20 个交易日均值（≥ 15 个有效日），当月最后交易日取值
    （2026-12-12 窗口规范，原为当月均值、无门槛）。反映信息不对称和隔夜风险。
    数据：open [db], close [arch]/[db]
    """
    data = load_data([_OPEN, _CLOSE], start=start, end=end)
    open_p  = data.get(_OPEN)
    close   = data.get(_CLOSE)

    if open_p is None or close is None:
        warnings.warn("[microstructure] calc_overnight_ret: 缺少 open 或 close 数据")
        return pd.DataFrame()

    mask = build_investable_mask(start=start, end=end, freq="D")

    # 甲类（M1）：open_t / 上一个有成交日收盘 − 1，保留复牌首日；观测日套逐日清洗掩码
    common_cols = open_p.columns.intersection(close.columns)
    overnight = _traded_returns(open_p[common_cols], start, end, keep_resume=True,
                                base=close[common_cols])
    overnight = apply_universe(overnight, mask)

    factor = to_monthly(overnight.rolling(WIN_1M, min_periods=MIN_OBS_1M).mean(), method="eom")
    return _pp(factor)


# -----------------------------------------------------------------------------
# 9. 短期波动率（30日）
#    来源：[iref] IREF-sentiment/code/Data Processing.py
# -----------------------------------------------------------------------------
def calc_volatility_30(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    短期波动率：过去 VOLATILITY_WINDOW 个交易日日度收益率的标准差，月末取值。
    波动率越高，股票风险越大。

    数据：close [arch]/[db]
    """
    data = load_data([_CLOSE], start=start, end=end)
    close = data.get(_CLOSE)

    if close is None:
        warnings.warn("[microstructure] calc_volatility_30: 缺少 close 数据")
        return pd.DataFrame()

    mask = build_investable_mask(start=start, end=end, freq="D")
    # 甲类（M1）：有成交日收益、保留复牌首日；观测日套逐日清洗掩码
    ret     = apply_universe(_traded_returns(close, start, end, keep_resume=True), mask)
    vol_30  = ret.rolling(window=VOLATILITY_WINDOW, min_periods=MIN_ROLLING_VALID_DAYS).std()   # 同上（#15）

    factor = to_monthly(vol_30, method="last")
    return _pp(factor)


# =============================================================================
# ── 流动性风险因子（2026-08-18 激活）──────────────────────────────────────
#
# 这四个因子的代码骨架自建库起就在，一直卡在「缺 marketrtn_daily.csv」。
# 实际上该序列无需另行下载：`ff3_daily.csv` 的 MKT 列按定义就是
# 全市场可投资股票的 **VW 超额收益**（见 ff3_builder.py:289
# `return (vw_ret - rf_aligned).rename('MKT')`），因此
#
#       r_m = MKT + Rf
#
# 即为所需的日度市场收益率。`ap_betas` 另需的「日度流通市值」就是
# `neg_market_value.csv`。两项数据 2005-01-04 起全覆盖，故一并激活。
#
# 数学口径移植自 AF-pricing/Coding/factorcal.py（FactorGamma /
# FactorLiquidityBeta / FactorLiquidityBetaAP / FactorBeta），但原实现
# 是「月份 × 股票」双重 sklearn 循环，在 5861 只股票上不可行，
# 此处一律改为批量最小二乘（与 `_rolling_ff3_ols` 同一套解法）。
# =============================================================================

def _load_market_return_daily(start: Optional[str] = None,
                              end: Optional[str] = None) -> Optional[pd.Series]:
    """日度市场收益率 r_m = MKT + Rf（取自 ff3_daily.csv）。

    MKT 是 **超额** 市场收益（ff3_builder 里已减去 Rf），加回 Rf 才是
    PS Gamma / CAPM Beta 所需的原始市场收益。
    """
    from pathlib import Path

    ff3_path = Path("/Users/louis/MyProjects/Database/data/factors/ff3_daily.csv")
    if not ff3_path.exists():
        log.warning(f"[market_ret] FF3 日度文件不存在：{ff3_path}")
        return None

    ff3 = pd.read_csv(ff3_path, index_col=0, parse_dates=True)
    mkt = (ff3["MKT"] + ff3["Rf"]).rename("mkt_ret")
    if start:
        mkt = mkt.loc[start:]
    if end:
        mkt = mkt.loc[:end]
    return mkt.dropna()


def _batch_ols(X: np.ndarray, Y: np.ndarray, min_obs: int):
    """一次拟合 N 列因变量：对每列取自己的非空行解 (X'X)β = X'y。

    X : T×K（**须已含截距列**）   Y : T×N（可含 NaN）
    返回 (beta N×K, n_obs N, ok N)。与逐列 `LinearRegression().fit()`
    解同一组正规方程；用 pinv 而非 solve，对奇异矩阵优雅退化。
    """
    T, K = X.shape
    N = Y.shape[1]

    M     = ~np.isnan(Y)
    Mf    = M.astype(np.float64)
    Y0    = np.where(M, Y, 0.0)
    n_obs = M.sum(axis=0)

    XtX = np.empty((N, K, K))
    for i in range(K):
        for j in range(i, K):
            v = Mf.T @ (X[:, i] * X[:, j])
            XtX[:, i, j] = v
            XtX[:, j, i] = v
    Xty = (X.T @ Y0).T

    beta = np.full((N, K), np.nan)
    ok = n_obs >= min_obs
    if ok.any():
        beta[ok] = np.einsum('nij,nj->ni', np.linalg.pinv(XtX[ok]), Xty[ok])
    return beta, n_obs, ok


@functools.lru_cache(maxsize=4)
def _ps_gamma_raw(start: Optional[str] = None,
                  end: Optional[str] = None) -> pd.DataFrame:
    """PS Gamma 的原始月度面板（未经 preprocess，供 ps_liq_beta 复用）。

    逐月对每只股票做日内回归（Pastor-Stambaugh 2003 式 (1)）：

        r^e_{i,d+1} = θ + φ·r_{i,d} + γ·sign(r^e_{i,d})·v_{i,d} + ε

    其中 r^e = r_i - r_m（个股减市场），v 为成交额（百万元）。
    γ < 0 表示「成交量推动价格反转」即流动性差；γ 越负越不流动。
    窗口：每月最后交易日往前 20 个交易日，最少 PS_GAMMA_MIN_OBS(=15) 个有效观测
    （2026-12-12 窗口规范；原为当月、≥ 10；PS 2003 原文为当月 ≥ 15，未核）。
    """
    data = load_data([_CLOSE, "amt"], start=start, end=end)
    close, amt = data.get(_CLOSE), data.get("amt")
    if close is None or amt is None:
        log.warning("[ps_gamma] 缺少 close_adj 或 amt 数据")
        return pd.DataFrame()

    mkt = _load_market_return_daily(start=start, end=end)
    if mkt is None:
        return pd.DataFrame()

    # 乙类（M1）：停牌日与复牌首日收益为 NaN，成交额同步掩码（只留有成交日）
    ret_all = _traded_returns(close, start, end, keep_resume=False)
    st = _trade_status(start, end).reindex(index=amt.index, columns=amt.columns)
    amt = amt.where(st == 1)

    idx = close.index.intersection(amt.index).intersection(mkt.index)
    ret, amt, mkt = ret_all.loc[idx], amt.loc[idx], mkt.loc[idx]

    excess  = ret.sub(mkt, axis=0)              # r^e = r_i - r_m
    amt_mn  = amt / 1e6                          # 元 → 百万元

    # 右侧全部取滞后一日：sign(r^e_{i,d})·v_{i,d} 与 r_{i,d} 对齐到 d+1
    x_ret  = ret.shift(1)
    x_sgnv = np.sign(excess.shift(1)) * amt_mn.shift(1)
    x_sgnv = x_sgnv.replace([np.inf, -np.inf], np.nan)

    cols = close.columns
    periods = excess.index.to_period("M")
    last_pos = pd.Series(np.arange(len(excess)), index=excess.index).groupby(periods).max()
    rows, dates = [], []

    for ym, p in last_pos.items():
        if p + 1 < WIN_1M:
            continue
        m = slice(p + 1 - WIN_1M, p + 1)            # 过去 20 个交易日
        Y = excess.values[m]                        # T×N 因变量
        A = x_ret.values[m]                         # T×N 回归元1（逐股不同）
        B = x_sgnv.values[m]                        # T×N 回归元2（逐股不同）

        # 三者任一缺失该观测即无效
        M = ~(np.isnan(Y) | np.isnan(A) | np.isnan(B))
        n_obs = M.sum(axis=0)
        A0, B0, Y0 = (np.where(M, v, 0.0) for v in (A, B, Y))
        Mf = M.astype(np.float64)

        # 逐股的 3×3 正规方程，一次性堆叠求解（回归元逐股不同，
        # 故不能走 _batch_ols 的「共享 X」路径，需手工组装各阶矩）
        XtX = np.empty((len(cols), 3, 3))
        XtX[:, 0, 0] = n_obs
        XtX[:, 0, 1] = XtX[:, 1, 0] = A0.sum(axis=0)
        XtX[:, 0, 2] = XtX[:, 2, 0] = B0.sum(axis=0)
        XtX[:, 1, 1] = (A0 * A0).sum(axis=0)
        XtX[:, 1, 2] = XtX[:, 2, 1] = (A0 * B0).sum(axis=0)
        XtX[:, 2, 2] = (B0 * B0).sum(axis=0)
        Xty = np.column_stack([(Mf * Y0).sum(axis=0),
                               (A0 * Y0).sum(axis=0),
                               (B0 * Y0).sum(axis=0)])

        gamma = np.full(len(cols), np.nan)
        ok = n_obs >= PS_GAMMA_MIN_OBS
        if ok.any():
            sol = np.einsum('nij,nj->ni', np.linalg.pinv(XtX[ok]), Xty[ok])
            gamma[ok] = sol[:, 2]                   # γ = 第 3 个系数

        rows.append(pd.Series(gamma, index=cols))
        # 用**日历月末**标签，与 loader.to_monthly 的 resample("ME") 一致；
        # 若用当月最后交易日，遇到月末落在周末的月份就对不齐（实测 235 个月
        # 只有 156 个能与 to_monthly 的索引相交）。
        dates.append(ym.to_timestamp("M"))

    if not dates:
        return pd.DataFrame()
    return pd.DataFrame(rows, index=pd.DatetimeIndex(dates)).sort_index()


def _calc_ps_gamma(start: Optional[str] = None,
                   end: Optional[str] = None) -> pd.DataFrame:
    """
    Pastor-Stambaugh (2003) Gamma 流动性指标（月度）。

    γ 是「成交量对次日收益反转的推动力度」：越负 → 单位成交额引起的价格
    反转越大 → 流动性越差。因此 **γ 低 = 不流动 = 预期收益高**，
    与 amihud 方向相反（amihud 高 = 不流动）。

    需要数据：close_adj（日度）、amt（日度，元）、ff3_daily（推市场收益）
    来源：[af] factorcal.py FactorGamma
    """
    gamma = _ps_gamma_raw(start=start, end=end)
    if gamma.empty:
        return pd.DataFrame()
    return _pp(gamma)


def _calc_ps_liq_beta(start: Optional[str] = None,
                      end: Optional[str] = None) -> pd.DataFrame:
    """
    Pastor-Stambaugh (2003) 流动性 Beta（36 月滚动）。按参照实现
    `Dissertation/Chapter-1-AF-Pricing/Coding/factorcal.py` FactorLiquidityBeta 补齐（核对 M6 / M7，2026-12-11）：

    Step1 有效集 I_t = γ 在 t 与 t−1 都有值的股票，N_t = |I_t|
    Step2 Δγ_t = (V_t / V_1) · (1/N_t) Σ_{I_t} (γ_{i,t} − γ_{i,t−1})，V_t = I_t 内 t 月末流通市值之和
    Step3 γ̂_t = (V_{t−1} / V_1') · (1/N_t) Σ_{I_t} γ_{i,t}，V_{t−1} = I_t 内 t−1 月末流通市值之和
    Step4 AR：Δγ_t = a + b·Δγ_{t−1} + c·(V_{t−2}/V_1')·γ̂_{t−1} + u_t（第三项照参照实现，γ̂ 已含一次
          V 比值，故为二次缩放；PS 原文是否如此**未核**）。系数用**扩展窗口**（只用 ≤ t，≥ 24 个月），
          L_t = 100 · u_t。原实现为全样本 AR(1)（前视，S0-16）、市值加权 γ、无 V 缩放
    Step5 逐股 36 月滚动回归 r_i = α + b·r_m + c·L_t + ε，取 c（≥ 24 个月；参照实现用 [t−36, t)
          不含当月、≥ 30 个月，此处窗口含 t 月——t 月末已知，不前视）

    c > 0 表示该股在市场流动性恶化时跌得更多（流动性风险暴露高），按 PS 原文应要求更高的预期收益。
    需要数据：ps_gamma、neg_market_value、月度收益率、ff3_daily
    """
    gamma = _ps_gamma_raw(start=start, end=end)
    if gamma.empty:
        return pd.DataFrame()

    mv_d = load_data(["neg_market_value"], start=start, end=end).get("neg_market_value")
    if mv_d is None:
        log.warning("[ps_liq_beta] 缺少 neg_market_value 数据")
        return pd.DataFrame()
    mv = to_monthly(mv_d, method="last").reindex(index=gamma.index, columns=gamma.columns)

    # ── Step1-3：PS 聚合流动性（参照实现）────────────────────────────
    valid = gamma.notna() & gamma.shift(1).notna()
    N = valid.sum(axis=1).replace(0, np.nan)
    V_d = mv.where(valid).sum(axis=1)
    V_d1 = V_d[V_d > 0].iloc[0]
    dgamma = (V_d / V_d1) * (gamma.diff().where(valid).sum(axis=1) / N)
    V_l = mv.shift(1).where(valid).sum(axis=1)
    V_l1 = V_l[V_l > 0].iloc[0]
    ratio_l = V_l / V_l1
    gamma_hat = ratio_l * (gamma.where(valid).sum(axis=1) / N)

    # ── Step4：扩展窗口 AR → 流动性冲击 ────────────────────────────
    X = pd.DataFrame({"dg_lag": dgamma.shift(1), "x2": ratio_l.shift(1) * gamma_hat.shift(1)})
    u = _expanding_ar_resid(dgamma.where(V_d > 0), X)
    liq_shock = (100.0 * u).rename("L").dropna()
    if liq_shock.empty:
        log.warning("[ps_liq_beta] 流动性序列过短，无法估计扩展窗口 AR")
        return pd.DataFrame()

    # ── Step5：36 月滚动回归 r_i = α + b·r_m + c·L ─────────────────
    # 月收益不套组建池（#21）；当月零成交的月收益为 NaN（M1）
    close_all = load_data([_CLOSE], start=start, end=end)[_CLOSE]
    ret_m = _monthly_returns_traded(close_all, start, end)

    mkt_d = _load_market_return_daily(start=start, end=end)
    mkt_m = (1 + mkt_d).groupby(mkt_d.index.to_period("M")).prod() - 1
    mkt_m.index = mkt_m.index.to_timestamp("M")

    idx = ret_m.index.intersection(liq_shock.index).intersection(mkt_m.index)
    ret_m, L, rm = ret_m.loc[idx], liq_shock.loc[idx], mkt_m.loc[idx]

    cols, rows, dates = ret_m.columns, [], []
    for i in range(PS_BETA_WINDOW_MONTHS - 1, len(idx)):
        sl = slice(i - PS_BETA_WINDOW_MONTHS + 1, i + 1)
        X = np.column_stack([np.ones(PS_BETA_WINDOW_MONTHS),
                             rm.values[sl], L.values[sl]])
        Y = ret_m.values[sl]
        beta, _, ok = _batch_ols(X, Y, min_obs=24)
        rows.append(pd.Series(np.where(ok, beta[:, 2], np.nan), index=cols))
        dates.append(idx[i])

    if not dates:
        return pd.DataFrame()
    return _pp(pd.DataFrame(rows, index=pd.DatetimeIndex(dates)))


def _ap_market_return(close: pd.DataFrame, mv: pd.DataFrame) -> pd.Series:
    """AP 的市场收益 R_M（参照实现 factorcal.py `_calc_market_return` + `_calc_monthly_market_return`）：
    日收益按**前一交易日**流通市值加权（核对 S3-Q13，hub 12-11 裁定：参照实现用当日市值，
    这里用前一日，避免权重含当日收益），再在月内复利。

    日收益用**原始收盘价相邻比**（停牌日为 0、复牌日为累计跳空）：R_M 是「持有全市场」的指数收益，
    停牌股按最后价计入正是指数的做法；这与个股观测层面的 M1 规则（停牌日不作观测）不同。
    """
    r = close / close.shift(1) - 1
    w = mv.shift(1).reindex_like(r).where(r.notna() & (mv.shift(1).reindex_like(r) > 0))
    r_d = (r * w).sum(axis=1, min_count=1) / w.sum(axis=1)
    R_M = (1 + r_d).groupby(r_d.index.to_period("M")).prod(min_count=1) - 1
    R_M.index = R_M.index.to_timestamp("M")
    return R_M


@functools.lru_cache(maxsize=4)
def _ap_betas_raw(start: Optional[str] = None,
                  end: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    """Acharya-Pedersen (2005) 五个流动性 Beta 的原始月度面板（**按参照实现**，不是 AP 原文复现）。

    参照实现：`Dissertation/Chapter-1-AF-Pricing/Coding/factorcal.py` FactorLiquidityBetaAP
    （核对 M7，2026-12-11 hub 裁定「核实得了就按参照补齐」）：

        c_i,t = min(C1 + C2 · ILLIQ_i,t · P^M_{t−1}, C3)，P^M_{t−1} = 市场总市值_{t−1} / 基期（首月）
        R_M,t = 日收益按前一交易日流通市值加权、月内复利（参照实现为当日市值权重，见 _ap_market_return）
        c_M,t = Σ w_i,t c_i,t（t 月末流通市值加权）
        U_M,t = c_M,t 的 AR(2) 残差（**扩展窗口**，只用 ≤ t，≥ 24 个月；参照实现为全样本）
        β1 = Cov(R_i, R_M) / Var(R_M − U_M)    β2 = Cov(c_i, U_M) / Var(R_M − U_M)
        β3 = Cov(R_i, U_M) / Var(R_M − U_M)    β4 = Cov(c_i, R_M) / Var(R_M − U_M)
        β5 = β2 − β3 − β4
        个股级 36 月滚动（含 t 月），每个协方差 ≥ 24 个有效月

    与 AP 原文的差异（不得称为原文复现）：①个股级滚动，原文为组合级；②C3 = 60，原文 30（参照实现
    因 A 股 P^M 增长更快上调）；③个股 c_i 用水平值、只有市场 c_M 取新息（参照实现的做法）；④市值用
    财汇流通市值 neg_market_value，参照实现的 marketvalue.csv 口径未能核实。
    原实现（2026-08 ~ 12-11）用 c 与 R 的水平值、P^M 用当月且上限 30 倍、R_M 为月收益按月末市值截面加权，属更简化的版本。
    """
    data = load_data([_CLOSE, "amt", "neg_market_value"], start=start, end=end)
    close = data.get(_CLOSE)
    amt   = data.get("amt")
    mv    = data.get("neg_market_value")
    if close is None or amt is None or mv is None:
        log.warning("[ap_betas] 缺少 close_adj / amt / neg_market_value 数据")
        return {}

    # ── 日度 Amihud 非流动性 → 月度均值 ───────────────────────────
    #
    # ⚠️ 这里**不能**用全局 ILLIQ_SCALE(=1e5)。AP 的 c1/c2/c3(0.25/0.30/60)
    # 是一组有量纲的标定值，只在 ILLIQ 落在 O(0.01~1) 时才有意义。
    # 参照实现 factorcal.py 的 `amount` 单位是**千元**，而 Database 的
    # `amt.csv` 单位是**元**，差 1000 倍。故此处用 1e5 × 1000 = 1e8，与参照实现的标定对齐。
    AP_ILLIQ_SCALE = ILLIQ_SCALE * 1000.0

    # 乙类（M1）：停牌日与复牌首日收益为 NaN
    ret = _traded_returns(close, start, end, keep_resume=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        illiq_d = (ret.abs() / amt.where(amt > 0)) * AP_ILLIQ_SCALE
    illiq_m = to_monthly(illiq_d, method="mean")

    ret_m = _monthly_returns_traded(close, start, end)      # 当月零成交 → NaN
    mv_m  = to_monthly(mv, method="last").reindex(index=ret_m.index, columns=ret_m.columns)
    illiq_m = illiq_m.reindex(index=ret_m.index, columns=ret_m.columns)

    # ── P^M_{t−1}：上月市场总市值 / 基期（首月），首月取 1（参照实现）──────
    mv_tot = mv_m.sum(axis=1, min_count=1)
    p_lag = (mv_tot / mv_tot.dropna().iloc[0]).shift(1)
    p_lag.iloc[0] = 1.0

    # ── 折算为交易成本 c（上限 AP_C3）────────────────────────────
    cost = (AP_C1 + AP_C2 * illiq_m.mul(p_lag, axis=0)).clip(upper=AP_C3)

    # ── 市场侧：R_M = 日收益按前一日市值加权、月内复利（参照实现，见 _ap_market_return）；
    #    c_M = 当月 c_i 按当月末市值加权（参照实现，同一月末的流动性水平，不改 t−1）；
    #    U_M = c_M 的扩展窗口 AR(2) 新息 ──
    R_M = _ap_market_return(close, mv).reindex(ret_m.index)
    wc = mv_m.where(cost.notna())
    wc = wc.div(wc.sum(axis=1), axis=0)
    c_M = (cost * wc).sum(axis=1, min_count=1)
    U_M = _expanding_ar_resid(c_M, pd.DataFrame({"l1": c_M.shift(1), "l2": c_M.shift(2)}))

    idx = ret_m.index
    cols = ret_m.columns
    out = {k: [] for k in ("ap_beta1", "ap_beta2", "ap_beta3", "ap_beta4", "ap_beta5")}
    dates = []

    def _cov(Xn, y):
        """逐列 Cov(X[:,k], y)，按「X 该列与 y 都非空」的行计算（ddof=1），≥ 24 行。"""
        M = ~np.isnan(Xn) & ~np.isnan(y)[:, None]
        n = M.sum(axis=0)
        X0 = np.where(M, Xn, 0.0)
        Y0 = np.where(M, y[:, None], 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            xb = X0.sum(axis=0) / n
            yb = Y0.sum(axis=0) / n
            cov = (np.where(M, X0 - xb, 0.0) * np.where(M, Y0 - yb, 0.0)).sum(axis=0) / (n - 1)
        return np.where(n >= 24, cov, np.nan)

    W = AP_BETA_WINDOW_MONTHS
    for i in range(W - 1, len(idx)):
        sl = slice(i - W + 1, i + 1)
        Rm, Um = R_M.values[sl], U_M.values[sl]
        d = Rm - Um
        d = d[~np.isnan(d)]
        if len(d) < 24:
            continue
        denom = np.var(d, ddof=1)
        if not np.isfinite(denom) or denom <= 0:
            continue
        Ri, Ci = ret_m.values[sl], cost.values[sl]

        b1 = _cov(Ri, Rm) / denom
        b2 = _cov(Ci, Um) / denom
        b3 = _cov(Ri, Um) / denom
        b4 = _cov(Ci, Rm) / denom
        b5 = b2 - b3 - b4

        for k, v in zip(out, (b1, b2, b3, b4, b5)):
            out[k].append(pd.Series(v, index=cols))
        dates.append(idx[i])

    if not dates:
        return {}
    return {k: pd.DataFrame(v, index=pd.DatetimeIndex(dates)) for k, v in out.items()}


def _make_ap_beta_getter(key: str):
    """为 ap_beta1~5 各生成一个符合框架签名的因子函数。"""
    def _f(start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
        res = _ap_betas_raw(start=start, end=end)
        if not res or key not in res:
            return pd.DataFrame()
        return _pp(res[key])
    _f.__name__ = f"_calc_{key}"
    _f.__doc__ = f"Acharya-Pedersen (2005) {key}（参照实现版，非原文复现），36 月滚动。见 _ap_betas_raw。"
    return _f


_calc_ap_beta1 = _make_ap_beta_getter("ap_beta1")
_calc_ap_beta2 = _make_ap_beta_getter("ap_beta2")
_calc_ap_beta3 = _make_ap_beta_getter("ap_beta3")
_calc_ap_beta4 = _make_ap_beta_getter("ap_beta4")
_calc_ap_beta5 = _make_ap_beta_getter("ap_beta5")


def _calc_capm_beta(start: Optional[str] = None,
                    end: Optional[str] = None) -> pd.DataFrame:
    """
    CAPM 市场 Beta（240 交易日滚动 OLS，月末取值）。

    r_i = α + β·r_m + ε

    用原始收益而非超额收益：rf 在截面上是常数，会被截距吸收，β 完全相同
    （原 factorcal.py FactorBeta 的注释也是这么说的）。
    窗口 CAPM_BETA_WINDOW(=240)，最少 MIN_STOCK_OBS(=120) 个有效日（核对 M11，原为 10）。
    日收益按乙类口径（M1）：停牌日与复牌首日为 NaN。

    闭式解 β = Cov(r_i, r_m) / Var(r_m)，与逐股 OLS 等价。

    需要数据：close_adj（日度）、ff3_daily（推市场收益）
    来源：[af] factorcal.py FactorBeta
    """
    close = load_data([_CLOSE], start=start, end=end).get(_CLOSE)
    if close is None:
        log.warning("[capm_beta] 缺少 close_adj 数据")
        return pd.DataFrame()

    mkt = _load_market_return_daily(start=start, end=end)
    if mkt is None:
        return pd.DataFrame()

    ret_all = _traded_returns(close, start, end, keep_resume=False)   # 乙类（M1）
    idx = close.index.intersection(mkt.index)
    ret, mkt = ret_all.loc[idx], mkt.loc[idx]

    cols = ret.columns
    monthly_dates = pd.date_range(start=idx[0], end=idx[-1], freq="ME")
    rows, dates = [], []

    for month_end in monthly_dates:
        pos = idx <= month_end
        if pos.sum() < CAPM_BETA_WINDOW:
            continue
        sl = np.where(pos)[0][-CAPM_BETA_WINDOW:]

        Y = ret.values[sl]                       # T×N
        x = mkt.values[sl]                       # T
        good = ~np.isnan(x)
        Y, x = Y[good], x[good]

        M = ~np.isnan(Y)
        n = M.sum(axis=0)
        Y0 = np.where(M, Y, 0.0)
        # 每只股票用自己的非空行算均值，与逐股 dropna 后回归一致
        with np.errstate(invalid="ignore", divide="ignore"):
            xb = (M * x[:, None]).sum(axis=0) / np.where(n > 0, n, np.nan)
            yb = Y0.sum(axis=0) / np.where(n > 0, n, np.nan)
            xc = np.where(M, x[:, None] - xb, 0.0)
            cov = (xc * np.where(M, Y0 - yb, 0.0)).sum(axis=0)
            var = (xc ** 2).sum(axis=0)
            beta = np.where((n >= MIN_STOCK_OBS) & (var > 0),
                            cov / np.where(var > 0, var, np.nan), np.nan)

        rows.append(pd.Series(beta, index=cols))
        dates.append(month_end)

    if not dates:
        return pd.DataFrame()
    return _pp(pd.DataFrame(rows, index=pd.DatetimeIndex(dates)))


def _rolling_ff3_ols(ret_excess: pd.DataFrame,
                     factors: pd.DataFrame,
                     window_days: int = FF3_BETA_WINDOW,
                     min_stock_obs: int = MIN_STOCK_OBS) -> dict:
    """滚动 FF3 回归，**一次算完所有股票**（向量化）。

    对每个月的最后交易日，取往前 window_days 个交易日（默认 240）的日度超额收益逐股票拟合，
    个股有效日 ≥ min_stock_obs（默认 120）；窗口不足 window_days 个交易日的月份跳过。
    2026-12-12 窗口规范：原为 12 个日历月（`(month_end − 12 个月, month_end]`）、市场日 ≥ 200。

        r_i^e = α + β_mkt·MKT + β_smb·SMB + β_hml·HML + ε

    一次返回 IVOL 与三个 Beta，供 `_calc_ivol` 和 `_calc_ff3_betas` 共用
    （原本两个函数各跑一遍同样的回归）。

    ── 为什么等价 ──────────────────────────────────────────────
    与逐股 `LinearRegression().fit()` 解的是同一组正规方程 (X'X)β = X'y，
    只是把「逐列求解」换成「批量求解」。缺失值按列各自处理：每只股票
    只用自己非空的那些交易日，与原实现的 `y.dropna()` 行为一致。
    用 `pinv`（SVD 最小二乘）而非 `solve`，与 sklearn 内部一致，
    对奇异/病态矩阵能优雅退化。

    ── 为什么要改 ──────────────────────────────────────────────
    原实现是 248 个月末 × ~3500 只股票的双重循环，两个因子合计约 174 万次
    sklearn 拟合，实测耗时约 30 分钟。此版约 10 秒。
    """
    idx  = ret_excess.index
    cols = ret_excess.columns
    n_stk = len(cols)

    per = idx.to_period('M')
    last_pos = pd.Series(np.arange(len(idx)), index=idx).groupby(per).max()

    out = {k: [] for k in ('ivol', 'beta_mkt', 'beta_smb', 'beta_hml')}
    dates = []

    for ym, p in last_pos.items():
        if p + 1 < window_days:
            continue
        month_end = ym.to_timestamp(how='end').normalize()
        wmask = slice(p + 1 - window_days, p + 1)

        F = factors.values[wmask]                    # T×3
        Y = ret_excess.values[wmask]                 # T×N

        # 因子本身缺失的交易日整行剔除（原实现中这类行会让 sklearn 报错并跳过该股）
        good = ~np.isnan(F).any(axis=1)
        F, Y = F[good], Y[good]
        T = len(F)
        if T < min_stock_obs:
            continue

        X  = np.column_stack([np.ones(T), F])        # T×4，第 0 列为截距
        M  = ~np.isnan(Y)                            # T×N 有效观测掩码
        Mf = M.astype(np.float64)
        Y0 = np.where(M, Y, 0.0)
        n_obs = M.sum(axis=0)                        # 每只股票的有效样本数

        # X'X 按各股票自己的缺失模式加权：X'diag(m_n)X
        # 用 16 次「矩阵×向量」而非三算子 einsum，内存占用更小
        XtX = np.empty((n_stk, 4, 4))
        for i in range(4):
            for j in range(i, 4):
                v = Mf.T @ (X[:, i] * X[:, j])
                XtX[:, i, j] = v
                XtX[:, j, i] = v
        Xty = (X.T @ Y0).T                           # N×4

        beta = np.full((n_stk, 4), np.nan)
        ok = n_obs >= min_stock_obs
        if ok.any():
            beta[ok] = np.einsum('nij,nj->ni',
                                 np.linalg.pinv(XtX[ok]), Xty[ok])

        resid = np.where(M, Y0 - X @ beta.T, 0.0)
        sse   = (resid ** 2).sum(axis=0)
        with np.errstate(invalid='ignore', divide='ignore'):
            # JKP：sqrt(_rmse_² · edf / (edf + 1))，edf = n − 4 → SSE / (n − 3)（market_chars.sas:687）；
            # 再年化 ×√252（只改尺度）。2026-12-12 起，原为 SSE / (n − 4)
            ivol = np.sqrt(sse / (n_obs - 3)) * np.sqrt(252)
        ivol = np.where(ok, ivol, np.nan)

        s = lambda a: pd.Series(np.where(ok, a, np.nan), index=cols).dropna()
        out['ivol'].append(s(ivol))
        out['beta_mkt'].append(s(beta[:, 1]))
        out['beta_smb'].append(s(beta[:, 2]))
        out['beta_hml'].append(s(beta[:, 3]))
        dates.append(month_end)

    if not dates:
        return {}
    return {k: pd.DataFrame(v, index=dates) for k, v in out.items()}


@functools.lru_cache(maxsize=8)
def _ff3_rolling_result(start: Optional[str] = None,
                        end: Optional[str] = None,
                        window_days: int = FF3_BETA_WINDOW,
                        min_stock_obs: int = MIN_STOCK_OBS) -> dict:
    """加载日度超额收益 + FF3，跑一次 `_rolling_ff3_ols`，结果按 (start, end, 窗口, 门槛) 缓存。

    ff3_betas / beta_smb / beta_hml 共用 240 日 / 120 的一次回归；ivol 用 20 日 / 15 的另一次回归
    （2026-12-12 拆开，原四个因子共用 12 个月回归）。
    """
    from pathlib import Path

    close = load_data([_CLOSE], start=start, end=end).get(_CLOSE)
    if close is None:
        log.warning("[ff3_rolling] 缺少 close_adj 数据")
        return {}
    ret_all = _traded_returns(close, start, end, keep_resume=False)   # 乙类（M1）

    ff3_path = Path("/Users/louis/MyProjects/Database/data/factors/ff3_daily.csv")
    if not ff3_path.exists():
        log.warning(f"[ff3_rolling] FF3 文件不存在：{ff3_path}")
        return {}

    ff3 = pd.read_csv(ff3_path, index_col=0, parse_dates=True)[['MKT', 'SMB', 'HML', 'Rf']]

    ret_d = ret_all
    idx = ret_d.index.intersection(ff3.index)
    ret_d, ff3 = ret_d.loc[idx], ff3.loc[idx]

    ret_excess = ret_d.sub(ff3['Rf'], axis=0)
    return _rolling_ff3_ols(ret_excess, ff3[['MKT', 'SMB', 'HML']].copy(),
                            window_days=window_days, min_stock_obs=min_stock_obs)


def _calc_ivol(start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
    """
    特质波动率 IVOL（FF3 回归残差年化标准差）。

    IVOL = √(SSE/(n−3)) × √252（JKP ivol_ff3_21d 的自由度，market_chars.sas:687）
    过去 20 个交易日的 FF3 回归、个股有效日 ≥ 15（2026-12-12 用户定：JKP ivol_ff3_21d / AHXZ 2006；
    原为 12 个月回归、与三 β 共用）。
    日收益按乙类口径（M1）：停牌日与复牌首日为 NaN。

    回归模型：r_i^e = α + β_mkt×MKT + β_hml×HML + β_smb×SMB + ε，r_i^e = r_i − Rf（ff3_daily 的 Rf 列）
    来源：[af] factorcal.py FactorIVFF
    （2026-12-11 起与 ff3_betas / beta_smb / beta_hml 共用 `_ff3_rolling_result`，结果不变）
    """
    res = _ff3_rolling_result(start, end, IVOL_WINDOW, MIN_OBS_1M)
    if not res:
        return pd.DataFrame()
    return _pp(res['ivol'])


def _calc_ff3_betas(start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
    """
    Fama-French 三因子市场 Beta β_mkt（240 交易日滚动日度回归、个股 ≥ 120 日；2026-12-12 起，原为 12 个日历月）。

    SMB / HML 载荷由 beta_smb / beta_hml 两个独立因子提供（原先塞进 result.attrs，
    缓存往返会丢失，2026-08-18 拆分）。
    来源：[af] factorcal.py FactorBetaFF3
    """
    res = _ff3_rolling_result(start=start, end=end)
    if not res:
        return pd.DataFrame()
    return _pp(res['beta_mkt'])


def _calc_beta_smb(start: Optional[str] = None,
                   end: Optional[str] = None) -> pd.DataFrame:
    """
    Fama-French SMB 载荷（240 交易日滚动日度回归，同 ff3_betas）。

    r_i^e = α + β_mkt·MKT + β_smb·SMB + β_hml·HML + ε 中的 β_smb。
    衡量个股对**规模因子**的暴露：高 → 表现更像小盘股。

    与直接的 size 因子不同——size 是市值水平（特征），β_smb 是对规模
    因子收益的协动（载荷）。GKX 两者都收，因为在 A 股未必同向。

    需要数据：close_adj（日度）、ff3_daily
    来源：[af] factorcal.py FactorBetaFF3
    """
    res = _ff3_rolling_result(start=start, end=end)
    if not res:
        return pd.DataFrame()
    return _pp(res['beta_smb'])


def _calc_beta_hml(start: Optional[str] = None,
                   end: Optional[str] = None) -> pd.DataFrame:
    """
    Fama-French HML 载荷（240 交易日滚动日度回归，同 ff3_betas）。

    衡量个股对**价值因子**的暴露：高 → 表现更像价值股。
    与 bm（账面市值比，特征）的区别同 beta_smb 与 size 的区别。

    需要数据：close_adj（日度）、ff3_daily
    来源：[af] factorcal.py FactorBetaFF3
    """
    res = _ff3_rolling_result(start=start, end=end)
    if not res:
        return pd.DataFrame()
    return _pp(res['beta_hml'])


