# =============================================================================
# factors/fundamental.py
# 基本面因子库
#
# 包含所有财报/估值衍生的基本面信号：
#
#   pb               市净率（月末截面，无中性化）
#   bm               账面市值比 log(1/PB)（月末截面，无中性化，正向因子）
#   pe_ttm           市盈率 TTM（月末截面，无中性化）
#   pe1              市盈率（月末截面，无中性化）
#                    ⚠️ 名字是历史遗留：2026-08-17 起为静态口径（不再是原 Datayes 单季年化动态 PE），
#                       2026-12 起数据为聚源 PELYR（S1-R01 方案 Z）。详见 calc_pe1 docstring
#   （pb / bm 2026-12 起为聚源 PB，分母为最近一期报告净资产，见 calc_pb）
#   dividend_yield   股息率 TTM（月末截面，无中性化；2026-10-12 起聚源滚动 12 个月按除息日，不分红补 0）
#   size             市值因子 log(总市值)（月末截面，无中性化）
#                    → 数据源：market_value（Choice MV = 总股本含 H/B × A 股价）
#   size2            流通市值因子 log(流通市值)（月末截面，无中性化）
#                    → 数据源：neg_market_value（财汇 NEGOTIABLEMV，A 股流通市值）
#   net_profit_yoy   净利润同比增速（季度，滞后3个季度，流通市值+行业双重中性化）
#
#   ── 2026-08-17 新增（当时均来自 Choice；ev_ebitda / ev2_neutral 2026-12-11 起改读聚源，#44）──
#   ps_ttm           市销率 TTM（月末截面，无中性化）覆盖 100%
#   ev_ebitda        企业倍数 EV/EBITDA（月末截面，无中性化）聚源，池内覆盖约 98%
#   est_pe_ftm       预测市盈率（未来12月，月末截面，无中性化）⚠️ 覆盖仅约 51%
#   est_peg          预测 PEG（月末截面，无中性化）⚠️ 覆盖仅约 51%
#   ev2_neutral      log(企业价值剔除货币资金)（月末截面，**流通市值中性化**）
#
#   ── 2026-10-10 股息率改源 + 聚源估值新口径 ─────────────────────────────────
#   dividend_yield       改为滚动 12 个月按除息日（10-10 财汇 LYDY → 10-12 聚源 DividendRatio），不分红补 0
#   （dividend_yield_last 2026-10-11 删除：Choice LASTESTDIVIDEND 不用于任何因子，数据保留，原因见 FACTORS.md §14）
#   ep_fwd_hist / cfp_fwd_hist / ncfp_ttm / pe_rev_cagr3y / dy_cal_lyr（聚源）
#   （dy_rpt_lyr 2026-10-11 删除：报告期口径 1–3 月截面 94%~96% 为 0，无法排序）
#
# 中性化说明：
#   net_profit_yoy 做流通市值+行业双重中性化
#   ev2_neutral    做流通市值中性化（企业价值是水平量，不中性化即为市值代理）
#   其余因子均不做中性化
#
# 数据来源标注：
#   [arch]   来自 _archive/raw_data/ 历史 CSV（Wind，2014-2021），现仅已关闭的 net_profit_yoy 依赖
#   [db]     来自 Database（data/stock/A/ 为 Choice；pe1 / pb / ev2 / ev_ebitda 及聚源估值因子读 data/vendor/jydb/，
#            映射见 settings.DATABASE_FIELD_MAP，依赖登记见 config/factor_sources.py）
#   [orig]   移植自原 因子框架.py
# =============================================================================

import pandas as pd
import numpy as np
from typing import Optional
import warnings

from src.data.loader import load_data, to_monthly
from src.data.universe import apply_universe, build_investable_mask
from src.factors.base import preprocess
from src.config.settings import (
    NP_YOY_LAG_QUARTERS,
    MIN_ROLLING_VALID_DAYS,
    INDUSTRY_PATH,
)


# -----------------------------------------------------------------------------
# 辅助：构建 log(市值) 用于中性化与 Size 因子
# -----------------------------------------------------------------------------

def _get_log_mktcap(
    start: Optional[str],
    end: Optional[str],
    mask: pd.DataFrame,
    use_field: str = "neg_market_value",
) -> Optional[pd.DataFrame]:
    """
    计算月度 log(市值)（套逐日清洗掩码后取当月最后有值日）。

    Args:
        use_field: "market_value"    （Choice MV：总股本（含 H/B）× A 股价，用于 Size 因子）
                   "neg_market_value"（财汇 NEGOTIABLEMV：A 股流通市值，默认，用于 Size2 及市值中性化）

    数据覆盖：两字段均从 2005-01-04（DB_START）起可用（Datayes 已于 2026-08 退场）。
    """
    data = load_data([use_field], start=start, end=end)
    mv = data.get(use_field)

    if mv is None or mv.empty:
        warnings.warn(f"[fundamental] 无法获取市值数据：{use_field} 为空。")
        return None

    mv_m = to_monthly(apply_universe(mv, mask), method="last").replace(0, np.nan)
    if not mv_m.notna().any().any():
        warnings.warn(f"[fundamental] {use_field} 月度数据全为空。")
        return None

    return np.log(mv_m)


# -----------------------------------------------------------------------------
# 1. 市净率因子（PB）
#    来源：[db] 聚源 PB（vendor/jydb/pb_jydb.csv，2026-12 起，S1-R01 方案 Z）
# -----------------------------------------------------------------------------

def calc_pb(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    市净率因子（PB）：月末截面值，越小代表越"价值"。PB ≤ 0 置 NaN。无中性化。

    数据：pb → 聚源 `PB`（`vendor/jydb/pb_jydb.csv`）。
      - 分母 = **最近一期报告**归母净资产（MRQ，每次定期报告公告日切换），不是年报；
        市值 = 总股本（含 H/B）× **A 股价**（A+H / B 公司的 H / B 股按 A 股价计，同 size；与 EV 按各自股价不同，S3-Q28）。
      - 2026-12 起由 Choice PB 换为聚源（S1-R01 方案 Z，用户 12-11 定）：Choice 在报告期末即切到
        未公告年报（前视）且历史值多为重述版；聚源按公告日切换、用原始值。
      - 同时起 PB ≤ 0 置 NaN（原为保留负值、排在最便宜一端；用户 12-11 定）。
    """
    data = load_data(["pb"], start=start, end=end)
    pb = data.get("pb")

    if pb is None:
        warnings.warn("[fundamental] calc_pb: 缺少 pb 数据")
        return pd.DataFrame()

    mask = build_investable_mask(start=start, end=end, freq="D")
    pb_m = to_monthly(apply_universe(pb, mask), method="last")

    # PB <= 0（归母净资产为负）无意义，置 NaN（与 calc_bm 一致；2026-12 起）
    pb_m[pb_m <= 0] = np.nan

    return preprocess(pb_m)


# -----------------------------------------------------------------------------
# 2. 账面市值比因子（B/M）
#    来源：[db] 聚源 PB（取倒数后取对数；2026-12 起，S1-R01 方案 Z）
# -----------------------------------------------------------------------------

def calc_bm(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    账面市值比因子（B/M = 1/PB）：log(1/PB) = -log(PB)。
    越大代表估值越低（价值股），正向因子（高 B/M → 高预期收益）。
    参考 Fama-French HML 构建逻辑，无中性化。

    数据：pb → 聚源 `PB`（`vendor/jydb/pb_jydb.csv`），账面值 = **最近一期报告**归母净资产（MRQ），
    不是 FF 的年报账面值；市值 = 总股本（含 H/B）× A 股价。2026-12 起由 Choice 换源（S1-R01 方案 Z）。
    """
    data = load_data(["pb"], start=start, end=end)
    pb = data.get("pb")

    if pb is None:
        warnings.warn("[fundamental] calc_bm: 缺少 pb 数据")
        return pd.DataFrame()

    mask = build_investable_mask(start=start, end=end, freq="D")
    pb_m = to_monthly(apply_universe(pb, mask), method="last")

    # PB <= 0 无意义，置 NaN
    pb_m[pb_m <= 0] = np.nan

    # B/M = log(1/PB) = -log(PB)
    bm_m = -np.log(pb_m)

    return preprocess(bm_m)


# -----------------------------------------------------------------------------
# 3. 市盈率因子（PE TTM）
#    来源：[db] pe_ttm.csv（Choice PETTM）
# -----------------------------------------------------------------------------

def calc_pe_ttm(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    市盈率 TTM 因子：月末截面值，越小代表越"价值"。
    负值（亏损公司）置为 NaN。无中性化。

    数据：pe_ttm [db: pe_ttm.csv]（Choice PETTM，2005+；阶段 1 核对：分母跳变 89% 落在财报公告后 0–4 天，时点通过）
    """
    data = load_data(["pe_ttm"], start=start, end=end)
    pe = data.get("pe_ttm")

    if pe is None:
        warnings.warn("[fundamental] calc_pe_ttm: 缺少 pe_ttm 数据")
        return pd.DataFrame()

    mask = build_investable_mask(start=start, end=end, freq="D")
    pe_m = to_monthly(apply_universe(pe, mask), method="last")
    pe_m[pe_m <= 0] = np.nan

    return preprocess(pe_m)


# -----------------------------------------------------------------------------
# 4. 市盈率因子（PE1，键名历史遗留，现为静态 PE）
#    来源：[db] 聚源 PELYR（vendor/jydb/pe_lyr_jydb.csv，2026-12 起，S1-R01 方案 Z）
# -----------------------------------------------------------------------------

def calc_pe1(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    市盈率因子：月末截面值，越小代表估值越低。负值（亏损公司）置为 NaN。无中性化。

    ⚠️ 因子名是历史遗留，口径变更两次：
      2026-08-17 前（Datayes pe1）= 市值 / (最新单季净利 × 4)，单季年化动态 PE
      2026-08-17 起（Choice PE）  = 市值 / 最近年报净利，静态 PE
      2026-12 起（聚源 PELYR）     = 同为静态 PE（最近年报），但按年报**公告日**切换、用原始值
                                    （Choice 在 12-31 就切到未公告年报且多为重述值；S1-R01 方案 Z）。
                                    市值 = 总股本（含 H/B）× A 股价。

    换源原因：Datayes 停更于 2026-07-17，而 Choice 的 26 个字段里没有净利润，
    无法重建单季年化口径（与 PE 秩相关仅 0.20~0.43）。因此这不是无损换源，
    该因子的历史值已整体改变，不能与 2026-08-17 之前的回测数字直接比较。

    数据：pe1 → 聚源 PELYR（`vendor/jydb/pe_lyr_jydb.csv`，2005+）；Choice 原值留作对照键 `pe1_choice`
    """
    data = load_data(["pe1"], start=start, end=end)
    pe1 = data.get("pe1")

    if pe1 is None:
        warnings.warn("[fundamental] calc_pe1: 缺少 pe1 数据")
        return pd.DataFrame()

    mask  = build_investable_mask(start=start, end=end, freq="D")
    pe1_m = to_monthly(apply_universe(pe1, mask), method="last")
    pe1_m[pe1_m <= 0] = np.nan

    return preprocess(pe1_m)


# -----------------------------------------------------------------------------
# 5. 股息率因子（Dividend Yield）
#    来源：[db] 聚源 DividendRatio（vendor/jydb/dividend_ratio_ttm_jydb.csv；Choice dividend_ratio.csv 不用于因子）
# -----------------------------------------------------------------------------

def calc_dividend_yield(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    股息率 TTM 因子：过去 12 个月按除息日累计派现 ÷ 市值（%），月末截面，越高越好。无中性化。

    数据：dividend_ttm（聚源 dz_dindicesforvaluation.DividendRatio；2026-10-12 起，Louis 决定）。
    滚动 12 个月按除息日、A 股市值口径（同表 TotalMV = market_value 标准）。对应 JKP div12m_me。
    沿革：2026-10-10 ~ 10-11 用财汇 LYDY（同口径，2010 起秩相关 0.997），因财汇 2007–2009 大量漏记改用聚源；
    再之前用 Choice LASTESTDIVIDEND（最近一次分红收益率，定义不符，数据保留不用于因子）。

    **不分红 = 0**：聚源对不分红记 NULL。同表 PCFSTTM（pcf_ncf_ttm，交易日覆盖 100%）当日非空
    = 当日有估值记录，此时 NULL 补 0；两者都空则保持 NaN（同源判据，不跨源）。

    2026-10-10 之前读 Choice LASTESTDIVIDEND，实为「最近一次分红收益率」且停止分红后沿用，
    与本因子定义不符；该数据保留但不用于任何因子（2026-10-11 Louis 决定，原因见 FACTORS.md §14）。
    """
    data = load_data(["dividend_ttm", "pcf_ncf_ttm"], start=start, end=end)
    div, ref = data.get("dividend_ttm"), data.get("pcf_ncf_ttm")

    if div is None or ref is None:
        warnings.warn("[fundamental] calc_dividend_yield: 缺少 dividend_ttm / pcf_ncf_ttm 数据")
        return pd.DataFrame()

    div = div.reindex_like(ref).where(lambda d: d.notna() | ref.isna(), 0.0)
    mask  = build_investable_mask(start=start, end=end, freq="D")
    div_m = to_monthly(apply_universe(div, mask), method="last")

    return preprocess(div_m)


# -----------------------------------------------------------------------------
# 6. 市值因子（SIZE）— 总市值
#    数据：market_value（Choice MV，2005+）
# -----------------------------------------------------------------------------

def calc_size(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Size 因子：log(总市值)，月末取值。
    不做中性化（市值因子本身是中性化的控制变量，不宜自我中性化）。

    数据：market_value（Choice MV，2005+）= 总股本（含 H / B 股与限售股）× **A 股价**——A+H / B 公司的 H / B 股
    按 A 股价计（与 pb / bm 的市值同口径，与 ev2_neutral 的 EV 按各自股价不同；核对 S3-Q28，#20 结论：
    与 A 股市值版秩相关 0.996、IC / 夏普无差别，维持）
    """
    mask = build_investable_mask(start=start, end=end, freq="D")
    log_mktcap = _get_log_mktcap(start, end, mask, use_field="market_value")

    if log_mktcap is None:
        warnings.warn("[fundamental] calc_size: 无法计算 log(总市值)")
        return pd.DataFrame()

    return preprocess(log_mktcap, neutralize=None)


# -----------------------------------------------------------------------------
# 7. 流通市值因子（SIZE2）— 流通市值
#    数据：neg_market_value（财汇 NEGOTIABLEMV，2005+）
# -----------------------------------------------------------------------------

def calc_size2(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Size2 因子：log(流通市值)，月末取值。
    与 Size（总市值）的差异体现在限售股比例较高的个股上。
    不做中性化。

    数据：neg_market_value（财汇 NEGOTIABLEMV，A 股流通市值，2005+）
    """
    mask = build_investable_mask(start=start, end=end, freq="D")
    log_mktcap = _get_log_mktcap(start, end, mask, use_field="neg_market_value")

    if log_mktcap is None:
        warnings.warn("[fundamental] calc_size2: 无法计算 log(流通市值)")
        return pd.DataFrame()

    return preprocess(log_mktcap, neutralize=None)


# -----------------------------------------------------------------------------
# 8. 净利润同比增速（NetProfit YoY Growth）
#    来源：[arch] 归属母公司净利润.csv + [orig] 因子框架.py
# -----------------------------------------------------------------------------

def calc_net_profit_yoy(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    净利润同比增速：当季净利润 / 上年同季净利润 - 1。

    处理细节（延续 因子框架.py 做法）：
    - 数据为季度频率，滞后 NP_YOY_LAG_QUARTERS 个季度（财报披露延迟，默认3季度）
    - 即：在 t 月使用 t-3 季度的财务数据，确保无前瞻偏差
    - 去极值后做流通市值+行业双重中性化

    注：目前该数据仅存在于存档 CSV（归属母公司净利润.csv），
        Database 尚未覆盖净利润季度数据，后续补充后可扩展。

    数据：net_profit [arch: 归属母公司净利润.csv]（季度）
    """
    data = load_data(["net_profit"], start=start, end=end)
    net_profit = data.get("net_profit")

    if net_profit is None:
        warnings.warn("[fundamental] calc_net_profit_yoy: 缺少 net_profit 数据")
        return pd.DataFrame()

    mask = build_investable_mask(start=start, end=end, freq="D")

    # 净利润为季度数据，对齐后计算同比增速
    np_monthly = net_profit  # 保持原始季度频率

    # 应用股票池掩码（月末掩码对齐）
    mask_m = mask.resample("ME").last().fillna(False)

    # 同比增速：当期 / 上年同期 - 1（即 shift(4) 对季度数据）
    yoy = np_monthly / np_monthly.shift(4) - 1

    # 滞后 NP_YOY_LAG_QUARTERS 个季度（财报披露延迟）
    yoy = yoy.shift(NP_YOY_LAG_QUARTERS)

    # 去除极端值（同比增速可能因基期接近零而出现极大值）
    yoy = yoy.replace([np.inf, -np.inf], np.nan)

    # 月度对齐（季度末填充到月度）
    yoy = yoy.resample("ME").last().ffill(limit=2)

    # 应用股票池掩码
    common_idx  = yoy.index.intersection(mask_m.index)
    common_cols = yoy.columns.intersection(mask_m.columns)
    yoy = yoy.reindex(index=common_idx, columns=common_cols)
    mask_aligned = mask_m.reindex(index=common_idx, columns=common_cols)
    yoy[~mask_aligned] = np.nan

    # 流通市值+行业双重中性化
    log_mktcap = _get_log_mktcap(start, end, mask, use_field="neg_market_value")

    return preprocess(
        yoy,
        neutralize="size+industry",
        log_mktcap=log_mktcap,
        industry_path=INDUSTRY_PATH,
    )


# -----------------------------------------------------------------------------
# 9. 市销率因子（PS TTM）
#    来源：[db] ps_ttm.csv（Choice PSTTM）
# -----------------------------------------------------------------------------

def calc_ps_ttm(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    市销率 TTM 因子：月末截面值，越小代表估值越低。

    相比 PE，PS 的分母是营收而非利润，亏损公司同样有值——2026-08-14 截面
    非空 100%、负值 0.0%，是这批估值字段里最干净的一个。

    负值置为 NaN（理论上不存在，防御性处理）。无中性化。

    数据：ps_ttm [db: ps_ttm.csv]（Choice PSTTM，2005+）
    """
    data = load_data(["ps_ttm"], start=start, end=end)
    ps = data.get("ps_ttm")

    if ps is None:
        warnings.warn("[fundamental] calc_ps_ttm: 缺少 ps_ttm 数据")
        return pd.DataFrame()

    mask = build_investable_mask(start=start, end=end, freq="D")
    ps_m = to_monthly(apply_universe(ps, mask), method="last")
    ps_m[ps_m <= 0] = np.nan

    return preprocess(ps_m)


# -----------------------------------------------------------------------------
# 10. 企业倍数因子（EV / EBITDA）
#     来源：[db] 聚源 EVToEBITDA（vendor/jydb/ev_to_ebitda_jydb.csv，2026-12-11 起，#44）
# -----------------------------------------------------------------------------

def calc_ev_ebitda(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    企业倍数因子 EV/EBITDA：月末截面值，越小代表估值越低。

    相比 PE，EV/EBITDA 剔除了资本结构与折旧摊销的影响，跨行业可比性更好。
    2026-08-14 截面非空 98.1%，其中 16.9% 为负（EBITDA 为负的亏损公司），
    与 PE 一样置为 NaN。无中性化。

    数据：ev_ebitda → 聚源 `EVToEBITDA`（`vendor/jydb/ev_to_ebitda_jydb.csv`，2005+；2026-12-11 起，#44）。
      - EV = 公司总市值（H / B 股按各自股价）+ 净负债（剔除货币资金）；EBITDA = **最近年报**（非 TTM），
        按年报公告日切换（Choice 在 12-31 即切到未公告年报，已弃用，对照键 `ev_ebitda_choice`）。
      - 缺失以金融股为主（银行 / 非银无 EBITDA）；组建池内覆盖约 98%（Choice 2007–12 仅约 85%）。
      - 上面「截面非空 98.1%、16.9% 为负」是 2026-08 Choice 的数字；聚源池内负值约 7.5%。
    """
    data = load_data(["ev_ebitda"], start=start, end=end)
    ev = data.get("ev_ebitda")

    if ev is None:
        warnings.warn("[fundamental] calc_ev_ebitda: 缺少 ev_ebitda 数据")
        return pd.DataFrame()

    mask = build_investable_mask(start=start, end=end, freq="D")
    ev_m = to_monthly(apply_universe(ev, mask), method="last")
    ev_m[ev_m <= 0] = np.nan

    return preprocess(ev_m)


# -----------------------------------------------------------------------------
# 11. 预测市盈率因子（PE, 未来12月）
#     来源：[db] est_pe_ftm.csv（Choice ESTPEFTM）
# -----------------------------------------------------------------------------

def calc_est_pe_ftm(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    预测市盈率因子（未来12个月）：月末截面值，越小代表估值越低。

    与 pe_ttm 的区别在于分母是分析师一致预期盈利而非已实现盈利，含前瞻信息。

    ⚠️ **历史时点未验证**（核对 S1-Q04 / S3-Q24）：Choice 一致预期的历史值是否为当时可见的预测无法从数据验证，
    不能排除供应商事后修订或回填；进入 ML（A59 / B110）有残余前视风险，是否接受由用户定。
    ⚠️ 覆盖：组建池（g 关）内正值约 58%（2007 约 38%、2015 约 68%、2025 约 51%）——只有被分析师跟踪的标的
    才有值，有覆盖股票的市值分位中位 0.65、无覆盖 0.29，偏向大盘，解读时须注意选择偏差。

    负值置为 NaN。无中性化。

    数据：est_pe_ftm [db: est_pe_ftm.csv]（Choice ESTPEFTM，2005+；历史时点未验证）
    """
    data = load_data(["est_pe_ftm"], start=start, end=end)
    pe = data.get("est_pe_ftm")

    if pe is None:
        warnings.warn("[fundamental] calc_est_pe_ftm: 缺少 est_pe_ftm 数据")
        return pd.DataFrame()

    mask = build_investable_mask(start=start, end=end, freq="D")
    pe_m = to_monthly(apply_universe(pe, mask), method="last")
    pe_m[pe_m <= 0] = np.nan

    return preprocess(pe_m)


# -----------------------------------------------------------------------------
# 12. 预测 PEG 因子
#     来源：[db] est_peg.csv（Choice ESTPEG）
# -----------------------------------------------------------------------------

def calc_est_peg(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    预测 PEG 因子：预测 PE / 预测盈利增速，越小代表「成长性相对估值」越便宜。

    ⚠️ 注意：
      1. **历史时点未验证**（S1-Q04 / S3-Q24），同 est_pe_ftm；进入 ML 有残余前视风险，是否接受由用户定
      2. 覆盖：组建池内正值约 55%，偏向大盘股
      3. PEG 是「比率的比率」，分母增速接近 0 时数值会爆炸，噪声天然大于 PE
      4. 截面排序主要由**预测增速**决定（与隐含增速秩相关约 −0.88），方向表 +1 是全样本实证、仅作敏感性
         （先验 −1；核对 S3-Q23）

    只保留 **PEG > 0 且预测 PE > 0**（即预测 PE、预测增速同为正）；原先只过滤 PEG > 0，
    预测 PE 与增速同为负时比值为正会被留下（核对 S3-Q22，2026-12-11 修，约 0.28% 的有值格）。无中性化。

    数据：est_peg [db: est_peg.csv]（Choice ESTPEG，2005+）+ est_pe_ftm（同为 Choice、同日，只用于符号过滤）
    """
    data = load_data(["est_peg", "est_pe_ftm"], start=start, end=end)
    peg, pe = data.get("est_peg"), data.get("est_pe_ftm")

    if peg is None or pe is None:
        warnings.warn("[fundamental] calc_est_peg: 缺少 est_peg / est_pe_ftm 数据")
        return pd.DataFrame()

    mask  = build_investable_mask(start=start, end=end, freq="D")
    # 同日且不回退（hub 12-11 裁定）：月末值 = PEG 月内最后有值日的 PEG；只有**同一天**预测 PE > 0 才保留，
    # 否则置空（不回退到月内更早的日子，月末值语义与原先一致）
    peg_d = apply_universe(peg, mask)
    pe_sync = pe.reindex_like(peg_d).fillna(-np.inf).where(peg_d.notna())   # 只在 PEG 有值日有值 → 取到的是同一天
    peg_m = to_monthly(peg_d, method="last")
    pe_m  = to_monthly(pe_sync, method="last")
    peg_m = peg_m.where((peg_m > 0) & (pe_m > 0))

    return preprocess(peg_m)


# -----------------------------------------------------------------------------
# 13. 企业价值因子（log EV，市值中性化）
#     来源：[db] 聚源 EnterpriseValueN（vendor/jydb/ev_excl_cash_jydb.csv，2026-12-11 起，#44）
# -----------------------------------------------------------------------------

def calc_ev2_neutral(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    企业价值（剔除货币资金）因子：log(EV) 后做流通市值中性化（EV 为聚源 EnterpriseValueN，2026-12-11 起）。

    ⚠️ 为什么必须中性化：企业价值是以「元」为单位的水平量（Choice EV2 2026-08-14 截面中位数
    约 62 亿），不是比率。原样使用本质上就是一个市值代理，会与 size 因子高度共线，
    跑出来的信号只是规模溢价的复制品。取对数后对 log(流通市值) 回归取残差，
    剥离规模成分，剩下的才是「同等规模下企业价值偏高/偏低」这一独立信息。

    非正值置为 NaN（取对数要求），中性化方式：size。

    数据：ev2 → 聚源 `EnterpriseValueN`（`vendor/jydb/ev_excl_cash_jydb.csv`，2005+；2026-12-11 起，#44）+ neg_market_value。
      - EV = 公司总市值（A 股 × A 股价 + H / B 股 × 各自股价）+ 净负债（剔除货币资金），净负债按定期报告公告日切换
        （Choice EV2 在季末即切到未公告报表，已弃用，对照键 `ev2_choice`）。
      - ⚠️ 口径（核对 S3-Q26 / S3-Q28）：EV 的股权部分是**公司总价值**（A、H / B 各按自身股价，含限售股），
        却对 **A 股流通市值** 中性化，残差除「同规模下 EV 偏高 / 偏低」（杠杆）外还混有非流通股占比、
        H / B 股占比与 A/H 价差等成分。维持现定义（改中性化变量属新口径）。
      - 负债范围与财汇「短期借款 + 长期借款」不同（科目未确认）；2007–2009 约 300 只股票净负债随股价漂移
        （非前视，原因未确认）。换源后该因子 IC 在不受前视影响的月份也变弱，属定义变化（核对第十节 10.6）。
    """
    data = load_data(["ev2"], start=start, end=end)
    ev2 = data.get("ev2")

    if ev2 is None:
        warnings.warn("[fundamental] calc_ev2_neutral: 缺少 ev2 数据")
        return pd.DataFrame()

    mask   = build_investable_mask(start=start, end=end, freq="D")
    ev2_m  = to_monthly(apply_universe(ev2, mask), method="last")
    ev2_m[ev2_m <= 0] = np.nan
    log_ev2 = np.log(ev2_m)

    log_mktcap = _get_log_mktcap(start, end, mask, use_field="neg_market_value")

    return preprocess(
        log_ev2,
        neutralize="size",
        log_mktcap=log_mktcap,
    )


# -----------------------------------------------------------------------------
# 2026-10-10 聚源估值表新口径（dz_dindicesforvaluation，数据商定义）
#   选取与口径：Quant/docs/【方案】聚源估值新口径候选因子.md；
#   时点核验：Database/docs/【核验】聚源估值表时点.md（按公告日生效，TTM 类在业绩快报日即更新）；
#   隐含市值 = 聚源 TotalMV = Choice market_value 口径（月末 400 只 99.7% 一致）。
#   统一规则沿用现有估值因子：盈利类负值置 NaN（同 ep）、现金流类保留负号（同 cfp）、
#   增长调整类负值置 NaN（同 est_peg）、不中性化。
# -----------------------------------------------------------------------------

def _jydb_monthly(field: str, start, end, name: str) -> Optional[pd.DataFrame]:
    x = load_data([field], start=start, end=end).get(field)
    if x is None:
        warnings.warn(f"[fundamental] {name}: 缺少 {field} 数据")
        return None
    mask = build_investable_mask(start=start, end=end, freq="D")
    return to_monthly(apply_universe(x, mask), method="last")


def calc_ep_fwd_hist(start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
    """
    动态盈利收益率：1 / 动态 PE，动态 PE 的全年盈利 = 已披露累计盈利按历史季节占比外推。
    与 ep（TTM）、ep_lsy（扣非 TTM）、est_pe_ftm（分析师预期）口径不同；与 ep 截面秩相关 0.84。
    负值（外推亏损）置 NaN，同 ep。数据：pe_fwd_hist（聚源 ForwardPEHR）。
    """
    x = _jydb_monthly("pe_fwd_hist", start, end, "ep_fwd_hist")
    return pd.DataFrame() if x is None else preprocess(1.0 / x.where(x > 0))


def calc_cfp_fwd_hist(start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
    """
    动态经营现金流收益率：1 / 动态市现率（经营现金流，历史季节占比外推全年）。
    与 cfp（TTM，财汇报表 ÷ Choice 市值）截面秩相关 0.36。保留负号，同 cfp。
    数据：pcf_ocf_fwd_hist（聚源 ForwardPCFHR）。
    """
    x = _jydb_monthly("pcf_ocf_fwd_hist", start, end, "cfp_fwd_hist")
    return pd.DataFrame() if x is None else preprocess((1.0 / x).where(np.isfinite(1.0 / x)))


def calc_ncfp_ttm(start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
    """
    现金净增加额收益率：1 / 市现率（现金及现金等价物净增加额，TTM）。
    与 cfp（经营现金流口径）截面秩相关仅 0.14。保留负号，同 cfp。
    数据：pcf_ncf_ttm（聚源 PCFSTTM）。
    """
    x = _jydb_monthly("pcf_ncf_ttm", start, end, "ncfp_ttm")
    return pd.DataFrame() if x is None else preprocess((1.0 / x).where(np.isfinite(1.0 / x)))


def calc_pe_rev_cagr3y(start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
    """
    PE TTM ÷ 营业收入三年复合增长率（成长调整估值，类 PEG，用历史实际营收增长）。
    越小越便宜。只保留比值 > 0 且同日聚源 PE TTM > 0（即 PE、增速同为正），同 est_peg。与 ep 截面秩相关 −0.65。
    数据：pe_to_rev_cagr3y（聚源 PETTMToORRate）+ pe_ttm_jydb（聚源 PE TTM，同表同日，只用于符号过滤）。
    """
    # 2026-12-12（核对 S3-Q21 / N1）：比值 > 0 不能排除「PE 与增速同为负」；同源过滤聚源 PE TTM > 0
    # （PE > 0 且比值 > 0 ⇒ 增速 > 0）。同日且不回退（同 est_peg）：月末值 = 比值月内最后有值日的比值，
    # 同一天聚源 PE TTM > 0 才保留，否则置空。pe_ttm_jydb 只用于这一个因子的过滤。
    d = load_data(["pe_to_rev_cagr3y", "pe_ttm_jydb"], start=start, end=end)
    x, pe = d.get("pe_to_rev_cagr3y"), d.get("pe_ttm_jydb")
    if x is None or pe is None:
        warnings.warn("[fundamental] pe_rev_cagr3y: 缺少 pe_to_rev_cagr3y / pe_ttm_jydb 数据")
        return pd.DataFrame()
    mask = build_investable_mask(start=start, end=end, freq="D")
    x_d = apply_universe(x, mask)
    pe_sync = pe.reindex_like(x_d).fillna(-np.inf).where(x_d.notna())   # 只在比值有值日有值 → 取到同一天
    x_m, pe_m = to_monthly(x_d, method="last"), to_monthly(pe_sync, method="last")
    return preprocess(x_m.where((x_m > 0) & (pe_m > 0)))


def calc_dy_cal_lyr(start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
    """
    股息率（上一日历年）：上一日历年按除息日累计派现 ÷ 市值（%），1 月初换年。
    与 dividend_yield（滚动 12 个月）的差别是窗口按日历年。聚源不分红记 0。
    数据：dividend_cal_lyr（聚源 DividendRatioLYR）。
    """
    x = _jydb_monthly("dividend_cal_lyr", start, end, "dy_cal_lyr")
    return pd.DataFrame() if x is None else preprocess(x)

