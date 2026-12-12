# =============================================================================
# main.py
# 策略框架主入口
#
# 使用方式：
#   python -m src.main   （以包方式运行，须在 Quant/ 根目录执行）
#
# 控制逻辑：
#   通过 FACTOR_FLAGS 字典中的布林值控制哪些因子参与计算。
#   True  = 计算该因子并进行回测
#   False = 跳过
#
# 因子缓存：
#   因子值计算完成后自动保存至 output/cache/<factor>（缓存目录）
#   下次运行时先做新鲜度校验，通过才读缓存，否则自动重算并覆盖。
#   校验两条判据（见 _cache_stale_reason）：
#     ① 缓存文件 mtime 必须晚于 Database 源目录的最新 mtime
#        → Database 跑过 update.py / 换过数据源，缓存立即失效
#     ② 缓存末行必须覆盖到本次 BACKTEST_END 所在月末
#        → 跨月后缓存自动失效
#   因此常规使用保持 force_recalc=False 即可，不必手工判断该不该重算。
#   只有「改了因子计算逻辑本身」（Database 数据没动，mtime 不变）才需手工置 True。
#
# 待激活因子（标注 [需补充数据]）：
#   这些因子代码已实现，但需要在 Database 中补充对应数据后才能启用。
#   补充数据后将 False 改为 True 即可激活。
# =============================================================================

import contextlib
import json
import sys
import time
import warnings
import functools
import pandas as pd
from pathlib import Path

# 确保项目根目录在 Python 路径中
sys.path.insert(0, str(Path(__file__).parent))

from src.config.factor_sources import factor_source_files, missing_source_files, INFERENCE_SOURCE_FILES
from src.backtest.metrics import single_factor_inference
from src.config.settings import (
    HIST_START,
    FACTOR_OUTPUT_DIR,
    DATABASE_DIR,
    HK_DATABASE_DIR,
    DB_START,
)
from src.strategy.combine_factors import (
    align_factor_directions,
    restrict_to_pool,
    rolling_ic_directions,
    calc_rolling_icir_weights,
    combine_factors,
    lowdin_orthogonalize,
)
from src.backtest.engine import calc_monthly_returns, formation_pool, formation_weights, group_return
from src.backtest.metrics import calc_ic
from src.backtest.report import print_factor_report, save_report, plot_nav_curve

# 因子缓存目录
CACHE_DIR = FACTOR_OUTPUT_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _as_list(x):
    """把 int 或 list 统一成 list。n_groups 兼容两种写法。"""
    return list(x) if isinstance(x, (list, tuple)) else [x]


# =============================================================================
# 市场回测开关（独立控制，互不影响）
# =============================================================================
#
# 每个市场均可独立开关：
#   RUN_A  = True  → 运行 A 股回测
#   RUN_HK = True  → 运行港股回测
#   两者都 True    → 先跑 A 股，再跑港股（各自独立缓存，互不干扰）
#   两者都 False   → 跳过所有回测（打印提示后退出）
#
# 港股可用因子（受限于现有数据，见 FACTOR_FLAGS_HK）：
#   turnover_20  换手率（turn.csv）
#   amihud       Amihud 非流动性（close_adj + amt）
#   cs_spread    CS 价差（high_adj + low_adj）
#
# 港股不可用因子（数据不存在，仅 A 股专属）：
#   所有基本面因子（pe/pb/size/bm/dividend_yield 等）
#   reversal/momentum/roll_spread/overnight_ret/volatility（依赖存档或不复权价格）
# =============================================================================

RUN_A  = True     # ← A 股回测开关
RUN_HK = False    # ← 港股回测开关
                  #   2026-08-23 关闭：港股数据冻结于 2026-07-17
                  #   （Database/src/update.py 自 2026-08-17 起注释掉 US/HK 更新），
                  #   月度回测最后一期不完整，结果不可用。
                  #   恢复港股更新后再置回 True。

# -----------------------------------------------------------------------------
# 港股因子计算开关（仅 RUN_HK=True 时生效）
# -----------------------------------------------------------------------------
FACTOR_FLAGS_HK = {
    "turnover_20": True,   # 换手率（20日均）
    "amihud":      True,   # Amihud 非流动性（3月滚动）
    "cs_spread":   True,   # Corwin-Schultz 高低价价差
}

# -----------------------------------------------------------------------------
# 港股多因子合成配置（仅 RUN_HK=True 时生效）
# -----------------------------------------------------------------------------
COMBINE_FACTORS_HK = {
    "microstructure": ["turnover_20", "amihud", "cs_spread"],
}

FACTOR_DIRECTIONS_HK = {
    "turnover_20": -1,   # 换手率越低 → 预期收益越高（参考 A 股结论）
    "amihud":      +1,   # 非流动性越高 → 流动性溢价，预期收益越高
    "cs_spread":   -1,   # 价差越低（流动性越好）→ 预期收益越高
}

# =============================================================================
# 因子计算开关（布林控制）
# 修改此处的 True/False 控制哪些因子参与计算和回测
# =============================================================================

# =============================================================================
# 多因子合成配置
# =============================================================================

# 各因子 IC 方向（+1 = 正向，-1 = 负向）
# 负向因子在合成时乘以 -1，使得高分 = 好股票
FACTOR_DIRECTIONS = {
    # 微观结构（已验证方向）
    "reversal_20":               -1,   # IC < 0，翻转
    "momentum_12_1":             -1,   # IC < 0，翻转
    "turnover_20":               -1,   # IC < 0，翻转
    "turnover_20_neutral":       -1,   # 同 turnover_20（待验证后确认）
    "turnover_20_ff":            -1,   # 自由流通口径，方向同 turnover_20（待验证）
    "turnover_20_ff_neutral":    -1,   # 同上
    "amihud":                    +1,   # IC > 0，保持
    "amihud_neutral":            +1,   # 同 amihud（待验证后确认）
    "amihud_zero_adj":           +1,   # IC > 0，保持
    "amihud_zero_adj_neutral":   +1,   # 同 amihud_zero_adj（待验证后确认）
    "cs_spread":                 -1,   # IC < 0，翻转
    "roll_spread":               -1,   # IC < 0，翻转
    "overnight_ret":             +1,   # IC > 0，保持
    "volatility_30":             -1,   # IC < 0，翻转（2026-12-12 停用，合成池改用 rvol_21）
    "rvol_21":                   -1,   # 先验 −1（AHXZ 2006 波动率）；2026-12-12 起替代 volatility_30 进合成池
    # 基本面（待回测后确认方向，暂按经济逻辑设定）
    "pb":                        -1,   # PB 越低 = 价值股，预期收益正向（低PB好）
    "bm":                        +1,   # B/M 越高 = 价值股，正向因子
    "pe_ttm":                    -1,   # PE 越低 = 价值股（低PE好）
    "pe1":                       -1,   # ⚠️ 键名遗留：现为聚源 PELYR 静态 PE（2026-12 起，S1-R01 方案 Z）
    "dividend_yield":            +1,   # 股息率越高越好（2026-10-10 起财汇滚动 12 个月）
    # 2026-10-10 聚源估值新口径（先按经济逻辑设，跑完回填）
    "ep_fwd_hist":               +1,   # 收益率形式，越高越便宜
    "cfp_fwd_hist":              +1,
    "ncfp_ttm":                  +1,   # 无稳定方向（全样本 IC −0.002、ICIR −0.04）；+1 仅用于单因子多空定向（核对 S3-Q27 / N6）
    "pe_rev_cagr3y":             -1,   # 类 PEG，越低越便宜（est_peg 实测反向，此处待验证）
    "dy_cal_lyr":                +1,
    "ps_ttm":                    -1,   # PS 越低 = 越便宜
    "ev_ebitda":                 -1,   # 企业倍数越低 = 越便宜
    "est_pe_ftm":                -1,   # 预测 PE 越低 = 越便宜
    "est_peg":                   +1,   # 全样本实证、仅作敏感性（先验 −1）：排序主要反映预测增速，高增速后续收益低（核对 S3-Q23 / N5）
    "ev2_neutral":               -1,   # 同等规模下企业价值越低 = 越便宜（先按逻辑设，跑完回填）
    "size":                      -1,   # 小市值溢价（小市值好）
    "size2":                     -1,   # 同 size
    "net_profit_yoy":            +1,   # 净利润增速越高越好
}

MULTI_FACTOR_CONFIG = {
    "run_combine":       True,   # ← 主开关：False = 只跑单因子，True = 同时跑多因子合成
    "use_orthogonalize": False,  # True = 先做 Lowdin 正交化再合成
    "icir_window":       12,     # 滚动 ICIR 权重的窗口（月）
    "run_equal_weight":  True,   # 是否运行等权版本
    "run_icir_weight":   True,   # 是否运行 ICIR 权重版本
    # ── #51 主合成方向（hub 12-11 裁定；方案 docs/【方案】框架优化 2026-12.md 第六节）──────────────
    #   "rolling_ic"（主口径）：t 月方向 = sign(过去 IC 的扩展窗口均值)，只用 IC_{≤t−1}，至少 direction_min_months 个。
    #   "static"：FACTOR_DIRECTIONS 静态表（含全样本回填的方向，只作敏感性）。
    # 敏感性另写 stats/sensitivity_direction/{static,min24,min36}/（同名文件），主口径文件不变。
    "direction_mode":            "rolling_ic",
    "direction_min_months":      18,          # 2005 预热下组建池 2005-07 起非空，到 2007-01 恰 18 个 IC
    "direction_min_months_sens": [24, 36],
    "direction_sens_static":     True,
}

# S0-15 预热（hub 12-11 裁定）：A 股因子、组建池、月度收益、IC 从 DB_START（2005-01-04）起算，
# 回测与评估输出仍从 BACKTEST_START 起。因子缓存整段保存（含预热），见 _cache_stale_reason 的预热门禁。
WARMUP_START = DB_START

# =============================================================================
# 多因子合成因子池
#
# 独立于 FACTOR_FLAGS：FACTOR_FLAGS 控制哪些因子跑单因子回测，
# COMBINE_FACTORS 控制哪些因子进入多因子合成，两者互不干扰。
#
# 使用说明：
#   - 同类双版本因子（如 turnover_20 / turnover_20_neutral）只选其一填入
#   - 将某一类全部注释掉 = 该类不参与合成（等效于分类开关）
#   - 列表中的因子必须在 FACTOR_FLAGS 中为 True（否则无缓存可用）
# =============================================================================

COMBINE_FACTORS = {
    # ── 微观结构（7个）────────────────────────────────────────────────────────
    # 因子选择依据（2007-2026 单因子回测 + 截面 Spearman 相关性分析）：
    #   · turnover_20_neutral 替代 turnover_20（2026-05 数据源统一后更新）：
    #     数据源切换至纯 iFinD 后，原始 turn 与市值强相关，ICIR 从 -0.715 降至 -0.383；
    #     市值中性化版本 ICIR -0.712，LS Sharpe 1.35，信号纯净且与 size 低相关，
    #     合成中已有 size，故用中性化版本剥离冗余。
    #   · amihud vs amihud_zero_adj → amihud ICIR 更强（0.380 vs 0.265），选 amihud
    #   · momentum_12_1 ICIR=-0.099，A股失效，不纳入
    "microstructure": [
        "turnover_20_neutral",  # ICIR -0.712 ★★★ 换手率（市值中性化，纯流动性信号）
        "reversal_20",          # ICIR -0.450 ★★★ 短期反转
        "roll_spread",          # ICIR -0.481 ★★★ Roll 价差
        "cs_spread",            # ICIR -0.438 ★★★ CS 价差
        "amihud",               # ICIR +0.380 ★★★ Amihud 非流动性（无中性化）
        "rvol_21",              # 短期波动率（20 日，JKP rvol_21d）；2026-12-12 替代 volatility_30（两者高度重复，用户定）
        "overnight_ret",        # ICIR +0.219 ★   隔夜收益率（弱但独立信号）
    ],
    # ── 基本面（3个）────────────────────────────────────────────────────────
    # 因子选择依据：
    #   · bm vs pb → bm 正向，符合 Fama-French HML 逻辑，选 bm
    #   · pe1 vs pe_ttm → 当时 pe1 为 Datayes 单季年化动态 PE，ICIR -0.298 > pe_ttm -0.241
    #     （pe1 现为聚源 PELYR 静态 PE，2026-12 起；选择依据待阶段 8 重跑后复核）
    #   · size vs size2 → size（总市值）ICIR -0.355 > size2 -0.263
    #   · size ↔ amihud 截面相关 ρ=-0.770，信息有重叠，但经济含义不同，保留两者（方案A）
    #   · dividend_yield LS Sharpe 异常（1.91 vs ICIR 0.181），混入规模效应，暂不纳入
    "fundamental": [
        "size",           # ICIR -0.355 ★★★ 小市值溢价（总市值）
        "bm",             # ICIR +0.334 ★★  账面市值比（价值因子，Fama-French HML）
        "pe1",            # ICIR -0.298 ★★  市盈率（键名遗留；现为聚源 PELYR 静态 PE）
    ],
}

FACTOR_FLAGS = {
    # ── 微观结构因子（活跃，可直接计算）────────────────────────────────────
    "reversal_20":               True,    # 短期反转（20日累计收益）
    "momentum_12_1":             True,    # 中期动量（12-1月）
    "turnover_20":               True,    # 换手率（20日均，无中性化）
    "turnover_20_neutral":       True,   # 换手率（20日均，流通市值中性化）
    "turnover_20_ff":            True,    # 自由流通换手率（聚源，20日均，无中性化）
    "turnover_20_ff_neutral":    True,    # 自由流通换手率（聚源，20日均，流通市值中性化）
    "amihud":                    True,    # Amihud 非流动性（120 日不滞后，JKP ami_126d；2026-12-12 起）
    "amihud_neutral":            True,   # Amihud 非流动性（120 日不滞后，流通市值中性化）
    "amihud_zero_adj":           True,    # Amihud 零交易日调整版（log+NT修正，无中性化）
    "amihud_zero_adj_neutral":   True,   # Amihud 零交易日调整版（流通市值中性化）
    "cs_spread":                 True,    # Corwin-Schultz 高低价价差
    "roll_spread":               True,    # Roll 价差
    "overnight_ret":             True,    # 隔夜收益率（20 日滚动均值、≥ 15 日；2026-12-12 起）
    "volatility_30":             False,   # 短期波动率（30日）——2026-12-12 停用（与 rvol_21 重复，合成池改用 rvol_21）

    # ── 基本面因子（活跃，可直接计算）──────────────────────────────────────
    "pb":                        True,   # 市净率（聚源 PB，MRQ 净资产；PB ≤ 0 置空；无中性化）
    "bm":                        True,   # 账面市值比 log(1/PB)（聚源 PB；无中性化，正向因子）
    "pe_ttm":                    True,   # 市盈率 TTM（无中性化）
    "pe1":                       True,   # 市盈率（⚠️ 键名遗留；现为聚源 PELYR 静态口径）
    "dividend_yield":            True,   # 股息率 TTM（无中性化；2026-10-10 起财汇 LYDY 滚动 12 个月）
    # ── ★ 2026-10-10 聚源估值新口径（数据商定义，见 docs/【方案】聚源估值新口径候选因子.md）──
    "ep_fwd_hist":               True,   # 动态 EP（历史季节占比外推）
    "cfp_fwd_hist":              True,   # 动态经营现金流收益率
    "ncfp_ttm":                  True,   # 现金净增加额 TTM / 市值
    "pe_rev_cagr3y":             True,   # PE TTM ÷ 营收三年复合增速
    "dy_cal_lyr":                True,   # 股息率：上一日历年按除息日
    "ps_ttm":                    True,   # 市销率 TTM（无中性化）
    "ev_ebitda":                 True,   # 企业倍数 EV/EBITDA（聚源 EVToEBITDA，EBITDA 为最近年报；无中性化；#44）
    "est_pe_ftm":                True,   # 预测 PE 未来12月（无中性化）⚠️ 覆盖约 51%
    "est_peg":                   True,   # 预测 PEG（无中性化）⚠️ 覆盖约 51%
    "ev2_neutral":               True,   # log(EV)（聚源 EnterpriseValueN，公司总市值口径；#44），流通市值中性化
    "size":                      True,   # log(总市值)（无中性化）
    "size2":                     True,   # log(流通市值)（无中性化）
    "net_profit_yoy":            False,   # 净利润同比增速（流通市值+行业双重中性化）

    # ── 风险/流动性风险因子 ────────────────────────────────────────────────
    # [已补充] FF3 日度因子 + rf_daily.csv（2026-07-15 就绪）
    "ivol":                      True,    # 特质波动率（FF3 残差年化标准差）
    "ff3_betas":                 True,    # FF3 市场 Beta（= β_mkt，口径未变）

    # ★ 2026-08-18 激活。原标注「需补 marketrtn_daily.csv」已失效：
    #   ff3_daily.csv 的 MKT 是超额市场收益，r_m = MKT + Rf 即所需序列；
    #   ap_betas 需要的日度流通市值就是 neg_market_value.csv。均已就绪。
    "beta_smb":                  True,    # FF3 规模载荷（原塞在 attrs 里被丢弃）
    "beta_hml":                  True,    # FF3 价值载荷（同上）
    "capm_beta":                 True,    # CAPM 市场 Beta（240日滚动）
    "ps_gamma":                  True,    # Pastor-Stambaugh Gamma
    "ps_liq_beta":               True,    # PS 流动性 Beta（36月滚动）
    "ap_beta1":                  True,    # Acharya-Pedersen β1（市场收益）
    "ap_beta2":                  True,    # AP β2（流动性共动）
    "ap_beta3":                  True,    # AP β3（收益 vs 市场流动性）
    "ap_beta4":                  True,    # AP β4（流动性 vs 市场收益）
    "ap_beta5":                  True,    # AP β5 = β2 − β3 − β4（净流动性）

    # ── ★ 2026-08-18 特征扩充（src/factors/expansion.py，现 25 个）────────
    # 为 ML 面板准备特征宽度。入选标准：GKX/JKP 有清晰构建方法 + Choice
    # 现有字段可构建 + **不做估值反推**（财报数据优先，没有就不做）。
    # 动量 / 反转族
    "ret_2_1":                   False,   # 2026-12-12 停用（无参考；动量族按 JKP 153 选 A）
    "ret_3_1":                   True,
    "ret_6_1":                   True,
    "ret_6_0":                   False,   # 2026-12-12 停用（不在 JKP 153）
    "ret_9_1":                   True,
    "ret_12_7":                  True,
    "ret_36_13":                 False,   # 2026-12-12 停用，长期反转改用 ret_60_12
    "ret_60_12":                 True,    # 长期反转 JKP ret_60_12（2026-12-12 新增）
    "resff3_12_1":               True,    # FF3 残差动量 JKP resff3_12_1（2026-12-12 新增）
    "resff3_6_1":                True,    # FF3 残差动量 JKP resff3_6_1（2026-12-12 新增）
    "seasonality":               True,   # 季节性动量（6~10年同月）
    "prc_high_252":              True,   # 52周高点接近度
    # 波动 / 极值族
    "rvol_21":                   True,
    "rvol_252":                  True,
    "rmax1_21":                  True,   # MAX effect
    "rmax5_21":                  True,
    "skew_21":                   True,
    # 流动性 / 微观结构族
    # ✅ 2026-08-20 重构并重新启用：改为 Liu (2006) 的 LM 指标
    #    （252日窗口 + 换手率打破平局）。初版「21日零成交占比」的分组塌陷
    #    不是数据性质而是构建缺陷——漏了 Liu 原文里专门用来打破平局的
    #    换手率项，导致截面 96%~99.7% 取同一个值。修正后各截面取值几乎全不同
    #    （5192 只股票 5191 个不同取值）。详见 expansion.py 该函数注释。
    "zero_trades_252":           True,
    "dolvol_126":                True,
    "turn_std_21":               True,
    "close_vwap_dev":            True,   # ★ VWAP 独有
    "amihud_vwap":               True,   # ★ VWAP 独有
    "high_low_range":            True,
    # 规模 / 股本族
    "age":                       True,
    # 估值比率的时序变换（仅变换，无反推）
    "ep":                        True,
    "ep_lsy":                    True,   # LSY 口径 EP：TTM 扣非（财汇 PETTMNPAAEI），负值保留
    "sp":                        True,
    "pb_chg_12":                 True,
    # ── ★ 2026-10-03 会计因子（src/factors/accounting.py，48 个，财汇 PIT 报表）──
    # 对标 JKP 命名；38 个做「市值+行业」中性化（行业 = 聚源申万一级，时点），其余见 SPECS
    "ni_be":                     True,
    "ni_at":                    True,
    "ope_be":                    True,
    "ebit_sale":                 True,
    "gp_at":                     True,
    "netmargin":                 True,
    "pi_nix":                    True,
    "oaccruals_at":              True,
    "oaccruals_ni":              True,
    "ocf_at":                    True,
    "ocf_debt":                  True,
    "ocf_ni":                    True,
    "at_gr1":                    True,
    "be_gr1a":                   True,
    "sale_gr1":                  True,
    "ni_gr1":                    True,
    "inv_gr1a":                  True,
    "rec_gr1a":                  True,
    "cash_gr1a":                 True,
    "lt_gr1":                  True,
    "debtlt_gr1a":               True,
    "tax_gr1a":                  True,
    "capx_gr1a":                 True,
    "capx_at":                   True,
    "lev":                       True,
    "ca_cl":                     True,
    "caliq_cl":                  True,
    "cash_at":                   True,
    "noa_at":                    True,
    "sale_at":                   True,
    "inv_turnover":                  True,
    "sale_rec":                  True,
    "rd_sale":                   True,
    "rd_at":                     True,
    "niq_su":                    True,
    "saleq_su":                  True,
    "ni_inc8q":                  True,
    "f_score":                   True,
    "qmj_prof":                  True,
    "capex_abn":                 True,
    "dsale_dinv":                True,
    "dsale_drec":                True,
    "dsale_dsga":                True,
    "cfp":                       True,
    "fcf_me":                    True,
    "debt_me":                   True,
    "netdebt_me":                True,
    "rd_me":                     True,
}

# =============================================================================
# 回测时间范围（在此处调整，其他地方不需要改）
#
# 可用数据范围参考：
#   存档（_archive/raw_data）：2014-01-01 ~ 2021-03-31
#     包含：后复权价格、换手率、PB、流通股本、ST标记、交易状态、上市天数
#   Database（/Mirror/MyProjects/Database）：2004-01-02 ~ 至今
#     包含：OHLCV、换手率、成交额、PE/PB/市值/股息率等全量指标
#
# 常用区间：
#   主回测   "2007-01-01" ~ None（全因子统一起点，PB/PE 数据可信度较好）
#   近十年   "2014-01-01" ~ "2024-12-31"（存档+Database 双源覆盖）
# =============================================================================

BACKTEST_START = "2007-01-01"   # ← 修改起始日期
#   选择 2007 起：2007 前 A 股市场规模小，PB/PE 数据可信度偏低，各因子统一对齐

# 截止日期：自动取上一个完整月末
#   逻辑：当月数据不完整，只用已完整收盘的月份
#   例：今天 2026-04-21 → 自动设为 2026-03-31
#   每次运行自动更新，无需手动修改
BACKTEST_END = str(
    (pd.Timestamp.today().to_period("M") - 1).to_timestamp("M").date()
)

# =============================================================================
# 回测参数
# =============================================================================

BACKTEST_CONFIG = {
    "start":        BACKTEST_START,
    "end":          BACKTEST_END,
    "n_groups":     5,             # 分组数。可以是 int，也可以是 list
                                   #   5        → 只跑五分组（默认，与全部历史记录一致）
                                   #   [5, 10]  → 五分组 + 十分组各出一份报告
                                   # ⚠️ **列表的第一个是主口径**：它的输出文件不带后缀、
                                   #    并用于多因子合成；其余只额外产出 `_gN` 后缀的报告。
                                   #    默认保持 5 不动——CLAUDE.md / FACTORS.md 里
                                   #    62 个因子的全部结果与验收基准都是五分组的。
                                   #    十分组是 GKX/JKP 的学术惯例，与 src/ml 对比时用。
    "freq":         12,            # 数据频率（月度=12，季度=4）
    "save_output":  True,          # 是否保存回测结果到 FACTOR_OUTPUT_DIR
    # ── #45 并列报告口径（开源对照 #3，JKP；默认关，主口径与现有输出不变）────────────
    # 打开后在现有输出旁多写 `<名>_bpnm_*` / `<名>_vwcap_*`（单因子与合成），原文件不动。
    #   report_bp_non_micro：断点只用非最小 30% 股票（规则 g 同一判据，= g 开池）定，组建池全体入组。
    #                        只在 g 关时有意义（g 开时断点池 = 组建池，自动跳过）。
    #   report_vw_cap      ：市值加权时把每只股票的市值金额截到 g 开池 A 股市值第 vw_cap_pct 分位再归一化。
    # 注：JKP 原参数是 NYSE 第 20 百分位（微盘）/ 第 80 百分位（上限）；30% 与 g 开池 80 分位是 A 股类比（hub 12-11）。
    "report_bp_non_micro": False,
    "report_vw_cap":       False,
    "vw_cap_pct":          0.80,
    "force_recalc": False,         # True = 无条件重算所有因子，忽略新鲜度校验
                                   # False = 走新鲜度校验（推荐，见文件头「因子缓存」）
                                   #   数据更新 / 跨月 会被自动识别并重算，
                                   #   只有改了因子计算逻辑本身才需手工置 True。
                                   # 注：2026-08 A 股数据源 iFinD→Choice 的全量重算
                                   #     已于 2026-08-23 完成，缓存均已基于 Choice。
}

# =============================================================================
# 因子计算函数映射
# =============================================================================

def _get_factor_func(factor_name: str):
    """根据因子名称返回对应的计算函数。"""
    from src.factors.microstructure import (
        calc_reversal_20, calc_momentum_12_1,
        calc_turnover_20, calc_turnover_20_neutral,
        calc_turnover_20_ff, calc_turnover_20_ff_neutral,
        calc_amihud, calc_amihud_neutral,
        calc_amihud_zero_adj, calc_amihud_zero_adj_neutral,
        calc_cs_spread, calc_roll_spread,
        calc_overnight_ret, calc_volatility_30,
        _calc_ps_gamma, _calc_ps_liq_beta,
        _calc_ap_beta1, _calc_ap_beta2, _calc_ap_beta3,
        _calc_ap_beta4, _calc_ap_beta5,
        _calc_capm_beta, _calc_ivol, _calc_ff3_betas,
        _calc_beta_smb, _calc_beta_hml,
    )
    from src.factors.fundamental import (
        calc_pb, calc_bm, calc_pe_ttm, calc_pe1,
        calc_dividend_yield, calc_size, calc_size2, calc_net_profit_yoy,
        calc_ps_ttm, calc_ev_ebitda, calc_est_pe_ftm, calc_est_peg,
        calc_ev2_neutral,
        calc_ep_fwd_hist, calc_cfp_fwd_hist, calc_ncfp_ttm,
        calc_pe_rev_cagr3y, calc_dy_cal_lyr,
    )

    mapping = {
        # 微观结构（无中性化）
        "reversal_20":               calc_reversal_20,
        "momentum_12_1":             calc_momentum_12_1,
        "turnover_20":               calc_turnover_20,
        "amihud":                    calc_amihud,
        "amihud_zero_adj":           calc_amihud_zero_adj,
        "cs_spread":                 calc_cs_spread,
        "roll_spread":               calc_roll_spread,
        "overnight_ret":             calc_overnight_ret,
        "volatility_30":             calc_volatility_30,
        # 微观结构（流通市值中性化）
        "turnover_20_neutral":       calc_turnover_20_neutral,
        "turnover_20_ff":            calc_turnover_20_ff,
        "turnover_20_ff_neutral":    calc_turnover_20_ff_neutral,
        "amihud_neutral":            calc_amihud_neutral,
        "amihud_zero_adj_neutral":   calc_amihud_zero_adj_neutral,
        # 风险 / 流动性风险
        "ps_gamma":                  _calc_ps_gamma,
        "ps_liq_beta":               _calc_ps_liq_beta,
        "ap_beta1":                  _calc_ap_beta1,
        "ap_beta2":                  _calc_ap_beta2,
        "ap_beta3":                  _calc_ap_beta3,
        "ap_beta4":                  _calc_ap_beta4,
        "ap_beta5":                  _calc_ap_beta5,
        "capm_beta":                 _calc_capm_beta,
        "ivol":                      _calc_ivol,
        "ff3_betas":                 _calc_ff3_betas,
        "beta_smb":                  _calc_beta_smb,
        "beta_hml":                  _calc_beta_hml,
        # 基本面
        "pb":                        calc_pb,
        "bm":                        calc_bm,
        "pe_ttm":                    calc_pe_ttm,
        "pe1":                       calc_pe1,
        "dividend_yield":            calc_dividend_yield,
        "size":                      calc_size,
        "size2":                     calc_size2,
        "net_profit_yoy":            calc_net_profit_yoy,
        "ps_ttm":                    calc_ps_ttm,
        "ev_ebitda":                 calc_ev_ebitda,
        "est_pe_ftm":                calc_est_pe_ftm,
        "est_peg":                   calc_est_peg,
        "ev2_neutral":               calc_ev2_neutral,
        "ep_fwd_hist":               calc_ep_fwd_hist,
        "cfp_fwd_hist":              calc_cfp_fwd_hist,
        "ncfp_ttm":                  calc_ncfp_ttm,
        "pe_rev_cagr3y":             calc_pe_rev_cagr3y,
        "dy_cal_lyr":                calc_dy_cal_lyr,
    }

    # ── 特征扩充（expansion.py）：函数名统一为 calc_<因子名> ──────────────
    from src.factors import expansion
    for _name in (
        "ret_2_1", "ret_3_1", "ret_6_1", "ret_6_0", "ret_9_1", "ret_12_7",
        "ret_36_13", "ret_60_12", "resff3_12_1", "resff3_6_1", "seasonality", "prc_high_252",
        "rvol_21", "rvol_252", "rmax1_21", "rmax5_21", "skew_21",
        "zero_trades_252", "dolvol_126", "turn_std_21",
        "close_vwap_dev", "amihud_vwap", "high_low_range",
        "age",
        "ep", "ep_lsy", "sp", "pb_chg_12",
    ):
        mapping[_name] = getattr(expansion, f"calc_{_name}")

    # ── 会计因子（accounting.py，财汇 PIT 报表；2026-10-03 接入）──────────
    from src.factors import accounting
    clash = set(accounting.ACCOUNTING_FACTORS) & set(mapping)
    assert not clash, f"会计因子与既有因子重名: {clash}"
    mapping.update(accounting.ACCOUNTING_FACTORS)

    return mapping.get(factor_name)


# =============================================================================
# 阶段计时
# =============================================================================
#
# 起因：实测「62 个因子全部命中缓存」仍要约 11 分钟，而读完 65 个缓存文件
# （878 MB）只需 6 秒——说明耗时既不在因子计算、也不在缓存 IO，而在因子算完
# **之后**那一段。但那一段里有两个嫌疑人（分组回测的 pandas 运算 vs
# matplotlib 画图），在分清楚之前任何优化都是猜。
#
# 这里只做测量，不做优化：累计各阶段耗时，Step 2 结束时打印一张分布表。
# 开销是每次调用一次 perf_counter，可忽略。

_STAGE_SECS: dict[str, float] = {}


@contextlib.contextmanager
def _stage(name: str):
    """累计某个阶段的耗时。嵌套安全（各自独立计各自的）。"""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        _STAGE_SECS[name] = _STAGE_SECS.get(name, 0.0) + time.perf_counter() - t0


def _print_stage_breakdown() -> None:
    """打印阶段耗时分布。无数据时静默跳过。"""
    if not _STAGE_SECS:
        return
    total = sum(_STAGE_SECS.values())
    if total <= 0:
        return
    print(f"\n{'─' * 60}")
    print(f"  阶段耗时分布（合计 {total:.1f}s）")
    print(f"{'─' * 60}")
    for name, secs in sorted(_STAGE_SECS.items(), key=lambda kv: -kv[1]):
        bar = "█" * max(1, round(secs / total * 30))
        print(f"    {name:<18s} {secs:7.1f}s  {secs / total * 100:5.1f}%  {bar}")
    print(f"{'─' * 60}")


# =============================================================================
# 主流程
# =============================================================================

@functools.lru_cache(maxsize=4)
def _database_mtime(market: str) -> float:
    """
    Database 源目录下所有 CSV 的最新 mtime。

    整轮回测只 stat 一次（lru_cache），62 个因子共用同一个值。
    取整个目录的 max 而非单看 close.csv：choice_derive.py --promote 是
    28 个文件一起拷入，但 listed_days.csv 由 choice_listed_days.py 单独
    生效，晚几秒；且基本面因子读的是 pb/pe_ttm 而非 close。取 max 才不漏。
    """
    src_dir = HK_DATABASE_DIR if market == "HK" else DATABASE_DIR
    return max((f.stat().st_mtime for f in src_dir.glob("*.csv")), default=0.0)


def _cache_meta_path(cache_path: Path) -> Path:
    return cache_path.with_suffix(".meta.json")


def _cache_stale_reason(cache_path: Path, end, market: str,
                        factor_name: str | None = None,
                        required_start: str | None = None) -> str | None:
    """
    缓存新鲜度校验。返回 None = 可用；返回字符串 = 失效原因（用于打印）。

    判据 1  Database 数据比缓存新
            → update.py 跑过、或数据源整体重建过，缓存基于旧数据，必须重算。
    判据 1b 该因子在 config/factor_sources.py 登记的源文件（如 vendor/ 下的聚源文件）比缓存新
            → 只看 data/stock/A/ 会漏掉 vendor 等目录的更新（S0-06；FP-R01，2026-12）。
            未登记的因子不做此项，行为与原来相同。
    判据 2  缓存末行没覆盖到本次 BACKTEST_END 所在月末
            → 跨月了，缓存短一期。
    判据 3  预热门禁（#51 / S0-15，hub 12-11 裁定）：缓存的**计算起点**必须 ≤ required_start（A 股 = DB_START）。
            计算起点记在旁边的 `<因子>.meta.json`（写缓存时记录）；没有该文件（旧缓存，从 2007 算）一律失效。
            不直接比缓存首行：长窗口因子（如 ret_36_13）即使从 2005 算，首行也晚于 2005，按首行判会永远重算。

    任一不满足即失效。校验失败一律返回原因而非抛错——最坏情况是多算一次，
    不会因为缓存文件损坏让整轮回测挂掉。
    """
    try:
        cache_mtime = cache_path.stat().st_mtime
        if cache_mtime < _database_mtime(market):
            return "Database 数据已更新"
    except OSError:
        return "缓存文件不可读"

    if factor_name and market == "A":
        for src in factor_source_files(factor_name):
            try:
                if cache_mtime < src.stat().st_mtime:
                    return f"源文件 {src.name} 已更新"
            except OSError:
                return f"源文件 {src.name} 不存在"

    # 只读第一列（日期索引），避免为了看一个日期把 15MB 宽表整个载入
    try:
        idx = pd.read_csv(cache_path, index_col=0, usecols=[0]).index
        if len(idx) == 0:
            return "缓存为空表"
        last = pd.Timestamp(idx[-1])
    except Exception:
        return "缓存无法解析"

    need = pd.Timestamp(end).to_period("M").to_timestamp("M")
    if last < need:
        return f"缓存末行 {last.date()} 未覆盖回测截止 {need.date()}"

    if required_start is not None:
        try:
            meta = json.loads(_cache_meta_path(cache_path).read_text())
            got = pd.Timestamp(meta["start"])
        except Exception:
            return f"缓存首行未覆盖预热起点（无计算起点记录，要求 ≤ {required_start}）"
        if got > pd.Timestamp(required_start):
            return f"缓存首行未覆盖预热起点（计算起点 {got.date()} > 要求 {required_start}）"

    return None


def _load_factor_cached(
    factor_name: str,
    func,
    start: str,
    end,
    force_recalc: bool,
    cache_prefix: str = "",
    required_start: str | None = None,
) -> pd.DataFrame | None:
    """
    因子加载（带缓存）。

    缓存策略：
      - 缓存文件：CACHE_DIR/<cache_prefix><factor_name>.csv
      - A 股（默认）：cache_prefix=""，文件名如 "turnover_20.csv"
      - 港股：       cache_prefix="hk_"，文件名如 "hk_turnover_20.csv"
      - 命中缓存 + force_recalc=False + 通过新鲜度校验 → 直接读取，跳过计算
      - 未命中 / force_recalc=True / 校验不通过        → 重新计算并覆盖缓存
      新鲜度校验见 _cache_stale_reason（数据更新、跨月均会自动失效）。
    """
    cache_path = CACHE_DIR / f"{cache_prefix}{factor_name}.csv"
    market = "HK" if cache_prefix == "hk_" else "A"

    if not force_recalc and cache_path.exists():
        stale = _cache_stale_reason(cache_path, end, market, factor_name=factor_name,
                                    required_start=required_start)
        if stale is None:
            print(f"  ✓ 读取缓存：{cache_path.name}")
            df = pd.read_csv(cache_path, index_col=0)
            df.index = pd.to_datetime(df.index)
            return df
        print(f"  ⟳ 缓存失效（{stale}），重算：{cache_path.name}")

    # 计算因子
    factor = func(start=start, end=end)
    if factor is None or factor.empty:
        return None

    # 写入缓存。
    # existed 必须在 to_csv **之前**取：写完之后 exists() 恒为 True，
    # 原实现在写盘后才判断，于是「失效重算」被打印成「计算完成，已缓存」，
    # 与首次计算长得一模一样——排查「缓存到底失效没有」时日志会误导人。
    existed = cache_path.exists()
    factor.to_csv(cache_path)
    # 记录计算起点（预热门禁用；ML / benchmark 只读 *.csv，不受影响）
    _cache_meta_path(cache_path).write_text(json.dumps(
        {"start": str(start), "end": str(end), "written": pd.Timestamp.now().isoformat(timespec="seconds")}))
    if not existed:
        action = "计算完成，已缓存"
    elif force_recalc:
        action = "强制重算并覆盖缓存"
    else:
        action = "失效重算并覆盖缓存"
    print(f"  ✓ {action}：{cache_path.name}  shape={factor.shape}")
    return factor


def _prepare_parallel_specs(market, start, end, cap_w) -> tuple:
    """
    #45 并列报告口径的输入（默认两个开关都关 → 返回 (None, None)，不做任何计算）。
      bp_nm  ：非微盘断点掩码（组建池 ∩ 非最小 30% = g 开池）；g 开时与组建池相同 → 不出 bpnm。
      cap_lvl：VW-cap 每月市值金额上限 = g 开池 A 股市值第 vw_cap_pct 分位。
    只支持 A 股（港股无 A 股市值口径）。
    """
    want_bp = BACKTEST_CONFIG.get("report_bp_non_micro", False)
    want_cap = BACKTEST_CONFIG.get("report_vw_cap", False)
    if market != "A" or not (want_bp or want_cap):
        return None, None
    from src.backtest.engine import formation_non_micro, vw_cap_level
    from src.config.settings import FORMATION_CONFIG
    non_micro = formation_non_micro(start, end)
    bp_nm = None
    if want_bp:
        if FORMATION_CONFIG.get("exclude_bottom_size"):
            print("  [#45] 规则 g 已开：断点池 = 组建池，非微盘断点口径与默认相同，跳过 _bpnm 输出")
        else:
            bp_nm = non_micro
            print(f"  [#45] 非微盘断点：断点股票月均 {non_micro.sum(axis=1).mean():.0f} 只（g 开池）")
    cap_lvl = None
    if want_cap and cap_w is not None:
        cap_lvl = vw_cap_level(cap_w, non_micro, pct=BACKTEST_CONFIG.get("vw_cap_pct", 0.80))
        print(f"  [#45] VW-cap：市值金额上限 = g 开池第 {BACKTEST_CONFIG.get('vw_cap_pct', 0.80):.0%} 分位"
              f"（最近一月 {cap_lvl.dropna().iloc[-1] / 1e8:.1f} 亿元）")
    return bp_nm, cap_lvl


def _save_parallel_specs(name, factor, fwd_ret, n_groups, ic_series, cap_w, bp_nm, cap_lvl,
                         stats_dir, freq) -> None:
    """#45：在现有输出旁写 `<name>_bpnm_*`（等权）与 `<name>_vwcap_*`（市值加权、截断）。开关关时什么都不做。"""
    if bp_nm is not None:
        save_report(f"{name}_bpnm", group_return(factor, fwd_ret, n_groups=n_groups, bp_mask=bp_nm),
                    ic_series, stats_dir, freq=freq)
    if cap_lvl is not None and cap_w is not None:
        save_report(f"{name}_vwcap", group_return(factor, fwd_ret, n_groups=n_groups, weights=cap_w,
                                                  weight_cap=cap_lvl), ic_series, stats_dir, freq=freq)


def _run_composites(tag, aligned, monthly_ret, fwd_ret, start, ng, freq, save_out, out_dir, img_dir,
                    cap_w, bp_nm, cap_lvl) -> dict:
    """
    等权 / 滚动 ICIR 合成（#51 重构自原步骤 4.4、4.5，逻辑不变）。合成在含预热的全部月份上计算
    （ICIR 权重要前史），分组 / IC / 报告只用 start 起的月份。返回 {标签: (LS 序列, IC 序列)} 供推断表对照行。
    """
    out = {}
    t0 = pd.Timestamp(start)
    jobs = []
    if MULTI_FACTOR_CONFIG.get("run_equal_weight", True):
        jobs.append(("multi_factor_equal", "等权（Equal Weight）", None))
    if MULTI_FACTOR_CONFIG.get("run_icir_weight", True):
        jobs.append(("multi_factor_icir", "滚动 ICIR 权重", "icir"))
    for name, label, kind in jobs:
        print("\n" + "─" * 40)
        print(f"  多因子合成：{label}")
        if kind == "icir":
            print(f"  滚动窗口：{MULTI_FACTOR_CONFIG['icir_window']} 个月")
            w = calc_rolling_icir_weights(aligned, monthly_ret, window=MULTI_FACTOR_CONFIG["icir_window"])
            latest_w = w.dropna(how="all").iloc[-1]
            print("\n  最新一期各因子权重：")
            for fname, wv in latest_w.sort_values(ascending=False).items():
                print(f"    {fname}: {wv:.4f}")
            composite = combine_factors(aligned, weights=w)
        else:
            composite = combine_factors(aligned, weights="equal")
        comp_out = composite.loc[t0:]
        grp = group_return(comp_out, fwd_ret, n_groups=ng)
        ic = calc_ic(comp_out, fwd_ret, method="spearman")
        print_factor_report(name, grp, ic, freq=freq)
        out[f"[合成·{tag}] {name}"] = (grp["LS"], ic)
        if save_out:
            out_dir.mkdir(parents=True, exist_ok=True)
            save_report(name, grp, ic, out_dir, freq=freq)
            if cap_w is not None:
                save_report(f"{name}_vw", group_return(comp_out, fwd_ret, n_groups=ng, weights=cap_w),
                            ic, out_dir, freq=freq)
            _save_parallel_specs(name, comp_out, fwd_ret, ng, ic, cap_w, bp_nm, cap_lvl, out_dir, freq)
            if img_dir is not None:
                plot_nav_curve(name, grp, img_dir, freq=freq, dual_panel=True)
    return out


def _append_composite_inference(stats_dir, comp_rows) -> None:
    """在 _inference_summary.csv 末尾加合成对照行（主口径与敏感性；不属于检验族，不参与 Holm / BH）。"""
    path = stats_dir / "_inference_summary.csv"
    if not comp_rows or not path.exists():
        return
    try:
        from src.backtest.metrics import nw_mean_test
        tab = pd.read_csv(path, index_col=0)
        rows = {}
        for key, (ls, ic) in comp_rows.items():
            a, b = nw_mean_test(ls, 6), nw_mean_test(ic, 6)
            rows[key] = {"in_results": True, "aligned": True, "n_months_ls": a["n"], "ls_mean": a["mean"],
                         "ls_t_nw": a["t"], "ls_p": a["p"], "n_months_ic": b["n"], "ic_mean": b["mean"],
                         "ic_t_nw": b["t"], "ic_p": b["p"], "errors": "合成对照行，不属于检验族"}
        pd.concat([tab, pd.DataFrame.from_dict(rows, orient="index")]).to_csv(path)
    except Exception as e:
        warnings.warn(f"[inference] 合成对照行写入失败：{e}")


def _load_alpha_factors(end) -> tuple:
    """
    #50 α 回归用的因子收益（收益月索引）：CAPM 主口径 = ff3_monthly 的 MKT（全市场 VW 超额收益），
    CAPM 稳健性与 CH-3 = ch3_monthly 的 MKT / SMB / VMG。只取 ≤ 回测截止月的行
    （ff3_monthly 末行可能是未完月）。文件缺失时返回 None 并告警，不中断。
    """
    lim = pd.Timestamp(end).to_period("M").to_timestamp("M") + pd.offsets.MonthEnd(1)   # 最后一个组建月的收益月
    mkt, ch3 = None, None
    try:
        ff = pd.read_csv(INFERENCE_SOURCE_FILES["ff3_monthly"], index_col=0, parse_dates=True)
        mkt = ff["MKT"].loc[:lim].dropna()
    except Exception as e:
        warnings.warn(f"[inference] 读取 ff3_monthly 失败，跳过 CAPM α：{e}")
    try:
        c = pd.read_csv(INFERENCE_SOURCE_FILES["ch3_monthly"], index_col=0, parse_dates=True)
        ch3 = c[["MKT", "SMB", "VMG"]].loc[:lim].dropna()
    except Exception as e:
        warnings.warn(f"[inference] 读取 ch3_monthly 失败，跳过 CH-3 α：{e}")
    return mkt, ch3


def _inference_directions(results, directions, market="A"):
    """
    推断表用的方向（#51 门禁 2）：direction_mode="rolling_ic" 时，方向表里有方向的因子用逐月方向
    （rolling_ic_directions，只用 IC_{≤t−1}，含预热 IC），其余因子不对齐；"static" 时用静态表。
    """
    if market != "A" or MULTI_FACTOR_CONFIG.get("direction_mode", "static") != "rolling_ic":
        return directions
    ic = {f: r["ic_full"] for f, r in results.items() if f in directions and "ic_full" in r}
    if not ic:
        return directions
    return rolling_ic_directions(ic, MULTI_FACTOR_CONFIG.get("direction_min_months", 18))


def _write_inference_summary(results, family, directions, market, end, stats_dir) -> None:
    """单因子显著性汇总（#46 / #50）→ stats_dir/_inference_summary.csv。任何异常只告警，不影响后续步骤。
    主表用 _inference_directions（逐月方向时先构造 LS_aligned 再回归）；逐月方向下另存静态方向版
    `_inference_summary_static_dir.csv` 留档（不作主结果）。"""
    try:
        mkt, ch3 = _load_alpha_factors(end) if market == "A" else (None, None)
        dirs = _inference_directions(results, directions, market)
        tab = single_factor_inference(results, family, dirs, mkt_ff=mkt, ch3=ch3, lags=6)
        path = stats_dir / "_inference_summary.csv"
        tab.to_csv(path)
        if isinstance(dirs, pd.DataFrame):
            single_factor_inference(results, family, directions, mkt_ff=mkt, ch3=ch3, lags=6).to_csv(
                stats_dir / "_inference_summary_static_dir.csv")
        m = tab.attrs["family_size"]
        n_holm = int((tab.get("ls_p_holm") < 0.05).sum()) if "ls_p_holm" in tab else 0
        n_bh = int((tab.get("ls_q_bh") < 0.05).sum()) if "ls_q_bh" in tab else 0
        n_t3 = int(tab["hlz_t3"].fillna(False).astype(bool).sum()) if "hlz_t3" in tab else 0
        print(f"\n  [显著性] 检验族 {m} 个（开跑时冻结；成功 {int(tab['in_results'].sum())} 个），"
              f"等权多空 NW(6)：Holm p<5% {n_holm} 个、BH q<5% {n_bh} 个、|t|>3 {n_t3} 个"
              f"（α 的 p 只作描述，不入族）→ {path.name}")
    except Exception as e:
        warnings.warn(f"[inference] 单因子显著性汇总失败：{e}")


def _run_single_market(
    market: str,
    market_label: str,
    active_flags: dict,
    combine_cfg: dict,
    directions: dict,
    cache_prefix: str,
    start: str,
    end,
    n_groups,          # int 或 list[int]
    freq: int,
    save_out: bool,
    force_recalc: bool,
) -> dict:
    """
    单市场完整回测流程（单因子 + 多因子合成）。

    由 main() 调用，按市场拆开后各自独立运行。
    返回 {factor_name: {"factor": ..., "group_ret": ..., "ic_series": ...}}
    """
    print("=" * 60)
    print(f"  量化因子回测框架  [{market_label}]")
    print(f"  回测区间：{start} ~ {end or '至今'}")
    _gs = _as_list(n_groups)
    print(f"  分组数：{_gs[0]}（主口径）"
          + (f" + {_gs[1:]}（附加报告）" if len(_gs) > 1 else "")
          + f"，频率：{'月度' if freq == 12 else '季度'}")
    print(f"  因子缓存：{'强制重算' if force_recalc else '启用（命中则跳过计算）'}")
    print("=" * 60)

    # 市场专属输出目录（按 market 动态构建，自动创建）
    stats_dir = FACTOR_OUTPUT_DIR / market / "stats"
    img_dir   = FACTOR_OUTPUT_DIR / market / "img"
    stats_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    # S0-15 预热（A 股）：因子、组建池、收益、IC 从 WARMUP_START 起算；报告与评估输出裁到 start
    warm = WARMUP_START if market == "A" else start
    if warm != start:
        print(f"  预热：因子 / 组建池 / 收益 / IC 从 {warm} 起算，输出从 {start} 起")

    # --- 步骤 1：计算月度收益率（全局复用）---
    print(f"\n[Step 1] 计算月度持仓收益率（{market_label}）...")
    try:
        monthly_ret = calc_monthly_returns(start=warm, end=end, market=market)
        print(f"  ✓ 月度收益率矩阵：{monthly_ret.shape}")
        # 组合市值加权的权重（t 月末 A 股市值，与规则 g 同口径；#40）。等权仍为主文件，市值加权另存 `_vw`
        cap_w = formation_weights(start=warm, end=end, market=market)
        # #45 并列报告口径（默认关）：断点掩码与 VW-cap 金额上限，只用 t 月末信息
        try:
            bp_nm, cap_lvl = _prepare_parallel_specs(market, warm, end, cap_w)
        except Exception as e:                                   # 并列口径失败不影响主口径
            warnings.warn(f"[#45] 并列报告口径准备失败，跳过：{e}")
            bp_nm, cap_lvl = None, None
    except Exception as e:
        print(f"  ✗ 月度收益率计算失败：{e}")
        return {}

    # --- 步骤 2：逐因子加载（缓存优先）+ 回测 ---
    active_factors = [name for name, flag in active_flags.items() if flag]
    # 多重检验的族在开跑时冻结 = 全部启用因子（#46，hub 12-11 裁定 FP-R03）：之后失败的因子 p 记缺失，仍计入族大小
    test_family = list(active_factors)
    print(f"\n[Step 2] 共 {len(active_factors)} 个因子待处理：{active_factors}")

    results = {}

    for factor_name in active_factors:
        print(f"\n{'─' * 40}")
        print(f"  因子：{factor_name}")

        func = _get_factor_func(factor_name)
        if func is None:
            print(f"  ✗ 未找到因子函数：{factor_name}")
            continue

        # 非 A 股市场：将 market 绑定到因子函数（partial 不影响 A 股默认调用）
        if market != "A":
            func = functools.partial(func, market=market)

        # 因子加载（缓存优先）
        try:
            with _stage("因子加载/计算"):
                factor_full = _load_factor_cached(
                    factor_name, func, warm, end, force_recalc,
                    cache_prefix=cache_prefix,
                    required_start=(warm if market == "A" else None),
                )
            if factor_full is None or factor_full.empty:
                print(f"  ✗ {factor_name} 返回空 DataFrame，跳过")
                continue
            factor = factor_full.loc[pd.Timestamp(start):]          # 报告 / 分组只用 start 起的月份
        except NotImplementedError as e:
            print(f"  ⚠ {factor_name} 尚未激活：{e}")
            continue
        except Exception as e:
            warnings.warn(f"  ✗ {factor_name} 计算异常：{e}")
            continue

        # 分组回测
        # fwd_ret：下期收益（T月末因子 → 预测 T+1月收益，避免前瞻偏差）
        try:
            fwd_ret   = monthly_ret.shift(-1)
            with _stage("calc_ic"):
                ic_full = calc_ic(factor_full, fwd_ret, method="spearman")   # 含预热：供逐月方向（#51）
                ic_series = ic_full.loc[pd.Timestamp(start):]

            # n_groups 可以是 int 或 list。**首个分组数是主口径**：
            # 它的结果进 results（供多因子合成用）、输出文件不带后缀，
            # 与历史文件名和文档里的记录完全一致。
            # 其余分组数只额外产出一份带 `_gN` 后缀的报告，互不干扰。
            for gi, ng in enumerate(_as_list(n_groups)):
                with _stage("group_return"):
                    grp_ret = group_return(factor, fwd_ret, n_groups=ng)
                suffix  = "" if gi == 0 else f"_g{ng}"

                if gi == 0:
                    results[factor_name] = {
                        "factor":    factor_full,      # 含预热（合成的池内标准化 / ICIR 权重要用前史）
                        "group_ret": grp_ret,          # 输出期（start 起）
                        "ic_series": ic_series,        # 输出期
                        "ic_full":   ic_full,          # 含预热
                    }
                    # 市值加权组收益（#40）无条件计算并保存（#46 FP-R03：推断汇总不依赖 save_output）
                    if cap_w is not None:
                        with _stage("group_return"):
                            results[factor_name]["group_ret_vw"] = group_return(
                                factor, fwd_ret, n_groups=ng, weights=cap_w)

                with _stage("print_report"):
                    print_factor_report(f"{factor_name}{suffix}", grp_ret,
                                        ic_series, freq=freq)

                if save_out:
                    out_name = f"{factor_name}{suffix}"
                    with _stage("save_report"):
                        save_report(out_name, grp_ret, ic_series, stats_dir,
                                    freq=freq)
                        if gi == 0 and cap_w is not None:      # 市值加权口径（#40），同一分组成员
                            save_report(f"{out_name}_vw", results[factor_name]["group_ret_vw"],
                                        ic_series, stats_dir, freq=freq)
                        if gi == 0:                            # #45 并列口径（默认关）
                            _save_parallel_specs(out_name, factor, fwd_ret, ng, ic_series, cap_w,
                                                 bp_nm, cap_lvl, stats_dir, freq)
                    factor_direction = directions.get(factor_name, 1)
                    with _stage("plot_nav_curve"):
                        plot_nav_curve(out_name, grp_ret, img_dir, freq=freq,
                                       direction=factor_direction)

        except Exception as e:
            warnings.warn(f"  ✗ {factor_name} 回测异常：{e}")
            continue

    # --- 步骤 3：单因子汇总 ---
    _print_stage_breakdown()
    print(f"\n{'=' * 60}")
    print(f"  单因子完成！成功处理 {len(results)}/{len(active_factors)} 个因子")
    if results:
        ic_means = {
            name: res["ic_series"].mean()
            for name, res in results.items()
            if not res["ic_series"].dropna().empty
        }
        ic_df = pd.Series(ic_means).sort_values(ascending=False)
        print("\n  各因子 RankIC 均值排名：")
        print(ic_df.to_string())
    print("=" * 60)

    # --- 步骤 3b：单因子显著性汇总（#46 NW t + Holm / BH；#50 CAPM / CH-3 α）---
    # 无条件计算并写出（不依赖 save_output）。只写 _inference_summary.csv，不改其他输出文件。
    _write_inference_summary(results, test_family, directions, market, end, stats_dir)

    # --- 步骤 4：多因子合成打分回测 ---
    if not MULTI_FACTOR_CONFIG.get("run_combine", False):
        print(f"\n{'=' * 60}")
        print("  [Step 4] 多因子合成：已关闭（run_combine=False）")
        print("  单因子回测完成。如需运行合成，将 run_combine 改为 True。")
        print("=" * 60)
        return results

    print(f"\n{'=' * 60}")
    print("  [Step 4] 多因子合成打分模型")
    print("=" * 60)

    # 4.1 从 combine_cfg 中收集参与合成的因子
    combine_names = [f for lst in combine_cfg.values() for f in lst]

    # 校验：必须在 results 中（已跑过单因子）且在 directions 中
    missing = [n for n in combine_names if n not in results]
    if missing:
        print(f"  ⚠ 以下因子不在单因子结果中（未在 FACTOR_FLAGS 中激活或计算失败）：{missing}")
        combine_names = [n for n in combine_names if n in results]

    factors_for_combine = {
        name: results[name]["factor"]
        for name in combine_names
        if name in directions
    }
    active_directions = {
        name: directions[name]
        for name in factors_for_combine
    }

    if len(factors_for_combine) < 2:
        print("  ⚠ 可用因子数不足 2 个，跳过多因子合成")
        return results

    micro_in = [f for f in combine_cfg.get("microstructure", []) if f in factors_for_combine]
    fund_in  = [f for f in combine_cfg.get("fundamental",    []) if f in factors_for_combine]
    print(f"\n  参与合成因子（共 {len(factors_for_combine)} 个）")
    if micro_in:
        print(f"    微观结构（{len(micro_in)}）：{micro_in}")
    if fund_in:
        print(f"    基本面  （{len(fund_in)}）：{fund_in}")

    # 4.2 限定组建日股票池（含预热月份）+ 池内重新去极值 / 标准化（#34）
    print("\n  池内标准化...")
    pool = formation_pool(start=warm, end=end, market=market)
    pooled = restrict_to_pool(factors_for_combine, pool)
    fwd_ret = monthly_ret.shift(-1)
    ic_pool = {n: results[n].get("ic_full", results[n]["ic_series"]) for n in pooled}

    # 4.3 方向（#51）：主口径逐月方向 = sign(过去 IC 扩展均值)，只用 IC_{≤t−1}
    # 港股无预热（IC 从 start 起），逐月方向会让合成起点后移，仍用静态表
    mode = MULTI_FACTOR_CONFIG.get("direction_mode", "static") if market == "A" else "static"
    min_m = MULTI_FACTOR_CONFIG.get("direction_min_months", 18)
    if mode == "rolling_ic":
        # 门禁 1：合成池每个因子在输出起点前（start 前一个月末及以前）至少 min_m 个 IC，否则不进入合成
        cutoff = pd.Timestamp(start) - pd.offsets.MonthEnd(1)
        n_ic = {n: int(ic.loc[:cutoff].notna().sum()) for n, ic in ic_pool.items()}
        bad = {n: k for n, k in n_ic.items() if k < min_m}
        if bad:
            print(f"  ✗ [门禁 1] 以下合成池因子在 {cutoff.date()} 及以前的 IC 不足 {min_m} 个：{bad}")
            print("    （预热未生效或缓存未覆盖预热起点）→ 不进入合成。")
            return results
        print(f"  ✓ [门禁 1] 合成池 {len(n_ic)} 个因子在 {cutoff.date()} 及以前 IC 个数：{min(n_ic.values())}–{max(n_ic.values())}（≥ {min_m}）")

    variants = [("main", mode, min_m, stats_dir)]
    if mode == "rolling_ic":
        sens_dir = stats_dir / "sensitivity_direction"
        for m2 in MULTI_FACTOR_CONFIG.get("direction_min_months_sens", []):
            variants.append((f"min{m2}", "rolling_ic", m2, sens_dir / f"min{m2}"))
        if MULTI_FACTOR_CONFIG.get("direction_sens_static", True):
            variants.append(("static", "static", None, sens_dir / "static"))

    comp_rows = {}
    for tag, vmode, vmin, out_dir in variants:
        print("\n" + "═" * 40)
        print(f"  合成方向口径：{tag}（{'逐月方向，门槛 ' + str(vmin) + ' 个月' if vmode == 'rolling_ic' else 'FACTOR_DIRECTIONS 静态表'}）"
              + ("  ← 主口径" if tag == "main" else "  （敏感性）"))
        dirs = rolling_ic_directions(ic_pool, vmin) if vmode == "rolling_ic" else active_directions
        if tag == "main" and isinstance(dirs, pd.DataFrame):
            dirs.to_csv(stats_dir / "composite_directions.csv")
        aligned = align_factor_directions(pooled, dirs)
        ret_hist = monthly_ret
        if tag == "static" and warm != start:
            # 静态方向敏感性 = 真正复现旧静态口径（S4I-R02）：收益与 IC 历史只从 start 起（ICIR 权重不用预热 IC）。
            # 池内标准化与静态方向逐月独立，先裁剪不影响 start 起的值；EW 与 ICIR 均与改前路径逐位相同（同一因子输入）。
            t0 = pd.Timestamp(start)
            aligned = {k: v.loc[t0:] for k, v in aligned.items()}
            ret_hist = monthly_ret.loc[t0:]
        if MULTI_FACTOR_CONFIG.get("use_orthogonalize", False):
            print("\n  Lowdin 正交化...")
            aligned = lowdin_orthogonalize(aligned)
        comp_rows.update(_run_composites(
            tag, aligned, ret_hist, fwd_ret, start, _as_list(n_groups)[0], freq, save_out,
            out_dir, img_dir if tag == "main" else None, cap_w,
            bp_nm if tag == "main" else None, cap_lvl if tag == "main" else None))

    _append_composite_inference(stats_dir, comp_rows)

    print(f"\n{'=' * 60}")
    print("  多因子合成完成！")
    print("=" * 60)

    return results


DIRECTION_TABLE_PATH = Path(__file__).resolve().parents[1] / "docs" / "reference" / "factor_directions.csv"


def _check_direction_table() -> None:
    """
    方向来源表（#51 补 2）：每个启用因子一行，记方向表值、来源（文献 / 经济先验 / 全样本实证）、依据、
    实证样本区间。这里只核对 table_direction 与 FACTOR_DIRECTIONS 一致；不一致或缺表只告警。
    """
    try:
        t = pd.read_csv(DIRECTION_TABLE_PATH, dtype={"table_direction": "string"})
    except Exception as e:
        warnings.warn(f"[directions] 读取方向来源表失败：{e}")
        return
    tab = {r.factor: int(r.table_direction) for r in t.itertuples() if pd.notna(r.table_direction) and r.table_direction != ""}
    bad = {f: (tab.get(f), FACTOR_DIRECTIONS.get(f)) for f in set(tab) | {k for k in FACTOR_DIRECTIONS if FACTOR_FLAGS.get(k)}
           if tab.get(f) != FACTOR_DIRECTIONS.get(f)}
    if bad:
        warnings.warn(f"[directions] 方向来源表与 FACTOR_DIRECTIONS 不一致（表值, 代码值）：{bad}")
    else:
        print(f"  ✓ 方向来源表自检通过（{len(tab)} 个有方向的因子与 FACTOR_DIRECTIONS 一致）")


def main():
    """
    主入口：按 RUN_A / RUN_HK 开关依次运行各市场回测。

    开关组合说明：
        RUN_A=True,  RUN_HK=False → 只跑 A 股（默认）
        RUN_A=False, RUN_HK=True  → 只跑港股（研究港股时 A 股不计算）
        RUN_A=True,  RUN_HK=True  → A 股 + 港股依次运行
        RUN_A=False, RUN_HK=False → 不运行任何回测（打印提示后退出）
    """
    start        = BACKTEST_CONFIG["start"]
    end          = BACKTEST_CONFIG["end"]
    n_groups     = BACKTEST_CONFIG["n_groups"]
    freq         = BACKTEST_CONFIG["freq"]
    save_out     = BACKTEST_CONFIG["save_output"]
    force_recalc = BACKTEST_CONFIG.get("force_recalc", False)

    # 因子源文件依赖登记自检（FP-R01 / S1Z-R02）：登记了但不存在的源文件明确告警。
    # 缺文件的因子在 _cache_stale_reason 里会判「源文件不存在」并重算，重算时读数据才会真正报错。
    if RUN_A:
        _missing = missing_source_files()
        if _missing:
            for _f, _paths in sorted(_missing.items()):
                warnings.warn(f"[factor_sources] 因子 {_f} 的登记源文件不存在：{[str(x) for x in _paths]}")
        else:
            print("  ✓ 因子源文件依赖登记自检通过（登记文件均存在）")

    # 方向来源表自检（#51）：docs/reference/factor_directions.csv 的 table_direction 须与 FACTOR_DIRECTIONS 一致
    if RUN_A:
        _check_direction_table()

    # 构建待运行市场列表（保持固定顺序：A 股 → 港股）
    markets_to_run = []
    if RUN_A:
        markets_to_run.append(dict(
            market       = "A",
            market_label = "A 股",
            active_flags = FACTOR_FLAGS,
            combine_cfg  = COMBINE_FACTORS,
            directions   = FACTOR_DIRECTIONS,
            cache_prefix = "",
        ))
    if RUN_HK:
        markets_to_run.append(dict(
            market       = "HK",
            market_label = "港股（HK）",
            active_flags = FACTOR_FLAGS_HK,
            combine_cfg  = COMBINE_FACTORS_HK,
            directions   = FACTOR_DIRECTIONS_HK,
            cache_prefix = "hk_",
        ))

    if not markets_to_run:
        print("⚠  RUN_A 和 RUN_HK 均为 False，无市场需要回测，退出。")
        return {}

    all_results = {}
    for mkt in markets_to_run:
        all_results[mkt["market"]] = _run_single_market(
            market       = mkt["market"],
            market_label = mkt["market_label"],
            active_flags = mkt["active_flags"],
            combine_cfg  = mkt["combine_cfg"],
            directions   = mkt["directions"],
            cache_prefix = mkt["cache_prefix"],
            start        = start,
            end          = end,
            n_groups     = n_groups,
            freq         = freq,
            save_out     = save_out,
            force_recalc = force_recalc,
        )

    return all_results


if __name__ == "__main__":
    main()
