# =============================================================================
# config/settings.py
# 全局路径与参数配置
# =============================================================================

from pathlib import Path

# -----------------------------------------------------------------------------
# 项目根目录（本文件位于 src/config/settings.py，故向上三级到 Quant 根）
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent.parent

# -----------------------------------------------------------------------------
# 数据路径
# -----------------------------------------------------------------------------

# 存档（Wind，仅 net_profit；loader 裁剪窗口 2014-01 ~ 2021-03，实际有效记录 2014-04 ~ 2020-10）
ARCHIVE_DATA_DIR = PROJECT_ROOT / "_archive" / "raw_data"

# Database A 股宽表（Choice；财汇 / 聚源字段在 data/vendor/，见下方 DATABASE_FIELD_MAP）
DATABASE_DIR = Path("/Users/louis/MyProjects/Database/data/stock/A")

# Database：港股日度数据（iFinD，2004-01-02 至今）
HK_DATABASE_DIR = Path("/Users/louis/MyProjects/Database/data/stock/HK")

# 行业（用于行业中性化）：聚源 dz_exgindustry「申万行业分类(新)」月末宽表，时点口径，2005 起全覆盖。
# 2026-10-02 替代 Wind h5（_archive/raw_data/FactorLoading_Industry_arch.h5：止于 2021-02、
# 覆盖 76%~97%，且因缺 pytables + 日期格式不匹配从未生效）。生成：jydb_extract.py --what industry_sw
INDUSTRY_PATH = Path("/Users/louis/MyProjects/Database/data/vendor/jydb/industry_sw_jydb.csv")

# 回测结果根目录（与 factors/、backtest/ 等模块平级）
# 实际输出按市场分层：
#   output/A/stats/   → A 股 CSV 统计文件
#   output/A/img/     → A 股净值曲线图
#   output/HK/stats/  → 港股 CSV 统计文件
#   output/HK/img/    → 港股净值曲线图
#   output/cache/     → 因子缓存（共享，不按市场分）
FACTOR_OUTPUT_DIR = PROJECT_ROOT / "output"
FACTOR_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# AF-pricing 因子方法参考路径（不复制代码，仅作来源注释）
AF_PRICING_CODING_DIR = Path("/Users/louis/MyProjects/AF-pricing/Coding")

# -----------------------------------------------------------------------------
# 港股 Database 字段映射
# 数据来源：iFinD，格式 index=日期, columns=股票代码（与 A 股 Database 相同）
# 覆盖：close_adj / open_adj / high_adj / low_adj / volume / amt / turn
# 注意：港股无 A 股的 ST / status / listed_days / PE / PB 等，
#       Universe 过滤仅依赖 close_adj（见 data/universe.py build_investable_mask_hk）
# -----------------------------------------------------------------------------
HK_DATABASE_FIELD_MAP = {
    "close_adj": "close_adj.csv",
    "open_adj":  "open_adj.csv",
    "high_adj":  "high_adj.csv",
    "low_adj":   "low_adj.csv",
    "volume":    "volume.csv",
    "amt":       "amt.csv",
    "turn":      "turn.csv",
}

# 港股仙股过滤：股价低于此值（HKD）的股票剔除（等价于 A 股 ST 剔除）
PENNY_STOCK_PRICE_MIN = 1.0   # HKD

# -----------------------------------------------------------------------------
# 存档数据字段映射
# 原始 CSV 格式：index=股票代码, columns=日期（转置格式）
#
# Archive 来自 Wind；Database 为 Choice（data/stock/A/）+ 财汇 / 聚源（data/vendor/），
# 2005-01-04 起，股票列为时点并集。两源定义与复权算法不同：
#   - 除 net_profit 外不再使用存档，所有字段只读 Database，不拼接。
#   - net_profit 是唯一的存档字段，仅供已关闭的 net_profit_yoy；
#     会计块已有按公告日对齐的同概念因子 ni_gr1（财汇 PIT）。
# -----------------------------------------------------------------------------
ARCHIVE_FIELD_MAP = {
    "net_profit":     "归属母公司净利润.csv",   # 归母净利润（季度），Archive 专属
}

# -----------------------------------------------------------------------------
# Database 字段映射
# Database CSV 格式：index=日期, columns=股票代码（标准格式）
# -----------------------------------------------------------------------------
DATABASE_FIELD_MAP = {
    # 价格（不复权）—— 2026-10-02 起权威来源为财汇 tq_qt_skdailyprice 直接字段（第②级），
    # 替代 Choice 派生（MV/TOTALSHARE，第③级）。全时段单一来源、不拼接；财汇缺格保持 NaN。
    # 见 Database/docs/【登记】指标权威来源.md。生成：python3 src/vendor_caihui_quote.py
    "close":           "../../vendor/caihui/wide/close_caihui.csv",
    "open":            "../../vendor/caihui/wide/open_caihui.csv",
    "high":            "../../vendor/caihui/wide/high_caihui.csv",
    "low":             "../../vendor/caihui/wide/low_caihui.csv",
    "high_adj":        "high_adj.csv",
    "low_adj":         "low_adj.csv",
    # 后复权价格（原为存档专属，现已补入 Database）
    "close_adj":       "close_adj.csv",
    "open_adj":        "open_adj.csv",
    # 交易量
    "volume":          "volume.csv",
    "amt":             "amt.csv",
    "turn":            "turn.csv",
    # 自由流通换手率（聚源 dz_stockperformance.TurnoverRateFreeFloat，%，日度；2026-09-29 接入）
    # 分母 = 自由流通股本（流通股再剔除大股东/高管等长期持股），与 turn 同形、停牌日已置 NaN。
    # 文件在 Database 的供应商隔离区，不在 data/stock/A/，故用相对路径跳出去。
    # 生成：cd ~/MyProjects/Database && python3 src/jydb_extract.py --what turn_ff（需 VPN）
    "turn_ff":         "../../vendor/jydb/turn_ff_jydb.csv",
    # 成交均价 VWAP（= AMOUNT/VOLUME，Choice 全精度；2026-08-18 接入）
    # ★ 这是相对 CRSP / JKP 的独有字段——美国学术库不提供日内 VWAP，
    #   故 close/vwap 偏离、VWAP 口径 Amihud 这类特征在英文文献里罕见。
    "vwap":            "vwap.csv",             # 不复权
    "vwap_adj":        "vwap_adj.csv",         # 后复权
    # 基本面估值（快照）
    "pe_ttm":           "pe_ttm.csv",           # 市盈率 TTM（Choice PETTM）
    # ⚠️ 键名 pe1 是历史遗留：原 Datayes pe1 = 单季年化动态 PE，2026-08-17 改为 Choice PE（静态），
    #    2026-12 再改为聚源 PELYR（静态，最近年报）。
    # S1-R01 方案 Z（核对 docs/【核对】阶段1-数据层.md 第七节；用户 12-11 定）：Choice 静态 PE / PB
    #    在报告期末就切到未公告年报（0–4 个月前视）且历史值多为事后重述；聚源 PELYR 99.2% 在公告日
    #    0–1 个交易日切换、可检测重述样本中 98.4% 为原始值。市值 = 总股本（含 H/B）× A 股价。
    #    残留：83 例早于财汇公告日切换（其中 21 个 g 关股票·月疑 1 日前视，待办 #48 只登记）。
    "pe1":              "../../vendor/jydb/pe_lyr_jydb.csv",   # 聚源 PELYR（静态市盈率，最近年报）
    "pe1_choice":       "pe.csv",               # Choice PE —— 仅作新旧对照，不进任何因子、不进 ML
    # 市盈率（TTM、扣非；财汇 PETTMNPAAEI）→ ep_lsy、CH-3/CH-4 VMG（2026-10-02，替代最新报告期年化口径）
    "pe_ttm_deducted":  "../../vendor/caihui/wide/pe_ttm_deducted_caihui.csv",
    # 市盈率（最新报告期年化、扣非；财汇 PEMRQNPAAEI）——仅作对照，不进因子
    "pe_mrq_deducted":  "../../vendor/caihui/wide/pe_mrq_deducted_caihui.csv",
    # 市净率：聚源 PB（S1-R01 方案 Z）。分母 = **最近一期报告**归母净资产（MRQ，每次定期报告公告日切换），
    #    不是年报；疑似扣除其他权益工具（永续债 / 优先股，未确认）。市值 = 总股本（含 H/B）× A 股价。
    #    注意 FF3 / FF5 builder 自读 Choice pb.csv（不经本映射），框架内 PB 有两个来源。
    "pb":               "../../vendor/jydb/pb_jydb.csv",       # 聚源 PB（MRQ 净资产）
    "pb_choice":        "pb.csv",               # Choice PB（年报口径、含前视）—— 仅作新旧对照，不进任何因子、不进 ML
    # ⚠️ Choice LASTESTDIVIDEND 实为「最近一次分红每股 ÷ 当前股价」，停止分红后一直沿用（2026-10-10 实测），
    #    不是 TTM 股息率。2026-10-11 Louis 决定：数据保留、**不用于任何因子**（原因见 FACTORS.md §14）；
    #    dividend_yield 用下面的财汇滚动口径
    "dividend_ratio":   "dividend_ratio.csv",   # 最近一次分红收益率（Choice LASTESTDIVIDEND，%）——仅存档，不进因子
    # 股息率，滚动 12 个月按除息日（%；不分红记 NULL）→ dividend_yield。
    # 2026-10-12 起改用聚源 dz_dindicesforvaluation.DividendRatio（Louis 决定）：与财汇 LYDY 同口径（2010 起截面秩相关 0.997），
    # 但财汇 2007–2009 大量漏记（2007 有值 32% vs 聚源 48%，漏记格两家分红明细均显示有分红），补 0 规则会把漏记变成「不分红」。
    # 财汇版（dividend_ttm_caihui）保留，仅作印证。
    "dividend_ttm":        "../../vendor/jydb/dividend_ratio_ttm_jydb.csv",
    "dividend_ttm_caihui": "../../vendor/caihui/wide/dividend_yield_ttm_caihui.csv",
    # ── 聚源估值表新口径（dz_dindicesforvaluation，2026-10-10 接入；隐含市值 = market_value 口径）──
    # 口径与选取见 Database/docs/【登记】指标权威来源.md §四、Quant/docs/【方案】聚源估值新口径候选因子.md
    # 生成：cd ~/MyProjects/Database && python3 src/jydb_extract.py --what valuation（需 VPN）
    "pe_fwd_hist":      "../../vendor/jydb/pe_fwd_hist_jydb.csv",        # 动态 PE（历史季节占比外推）
    "pcf_ocf_fwd_hist": "../../vendor/jydb/pcf_ocf_fwd_hist_jydb.csv",   # 动态市现率（经营现金流）
    "pcf_ncf_ttm":      "../../vendor/jydb/pcf_ncf_ttm_jydb.csv",        # 市现率（现金净增加额，TTM）
    "pe_to_rev_cagr3y": "../../vendor/jydb/pe_to_rev_cagr3y_jydb.csv",   # PE TTM ÷ 营收三年复合增速
    "pe_ttm_jydb":      "../../vendor/jydb/pe_ttm_jydb.csv",             # 聚源 PE（TTM）——**只用于** pe_rev_cagr3y 的符号过滤（核对 S3-Q21），不进任何因子本身
    "dividend_cal_lyr": "../../vendor/jydb/dividend_ratio_cal_lyr_jydb.csv",  # 股息率：上一日历年按除息日（%，不分红记 0）
    "ps_ttm":           "ps_ttm.csv",           # 市销率 TTM（Choice PSTTM）
    # 企业价值：聚源 EnterpriseValueN / EVToEBITDA（2026-12-11 起，待办 #44；核对 docs/【核对】阶段1-数据层.md 第十节）。
    #   Choice EV2 / EVTOEBITDA 在季末 / 年末就切到未公告报表（S1-Q03）。聚源净负债、EBITDA 按公告日切换。
    #   口径：EV = 公司总市值（A 股 × A 股价 + H / B 股 × 各自股价）+ 净负债（剔除货币资金）；负债范围与财汇
    #   「短期借款 + 长期借款」不同（科目未确认）；EBITDA = 最近年报（非 TTM）；2007–2009 约 300 只股票净负债
    #   随股价漂移（非前视，原因未确认）；EVToEBITDA 缺失以金融股为主（无 EBITDA）。
    "ev2":              "../../vendor/jydb/ev_excl_cash_jydb.csv",  # 聚源 EnterpriseValueN（元）
    "ev_ebitda":        "../../vendor/jydb/ev_to_ebitda_jydb.csv",  # 聚源 EVToEBITDA（EBITDA 为最近年报）
    "ev2_choice":       "ev2.csv",              # Choice EV2 —— 仅作新旧对照，不进任何因子、不进 ML
    "ev_ebitda_choice": "ev_ebitda.csv",        # Choice EVTOEBITDA —— 仅作新旧对照，不进任何因子、不进 ML
    "est_pe_ftm":       "est_pe_ftm.csv",       # 预测市盈率（未来12月），覆盖约 51%
    "est_peg":          "est_peg.csv",          # 预测 PEG，覆盖约 51%
    # 市值（三个相似但不同的指标，用途见登记表）
    "market_value":     "market_value.csv",     # 总市值（含 H/B 股，按 A 股价；Choice MV）→ size、市值分母因子
    # 流通市值：2026-10-02 起财汇 tq_sk_finindic.NEGOTIABLEMV（第②级），替代 Choice 派生 D3
    "neg_market_value": "../../vendor/caihui/wide/neg_market_value_caihui.csv",  # → 中性化、size2、FF3
    # A 股市值（含限售股）：财汇 tq_sk_finindic.TOTMKTCAP（第②级）→ 规则 g、LSY 复现、CH-3/CH-4
    "a_market_value":   "../../vendor/caihui/wide/a_market_value_caihui.csv",
    # 股票池过滤（原为存档专属，现已补入 Database）
    # Database 中字段名与存档不同，此处统一映射
    "is_st":            "st.csv",               # 1=ST，0=正常
    "trade_status":     "status.csv",           # 1=正常交易，0=停牌（与存档字符串格式不同）
    "listing_days":     "listed_days.csv",      # 上市至今交易日数
    "float_shares":     "float_shares.csv",     # 流通股本（Choice LIQSHARE；2026-10-02 由 free_float_shares 改名）
    "total_shares":     "total_shares.csv",     # 总股本（含 H/B 股，Choice TOTALSHARE；2026-10-02 新增）
}

# -----------------------------------------------------------------------------
# 时间范围
# -----------------------------------------------------------------------------
HIST_START = "2014-01-01"   # 存档 net_profit 的 loader 裁剪窗口起点（实际有效记录 2014-04 起）
HIST_END   = "2021-03-31"   # 存档 net_profit 的 loader 裁剪窗口终点（实际有效记录止于 2020-10）
DB_START   = "2005-01-04"   # Database 数据起始
# ⚠️ 2026-08 数据源变更：A 股已 100% 迁至 Choice，Datayes 于 2026-08-17 完全退场。
#    起点由 2003-01-02 改为 2005-01-04，股票列由 6077 改为 5861（时点并集）。
#    当前形状 5250 × 5861，覆盖 2005-01-04 ~ 2026-08-14，全部 29 个字段口径一致。
#    以 .sources.json 为准，不要以本注释为准——核实方法是直接读各 CSV 末行日期。
#    详见 Database/docs/【主文档】框架全景记录与Choice迁移方案.md

# -----------------------------------------------------------------------------
# 股票池过滤参数
# -----------------------------------------------------------------------------
IPO_FILTER_DAYS          = 60    # 新股过滤：上市不足 N 个交易日的股票排除
MIN_ROLLING_VALID_DAYS   = 10    # 截面回归最少样本（base.py 中性化）；volatility_30（已停用）。日频窗口门槛见下「窗口规范」
# ↑ 以上两项只用于**逐日**清洗掩码 build_investable_mask(freq="D")（因子计算输入）。
#   组建日（t 月末）的股票池由下面的 FORMATION_CONFIG 决定（2026-10-01 起与文献对齐）。

# -----------------------------------------------------------------------------
# 组建日股票池（t 月末）—— 与 LSY 2019 / HQZ / 顾明等对齐，见 docs/【方法】回测口径与文献对齐.md
# -----------------------------------------------------------------------------
# 规则 → 依据：
#   sample              a  样本：lsy = 60/00/30；lsy_star = + 科创板 688/689；all = + 北交所     LSY
#   trading_on_formation b  t 月最后交易日有成交（status=1）                                       HQZ
#   min_trade_days_month c  t 月成交天数 ≥ min(15, t 月全市场交易日数)                               LSY
#                           （2026-12-10 Louis 定：2026-02 仅 14 个交易日，固定 15 会使整月池为空）
#   min_trade_days_12m   c  过去 12 个月成交天数 ≥ 120                                              LSY
#   min_listed_months    d  上市满 N 个月（日历，list_date + N 月 ≤ t）                              LSY、HQZ
#   exclude_st           e  t 月最后交易日 ST / *ST 剔除                                            顾明等
#   exclude_delist_period f t 月末处于待退市（退市整理期）剔除                                      顾明等
#   exclude_bottom_size  g  t 月末 A 股市值最小 bottom_size_pct 剔除（布尔开关）                   LSY、HQZ
#   bottom_size_pct         剔除比例，默认 0.30
#                           市值 = a_market_value（财汇 tq_sk_finindic.TOTMKTCAP，A 股市值含限售股，
#                           与 LSY 口径一致；2026-10-02 Louis 决定）
#                           排序范围：所选样本内当月有市值的全部股票
#                           ★ 主框架默认关闭：被剔除的小市值股票的收益同样重要（2026-10-02 Louis 决定）；
#                             LSY 复现、CH-3/CH-4 构建时显式打开
#   exclude_duplicate_codes h  同一公司重复代码剔除旧码（2026-10-20 Louis 决定，Database TODO 5v）：
#                           Choice 代码变更后把历史挂到新码、旧码也保留 → 同一公司两列、数据相同。
#                           按 Database 证券事件表（代码变更、历史并入继任代码的吸收合并），
#                           在新码当日也在截面的月份剔除旧码。转板按新股处理、600018 不处理（同日决定）
FORMATION_CONFIG = {
    "sample":                "lsy",
    "trading_on_formation":  True,
    "min_trade_days_month":  15,
    "min_trade_days_12m":    120,
    "min_listed_months":     6,
    "exclude_st":            True,
    "exclude_delist_period": True,
    "exclude_bottom_size":   False,
    "bottom_size_pct":       0.30,
    "exclude_duplicate_codes": True,
}

# 组建日股票池所需的 Database 侧数据
STOCKS_LIST_PATH    = Path("/Users/louis/MyProjects/Database/data/stocks_list/A.csv")          # 证券主表（list_date）
DELIST_PERIOD_PATH  = Path("/Users/louis/MyProjects/Database/data/stock/A_monthly/delist_period.csv")   # 待退市月末名单（Choice sector 001026）
STOCK_EVENTS_PATH   = Path("/Users/louis/MyProjects/Database/data/stocks_list/A_events.csv")   # 证券事件表（规则 h）

# -----------------------------------------------------------------------------
# 因子计算参数
# -----------------------------------------------------------------------------

# ── 窗口规范（B-柔性，2026-12-12 用户定；docs/【核对】阶段3-因子.md 第七节 7.1）──────────────
# 日频窗口按 A 股交易日固定长度（「n 个月」的 A 股等价：月均 20.2、年均 243 个交易日），
# 最少有效观测沿用 JKP 绝对数（main.sas:154-160：1 / 6 / 12 个月 ≥ 15 / 60 / 120；3 个月按 75% 取 45）。
# 窗口终点统一为当月最后交易日（to_monthly(..., "eom")，该日不够门槛即为空，不回退到月内更早日）。
# 键名不随长度改（rvol_21 现为 20 日、prc_high_252 现为 240 日等，同 JKP 用 _21d / _252d 标日历月）。
WIN_1M, WIN_3M, WIN_6M, WIN_12M = 20, 60, 120, 240
MIN_OBS_1M, MIN_OBS_3M, MIN_OBS_6M, MIN_OBS_12M = 15, 45, 60, 120
# 例外（按指标语义）：
REVERSAL_END_MIN_OBS     = 10    # reversal_20 两端价格各自窗口有效日 ≥ 10（两点价格比，不是 20 日统计量；
                                 # 提到 15 时 2015-08 组建池覆盖 95.4% → 85.6%，agy 实测）
CS_SPREAD_MIN_EST        = 11    # cs_spread 20 日内两日估计 ≥ 11（JKP bidask_hl：char_macros.sas:284 count > 10，main.sas:152）
# roll_spread：20 日内有效收益 ≥ MIN_OBS_1M(=15)，即相邻配对 ≥ 14

# 微观结构因子
REVERSAL_WINDOW          = WIN_1M  # 短期反转因子回看窗口（交易日）
MOMENTUM_LONG            = 12    # 中期动量因子长端（月）
MOMENTUM_SKIP            = 1     # 中期动量因子跳过最近 N 月（避免短期反转）
TURNOVER_WINDOW          = WIN_1M  # 换手率滚动窗口（交易日）
# amihud / amihud_neutral：120 交易日、≥ 60、不滞后（JKP ami_126d，market_chars.sas:601-607；2026-12-12 用户定，
# 推翻 M9「维持 3 个月 + 滞后 1 个月」）。原常量 AMIHUD_WINDOW_MONTHS / AMIHUD_LAG_MONTHS 已删。
ILLIQ_SCALE              = 1e5   # Amihud 缩放系数（成交额已换算为百万元后使用）
VOLATILITY_WINDOW        = 30    # 短期波动率窗口（交易日）
# 复牌首日收益（核对 M1，2026-12-11 hub 裁定）：日收益只在有成交日算、分母为上一个有成交日收盘。
# 单股统计量（volatility_30 / amihud / amihud_zero_adj / roll_spread / overnight_ret）默认保留复牌首日
# （CRSP / JKP 口径；该收益可能是多日累计）。设为整数 N 时，停牌 > N 个交易日后的复牌首日置空（敏感性，默认关）。
RESUME_RETURN_MAX_GAP: "int | None" = None

# 需要额外数据的复杂因子（FF3 / 市场收益率序列）
CAPM_BETA_WINDOW         = WIN_12M # CAPM Beta 滚动窗口（交易日，12 个月）
MIN_STOCK_OBS            = MIN_OBS_12M  # 12 个月窗口的个股最少有效日（capm_beta、FF3 三 β、rvol_252 等；核对 M11）
FF3_BETA_WINDOW          = WIN_12M # FF3 三 β（ff3_betas / beta_smb / beta_hml）滚动窗口（交易日；2026-12-12 起，原为 12 个日历月）
IVOL_WINDOW              = WIN_1M  # ivol：FF3 残差 20 交易日、≥ 15（JKP ivol_ff3_21d / AHXZ 2006；2026-12-12 用户定，原与三 β 同为 12 个月）
PS_GAMMA_MIN_OBS         = MIN_OBS_1M  # Pastor-Stambaugh Gamma：20 日窗口最少观测（2026-12-12 起，原为当月 ≥ 10）
PS_BETA_WINDOW_MONTHS    = 36    # PS Liquidity Beta 滚动窗口（月）
AP_BETA_WINDOW_MONTHS    = 36    # Acharya-Pedersen Beta 滚动窗口（月）
AP_C1, AP_C2, AP_C3      = 0.25, 0.30, 60.0  # AP illiquidity cost 参数。C3=60 沿用参照实现 factorcal.py
                                             # （AP 2005 原文美股为 30，参照实现因 A 股 P^M 增长更快上调为 60）
LIQ_AR_MIN_MONTHS        = 24    # PS / AP 市场流动性 AR 的扩展窗口最少月数（只用 ≤ t，核对 M6 / M7）

# 基本面因子
PB_NEUTRALIZE_SIZE       = True  # PB 是否做市值中性化
PB_NEUTRALIZE_INDUSTRY   = True  # PB 是否做行业中性化
NP_YOY_LAG_QUARTERS      = 3     # 净利润同比增速滞后季度数（财报披露延迟）

# 换手率中性化
TURN_NEUTRALIZE_SIZE     = True  # 换手率做市值中性化

# -----------------------------------------------------------------------------
# 价格复权选择（影响所有基于价格收益率的因子）
# True  = 后复权：close_adj / open_adj（默认，避免除权日收益失真）
# False = 不复权：close / open（如需对比或复现特定文献时使用）
#
# 不受此开关影响的因子（有固定原因）：
#   amihud     → 始终用 close_adj（日度收益率必须复权）
#   cs_spread  → 始终用 high_adj / low_adj（跨日价格比较必须复权）
#   turnover_20→ 市值计算用 close（不复权，代表当日真实市值）
# -----------------------------------------------------------------------------
USE_ADJ_PRICE            = True  # ← 修改此处切换价格来源
