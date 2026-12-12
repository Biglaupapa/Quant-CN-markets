# =============================================================================
# config/factor_sources.py
# 因子 → 源文件登记（缓存新鲜度的依赖检查；方案 docs/【方案】框架优化 2026-12.md §1.2，
# hub 12-11 裁定 FP-R01 / S1Z-R01，S0-06）
#
# 为什么需要：main._cache_stale_reason 原来只比较 Database/data/stock/A/*.csv 的最新 mtime。
# 读 data/vendor/（财汇、聚源）、data/factors/ff3_daily.csv、data/mappings/ 等的因子，
# 源文件更新后缓存不会失效，会静默沿用旧值。
#
# 两张表：
#   - FACTOR_SOURCE_FIELDS：因子 → 它经 loader 读的字段名。字段经 settings.DATABASE_FIELD_MAP
#     解析成文件路径，与 loader 用同一张映射——换映射（如 S1-R01 方案 Z、#44 EV 换聚源）时登记自动跟着变。
#   - FACTOR_EXTRA_FILES：因子 → 不经 loader 直接读的文件（相对 Database/data/）：会计 PIT 面板、
#     财汇利润表（SUE）、security_map（SUE 的 accounting.py 模块级读取）、申万行业（行业中性化）、ff3_daily。
#
# 覆盖范围：FACTOR_FLAGS 里全部启用的 A 股因子（116 个，2026-12-11）。表的内容由
# `python scripts/check_factor_sources.py --emit` 按实际读取追踪生成，再人工核对：
#   - 新增 / 修改因子后必须重跑该脚本；它会列出「读了但未登记」的源（必须为空）和「登记了但没读到」的源。
#   - 未登记的因子只用 main 里原有的判据（data/stock/A 目录 mtime + 缓存末行），行为与改前相同。
# 字段也登记了 data/stock/A/ 下的（如 close_adj），原判据已覆盖，列上是为了登记完整、便于核对。
# =============================================================================

from __future__ import annotations

from pathlib import Path

from src.config.settings import DATABASE_DIR, DATABASE_FIELD_MAP

DB_DATA = Path("/Users/louis/MyProjects/Database/data")   # FACTOR_EXTRA_FILES 的相对路径基准

# 逐日清洗掩码 build_investable_mask(freq="D") 读的字段
_INV = ["trade_status", "is_st", "listing_days"]
_IND = ["vendor/jydb/industry_sw_jydb.csv"]       # 申万一级（时点）：会计因子的市值 + 行业中性化
_FF3D = ["factors/ff3_daily.csv"]                 # ff3_builder 派生产物：β / IVOL / PS 类
# 2026-12-11（核对 M1）：β / IVOL / PS / AP 类改用有成交日收益，新增读 trade_status
# 2026-12-11（核对 K1–K11）：会计块 10 个因子的 PIT 依赖按改后代码重登（check_factor_sources.py --only 追踪生成）


def _pit(field: str, *kinds: str) -> list[str]:
    """会计 PIT 面板文件：vendor/caihui/pit/<字段>__<cur|py_ann|py_same>.csv"""
    return [f"vendor/caihui/pit/{field}__{k}.csv" for k in kinds]


FACTOR_SOURCE_FIELDS: dict[str, list[str]] = {
    'reversal_20': ['close_adj'] + _INV,
    'momentum_12_1': ['close_adj'] + _INV,
    'turnover_20': ['turn'] + _INV,
    'turnover_20_neutral': ['neg_market_value', 'turn'] + _INV,
    'turnover_20_ff': ['turn_ff'] + _INV,
    'turnover_20_ff_neutral': ['neg_market_value', 'turn_ff'] + _INV,
    'amihud': ['amt', 'close_adj'] + _INV,
    'amihud_neutral': ['amt', 'close_adj', 'neg_market_value'] + _INV,
    'amihud_zero_adj': ['close_adj', 'volume'] + _INV,
    'amihud_zero_adj_neutral': ['close_adj', 'neg_market_value', 'volume'] + _INV,
    'cs_spread': ['high_adj', 'low_adj'] + _INV,
    'roll_spread': ['close_adj'] + _INV,
    'overnight_ret': ['close_adj', 'open_adj'] + _INV,
    'volatility_30': ['close_adj'] + _INV,
    'pb': ['pb'] + _INV,
    'bm': ['pb'] + _INV,
    'pe_ttm': ['pe_ttm'] + _INV,
    'pe1': ['pe1'] + _INV,
    'dividend_yield': ['dividend_ttm', 'pcf_ncf_ttm'] + _INV,
    'ep_fwd_hist': ['pe_fwd_hist'] + _INV,
    'cfp_fwd_hist': ['pcf_ocf_fwd_hist'] + _INV,
    'ncfp_ttm': ['pcf_ncf_ttm'] + _INV,
    'pe_rev_cagr3y': ['pe_to_rev_cagr3y', 'pe_ttm_jydb'] + _INV,   # pe_ttm_jydb 只用于符号过滤（S3-Q21）
    'dy_cal_lyr': ['dividend_cal_lyr'] + _INV,
    'ps_ttm': ['ps_ttm'] + _INV,
    'ev_ebitda': ['ev_ebitda'] + _INV,
    'est_pe_ftm': ['est_pe_ftm'] + _INV,
    'est_peg': ['est_peg', 'est_pe_ftm'] + _INV,   # est_pe_ftm 只用于符号过滤（核对 S3-Q22）
    'ev2_neutral': ['ev2', 'neg_market_value'] + _INV,
    'size': ['market_value'] + _INV,
    'size2': ['neg_market_value'] + _INV,
    'ivol': ['close_adj'] + _INV,
    'ff3_betas': ['close_adj'] + _INV,
    'beta_smb': ['close_adj'] + _INV,
    'beta_hml': ['close_adj'] + _INV,
    'capm_beta': ['close_adj'] + _INV,
    'ps_gamma': ['amt', 'close_adj'] + _INV,
    'ps_liq_beta': ['amt', 'close_adj', 'neg_market_value'] + _INV,
    'ap_beta1': ['amt', 'close_adj', 'neg_market_value'] + _INV,
    'ap_beta2': ['amt', 'close_adj', 'neg_market_value'] + _INV,
    'ap_beta3': ['amt', 'close_adj', 'neg_market_value'] + _INV,
    'ap_beta4': ['amt', 'close_adj', 'neg_market_value'] + _INV,
    'ap_beta5': ['amt', 'close_adj', 'neg_market_value'] + _INV,
    'ret_2_1': ['close_adj'] + _INV,
    'ret_3_1': ['close_adj'] + _INV,
    'ret_6_1': ['close_adj'] + _INV,
    'ret_6_0': ['close_adj'] + _INV,
    'ret_9_1': ['close_adj'] + _INV,
    'ret_12_7': ['close_adj'] + _INV,
    'ret_36_13': ['close_adj'] + _INV,
    'ret_60_12': ['close_adj'] + _INV,
    'resff3_12_1': ['close_adj'] + _INV,
    'resff3_6_1': ['close_adj'] + _INV,
    'seasonality': ['close_adj'] + _INV,
    'prc_high_252': ['close_adj'] + _INV,
    'rvol_21': ['close_adj'] + _INV,
    'rvol_252': ['close_adj'] + _INV,
    'rmax1_21': ['close_adj'] + _INV,
    'rmax5_21': ['close_adj'] + _INV,
    'skew_21': ['close_adj'] + _INV,
    'zero_trades_252': ['turn'] + _INV,
    'dolvol_126': ['amt'] + _INV,
    'turn_std_21': ['turn'] + _INV,
    'close_vwap_dev': ['close_adj', 'vwap_adj'] + _INV,
    'amihud_vwap': ['amt', 'vwap_adj'] + _INV,
    'high_low_range': ['close_adj', 'high_adj', 'low_adj'] + _INV,
    'age': _INV,
    'ep': ['pe_ttm'] + _INV,
    'ep_lsy': ['pe_ttm_deducted'] + _INV,
    'sp': ['ps_ttm'] + _INV,
    'pb_chg_12': ['pb'] + _INV,
    'ni_be': ['neg_market_value'] + _INV,
    'ni_at': ['neg_market_value'] + _INV,
    'ope_be': ['neg_market_value'] + _INV,
    'ebit_sale': ['neg_market_value'] + _INV,
    'gp_at': ['neg_market_value'] + _INV,
    'netmargin': ['neg_market_value'] + _INV,
    'pi_nix': ['neg_market_value'] + _INV,
    'oaccruals_at': ['neg_market_value'] + _INV,
    'oaccruals_ni': ['neg_market_value'] + _INV,
    'ocf_at': ['neg_market_value'] + _INV,
    'ocf_debt': ['neg_market_value'] + _INV,
    'ocf_ni': ['neg_market_value'] + _INV,
    'at_gr1': ['neg_market_value'] + _INV,
    'be_gr1a': ['neg_market_value'] + _INV,
    'sale_gr1': ['neg_market_value'] + _INV,
    'ni_gr1': ['neg_market_value'] + _INV,
    'inv_gr1a': ['neg_market_value'] + _INV,
    'rec_gr1a': ['neg_market_value'] + _INV,
    'cash_gr1a': ['neg_market_value'] + _INV,
    'lt_gr1': ['neg_market_value'] + _INV,
    'debtlt_gr1a': ['neg_market_value'] + _INV,
    'tax_gr1a': ['neg_market_value'] + _INV,
    'capx_gr1a': ['neg_market_value'] + _INV,
    'capx_at': ['neg_market_value'] + _INV,
    'lev': ['neg_market_value'] + _INV,
    'ca_cl': ['neg_market_value'] + _INV,
    'caliq_cl': ['neg_market_value'] + _INV,
    'cash_at': ['neg_market_value'] + _INV,
    'noa_at': ['neg_market_value'] + _INV,
    'sale_at': ['neg_market_value'] + _INV,
    'inv_turnover': ['neg_market_value'] + _INV,
    'sale_rec': ['neg_market_value'] + _INV,
    'rd_sale': ['neg_market_value'] + _INV,
    'rd_at': ['neg_market_value'] + _INV,
    'niq_su': _INV,
    'saleq_su': _INV,
    'ni_inc8q': _INV,
    'f_score': ['total_shares'] + _INV,
    'qmj_prof': _INV,
    'capex_abn': ['neg_market_value'] + _INV,
    'dsale_dinv': ['neg_market_value'] + _INV,
    'dsale_drec': ['neg_market_value'] + _INV,
    'dsale_dsga': ['neg_market_value'] + _INV,
    'cfp': ['market_value'] + _INV,
    'fcf_me': ['market_value'] + _INV,
    'debt_me': ['market_value'] + _INV,
    'netdebt_me': ['market_value'] + _INV,
    'rd_me': ['market_value'] + _INV,
}

FACTOR_EXTRA_FILES: dict[str, list[str]] = {
    'ivol': _FF3D,
    'resff3_12_1': ['factors/ff3_monthly.csv'],   # 月度 FF3（ff3_builder 派生）
    'resff3_6_1': ['factors/ff3_monthly.csv'],
    'ff3_betas': _FF3D,
    'beta_smb': _FF3D,
    'beta_hml': _FF3D,
    'capm_beta': _FF3D,
    'ps_gamma': _FF3D,
    'ps_liq_beta': _FF3D,
    'ni_be': _pit('PARENETP', 'cur', 'py_ann', 'py_same') + _pit('PARESHARRIGH', 'cur') + _IND,
    'ni_at': _pit('NETPROFIT', 'cur', 'py_ann', 'py_same') + _pit('TOTASSET', 'cur') + _IND,
    'ope_be': _pit('PARESHARRIGH', 'cur') + _pit('PERPROFIT', 'cur', 'py_ann', 'py_same') + _IND,
    'ebit_sale': _pit('BIZINCO', 'cur', 'py_ann', 'py_same') + _pit('FINEXPE', 'cur', 'py_ann', 'py_same') + _pit('TOTPROFIT', 'cur', 'py_ann', 'py_same') + _IND,
    'gp_at': _pit('BIZCOST', 'cur', 'py_ann', 'py_same') + _pit('BIZINCO', 'cur', 'py_ann', 'py_same') + _pit('TOTASSET', 'cur') + _IND,
    'netmargin': _pit('BIZINCO', 'cur', 'py_ann', 'py_same') + _pit('PARENETP', 'cur', 'py_ann', 'py_same') + _IND,
    'pi_nix': _pit('NETPROFIT', 'cur', 'py_ann', 'py_same') + _pit('TOTPROFIT', 'cur', 'py_ann', 'py_same') + _IND,
    'oaccruals_at': _pit('MANANETR', 'cur', 'py_ann', 'py_same') + _pit('NETPROFIT', 'cur', 'py_ann', 'py_same') + _pit('TOTASSET', 'cur') + _IND,
    'oaccruals_ni': _pit('MANANETR', 'cur', 'py_ann', 'py_same') + _pit('NETPROFIT', 'cur', 'py_ann', 'py_same') + _IND,
    'ocf_at': _pit('MANANETR', 'cur', 'py_ann', 'py_same') + _pit('TOTASSET', 'cur') + _IND,
    'ocf_debt': _pit('MANANETR', 'cur', 'py_ann', 'py_same') + _pit('TOTLIAB', 'cur') + _IND,
    'ocf_ni': _pit('MANANETR', 'cur', 'py_ann', 'py_same') + _pit('PARENETP', 'cur', 'py_ann', 'py_same') + _IND,
    'at_gr1': _pit('TOTASSET', 'cur', 'py_same') + _IND,
    'be_gr1a': _pit('PARESHARRIGH', 'cur', 'py_same') + _pit('TOTASSET', 'cur') + _IND,
    'sale_gr1': _pit('BIZINCO', 'cur', 'py_ann', 'py_same') + _IND,
    'ni_gr1': _pit('PARENETP', 'cur', 'py_ann', 'py_same') + _IND,
    'inv_gr1a': _pit('INVE', 'cur', 'py_same') + _pit('TOTASSET', 'cur', 'py_same') + _IND,
    'rec_gr1a': _pit('ACCORECE', 'cur', 'py_same') + _pit('TOTASSET', 'cur', 'py_same') + _IND,
    'cash_gr1a': _pit('CURFDS', 'cur', 'py_same') + _pit('TOTASSET', 'cur') + _IND,
    'lt_gr1': _pit('TOTLIAB', 'cur', 'py_same') + _IND,
    'debtlt_gr1a': _pit('LONGBORR', 'cur', 'py_same') + _pit('TOTASSET', 'cur', 'py_same') + _IND,
    'tax_gr1a': _pit('INCOTAXEXPE', 'cur', 'py_ann', 'py_same') + _pit('TOTASSET', 'cur') + _IND,
    'capx_gr1a': _pit('ACQUASSETCASH', 'cur', 'py_ann', 'py_same') + _pit('TOTASSET', 'cur', 'py_ann', 'py_same') + _IND,
    'capx_at': _pit('ACQUASSETCASH', 'cur', 'py_ann', 'py_same') + _pit('TOTASSET', 'cur') + _IND,
    'lev': _pit('TOTASSET', 'cur') + _pit('TOTLIAB', 'cur') + _IND,
    'ca_cl': _pit('TOTALCURRLIAB', 'cur') + _pit('TOTCURRASSET', 'cur') + _IND,
    'caliq_cl': _pit('INVE', 'cur') + _pit('TOTALCURRLIAB', 'cur') + _pit('TOTCURRASSET', 'cur') + _pit('TOTASSET', 'cur') + _IND,
    'cash_at': _pit('CURFDS', 'cur') + _pit('TOTASSET', 'cur') + _IND,
    'noa_at': _pit('CURFDS', 'cur') + _pit('LONGBORR', 'cur') + _pit('SHORTTERMBORR', 'cur') + _pit('TOTASSET', 'cur', 'py_same') + _pit('TOTLIAB', 'cur') + _IND,
    'sale_at': _pit('BIZINCO', 'cur', 'py_ann', 'py_same') + _pit('TOTASSET', 'cur', 'py_same') + _IND,
    'inv_turnover': _pit('BIZCOST', 'cur', 'py_ann', 'py_same') + _pit('INVE', 'cur', 'py_same') + _IND,
    'sale_rec': _pit('ACCORECE', 'cur', 'py_same') + _pit('BIZINCO', 'cur', 'py_ann', 'py_same') + _IND,
    'rd_sale': _pit('BIZINCO', 'cur', 'py_ann', 'py_same') + _pit('DEVEEXPE', 'cur', 'py_ann', 'py_same') + _IND,
    'rd_at': _pit('DEVEEXPE', 'cur', 'py_ann', 'py_same') + _pit('TOTASSET', 'cur') + _IND,
    'niq_su': ['mappings/security_map.csv'] + ['vendor/caihui/income_stmt_caihui.csv', 'vendor/caihui/balance_sheet_caihui.csv', 'vendor/caihui/cashflow_stmt_caihui.csv'] + ['vendor/caihui/pit/_meta__enddate.csv'],   # 三表：统一公告日（S3-A303 a）
    'saleq_su': ['mappings/security_map.csv'] + ['vendor/caihui/income_stmt_caihui.csv', 'vendor/caihui/balance_sheet_caihui.csv', 'vendor/caihui/cashflow_stmt_caihui.csv'] + ['vendor/caihui/pit/_meta__enddate.csv'],   # 三表：统一公告日（S3-A303 a）
    'ni_inc8q': ['mappings/security_map.csv'] + ['vendor/caihui/income_stmt_caihui.csv', 'vendor/caihui/balance_sheet_caihui.csv', 'vendor/caihui/cashflow_stmt_caihui.csv'] + ['vendor/caihui/pit/_meta__enddate.csv'],   # 三表：统一公告日（S3-A303 a）
    'f_score': _pit('BIZCOST', 'cur', 'py_ann', 'py_same') + _pit('BIZINCO', 'cur', 'py_ann', 'py_same') + _pit('LONGBORR', 'cur', 'py_same') + _pit('MANANETR', 'cur', 'py_ann', 'py_same') + _pit('PARENETP', 'cur', 'py_ann', 'py_same') + _pit('TOTALCURRLIAB', 'cur', 'py_same') + _pit('TOTASSET', 'cur', 'py_same') + _pit('TOTCURRASSET', 'cur', 'py_same'),
    'qmj_prof': _pit('BIZCOST', 'cur', 'py_ann', 'py_same') + _pit('BIZINCO', 'cur', 'py_ann', 'py_same') + _pit('MANANETR', 'cur', 'py_ann', 'py_same') + _pit('PARENETP', 'cur', 'py_ann', 'py_same') + _pit('PARESHARRIGH', 'cur') + _pit('TOTASSET', 'cur'),
    'capex_abn': _pit('ACQUASSETCASH', 'cur', 'py_ann', 'py_same') + _pit('BIZINCO', 'cur', 'py_ann', 'py_same') + _IND,
    'dsale_dinv': _pit('BIZINCO', 'cur', 'py_ann', 'py_same') + _pit('INVE', 'cur') + _pit('TOTASSET', 'cur') + _IND,
    'dsale_drec': _pit('ACCORECE', 'cur') + _pit('BIZINCO', 'cur', 'py_ann', 'py_same') + _pit('TOTASSET', 'cur') + _IND,
    'dsale_dsga': _pit('BIZINCO', 'cur', 'py_ann', 'py_same') + _pit('SALESEXPE', 'cur', 'py_ann', 'py_same') + _IND,
    'cfp': _pit('MANANETR', 'cur', 'py_ann', 'py_same') + _pit('TOTASSET', 'cur') + _IND,
    'fcf_me': _pit('ACQUASSETCASH', 'cur', 'py_ann', 'py_same') + _pit('MANANETR', 'cur', 'py_ann', 'py_same') + _pit('TOTASSET', 'cur') + _IND,
    'debt_me': _pit('TOTASSET', 'cur') + _pit('TOTLIAB', 'cur') + _IND,
    'netdebt_me': _pit('CURFDS', 'cur') + _pit('TOTASSET', 'cur') + _pit('TOTLIAB', 'cur') + _IND,
    'rd_me': _pit('DEVEEXPE', 'cur', 'py_ann', 'py_same') + _pit('TOTASSET', 'cur') + _IND,
}


# 单因子显著性汇总（#46 / #50）读的因子收益文件。只用于 main 步骤 3b 的 α 回归，
# 在本表里只参与启动时的缺失检查；注意 `ff3_monthly.csv` 另作为 `resff3_12_1` / `resff3_6_1` 的缓存依赖登记在 FACTOR_EXTRA_FILES（2026-12-12 起）。
INFERENCE_SOURCE_FILES: dict[str, Path] = {
    "ff3_monthly": DB_DATA / "factors" / "ff3_monthly.csv",   # CAPM 主口径 MKT（全市场 VW 超额收益）
    "ch3_monthly": DB_DATA / "factors" / "ch3_monthly.csv",   # CAPM 稳健性 MKT、CH-3（MKT / SMB / VMG）
}


def factor_source_files(factor_name: str) -> list[Path]:
    """该因子登记的全部源文件（绝对路径）；未登记返回空列表。字段不在映射里时抛 KeyError（登记写错要暴露）。"""
    files = [(DATABASE_DIR / DATABASE_FIELD_MAP[f]).resolve()
             for f in FACTOR_SOURCE_FIELDS.get(factor_name, [])]
    files += [(DB_DATA / p).resolve() for p in FACTOR_EXTRA_FILES.get(factor_name, [])]
    return list(dict.fromkeys(files))   # 去重、保序


def missing_source_files() -> dict[str, list[Path]]:
    """登记了但不存在的源文件（main 启动时检查一次）。"""
    out = {}
    for name in set(FACTOR_SOURCE_FIELDS) | set(FACTOR_EXTRA_FILES):
        miss = [f for f in factor_source_files(name) if not f.exists()]
        if miss:
            out[name] = miss
    miss = [p for p in INFERENCE_SOURCE_FILES.values() if not p.exists()]
    if miss:
        out["<单因子显著性汇总>"] = miss
    return out
