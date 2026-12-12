# -*- coding: utf-8 -*-
"""
会计类因子 —— 数据源为财汇三张原始报表的 PIT 快照层
=====================================================
对标 JKP(Jensen-Kelly-Pedersen) 特征库命名，补上本框架此前完全缺失的
「会计块」。既有 62 个特征全部是量价与估值倍数衍生，唯一的财报类因子
`net_profit_yoy` 还依赖 2014~2021 的旧存档。

数据来自 `Database/data/vendor/caihui/pit/`，由 `Database/src/vendor_pit.py`
从三张原始报表按**公告日**展开而成。

为什么不用财汇现成的指标表
--------------------------
财汇有四张算好的指标表（`proindicdata` 313 列 / `proqindic` 144 列单季 /
`prottmindic` 146 列 TTM / `profinmainindex` 54 列），但**一张都不能用**：

- `prottmindic`：值被重述改写，公告日却停在首披日 → 前视且无字段可检测（17.6%）
- `proindicdata` / `proqindic`：首披/终披两日期塌陷。用首披日 → 5.8% 污染；
  用终披日 → **89% 的观测推迟整整一年**（几乎每份年报都会在次年年报里
  作为比较期例行重发，间隔中位数 365 天），数据直接废掉

只有三张原始报表没有这个权衡：`REPORTTYPE` 1（合并当期）与 3（合并重述）
各占一行、各挂自己的公告日，两版都在正确的日期上。

**这些现成表仍用于验算**——当期截面比对，PIT 缺陷在那里不咬人。
2026-09-02 逐因子对拍结果（截面 T=2025-05-31，约 5200~5500 只股票）：

| 我们的因子 | 财汇对照列 | Spearman | ≤1% 内 | 判读 |
|---|---|---|---|---|
| `ca_cl` 流动比率 | `CURRENTRT` | 0.9999 | **99.6%** | ✅ 逐位吻合 |
| `caliq_cl` 速动比率 | `QUICKRT` | 0.9999 | **99.6%** | ✅ 同时验证了稀疏科目补零 |
| `ocf_debt` | `OPNCFTOTLIAB` | 0.9960 | **98.8%** | ✅ 仅量纲差（财汇不乘 100）|
| `ocf_ni` | `OPNCFTONP` | 0.9770 | **97.3%** | ✅ 财汇用归母净利，已对齐 |
| `ocf_at` | `OPNCFTOTA` | 0.9961 | 96.7% | ✅ |
| `ni_be` ROE | `ROEDILUTED` | 0.9961 | 87.4% | ✅ |
| `sale_at`/`inv_turnover`/`sale_rec` | `*TURNRT` | 0.93~0.97 | — | ⚠️ 财汇用**当期累计**非 TTM（倍数中位 1.012），**我们的 TTM 版更适合做因子**——财汇口径一年内阶梯跳 4 倍 |
| `ni_at` ROA | `ROA` | 0.9807 | — | ⚠️ 财汇分子含息、分母另有定义；**分子分母已各自独立验过**，故非 bug |

**方法论**：验算不追求"和财汇一模一样"，而是**定位差异的来源**。
差异若能被口径解释、且我们的口径更适合因子构建，就保留自己的。

三张报表三种口径
----------------
| 报表 | 口径 | 单季还原 |
|---|---|---|
| 利润表 / 现金流量表 | 累计（BEGINDATE 恒为 0101） | 差分 |
| 资产负债表 | **时点** | **禁止差分** |

搞错不会报错，只会静默出错值。本模块用 `_ttm()` / `_q()` / `_yoy()`
三个辅助函数把口径固化下来，各因子不再自己拼公式。
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config.settings import INDUSTRY_PATH
from src.data.loader import load_data
from src.data.universe import build_investable_mask
from src.factors.base import preprocess

log = logging.getLogger(__name__)

PIT_DIR = Path("/Users/louis/MyProjects/Database/data/vendor/caihui/pit")


# ── PIT 面板读取与口径辅助 ────────────────────────────────────────────────────

@lru_cache(maxsize=256)
def _pit(field: str, variant: str = "cur") -> pd.DataFrame:
    """读一张 PIT 面板（月末 × 股票）。variant ∈ {cur, py_same, py_ann}。"""
    path = PIT_DIR / f"{field}__{variant}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"缺少 PIT 面板 {path.name}——先在 Database 侧跑 "
            f"`python3 src/vendor_pit.py --fields {field}`"
        )
    return pd.read_csv(path, index_col=0, parse_dates=True)


def _ttm(field: str) -> pd.DataFrame:
    """累计口径字段的 TTM：本期累计 + 上年年报 − 上年同期累计。"""
    return _pit(field, "cur") + _pit(field, "py_ann") - _pit(field, "py_same")


def _avg(field: str) -> pd.DataFrame:
    """时点口径字段的期初期末均值（与 TTM 分子配比时用）。"""
    return (_pit(field, "cur") + _pit(field, "py_same")) / 2


def _yoy(field: str) -> pd.DataFrame:
    """同比增长率（JKP 的 `_gr1` 后缀）。分母取绝对值，避免基期为负时符号翻转。"""
    cur, base = _pit(field, "cur"), _pit(field, "py_same")
    return (cur - base) / base.abs()


# 资产负债表上「没有就不列这一行」的科目：读出来是 NaN，语义其实是 0。
# 不补 0 的话，无长期借款的公司会整个因子缺失——实测 `debtlt_gr1a` 非空率
# 只有 24.4%、`noa_at` 26.7%，就是这么丢的。
SPARSE_ZERO = {"LONGBORR", "SHORTTERMBORR", "INVE", "ACCORECE", "NOTESRECE",
               "ACQUASSETCASH"}


def _z(field: str, variant: str = "cur") -> pd.DataFrame:
    """稀疏科目读取：缺失即 0——**只在该期报表存在时**（同一变体的总资产非空）补 0。

    2026-12-11（核对 K11）：原先整张面板补 0（含未上市 / 无报表的格子），靠分母用 `_avg("TOTASSET")`
    （含上年总资产）挡住「上年无报表」的格子；`_chg_at` 改为除以当期总资产后，必须在这里按
    报表存在性补 0，否则上年无报表会被当成 0、变化额等于当期全额。
    """
    df = _pit(field, variant)
    if field not in SPARSE_ZERO:
        return df
    has_report = _pit("TOTASSET", variant).reindex_like(df).notna()
    return df.fillna(0).where(has_report)


def _ttm_z(field: str) -> pd.DataFrame:
    """稀疏累计科目的 TTM（缺失按 0，只在报表存在时）。"""
    return _z(field, "cur") + _z(field, "py_ann") - _z(field, "py_same")


def _chg_at(field: str) -> pd.DataFrame:
    """
    同比变化额 ÷ **当期**总资产（JKP `chg_to_assets`，`_gr1a` 后缀，char_macros.sas:339-346）。
    只用于**资产负债表时点科目**（同期两个时点之差）；累计流量科目用 `_chg_at_ttm`。

    ⚠️ 这**不是**百分比增长率。JKP 对存货、应收、借款、税项这类科目一律用
    「变化额除以总资产」而非增长率——因为基期可能是 0 或接近 0，
    增长率会爆表。首版写成了 `_yoy`，是定义错误，已改正。
    2026-12-11（核对 K11，hub 裁定）：分母由平均总资产改为当期总资产，与 JKP 同名口径一致。
    """
    d = _z(field, "cur") - _z(field, "py_same")
    return d / _pit("TOTASSET")


def _chg_at_ttm(field: str) -> pd.DataFrame:
    """累计流量科目的同比变化额 ÷ 当期总资产：(TTM_t − TTM_{t−12 月}) / 总资产（核对 K2 / S3-Q32）。

    原先直接用 cur − py_same（同期累计值之差），Q1 是 3 个月、年报是 12 个月，量级随报告季别跳变。
    月频 PIT 面板的 `shift(12)` = 12 个月前**当时可见**的 TTM，不前视。
    """
    x = _ttm_z(field) if field in SPARSE_ZERO else _ttm(field)
    return (x - x.shift(12)) / _pit("TOTASSET")


def _ttm_growth(field: str, abs_base: bool) -> pd.DataFrame:
    """TTM 同比：(TTM_t − TTM_{t−12 月}) / 基期。月频 PIT 面板的 shift(12) = 12 个月前当时可见的 TTM（同 `_chg_at_ttm`）。
    abs_base=False：基期 ≤ 0 置空（JKP `var_growth`，char_macros.sas:333-335）；True：基期取绝对值（米筐 *_growth_ratio_ttm）。"""
    x = _ttm(field)
    base = x.shift(12)
    if abs_base:
        return (x - base) / base.abs().replace(0, np.nan)
    return x / base.where(base > 0) - 1


def _pos_ratio(num: pd.DataFrame, den: pd.DataFrame) -> pd.DataFrame:
    """num / den，只在两者都 > 0 时出值。"""
    return (num / den).where((num > 0) & (den > 0))


def _chg_to_exp(x: pd.DataFrame) -> pd.DataFrame:
    """JKP `chg_to_exp`（char_macros.sas:360-368）：当前值 ÷ 前两年同口径均值 − 1，均值 ≤ 0 置空。"""
    base = (x.shift(12) + x.shift(24)) / 2
    return (x / base.where(base > 0) - 1)


def _mktcap(start, end) -> pd.DataFrame:
    """月末总市值（Choice），用于分母是市值的那几个因子。"""
    mv = load_data(["market_value"], start=start, end=end)["market_value"]
    return mv.resample("ME").last()


def _align(df: pd.DataFrame, mask_m: pd.DataFrame) -> pd.DataFrame:
    """对齐到投资域月末掩码，域外置 NaN。"""
    idx = df.index.intersection(mask_m.index)
    col = df.columns.intersection(mask_m.columns)
    out = df.reindex(index=idx, columns=col)
    out[~mask_m.reindex(index=idx, columns=col)] = np.nan
    return out.replace([np.inf, -np.inf], np.nan)


# ── 因子定义表 ────────────────────────────────────────────────────────────────
#
# 每条：JKP 名 → (公式, 是否做市值+行业中性化, 中文说明)
# 公式是无参 lambda，返回「月末 × 股票」的 DataFrame。
#
# EBIT 用 `TOTPROFIT + FINEXPE` 近似（利润总额 + 财务费用）。财汇利润表没有
# 单列的利息支出，财务费用是最接近的代理，含汇兑损益因而略有噪声。

SPECS: dict[str, tuple] = {
    # ── 盈利能力 ──
    "ni_be":        (lambda: _ttm("PARENETP") / _pit("PARESHARRIGH"),   True,  "ROE（TTM归母净利/归母权益）"),
    # 2026-12-12 改名（原名 niq_at）：TTM 净利 / 当期总资产 = JKP ni_at（accounting_chars.sas:725）；JKP niq_at 是单季净利 / 上季总资产
    "ni_at":        (lambda: _ttm("NETPROFIT") / _pit("TOTASSET"),      True,  "ROA（TTM 净利 / 总资产，JKP ni_at；原名 niq_at）"),
    "ope_be":       (lambda: _ttm("PERPROFIT") / _pit("PARESHARRIGH"),  True,  "营业利润/归母权益"),
    "ebit_sale":    (lambda: (_ttm("TOTPROFIT") + _ttm("FINEXPE")) / _ttm("BIZINCO"), True, "EBIT利润率"),
    "gp_at":        (lambda: (_ttm("BIZINCO") - _ttm("BIZCOST")) / _pit("TOTASSET"), True, "毛利/总资产（GPA）"),
    "netmargin":    (lambda: _ttm("PARENETP") / _ttm("BIZINCO"),        True,  "净利率"),
    # 2026-12-12：利润总额与净利都 > 0 才出值（JKP accounting_chars.sas:971-973；CZ Tax_q.py:58-62），去掉负负得正
    "pi_nix":       (lambda: _pos_ratio(_ttm("TOTPROFIT"), _ttm("NETPROFIT")), True,  "税前利润/净利润（两者均 > 0）"),

    # ── 应计与盈利质量（与量价正交性最高的一组）──
    # ⚠️ 分母取不取 abs 按因子的文献定义逐个定（核对 S3-Q34 / A305）：
    #   - `ocf_ni`（现金含量）分母**带符号**：首版加过 abs，27.7% 的公司归母净利为负、符号被翻，
    #     与财汇 OPNCFTONP 的逐截面 Spearman 从 0.985 掉到 0.712，故去掉；
    #   - `oaccruals_ni`（百分比应计，Hafzalla et al. 2011 / JKP）分母按原文为 **|净利|**（2026-12-11 K8 改）；
    #   - `_yoy` 只对**基期**取 abs（基期为负时增长率符号会翻转）。
    # 2026-12-11（核对 K10）：oaccruals_at 分子改用合并净利 NETPROFIT（原归母 PARENETP），与合并经营现金流同口径
    "oaccruals_at": (lambda: (_ttm("NETPROFIT") - _ttm("MANANETR")) / _pit("TOTASSET"), True, "经营应计/总资产（Sloan 1996）"),
    # 2026-12-11（核对 K8）：oaccruals_ni 分母改为 |TTM 净利|（Hafzalla et al. 2011 / JKP 百分比应计）；
    # 分子仍为「净利 − 经营现金流」简化式（JKP 另含净金融资产变化，数据不全）。ocf_ni 保持带符号分母。
    # 2026-12-12 改名（原名 taccruals_ni）：(净利 − 经营现金流) / |净利| = JKP oaccruals_ni（accounting_chars.sas:762）；
    # JKP taccruals_ni（:764）是总应计（另含净金融资产变化），与本式不同
    "oaccruals_ni": (lambda: (_ttm("NETPROFIT") - _ttm("MANANETR")) / _ttm("NETPROFIT").abs(), True, "经营应计 / |净利润|（JKP oaccruals_ni；原名 taccruals_ni）"),
    "ocf_at":       (lambda: _ttm("MANANETR") / _pit("TOTASSET"),       True,  "经营现金流/总资产"),
    "ocf_debt":     (lambda: _ttm("MANANETR") / _pit("TOTLIAB"),        True,  "经营现金流/总负债"),
    "ocf_ni":       (lambda: _ttm("MANANETR") / _ttm("PARENETP"),       True, "经营现金流/归母净利（现金含量）"),

    # ── 增长与投资 ──
    "at_gr1":       (lambda: _yoy("TOTASSET"),                          True,  "总资产增长率"),
    "be_gr1a":      (lambda: _chg_at("PARESHARRIGH"),                      True,  "归母权益增长率"),
    # 2026-12-12（用户定，参考对照）：累计同比 → TTM 同比。sale_gr1 = JKP sale_x / lag12 − 1、基期 ≤ 0 置空
    # （char_macros.sas:333-335）；ni_gr1 = 米筐 net_profit_growth_ratio_ttm（基期取绝对值）。
    "sale_gr1":     (lambda: _ttm_growth("BIZINCO", abs_base=False),    True,  "营收增长率（TTM 同比）"),
    "ni_gr1":       (lambda: _ttm_growth("PARENETP", abs_base=True),    True,  "归母净利增长率（TTM 同比）"),
    "inv_gr1a":     (lambda: _chg_at("INVE"),                              True,  "存货增长率"),
    "rec_gr1a":     (lambda: _chg_at("ACCORECE"),                          True,  "应收账款增长率"),
    "cash_gr1a":    (lambda: _chg_at("CURFDS"),                            True,  "货币资金增长率"),
    "lt_gr1":       (lambda: _yoy("TOTLIAB"),                           True,  "总负债增长率（JKP lt_gr1；原名 debt_gr1，2026-12-12 改名）"),
    "debtlt_gr1a":  (lambda: _chg_at("LONGBORR"),                          True,  "长期借款增长率"),
    "tax_gr1a":     (lambda: _chg_at_ttm("INCOTAXEXPE"),                   True,  "所得税费用 TTM 同比变化 / 总资产"),
    "capx_gr1a":    (lambda: _chg_at_ttm("ACQUASSETCASH"),                 True,  "资本支出 TTM 同比变化 / 总资产"),
    "capx_at":      (lambda: _ttm("ACQUASSETCASH") / _pit("TOTASSET"),  True,  "资本支出强度"),

    # ── 杠杆与偿债 ──
    "lev":          (lambda: _pit("TOTLIAB") / _pit("TOTASSET"),        True,  "资产负债率"),
    "ca_cl":        (lambda: _pit("TOTCURRASSET") / _pit("TOTALCURRLIAB"), True, "流动比率"),
    "caliq_cl":     (lambda: (_pit("TOTCURRASSET") - _z("INVE")) / _pit("TOTALCURRLIAB"), True, "速动比率"),   # 存货缺失按 0（K5）
    "cash_at":      (lambda: _pit("CURFDS") / _pit("TOTASSET"),         True,  "现金占总资产"),
    "noa_at":       (lambda: (_pit("TOTASSET") - _pit("CURFDS")
                              - (_pit("TOTLIAB") - _z("SHORTTERMBORR") - _z("LONGBORR")))
                             / _pit("TOTASSET", "py_same"),             True,  "净经营资产/滞后一年总资产"),   # K8：JKP lag12(at)

    # ── 运营效率 ──
    "sale_at":      (lambda: _ttm("BIZINCO") / _avg("TOTASSET"),        True,  "总资产周转率（平均总资产，JKP at_turnover，2026-12-12 起）"),
    "inv_turnover": (lambda: _ttm("BIZCOST") / _avg("INVE"),            True,  "存货周转率：营业成本 TTM / 平均存货（JKP inv_turnover；原名 sale_inv，2026-12-12 改名）"),
    "sale_rec":     (lambda: _ttm("BIZINCO") / _avg("ACCORECE"),        True,  "应收账款周转率"),

    # ── 研发 ──
    #
    # ⚠️ `DEVEEXPE`（研发费用）在利润表里单列是 2018 年财报准则修订后的事，
    # 之前多数公司计入管理费用。所以这两个因子在 2018 年前覆盖极低，
    # 属数据真实性质而非缺陷；ML 面板的缺失率过滤会自行处理。
    "rd_sale":      (lambda: _ttm("DEVEEXPE") / _ttm("BIZINCO"),        True,  "研发费用/营收"),
    "rd_at":        (lambda: _ttm("DEVEEXPE") / _pit("TOTASSET"),       True,  "研发费用/总资产"),

    # ── 盈余意外（事件驱动，量价因子在结构上捕捉不到）──
    #
    # ★ 这三个是本批最有价值的：现有 62 个特征全是量价与估值衍生，
    #   PEAD（盈余公告后漂移）这一类信号完全没有代表。
    "niq_su":       (lambda: _to_monthly(_sue("PARENETP")),             False, "标准化未预期盈余 SUE"),
    "saleq_su":     (lambda: _to_monthly(_sue("BIZINCO")),              False, "标准化未预期营收"),
    "ni_inc8q":     (lambda: _to_monthly(_consecutive_up("PARENETP")),  False, "连续同比增长季度数"),

    # ── 复合指标 ──
    "f_score":      (lambda: _f_score(),                                False, "Piotroski F-Score（九项二元信号）"),
    "qmj_prof":     (lambda: _qmj_prof(),                               False, "QMJ 盈利质量（六项秩 z 均值再取秩 z，JKP z_ranks）"),
    "capex_abn":    (lambda: _capex_abn(),                              True,  "异常资本支出（相对三年均值）"),

    # ── 销售与配套项目的背离（盈余管理/舞弊的经典代理）──
    # 2026-12-11（核对 K3）：按 JKP chg_to_exp——各项先算「当前值 / 前两年同口径均值 − 1」再相减。
    # 原实现为营收同比增长率减「存货 / 应收变化额 ÷ 总资产」，两项单位不同。流量用 TTM，时点科目用 _z。
    "dsale_dinv":   (lambda: _chg_to_exp(_ttm("BIZINCO")) - _chg_to_exp(_z("INVE")),       True,  "营收相对预期 − 存货相对预期"),
    "dsale_drec":   (lambda: _chg_to_exp(_ttm("BIZINCO")) - _chg_to_exp(_z("ACCORECE")),   True,  "营收相对预期 − 应收相对预期"),
    "dsale_dsga":   (lambda: _chg_to_exp(_ttm("BIZINCO")) - _chg_to_exp(_ttm("SALESEXPE")), True, "营收相对预期 − 销售费用相对预期"),
}

# 分母是市值的因子单列——它们要跨源取 Choice 的 market_value，签名不同
SPECS_MV: dict[str, tuple] = {
    "cfp":          (lambda mv: _ttm("MANANETR") / mv,                  "经营现金流/市值"),
    "fcf_me":       (lambda mv: (_ttm("MANANETR") - _ttm("ACQUASSETCASH")) / mv, "自由现金流/市值"),
    # ⚠️ debt_me / netdebt_me 用**总负债**，不是 JKP 的有息负债（长短期借款 + 债券等；lt_gr1 本就是 JKP 总负债增长）；
    #    PIT 只有短借、长借，应付债券等未入库，核对 K8 决定保留总负债口径
    "debt_me":      (lambda mv: _pit("TOTLIAB") / mv,                   "总负债/市值（非 JKP 有息负债口径）"),
    "netdebt_me":   (lambda mv: (_pit("TOTLIAB") - _pit("CURFDS")) / mv, "净负债/市值（总负债口径）"),
    "rd_me":        (lambda mv: _ttm("DEVEEXPE") / mv,                  "研发费用/市值"),
}


def _make(name: str):
    """把 SPECS 里的一条编译成标准 calc_ 函数（签名与其余因子模块一致）。"""
    def calc(start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
        formula, neutral, _ = SPECS[name]
        mask_m = build_investable_mask(start=start, end=end, freq="D") \
                     .resample("ME").last().fillna(False)
        raw = _align(formula(), mask_m)
        if not neutral:
            return preprocess(raw)
        mv = load_data(["neg_market_value"], start=start, end=end)["neg_market_value"]
        logmv = np.log(mv.resample("ME").last().replace(0, np.nan))
        return preprocess(raw, neutralize="size+industry",
                          log_mktcap=logmv.reindex_like(raw),
                          industry_path=INDUSTRY_PATH)
    calc.__name__ = f"calc_{name}"
    calc.__doc__ = f"{SPECS[name][2]}　[财汇 PIT]"
    return calc


def _make_mv(name: str):
    def calc(start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
        formula, _ = SPECS_MV[name]
        mask_m = build_investable_mask(start=start, end=end, freq="D") \
                     .resample("ME").last().fillna(False)
        mv = _mktcap(start, end)
        raw = _align(formula(mv.reindex_like(_pit("TOTASSET"))), mask_m)
        logmv = np.log(mv.replace(0, np.nan))
        return preprocess(raw, neutralize="size+industry",
                          log_mktcap=logmv.reindex_like(raw),
                          industry_path=INDUSTRY_PATH)
    calc.__name__ = f"calc_{name}"
    calc.__doc__ = f"{SPECS_MV[name][1]}　[财汇 PIT × Choice 市值]"
    return calc


ACCOUNTING_FACTORS = {n: _make(n) for n in SPECS}
ACCOUNTING_FACTORS.update({n: _make_mv(n) for n in SPECS_MV})

globals().update({f"calc_{n}": f for n, f in ACCOUNTING_FACTORS.items()})

__all__ = ["ACCOUNTING_FACTORS", "SPECS", "SPECS_MV", "PIT_DIR"]


# ── 报告期空间：单季序列与盈余意外 ────────────────────────────────────────────
#
# SUE 这类因子需要「过去 8 个季度的单季序列」，而月末 PIT 面板只给 cur/py_same/py_ann
# 三个切片。做法是换个空间算：
#
#   1. 在**报告期空间**（COMPCODE × ENDDATE）上取首次披露值，还原单季
#   2. 在报告期空间上算 SUE
#   3. 用 `_meta__enddate` 把结果映回月末
#
# 第 3 步保证了 PIT 正确性——`_meta__enddate` 本身就是「T 时刻可见的最新报告期」。
# 第 1 步用**首次披露值**（REPORTTYPE=1）而非最新重述版，这对 SUE 恰恰更对：
# 盈余意外衡量的是市场当时收到的意外，就该用当时公布的数。

RAW_DIR = Path("/Users/louis/MyProjects/Database/data/vendor/caihui")
_MAP = pd.read_csv(Path("/Users/louis/MyProjects/Database/data/mappings/security_map.csv"),
                   dtype=str).dropna(subset=["caihui_compcode"])
# 一家公司可对应多个代码（重新上市 / 转板），每个代码都给；原 dict(zip()) 只留一个（Database TODO 5t）
_C2CODES = _MAP.groupby("caihui_compcode")["choice_code"].apply(list).to_dict()


@lru_cache(maxsize=1)
def _vendor_pit():
    """Database 的 PIT 构建模块（`Database/src/vendor_pit.py`），只借用其报表读取与公告日规则，不运行其主流程。"""
    import importlib.util
    import logging as _logging
    spec = importlib.util.spec_from_file_location(
        "vendor_pit", "/Users/louis/MyProjects/Database/src/vendor_pit.py")
    mod = importlib.util.module_from_spec(spec)
    root = _logging.getLogger()
    handlers, level = list(root.handlers), root.level
    spec.loader.exec_module(mod)                                   # 其模块级 logging.basicConfig 会改根 logger
    for h in list(root.handlers):                                  # 撤销：恢复 Quant 原有的根 logger 配置
        if h not in handlers:
            root.removeHandler(h)
    root.setLevel(level)
    _logging.getLogger("vendor_pit").setLevel(_logging.WARNING)   # 屏蔽其 INFO 日志
    return mod


@lru_cache(maxsize=32)
def _period_panel(field: str, fname: str = "income_stmt_caihui.csv") -> pd.DataFrame:
    """报告期 × 股票的**首次披露**累计值（REPORTTYPE=1）。

    2026-12-12（核对 S3-A303 方案 a，hub 裁定）：改用 Database 的 `vendor_pit.load_statement` 读表——
    与 PIT 层同一套规则（RT=1 的公告日统一为三表最早值、占位符公告日按法定截止日兜底），
    不再自己按利润表本表 PUBLISHDATE 排序取首行。`load_statement` 返回 RT 1 / 3 两版且不带 REPORTTYPE 列，
    这里按其保留的原始行号回读 REPORTTYPE、只取 RT=1（若取「每个报告期公告日最早的一行」，
    有 114 / 116 个报告期会取到同日或更早日期的 RT=3 重述值）。月末可见性仍由 `_meta__enddate` 决定。
    核值：取值与原实现逐位相同（`output/audit_stage3_b3/verify_a303a.py`）。
    """
    vp = _vendor_pit()
    df = vp.load_statement(fname, [field])
    # ⚠️ 依赖 load_statement 的实现细节：它返回的 DataFrame **保留了原 CSV 的行号作索引**（只做行过滤、不重排 / 不重置索引），
    # 这里按行号回读 REPORTTYPE。若 Database 改了该函数（如 reset_index），下面的断言会报错而不是静默取错版本（核对 S3-A313）。
    raw = pd.read_csv(RAW_DIR / fname, usecols=["COMPCODE", "ENDDATE", "REPORTTYPE"], dtype=str)
    assert df.index.isin(raw.index).all() and \
        (raw.loc[df.index, ["COMPCODE", "ENDDATE"]].to_numpy() == df[["COMPCODE", "ENDDATE"]].to_numpy()).all(), \
        "vendor_pit.load_statement 未保留原行号，无法回读 REPORTTYPE"
    rt = raw["REPORTTYPE"]
    df = df[rt.reindex(df.index).to_numpy() == "1"]
    df = df.sort_values("PUBLISHDATE", kind="stable").drop_duplicates(subset=["COMPCODE", "ENDDATE"], keep="first")
    w = df.pivot(index="ENDDATE", columns="COMPCODE", values=field)
    w = pd.DataFrame({code: w[comp] for comp in w.columns for code in _C2CODES.get(comp, [])},
                     index=w.index)
    return w.sort_index()


def _single_quarter(field: str, fname: str = "income_stmt_caihui.csv") -> pd.DataFrame:
    """
    累计口径 → 单季。Q1 即累计值；Q2~Q4 = 本期累计 − 上期累计。

    ⚠️ Q4 单季常为负（年末计提减值），实测约 45% 的公司如此。
    **这是真实现象，不要"修正"它。**
    """
    cum = _period_panel(field, fname)
    q = cum.diff()                                   # 相邻报告期作差
    is_q1 = pd.Index(cum.index).str.endswith("0331")
    q.loc[is_q1] = cum.loc[is_q1]                    # Q1 的累计即单季
    # 报告期不连续时（漏报一期）差分无意义，置 NaN
    yr = pd.Index(cum.index).str[:4].astype(int)
    # shift(4) = 去年同季 依赖报告期并集每年正好 4 个季末（2000 年起成立，1989–1999 缺行不影响 2005 起的窗口）
    _cnt = pd.Series(yr[yr >= 2000]).value_counts()
    assert (_cnt.drop(_cnt.index.max(), errors="ignore") == 4).all(), "报告期并集 2000 年起应每年 4 个季末"
    prev_yr = pd.Series(yr, index=cum.index).shift(1)
    q[~(pd.Series(is_q1, index=cum.index) | (prev_yr == yr))] = np.nan
    return q


def _to_monthly(period_df: pd.DataFrame) -> pd.DataFrame:
    """报告期空间 → 月末空间，按 `_meta__enddate`（T 时刻可见的最新报告期）映射。"""
    meta = pd.read_csv(PIT_DIR / "_meta__enddate.csv", index_col=0, parse_dates=True)
    meta = meta.astype(str).replace(r"\.0$", "", regex=True)
    cols = period_df.columns.intersection(meta.columns)
    out = pd.DataFrame(index=meta.index, columns=cols, dtype=float)
    lookup = {c: period_df[c] for c in cols}
    for c in cols:
        s = lookup[c]
        out[c] = meta[c].map(s)
    return out


def _sue(field: str, fname: str = "income_stmt_caihui.csv", window: int = 8) -> pd.DataFrame:
    """
    标准化未预期盈余（Foster 时序模型，Bernard-Thomas 1989）：

        SUE = (Q_t − Q_{t−4} − drift) / σ(Q − Q_{−4} 过去 window 期)

    用时序模型而非分析师一致预期：覆盖面更全（不依赖有无覆盖），
    且不引入分析师数据自身的时点问题。
    """
    q = _single_quarter(field, fname)
    d = q - q.shift(4)                                # 同比变化（去季节性）
    # 2026-12-11（核对 K7，JKP standardized_unexpected：char_macros.sas:372-387）：
    #   ① 过去 8 期同比变化至少 7 期（JKP「__chg_n <= qtrs_min(=6) 则置空」）；原为 4 期
    #   ② 历史长度门禁：距该股首个单季值 ≥ 12 个季度（≈ JKP count > 12 + 8×3 = 36 个月）
    drift = d.rolling(window, min_periods=7).mean().shift(1)
    sigma = d.rolling(window, min_periods=7).std().shift(1)
    sue = ((d - drift) / sigma.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    pos = np.arange(len(q), dtype=float)[:, None]
    first = np.where(q.notna().any(), q.notna().to_numpy().argmax(axis=0), np.nan)[None, :]
    return sue.where(pd.DataFrame(pos - first >= 12, index=q.index, columns=q.columns))


def _consecutive_up(field: str, max_q: int = 8) -> pd.DataFrame:
    """连续同比增长的季度数（JKP `ni_inc8q`），上限 max_q。"""
    q = _single_quarter(field)
    up = (q > q.shift(4)).astype(float).where(q.notna() & q.shift(4).notna())
    # 2026-12-11（核对 K6，JKP accounting_chars.sas:864-878）：最近 max_q 期同比比较**全部非缺失**才出值，
    # 值 = 从最新一期往回数的连续上升期数（遇 0 或缺失即止）。原实现跨缺口延续累计、且不要求 8 期齐全。
    U = up.to_numpy()
    run = np.zeros_like(U); acc = np.zeros(U.shape[1])
    for i in range(len(U)):
        acc = np.where(U[i] == 1, acc + 1, 0.0)          # 0 或缺失都重置
        run[i] = np.minimum(acc, max_q)
    full = up.notna().rolling(max_q, min_periods=max_q).sum() == max_q
    return pd.DataFrame(run, index=up.index, columns=up.columns).where(full & up.notna())


# ── 复合指标 ──────────────────────────────────────────────────────────────────

def _xs_z(df: pd.DataFrame) -> pd.DataFrame:
    """逐截面 z 分。合成多个量纲不同的指标时必须先做，否则大方差项主导。"""
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, np.nan), axis=0)


def _f_score() -> pd.DataFrame:
    """
    Piotroski(2000) F-Score：九项二元信号求和，0~9。

    原文九项与本实现的对应：
      盈利性 4 项：ROA>0、CFO>0、ΔROA>0、CFO>ROA（应计质量）
      杠杆/流动性 3 项：Δ长期负债率<0、Δ流动比率>0、未增发股本
      运营效率 2 项：Δ毛利率>0、Δ总资产周转>0

    「未增发股本」用 Choice 总股本 `total_shares`（TOTALSHARE）判断：一年内增幅 ≤ 2% 视作未增发。
    """
    # 2026-12-11（核对 K1 / S3-Q31）：ΔROA、Δ毛利率、Δ资产周转的比较基准改为「12 个月前当时可见的 TTM 指标」
    # （月频 PIT 面板 shift(12)，不前视）。原实现拿本期 TTM 比上年同期**累计值**（Q1–Q3 只有 3–9 个月），
    # 「周转上升」在 Q1 / 半年 / Q3 为真的比例达 99% / 97% / 89%。资产负债表项（长期负债率、流动比率）仍比上年同期时点值。
    ta, ta_p = _pit("TOTASSET"), _pit("TOTASSET", "py_same")
    roa   = _ttm("PARENETP") / ta
    roa_p = roa.shift(12)
    cfo   = _ttm("MANANETR") / ta
    ltd   = _z("LONGBORR") / ta
    ltd_p = _z("LONGBORR", "py_same") / ta_p
    cr    = _pit("TOTCURRASSET") / _pit("TOTALCURRLIAB")
    cr_p  = _pit("TOTCURRASSET", "py_same") / _pit("TOTALCURRLIAB", "py_same")
    gm    = (_ttm("BIZINCO") - _ttm("BIZCOST")) / _ttm("BIZINCO")
    gm_p  = gm.shift(12)
    at    = _ttm("BIZINCO") / ta
    at_p  = at.shift(12)

    # 总股本直接读 Choice TOTALSHARE（2026-10-02 起；原为 MV ÷ close 绕回，见登记表）
    sh = load_data(["total_shares"])["total_shares"].resample("ME").last().reindex_like(ta)
    no_issue = (sh <= sh.shift(12) * 1.02)                 # 一年内股本增幅 ≤2% 视作未增发

    sig = [roa > 0, cfo > 0, roa > roa_p, cfo > roa,
           ltd < ltd_p, cr > cr_p, no_issue,
           gm > gm_p, at > at_p]
    # 完整有效样本（K1，review 修改意见）：九项的全部输入都非空才出值，缺失不再被静默记为 0 分
    inputs = [roa, roa_p, cfo, ltd, ltd_p, cr, cr_p, sh, sh.shift(12), gm, gm_p, at, at_p]
    valid = pd.DataFrame(True, index=ta.index, columns=ta.columns)
    for x in inputs:
        valid &= x.reindex_like(ta).replace([np.inf, -np.inf], np.nan).notna()
    return sum(x.astype(float) for x in sig).where(valid)


def _xs_rank_z(df: pd.DataFrame) -> pd.DataFrame:
    """逐截面秩 z（JKP `z_ranks`，char_macros.sas:65-82）：截面排名（并列取平均秩）后减均值、除以标准差。"""
    r = df.rank(axis=1, method="average")
    return _xs_z(r)


def _qmj_prof() -> pd.DataFrame:
    """
    Asness-Frazzini-Pedersen QMJ 的盈利性分项（JKP `quality_minus_junk`，char_macros.sas:84-130）：
    六个指标各自逐截面**秩 z**，按可用分项取均值，再对均值取一次秩 z。
    2026-12-12（用户定，推翻 K9「维持普通 z」）：原为普通 z 分均值。
    与 JKP 的差别：截面为 PIT 面板全部股票（JKP 为当月有收益、有市值的普通股），未设截面最少股票数。
    """
    ta = _pit("TOTASSET")
    parts = {
        "gpoa": (_ttm("BIZINCO") - _ttm("BIZCOST")) / ta,
        "roe":  _ttm("PARENETP") / _pit("PARESHARRIGH"),
        "roa":  _ttm("PARENETP") / ta,
        "cfoa": _ttm("MANANETR") / ta,
        "gmar": (_ttm("BIZINCO") - _ttm("BIZCOST")) / _ttm("BIZINCO"),
        "acc": -(_ttm("PARENETP") - _ttm("MANANETR")) / ta,   # 应计越低越好，取负
    }
    zs = [_xs_rank_z(v.replace([np.inf, -np.inf], np.nan)) for v in parts.values()]
    # 按可用分项求均值（JKP 用 mean()，核对 K9）
    num = sum(z.fillna(0) for z in zs)
    cnt = sum(z.notna().astype(float) for z in zs)
    return _xs_rank_z(num / cnt.replace(0, np.nan))


def _capex_abn() -> pd.DataFrame:
    """
    异常资本支出：本期 capex/营收 相对过去三年均值的偏离。
    Titman-Wei-Xie(2004)：过度投资预示低回报。
    """
    sale = _ttm("BIZINCO")
    ci = _ttm("ACQUASSETCASH") / sale.where(sale > 0)        # 营收 ≤ 0 置空（JKP）
    # 2026-12-11（核对 K4，JKP accounting_chars.sas:948-953）：过去三年 = 12 / 24 / 36 个月前三个值的均值，
    # 三者都非空才出值。原实现为 shift(12).rolling(24) ≈ 过去 2 年的月度均值。
    base = (ci.shift(12) + ci.shift(24) + ci.shift(36)) / 3
    # 基线 ≤ 0 置空（核对 S3-A301，hub 12-12）：TTM 资本支出可因重述 / 科目调整为负，负基线会让比值符号翻转。
    # JKP 原式（accounting_chars.sas:948-953）只对营收 ≤ 0 置空，这里是额外的异常值防护，不是 JKP 要求。
    return ci / base.where(base > 0) - 1
