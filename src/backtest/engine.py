# =============================================================================
# backtest/engine.py
# 月度/季度分组回测核心
#
# 回测逻辑（2026-10-01 起与文献对齐，见 docs/【方法】回测口径与文献对齐.md）：
#   - 月度换仓：t 月末组建（只用 t 月及以前信息筛选），持有 t+1 月
#   - 月度收益率 = t+1 月末后复权收盘价 / t 月末后复权收盘价 - 1（收盘到收盘，LSY / HQZ / JKP）
#   - 持有期不再筛选：t+1 月被戴 ST、停牌，收益照算（停牌日收盘价为停牌前价格，自然按最后价）
#   - 退市：收益算到最后交易日，不打折
#
# 2026-10-01 之前：月初开盘买入、月末收盘卖出，且持有期价格套用了 t+1 月逐日投资域掩码
# → 持有期被 ST / 停牌的股票收益被截断或丢弃（丢弃者真实收益中位 −6.3%），系统性高估收益。
# 开盘入场口径未找到文献采用，已删除。
# =============================================================================

import pandas as pd
import numpy as np
from typing import Optional

from src.data.loader import load_data, load_data_hk
from src.data.universe import build_formation_mask, build_investable_mask_hk


def formation_pool(
    start: Optional[str] = None,
    end: Optional[str] = None,
    market: str = "A",
    formation_config: Optional[dict] = None,
) -> pd.DataFrame:
    """t 月末组建日股票池（月末 × 股票，bool）。A 股 = build_formation_mask，港股 = 月度投资域。"""
    if market == "HK":
        return build_investable_mask_hk(start=start, end=end, freq="M")
    return build_formation_mask(start=start, end=end, config=formation_config)


def formation_weights(
    start: Optional[str] = None,
    end: Optional[str] = None,
    market: str = "A",
) -> Optional[pd.DataFrame]:
    """组合市值加权的权重：t 月末 A 股市值（与规则 g 同一函数 `universe.formation_market_cap`）。

    港股无 A 股市值口径，返回 None（只报等权）。（待办 #40，2026-10-06）
    """
    if market != "A":
        return None
    from src.data.universe import formation_market_cap
    return formation_market_cap(start, end)


def calc_monthly_returns(
    start: Optional[str] = None,
    end: Optional[str] = None,
    market: str = "A",
    formation_config: Optional[dict] = None,
) -> pd.DataFrame:
    """
    月度持有收益率矩阵（收盘到收盘，持有期不筛选）。

        ret[m] = close_adj[m 月最后交易日] / close_adj[m-1 月最后交易日] - 1

    index = 收益实现月的月末（与原约定一致：调用方用 `.shift(-1)` 得到 t 月因子对应的 t+1 月收益）。

    两层，各管一件事：

    1. **组建（t 月末）**：t 月末不在组建日股票池（universe.build_formation_mask）的股票，
       其 t+1 月收益置 NaN。只用 t 月末信息，
       在这里落实是因为所有下游（单因子 IC、分组、合成、ML 基准）都用这张矩阵——一处生效。
       （因子侧按日计算后取「当月最后有效值」，月末当天停牌 / ST 的股票仍带因子值，
       2026-10-01 实测占各因子 1%~3%；不能依赖因子侧自己剔除。）
    2. **持有（t+1 月）**：价格**不套投资域掩码**。入组后发生的 ST、停牌、退市都按真实价格计入
       ——LSY / HQZ / JKP 的口径，避免「持续筛选预先排除未来输家」。

    - 停牌：原始数据停牌日 CLOSE 为停牌前价格 → 自然按最后价，整月停牌收益为 0
      （在市期内 close_adj 无 NaN，核对 S0-22 / 阶段 2 已确认）
    - 退市：最后成交日 L 之后到摘牌，close_adj 沿用 L 价；摘牌后的第一个月由
      `ffill(limit=1)` 补 L 价（收益为 0），再往后为空。实际持仓中依赖该 ffill 的格数为 0
      （组建日规则 b 已排除摘牌前停牌的股票）
    - 不打退市折价（A 股文献未加；退市整理期跌幅已在价格中）

    Parameters
    ----------
    market : str
        "A"（默认，A股）或 "HK"（港股）
    formation_config : dict, optional
        覆盖 settings.FORMATION_CONFIG（仅 A 股），用于逐条规则对比
    end : str, optional
        不传时默认截到**上一个完整月末**（与 `main.BACKTEST_END` 同一规则），
        避免把数据末端的未完月（如只有 4 个交易日）当成完整月收益（核对 S2-Q01，2026-12-10）。
        传了 `end` 的调用行为不变。
    """
    if end is None:
        end = str((pd.Timestamp.today().to_period("M") - 1).to_timestamp("M").date())
    loader = load_data_hk if market == "HK" else load_data
    close = loader(["close_adj"], start=start, end=end).get("close_adj")
    if close is None:
        raise ValueError(f"[engine] 缺少 close_adj 数据（market={market}）")

    # 持有：不套掩码的月末（或当月最后可得）收盘价
    close_me = close.resample("ME").last().ffill(limit=1)
    ret = close_me / close_me.shift(1) - 1

    # 组建：t 月末可投资 → 才有 t+1 月收益（shift(1) 把 t 月末的判断对齐到 t+1 行）
    formed = formation_pool(start, end, market, formation_config).shift(1)
    formed = formed.reindex(index=ret.index, columns=ret.columns).fillna(False).astype(bool)
    return ret.where(formed)


def formation_non_micro(
    start: Optional[str] = None,
    end: Optional[str] = None,
    formation_config: Optional[dict] = None,
) -> pd.DataFrame:
    """
    #45 非微盘断点 / VW-cap 用的股票集合：组建日股票池 ∩ 非「最小 bottom_size_pct」（规则 g 的同一判据，
    `universe.bottom_size_mask`）。g 关时即 g 开池；g 开时即组建池本身。只用 t 月末信息。
    """
    from src.config.settings import FORMATION_CONFIG
    from src.data.universe import bottom_size_mask
    cfg = {**FORMATION_CONFIG, **(formation_config or {})}
    pool = formation_pool(start, end, "A", formation_config)
    small = bottom_size_mask(pool.index, pool.columns, start, end, cfg.get("sample"), cfg["bottom_size_pct"])
    return pool & ~small


def vw_cap_level(cap: pd.DataFrame, mask: pd.DataFrame, pct: float = 0.80) -> pd.Series:
    """
    #45 VW-cap 的每月**市值金额**上限：`mask` 内（g 开池）股票 t 月末 A 股市值的第 pct 分位（元）。
    JKP「capped value weight」用 NYSE 第 80 百分位；本框架以 g 开池 80 分位作 A 股类比（hub 12-11 定）。
    """
    c = cap.reindex(index=mask.index, columns=mask.columns).where(mask & (cap > 0))
    return c.quantile(pct, axis=1)


def group_return(
    factor: pd.DataFrame,
    monthly_ret: pd.DataFrame,
    n_groups: int = 5,
    weights: Optional[pd.DataFrame] = None,
    bp_mask: Optional[pd.DataFrame] = None,
    weight_cap: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """
    分组回测：按因子得分分成 n_groups 组，计算每组等权月度收益率。

    Parameters
    ----------
    factor : pd.DataFrame
        月度因子值，index=月末日期，columns=股票代码
    monthly_ret : pd.DataFrame
        月度收益率（由 calc_monthly_returns() 计算）
    n_groups : int
        分组数（5 或 10）
    weights : pd.DataFrame, optional
        组内加权的权重（t 月末 A 股市值，`formation_weights`）。None = 等权。
        分组成员与等权**完全相同**（同一分位点），只改组内收益的加权方式；
        权重缺失或 ≤ 0 的股票只在市值加权的组内均值中不计入。（#40）
    bp_mask : pd.DataFrame, optional
        #45 非微盘断点：分位点只用掩码内股票（`formation_non_micro`）计算，组建池全体股票按同一分位点入组。
        None = 默认（全体定断点），行为不变。
    weight_cap : pd.Series, optional
        #45 VW-cap：按月的**市值金额**上限（`vw_cap_level`，元）。组内权重 = min(ME_i, 上限_t)，截断的是
        金额，之后组内归一化。只在传了 `weights` 时生效；某月上限缺失则该月不截断。None = 不截断。

    Returns
    -------
    pd.DataFrame
        各分组月度收益率，index=日期，columns=["G1","G2",...,"Gn","LS"]
        "LS" 列为多空组合（Gn - G1）
    """
    from src.strategy.optimizer import group_by_score

    # 对齐时间和股票
    common_idx  = factor.index.intersection(monthly_ret.index)
    common_cols = factor.columns.intersection(monthly_ret.columns)

    factor_aligned = factor.reindex(index=common_idx, columns=common_cols)
    ret_aligned    = monthly_ret.reindex(index=common_idx, columns=common_cols)

    # 分位点只在组建日股票池内切（与 calc_ic 先掩码后排秩一致）。
    # calc_monthly_returns 对不在 t 月末股票池的股票置 NaN，故「下期收益非空」即入池。
    # 原实现在因子全截面上切分位、求均值时才丢弃无收益股票：规则 g 打开时最小 30%
    # 有因子值无收益，size 的 G1 有 196/237 个月整组为空（2026-10-04 发现）。
    factor_aligned = factor_aligned.where(ret_aligned.notna())

    if bp_mask is None:
        groups = group_by_score(factor_aligned, n_groups=n_groups)
    else:
        groups = group_by_score(factor_aligned, n_groups=n_groups,
                                bp_mask=bp_mask.reindex(index=common_idx, columns=common_cols).fillna(False))
    w_aligned = (weights.reindex(index=common_idx, columns=common_cols)
                 if weights is not None else None)
    if w_aligned is not None and weight_cap is not None:
        lvl = weight_cap.reindex(common_idx).to_numpy(dtype=np.float64)[:, None]
        wv = w_aligned.to_numpy(dtype=np.float64)
        w_aligned = pd.DataFrame(np.where(np.isfinite(lvl), np.minimum(wv, lvl), wv),
                                 index=w_aligned.index, columns=w_aligned.columns)

    records = []
    for date in common_idx:
        row_g   = groups.loc[date]
        row_ret = ret_aligned.loc[date]
        record  = {}
        row_w = w_aligned.loc[date] if w_aligned is not None else None
        for g in range(1, n_groups + 1):
            stocks_in_group = row_g[row_g == g].index
            valid_ret       = row_ret.reindex(stocks_in_group).dropna()
            if row_w is None:
                record[f"G{g}"] = valid_ret.mean() if len(valid_ret) > 0 else np.nan
            else:
                w = row_w.reindex(valid_ret.index)
                ok = w.notna() & (w > 0)
                record[f"G{g}"] = (float((valid_ret[ok] * w[ok]).sum() / w[ok].sum())
                                   if ok.any() else np.nan)
        record["LS"] = record.get(f"G{n_groups}", np.nan) - record.get("G1", np.nan)
        records.append(record)

    return pd.DataFrame(records, index=common_idx)
