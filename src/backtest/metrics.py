# =============================================================================
# backtest/metrics.py
# 绩效指标计算
#
# 包含：
#   - 分组收益统计（年化收益、波动率、夏普比率、最大回撤、胜率）
#   - IC / RankIC 分析（月度截面相关性、ICIR）
#   - 多空对冲统计
#
# 来源：[orig] 因子框架.py 绩效指标 + [af] fama_macbeth.py IC 分析
# =============================================================================

import pandas as pd
import numpy as np
from scipy import stats
from typing import Optional


# -----------------------------------------------------------------------------
# 基础统计指标
# -----------------------------------------------------------------------------

def annualized_return(ret_series: pd.Series, freq: int = 12) -> float:
    """年化收益率（复利）"""
    n = len(ret_series.dropna())
    if n == 0:
        return np.nan
    cumret = (1 + ret_series.dropna()).prod()
    return cumret ** (freq / n) - 1


def annualized_volatility(ret_series: pd.Series, freq: int = 12) -> float:
    """年化波动率"""
    return ret_series.dropna().std() * np.sqrt(freq)


def sharpe_ratio(ret_series: pd.Series, freq: int = 12, rf: float = 0.0) -> float:
    """信息比率（Sharpe，无风险利率默认为 0）"""
    ann_ret = annualized_return(ret_series, freq) - rf
    ann_vol = annualized_volatility(ret_series, freq)
    return ann_ret / ann_vol if ann_vol > 0 else np.nan


def max_drawdown(ret_series: pd.Series) -> float:
    """最大回撤"""
    cumret = (1 + ret_series.fillna(0)).cumprod()
    roll_max = cumret.cummax()
    drawdown = (cumret - roll_max) / roll_max
    return drawdown.min()


def win_rate(ret_series: pd.Series) -> float:
    """月度胜率（正收益月份占比）"""
    valid = ret_series.dropna()
    return (valid > 0).sum() / len(valid) if len(valid) > 0 else np.nan


def group_summary(group_ret: pd.DataFrame, freq: int = 12) -> pd.DataFrame:
    """
    对分组收益表格生成汇总统计。

    Parameters
    ----------
    group_ret : pd.DataFrame
        由 engine.group_return() 输出，columns 包含 G1..Gn 和 LS
    freq : int
        数据频率（月度=12，季度=4）

    Returns
    -------
    pd.DataFrame
        汇总指标表，index=组别名称，columns=["年化收益","年化波动","夏普","最大回撤","胜率"]
    """
    records = {}
    for col in group_ret.columns:
        s = group_ret[col]
        records[col] = {
            "年化收益":  annualized_return(s, freq),
            "年化波动":  annualized_volatility(s, freq),
            "夏普比率":  sharpe_ratio(s, freq),
            "最大回撤":  max_drawdown(s),
            "月度胜率":  win_rate(s),
        }
    return pd.DataFrame(records).T


# -----------------------------------------------------------------------------
# IC / RankIC 分析
# -----------------------------------------------------------------------------

def calc_ic(
    factor: pd.DataFrame,
    forward_ret: pd.DataFrame,
    method: str = "spearman",
) -> pd.Series:
    """
    计算月度截面 IC（Information Coefficient）。

    Parameters
    ----------
    factor : pd.DataFrame
        因子值，index=月末日期，columns=股票代码
    forward_ret : pd.DataFrame
        下期收益率（factor 的 shift(-1)），相同维度
    method : str
        "pearson"  → Pearson IC（线性相关）
        "spearman" → Rank IC（秩相关，更稳健，默认）

    Returns
    -------
    pd.Series
        月度 IC 序列
    """
    common_idx  = factor.index.intersection(forward_ret.index)
    common_cols = factor.columns.intersection(forward_ret.columns)

    # ── 为什么是向量化而不是逐月循环 ────────────────────────────────────────
    # 原实现按 date 循环 234 次，每次做 4 次基于标签的 pandas 索引
    # （`.loc[date, common_cols]` + 三次 reindex/dropna），common_cols 有
    # 5867 个标签。scipy.spearmanr 本身在 5000 个元素上是毫秒级的，
    # 真正的开销全在这 936 次宽表标签索引上——实测每月约 90ms，
    # 62 个因子合计 **21.7 分钟，占整轮回测耗时的 95.4%**。
    #
    # 改法与本框架已有的四处向量化（见 CLAUDE.md「性能」一节）同源：
    # 循环外一次性对齐，然后按行做矩阵运算。
    #
    # 秩相关 = 秩上的 Pearson 相关，这是 Spearman 的定义本身，不是近似。
    # 关键是**掩码要先于排秩**：原实现是逐月把 factor 与 forward_ret 都非空
    # 的那批股票挑出来、再在这个存活子集上算秩。若先排秩后掩码，秩的分母
    # 会变，结果就不同了。下面 `where(mask)` 正是在复现这个顺序。
    F = factor.loc[common_idx, common_cols]
    R = forward_ret.loc[common_idx, common_cols]

    mask = F.notna() & R.notna()          # 逐格「两边都有值」
    F = F.where(mask)
    R = R.where(mask)

    if method == "spearman":
        # rank 默认 method="average"（并列取平均秩）、na_option="keep"，
        # 与 scipy.stats.rankdata 的默认行为一致。
        F = F.rank(axis=1)
        R = R.rank(axis=1)

    m = mask.to_numpy()
    n = m.sum(axis=1)
    a = np.nan_to_num(F.to_numpy(dtype=np.float64))   # 掩掉的格填 0
    b = np.nan_to_num(R.to_numpy(dtype=np.float64))

    # 按行去均值再算 Pearson。均值用掩码手算而不用 np.nanmean：
    # 整行全 NaN 时 nanmean 会抛 "Mean of empty slice" RuntimeWarning，
    # 而早期月份（2007 年前后上市公司少）这种行确实存在。
    # 去均值后必须再乘一次掩码——否则被掩掉的格会变成 −mean 混进求和。
    with np.errstate(invalid="ignore", divide="ignore"):
        a = (a - (a.sum(axis=1) / n)[:, None]) * m
        b = (b - (b.sum(axis=1) / n)[:, None]) * m

    with np.errstate(invalid="ignore", divide="ignore"):
        denom = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
        ic = np.where(denom > 0, (a * b).sum(axis=1) / denom, np.nan)

    # 原实现的 `len(both) < 10 → NaN` 规则，原样保留
    ic = np.where(n < 10, np.nan, ic)

    return pd.Series(ic, index=common_idx)


def ic_summary(ic_series: pd.Series) -> dict:
    """
    IC 统计汇总：均值、标准差、ICIR、显著月份占比。

    Returns
    -------
    dict
        {"IC均值", "IC标准差", "ICIR", "|IC|>0.02占比", "IC>0占比"}
    """
    valid = ic_series.dropna()
    return {
        "IC均值":       valid.mean(),
        "IC标准差":     valid.std(),
        "ICIR":         valid.mean() / valid.std() if valid.std() > 0 else np.nan,
        "|IC|>0.02占比": (valid.abs() > 0.02).mean(),
        "IC>0占比":     (valid > 0).mean(),
    }


# -----------------------------------------------------------------------------
# 单因子显著性：Newey-West t、多重检验校正、CAPM / CH-3 α
# （待办 #46 / #50；方案 docs/【方案】框架优化 2026-12.md 第三、五节，hub 12-11 裁定）
# -----------------------------------------------------------------------------

def bartlett_lrv(u: np.ndarray, lags: int) -> float:
    """
    去均值序列 u 的 Newey-West 长期方差（Bartlett 权重 1 − l/(L+1)，自协方差除以 n）：
        Σ_{l=-L..L} w_l · γ_l，γ_l = Σ_t u_t u_{t−l} / n
    与 ml/evaluate.dm_test 原实现逐运算一致（dm_test 现调用本函数）。L 取 min(lags, n−1)。
    """
    n = len(u)
    var = float((u ** 2).sum()) / n
    for lag in range(1, min(lags, n - 1) + 1):
        g = float((u[lag:] * u[:-lag]).sum()) / n
        var += 2.0 * (1.0 - lag / (lags + 1)) * g
    return var


def nw_mean_test(x: pd.Series, lags: int = 6) -> dict:
    """
    月度序列均值的 Newey-West t 检验（双侧，正态近似）。
    se = sqrt(LRV / n)；与 statsmodels OLS(x, 1) 的 HAC（maxlags=lags, use_correction=False）一致。
    少于 3 个观测返回 NaN。
    """
    v = pd.Series(x).dropna().to_numpy(dtype=np.float64)
    n = len(v)
    if n < 3:
        return {"n": n, "mean": np.nan, "se_nw": np.nan, "t": np.nan, "p": np.nan}
    m = float(v.mean())
    var = bartlett_lrv(v - m, lags) / n
    if not np.isfinite(var) or var <= 0:
        return {"n": n, "mean": m, "se_nw": np.nan, "t": np.nan, "p": np.nan}
    se = float(np.sqrt(var))
    t = m / se
    return {"n": n, "mean": m, "se_nw": se, "t": t, "p": float(2.0 * stats.norm.sf(abs(t)))}


def nw_ols(y: pd.Series, X: pd.DataFrame, lags: int = 6) -> dict:
    """
    时序 OLS（自动加常数项 const）+ Newey-West 协方差（Bartlett，maxlags=lags，无小样本修正）：
        cov = (X'X)^-1 · [Σ_l w_l Σ_t h_t h_{t−l}' （l = −L..L）] · (X'X)^-1，h_t = x_t · e_t
    与 statsmodels `OLS(y, add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})` 一致
    （其默认 use_correction=False、正态 p 值）。只用 y 与 X 都非空的行。
    返回 {"n", "params", "se", "t", "p", "r2"}（各为以 const + X 列为索引的 Series，r2 为数）。
    X 共线 / 矩阵奇异或病态（条件数 > 1e12）、结果非有限时，全部返回 NaN（不抛错；S2I-R01）。
    """
    df = pd.concat([pd.Series(y, name="__y__"), pd.DataFrame(X)], axis=1).dropna()
    cols = ["const"] + [c for c in df.columns if c != "__y__"]
    n, k = len(df), len(cols)
    nan = pd.Series(np.nan, index=cols)
    if n < k + 3:
        return {"n": n, "params": nan, "se": nan, "t": nan, "p": nan, "r2": np.nan}
    yv = df["__y__"].to_numpy(dtype=np.float64)
    Xv = np.column_stack([np.ones(n)] + [df[c].to_numpy(dtype=np.float64) for c in cols[1:]])
    XtX = Xv.T @ Xv
    bad = {"n": n, "params": nan, "se": nan, "t": nan, "p": nan, "r2": np.nan}
    if not np.all(np.isfinite(XtX)) or np.linalg.matrix_rank(Xv) < k or np.linalg.cond(XtX) > 1e12:
        return bad
    try:
        XtX_inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        return bad
    beta = XtX_inv @ (Xv.T @ yv)
    e = yv - Xv @ beta
    h = Xv * e[:, None]
    S = h.T @ h
    for lag in range(1, min(lags, n - 1) + 1):
        G = h[lag:].T @ h[:-lag]
        S += (1.0 - lag / (lags + 1)) * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    dg = np.diag(cov)
    if not np.all(np.isfinite(beta)) or not np.all(np.isfinite(dg)) or np.any(dg <= 0):
        return bad
    se = np.sqrt(dg)
    t = beta / se
    p = 2.0 * stats.norm.sf(np.abs(t))
    ss_res, ss_tot = float(e @ e), float(((yv - yv.mean()) ** 2).sum())
    return {"n": n, "params": pd.Series(beta, index=cols), "se": pd.Series(se, index=cols),
            "t": pd.Series(t, index=cols), "p": pd.Series(p, index=cols),
            "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan}


def p_adjust(p: pd.Series, method: str = "holm", m: Optional[int] = None) -> pd.Series:
    """
    多重检验校正（不依赖 statsmodels）：
      - "holm"：Holm 逐步下降，控制族错误率；
      - "bh"  ：Benjamini-Hochberg，返回 q 值（控制 FDR）。
    族大小 m 默认 = len(p)；可传更大的冻结族大小（hub 12-11 裁定 FP-R03：族在运行开始时冻结为全部
    启用因子，失败者 p 缺失仍计入族）——缺失 / 未出现的 p 一律按 1 处理（保守）。
    返回与输入同索引的 Series；缺失 p 的位置返回 NaN。
    """
    p = pd.Series(p, dtype="float64")
    m = len(p) if m is None else int(m)
    if m < len(p):
        raise ValueError(f"[metrics] p_adjust：族大小 m={m} 小于 p 的个数 {len(p)}")
    full = np.ones(m)
    obs = p.notna().to_numpy()
    full[: obs.sum()] = p[obs].to_numpy()
    order = np.argsort(full, kind="mergesort")
    ps = full[order]
    i = np.arange(1, m + 1)
    if method == "holm":
        adj = np.minimum(1.0, np.maximum.accumulate((m - i + 1) * ps))
    elif method == "bh":
        adj = np.minimum(1.0, np.minimum.accumulate((m / i * ps)[::-1])[::-1])
    else:
        raise ValueError(f"[metrics] p_adjust：未知 method={method!r}（holm / bh）")
    back = np.empty(m)
    back[order] = adj
    out = pd.Series(np.nan, index=p.index)
    out[obs] = back[: obs.sum()]
    return out


def factor_alpha(ls: pd.Series, factors: pd.DataFrame, lags: int = 6) -> dict:
    """
    多空月收益对因子收益的时序回归 α（NW）。

    月份对齐：`ls` 的索引是**组建月 t**（`engine.group_return` 的行，收益实现在 t+1 月）；
    `factors` 的索引是**收益月**（ff3_monthly.csv 的 date、ch3_monthly.csv 的 month_end）。
    故先把 ls 的索引 + 1 个月末，再按月内连接。多空是零成本组合，不减 RF。
    返回 {"n", "alpha_ann"（= 12 × 月 α）, "t", "p", "betas"（Series）}。
    """
    s = pd.Series(ls).dropna()
    s.index = pd.DatetimeIndex(s.index) + pd.offsets.MonthEnd(1)
    f = pd.DataFrame(factors).copy()
    f.index = pd.DatetimeIndex(f.index).to_period("M").to_timestamp("M")
    r = nw_ols(s, f, lags=lags)
    return {"n": r["n"], "alpha_ann": float(r["params"]["const"]) * 12, "t": float(r["t"]["const"]),
            "p": float(r["p"]["const"]), "betas": r["params"].drop("const")}


def _guard(row: dict, errors: list, label: str, fn) -> None:
    """单项计算的异常隔离：fn() 返回 dict 写入 row；出错只记到 errors，该项保持 NaN（S2I-R01）。"""
    try:
        row.update(fn())
    except Exception as e:                          # noqa: BLE001 —— 隔离是本函数的目的
        errors.append(f"{label}: {type(e).__name__}: {e}"[:200])


def single_factor_inference(
    results: dict,
    family: list,
    directions: dict,
    mkt_ff: Optional[pd.Series] = None,
    ch3: Optional[pd.DataFrame] = None,
    lags: int = 6,
) -> pd.DataFrame:
    """
    单因子显著性汇总表（每个族成员一行）。

    - 族 `family` = 运行开始时冻结的全部启用因子；不在 `results` 里（失败）的因子整行为 NaN，但仍计入族大小。
    - 多空：有方向的因子先对齐 `LS_aligned = direction × (Gn − G1)`，否则用原始 Gn − G1（aligned=False）。
      `directions` 可为静态 dict（{因子: ±1}）或逐月方向矩阵（月 × 因子，#51 `rolling_ic_directions`）：
      后者按 LS_aligned[t] = direction[t] × LS_raw[t] 逐月构造后再检验 / 回归（门禁 2），冷启动月不进样本。
    - 主检验 = 等权多空均值 NW t；IC 均值、市值加权多空均值各自在族内另做 Holm / BH（辅助）。
    - α（CAPM 用 `mkt_ff`；CAPM 稳健性用 ch3["MKT"]；CH-3 用 ch3[MKT, SMB, VMG]）的 p 只作描述，**不进检验族**。
      α 为**描述性**结果：ff3_monthly 的月度 MKT 与日度复合不完全一致（最大 4.3%，原因未确认，阶段 6 追查）。
    - 异常隔离（S2I-R01）：每个因子的 IC / 等权多空 / 市值加权多空 / 每组 α 各自 try，失败项为 NaN 并记入
      `errors` 列，不影响其他因子与族大小。
    """
    dynamic = isinstance(directions, pd.DataFrame)
    rows = {}
    for f in family:
        res = results.get(f)
        if dynamic:
            # 逐月方向（#51 门禁 2）：先构造 LS_aligned[t] = direction[t] × LS_raw[t]，再检验 / 回归；
            # 方向缺失的月份（冷启动）不进样本。不是事后乘方向。
            d = directions[f] if f in directions.columns else None
        else:
            d = directions.get(f)
        # 方向只对实际有结果的因子有意义（S2I-R02）：缺失行 aligned=False、direction=NaN
        if dynamic:
            dv = d.dropna() if d is not None else pd.Series(dtype=float)
            row = {"in_results": res is not None,
                   "direction": (float(dv.iloc[-1]) if len(dv) and res is not None else np.nan),
                   "aligned": bool(res is not None and d is not None),
                   "direction_mode": "rolling_ic" if d is not None else "",
                   "dir_flips": int((dv.diff().abs() > 0).sum()) if res is not None and d is not None else np.nan}
        else:
            row = {"in_results": res is not None,
                   "direction": d if (d is not None and res is not None) else np.nan,
                   "aligned": bool(res is not None and d is not None)}
        errs: list = []
        if res is not None:
            if dynamic:
                sign = (lambda idx, d=d: d.reindex(idx)) if d is not None else (lambda idx: 1)
            else:
                sign = (lambda idx, d=d: d) if d is not None else (lambda idx: 1)

            def _ic():
                ic = nw_mean_test(res["ic_series"], lags)
                return dict(n_months_ic=ic["n"], ic_mean=ic["mean"], ic_t_nw=ic["t"], ic_p=ic["p"])
            _guard(row, errs, "ic", _ic)

            specs = []
            if mkt_ff is not None:
                specs.append(("capm", pd.DataFrame({"MKT": mkt_ff})))
            if ch3 is not None:
                specs.append(("capm_ch3mkt", ch3[["MKT"]]))
                specs.append(("ch3", ch3[["MKT", "SMB", "VMG"]]))
            for tag, key in [("ls", "group_ret"), ("vw_ls", "group_ret_vw")]:
                g = res.get(key)
                if g is None or "LS" not in g:
                    continue
                ls = (g["LS"] * sign(g.index)).dropna() if dynamic else g["LS"] * sign(g.index)
                pre = f"{tag}_" if tag == "vw_ls" else ""

                def _mean(ls=ls, tag=tag):
                    r = nw_mean_test(ls, lags)
                    return {f"n_months_{tag}": r["n"], f"{tag}_mean": r["mean"],
                            f"{tag}_t_nw": r["t"], f"{tag}_p": r["p"]}
                _guard(row, errs, f"{tag}_mean", _mean)
                for name, X in specs:
                    def _alpha(ls=ls, X=X, name=name, pre=pre):
                        a = factor_alpha(ls, X, lags)
                        out_ = {f"{pre}{name}_alpha_ann": a["alpha_ann"], f"{pre}{name}_t": a["t"],
                                f"{pre}{name}_p": a["p"], f"{pre}n_months_{name}": a["n"]}
                        for b, v in a["betas"].items():
                            out_[f"{pre}{name}_b_{b.lower()}"] = float(v)
                        return out_
                    _guard(row, errs, f"{pre}{name}_alpha", _alpha)
        row["errors"] = "; ".join(errs) if errs else ""
        rows[f] = row
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "factor"
    m = len(family)
    for tag in ["ls", "ic", "vw_ls"]:
        if f"{tag}_p" not in out:
            out[f"{tag}_p"] = np.nan
        if f"{tag}_p" in out:
            out[f"{tag}_p_holm"] = p_adjust(out[f"{tag}_p"], "holm", m)
            out[f"{tag}_q_bh"] = p_adjust(out[f"{tag}_p"], "bh", m)
    if "ls_t_nw" not in out:
        out["ls_t_nw"] = np.nan
    if "ls_t_nw" in out:
        out["hlz_t3"] = (out["ls_t_nw"].abs() > 3).where(out["ls_t_nw"].notna())   # Harvey-Liu-Zhu (2016) 门槛
    out.attrs["family_size"] = m
    return out
