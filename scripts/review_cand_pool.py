"""候选因子复核②：加入合成池（逐个）+ 11-19 三项缺口。须先跑 review_cand_metrics.py（读 dirs.csv、fm.csv、single.csv）。

    python -B scripts/review_cand_pool.py --g off|on

与 src.main 合成同口径：restrict_to_pool（池内去极值 + 标准化）→ 方向对齐 → 等权（忽略 NaN）→ 5 分组。
候选方向 = 2007–2018 的 IC 符号（dirs.csv），不看 2019 起。只是分析，不改 COMBINE_FACTORS。
新因子先对齐池因子日期轴（否则 combine_factors 取日期交集会把合成截短，见方案 §6.x）。

输出 output/candidates_review_1210/g_{g}/：
  pool_add.csv        逐个加入：分段 EW / VW 夏普、Δ、月度多空差 NW t
  pool_ls.csv         各方案月度 EW 多空序列（供复核）
  gap1_select.csv     缺口 1：2007–2018 选、2019 起检验
  gap2_mix.csv        缺口 2：混合打分偏差拆分
  gap2_decomp.csv     缺口 2：G5 / G1 收益按「有覆盖 / 无覆盖」拆成权重变化与组内收益变化
  gap3_yearly.csv     缺口 3：逐年
  gap3_tests.csv      缺口 3：趋势与 2023 起 vs 之前的差异检验
"""
import argparse
import time

import numpy as np
import pandas as pd

from review_cand_common import OUT, SEGS, POOL, load_cands, load_cache, returns, seg, nw_t, sharpe, set_g

ap = argparse.ArgumentParser()
ap.add_argument("--g", choices=["on", "off"], required=True)
args = ap.parse_args()
t0 = time.time()
set_g(args.g)
from src.main import FACTOR_DIRECTIONS  # noqa: E402
from src.backtest.engine import group_return  # noqa: E402
from src.backtest.metrics import calc_ic  # noqa: E402
from src.strategy.optimizer import group_by_score  # noqa: E402
from src.strategy.combine_factors import align_factor_directions, restrict_to_pool, combine_factors  # noqa: E402
import statsmodels.api as sm  # noqa: E402

O = OUT / f"g_{args.g}"
ret, _, _, pool, capw = returns(args.g)
fwd = ret.shift(-1)
F = load_cache(POOL)
IDX = F[POOL[0]].index
CAND = {k: v.reindex(IDX) for k, v in load_cands().items()}
dirs = pd.read_csv(O / "dirs.csv", index_col=0)["dir"].to_dict()
DIRS = {**{n: FACTOR_DIRECTIONS[n] for n in POOL}, **dirs}
STD = restrict_to_pool({**F, **CAND}, pool)
print(f"[load] {time.time()-t0:.0f}s", flush=True)


def comp_of(names, fill0=None):
    d = align_factor_directions({k: STD[k] for k in names}, DIRS)
    if fill0:                                   # 缺失的新因子按 0（截面均值）计入，等权分母固定
        for k in fill0:
            ref = d[POOL[0]].notna().reindex(index=d[k].index, columns=d[k].columns).fillna(False).astype(bool)
            d[k] = d[k].mask(d[k].isna() & ref, 0.0)
    return combine_factors(d, weights="equal")


def ls(comp, w=None, where=None):
    c = comp if where is None else comp.where(where.reindex_like(comp).fillna(False).astype(bool))
    return group_return(c, fwd, n_groups=5, weights=w)["LS"]


def nwt_diff(d):
    d = d.dropna()
    if len(d) < 12:
        return np.nan, np.nan
    r = sm.OLS(d.values, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    return d.mean() * 100, r.tvalues[0]


base = comp_of(POOL)
LS = {"基准": ls(base)}
LSV = {"基准": ls(base, capw)}
IC = {"基准": calc_ic(base, fwd, method="spearman")}
SETS = {"+4（a1/a2/a7/l2，11-18 方案）": ["a1_rev", "a2_net_up", "a7_rating", "l2_limit_up_cnt_20"]}
names = [n for n in CAND if not n.startswith("a6x_")]
for n in names:
    SETS[f"+ {n}"] = [n]

rows = []
for nm, add in SETS.items():
    c = comp_of(POOL + add)
    LS[nm], LSV[nm] = ls(c), ls(c, capw)
    IC[nm] = calc_ic(c, fwd, method="spearman")
    for s in SEGS:
        e, v = seg(LS[nm], s), seg(LSV[nm], s)
        eb, vb = seg(LS["基准"], s), seg(LSV["基准"], s)
        m, t = nwt_diff(e - eb)
        rows.append({"方案": nm, "区间": s, "EW夏普": sharpe(e), "ΔEW夏普": sharpe(e) - sharpe(eb),
                     "VW夏普": sharpe(v), "ΔVW夏普": sharpe(v) - sharpe(vb),
                     "ΔIC": seg(IC[nm], s).mean() - seg(IC["基准"], s).mean(),
                     "月度多空差(%)": m, "NW t": t})
    print(f"  {nm}  {time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv(O / "pool_add.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(LS).to_csv(O / "pool_ls.csv", encoding="utf-8-sig")

# ═════════ 缺口 1：2007–2018 选，2019 起检验 ═════════
# 候选范围：各族 lag0 版本（lag1 是稳健性对照，a6x_* 是诊断，不参选）；北向 2017-03 起，2018 年底前不足 24 个月，不参选
fm = pd.read_csv(OUT / "g_off" / "fm.csv", index_col=0) if args.g == "on" else pd.read_csv(O / "fm.csv", index_col=0)
pa = pd.DataFrame(rows)
pa_in = pa[pa["区间"] == "2007–2018"].set_index("方案")
elig = [n for n in names if "lag1" not in n and not n.startswith("n")]
sel_rows, sel = [], []
for n in elig:
    t_in = fm.loc[n, "t 中位填补 2007–2018"]
    d_in = pa_in.loc[f"+ {n}", "ΔEW夏普"]
    ok = (abs(t_in) >= 3.0) and (d_in > 0)
    sel_rows.append({"因子": n, "FM t（g 关，控制池，中位填补，2007–18）": t_in,
                     "单独加入 ΔEW夏普（2007–18）": d_in, "入选": ok})
    if ok:
        sel.append(n)
# 同族只留一个（取样本内 FM |t| 最大）
fam = {}
for n in sel:
    k = n.split("_")[0]
    if k not in fam or abs(fm.loc[n, "t 中位填补 2007–2018"]) > abs(fm.loc[fam[k], "t 中位填补 2007–2018"]):
        fam[k] = n
sel = sorted(fam.values())
c_sel = comp_of(POOL + sel)
LS["+样本内选出"] = ls(c_sel)
LSV["+样本内选出"] = ls(c_sel, capw)
for s in ["2007–2018", "2019 起", "2023 起"]:
    e, eb = seg(LS["+样本内选出"], s), seg(LS["基准"], s)
    m, t = nwt_diff(e - eb)
    sel_rows.append({"因子": f"[检验] 合成池 + {'/'.join(sel)}｜{s}", "基准EW夏普": sharpe(eb), "EW夏普": sharpe(e),
                     "ΔEW夏普": sharpe(e) - sharpe(eb),
                     "ΔVW夏普": sharpe(seg(LSV["+样本内选出"], s)) - sharpe(seg(LSV["基准"], s)),
                     "月度多空差(%)": m, "NW t": t})
pd.DataFrame(sel_rows).to_csv(O / "gap1_select.csv", index=False, encoding="utf-8-sig")
print(f"[gap1] 选出 {sel}  {time.time()-t0:.0f}s", flush=True)

# ═════════ 缺口 2：混合打分偏差 ═════════
ADD = SETS["+4（a1/a2/a7/l2，11-18 方案）"]
ANA = ["a1_rev", "a2_net_up", "a7_rating"]
covd = (sum(STD[k].notna().astype(int) for k in ANA).gt(0)          # 有任一分析师因子
        .reindex(index=base.index, columns=base.columns).fillna(False).astype(bool))
c4 = comp_of(POOL + ADD)
c4_f0 = comp_of(POOL + ADD, fill0=ADD)


def vmatch(c):
    """按月在「有覆盖 / 无覆盖」两组内各自标准化，消除因平均因子数不同导致的分散度差异。"""
    out = c.copy() * np.nan
    for m_ in [covd, ~covd]:
        x = c.where(m_.reindex_like(c).fillna(False))
        out = out.fillna(x.sub(x.mean(1), axis=0).div(x.std(1), axis=0))
    return out


mix = {"基准（全池）": ls(base), "+4 默认（忽略缺失）": ls(c4), "+4 缺失填 0": ls(c4_f0),
       "+4 分组内再标准化": ls(vmatch(c4)), "基准 vs 分组内再标准化（对照）": ls(vmatch(base)),
       "基准｜仅有覆盖": ls(base, where=covd), "+4｜仅有覆盖": ls(c4, where=covd),
       "基准｜仅无覆盖": ls(base, where=~covd), "+4｜仅无覆盖": ls(c4, where=~covd)}
g_rows = []
for k, v in mix.items():
    for s in SEGS:
        g_rows.append({"方案": k, "区间": s, "EW夏普": sharpe(seg(v, s)), "年化LS(%)": seg(v, s).dropna().mean() * 1200})
# 有覆盖股票在 G1 / G5 中的占比
P = pool.reindex(index=IDX, columns=base.columns).fillna(False)
for k, c in [("基准", base), ("+4", c4), ("+4 缺失填 0", c4_f0), ("+4 分组内再标准化", vmatch(c4))]:
    gr = group_by_score(c.where(fwd.reindex_like(c).notna()), n_groups=5)
    cv = covd.reindex_like(gr).fillna(False)
    for gg in [1, 5]:
        inG = gr.eq(gg)
        sh = (inG & cv).sum(1) / inG.sum(1).replace(0, np.nan)
        g_rows.append({"方案": f"有覆盖占比 G{gg}｜{k}", "区间": "全样本", "EW夏普": sh.mean()})
allsh = (covd & fwd.reindex_like(covd).notna()).sum(1) / fwd.reindex_like(covd).notna().sum(1)
g_rows.append({"方案": "有覆盖占比｜全池", "区间": "全样本", "EW夏普": allsh.mean()})
pd.DataFrame(g_rows).to_csv(O / "gap2_mix.csv", index=False, encoding="utf-8-sig")

# G5 / G1 收益拆分：r_G = w_cov·r_cov + w_unc·r_unc；Δr_G = Σ(Δw·r̄) + Σ(w̄·Δr)
def parts(c):
    gr = group_by_score(c.where(fwd.reindex_like(c).notna()), n_groups=5)
    cv = covd.reindex_like(gr).fillna(False)
    R_ = fwd.reindex_like(gr)
    out = {}
    for gg in [1, 5]:
        inG = gr.eq(gg)
        n = inG.sum(1).replace(0, np.nan)
        for tag, m_ in [("cov", cv), ("unc", ~cv)]:
            sel_ = inG & m_
            out[(gg, tag, "w")] = sel_.sum(1) / n
            out[(gg, tag, "r")] = R_.where(sel_).mean(1)
    return out


pb, p4 = parts(base), parts(c4)
dec = []
for s in SEGS:
    row = {"区间": s}
    tot = 0
    for gg in [5, 1]:
        sign = 1 if gg == 5 else -1
        for tag in ["cov", "unc"]:
            wb, w4 = seg(pb[(gg, tag, "w")], s), seg(p4[(gg, tag, "w")], s)
            rb, r4 = seg(pb[(gg, tag, "r")], s).fillna(0), seg(p4[(gg, tag, "r")], s).fillna(0)
            mixc = sign * ((w4 - wb) * (rb + r4) / 2).mean() * 1200
            within = sign * (((wb + w4) / 2) * (r4 - rb)).mean() * 1200
            row[f"G{gg} {tag} 权重变化"] = mixc
            row[f"G{gg} {tag} 组内收益变化"] = within
            tot += mixc + within
    row["合计 ΔLS 年化(%)（≈）"] = tot
    row["实际 ΔLS 年化(%)"] = (seg(LS["+4（a1/a2/a7/l2，11-18 方案）"], s) - seg(LS["基准"], s)).mean() * 1200
    dec.append(row)
pd.DataFrame(dec).to_csv(O / "gap2_decomp.csv", index=False, encoding="utf-8-sig")
print(f"[gap2] {time.time()-t0:.0f}s", flush=True)

# ═════════ 缺口 3：逐年 ═════════
k4 = "+4（a1/a2/a7/l2，11-18 方案）"
yr = []
for y in range(2007, 2027):
    b_, a_ = LS["基准"].loc[str(y)].dropna(), LS[k4].loc[str(y)].dropna()
    row = {"年": y, "月数": len(b_), "基准年化LS(%)": b_.mean() * 1200, "+4年化LS(%)": a_.mean() * 1200,
           "Δ(%)": (a_ - b_).mean() * 1200, "Δ>0 月占比": ((a_ - b_) > 0).mean(),
           "ΔIC": IC[k4].loc[str(y)].mean() - IC["基准"].loc[str(y)].mean()}
    for n in ADD:
        row[f"IC {n}"] = calc_ic(CAND[n].loc[str(y)], fwd.loc[str(y)], method="spearman").mean() * DIRS[n]
    yr.append(row)
pd.DataFrame(yr).to_csv(O / "gap3_yearly.csv", index=False, encoding="utf-8-sig")

d = (LS[k4] - LS["基准"]).dropna()
tt = np.arange(len(d)) / 12.0
tests = []
r = sm.OLS(d.values * 100, sm.add_constant(tt)).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
tests.append({"检验": "月度多空差对时间（年）回归：斜率 %/月/年", "估计": r.params[1], "NW t": r.tvalues[1]})
dum = (d.index >= "2023-01-01").astype(float)
r = sm.OLS(d.values * 100, sm.add_constant(dum)).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
tests.append({"检验": "2023 起 − 2007–2022 的月度多空差之差（%/月）", "估计": r.params[1], "NW t": r.tvalues[1]})
dum = (d.index >= "2019-01-01").astype(float)
r = sm.OLS(d.values * 100, sm.add_constant(dum)).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
tests.append({"检验": "2019 起 − 2007–2018 的月度多空差之差（%/月）", "估计": r.params[1], "NW t": r.tvalues[1]})
for a, b in [("2007", "2022"), ("2023", "2026")]:
    x = d.loc[a:b]
    m, t = nwt_diff(x)
    tests.append({"检验": f"{a}–{b} 月度多空差均值（%/月）", "估计": m, "NW t": t, "月数": len(x),
                  "标准误(%/月)": x.std() * 100 / np.sqrt(len(x))})
# 单因子 IC：2023 起 vs 之前
for n in ADD:
    ic = calc_ic(CAND[n], fwd, method="spearman") * DIRS[n]
    ic = ic.dropna()
    dum = (ic.index >= "2023-01-01").astype(float)
    r = sm.OLS(ic.values, sm.add_constant(dum)).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    tests.append({"检验": f"{n} IC：2023 起 − 之前", "估计": r.params[1], "NW t": r.tvalues[1],
                  "之前均值": r.params[0]})
pd.DataFrame(tests).to_csv(O / "gap3_tests.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(LS).to_csv(O / "pool_ls.csv", encoding="utf-8-sig")
print(f"[done] g={args.g} {time.time()-t0:.0f}s → {O}", flush=True)
