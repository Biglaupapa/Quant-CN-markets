"""候选因子复核①：覆盖率、IC（分段 / 滞后 / 跳过首日）、分组多空（有覆盖股票内）、与既有因子秩相关、FM。

    python -B scripts/review_cand_metrics.py --g off|on

输出 output/candidates_review_1210/g_{g}/：coverage.csv、single.csv、ic_decay.csv、fm.csv、corr.csv（仅 g off）、
dirs.csv（各候选方向 = 2007–2018 的 IC 符号，供合成池检验用，不看 2019 起）、a6_decomp.csv。
"""
import argparse
import time

import numpy as np
import pandas as pd

from review_cand_common import (OUT, SEGS, POOL, NEIGH, START, END, load_cands, load_cache, returns, seg,
                                nw_t, sharpe, ir, set_g)

ap = argparse.ArgumentParser()
ap.add_argument("--g", choices=["on", "off"], required=True)
args = ap.parse_args()
t0 = time.time()
set_g(args.g)
from src.backtest.engine import group_return  # noqa: E402
from src.backtest.metrics import calc_ic  # noqa: E402
from src.factors.base import preprocess  # noqa: E402
from src.data.loader import load_data, to_monthly  # noqa: E402

O = OUT / f"g_{args.g}"
O.mkdir(parents=True, exist_ok=True)
ret, skip, day1, pool, capw = returns(args.g)
fwd, fwd_skip, fwd_day1 = ret.shift(-1), skip.shift(-1), day1.shift(-1)
IDX, COLS = ret.index, ret.columns
C = {k: v.reindex(index=IDX, columns=COLS) for k, v in load_cands().items()}
R = {k: v.reindex(index=IDX, columns=COLS) for k, v in load_cache(POOL + NEIGH).items()}
P = pool.reindex(index=IDX, columns=COLS).fillna(False).astype(bool)
print(f"[load] {time.time()-t0:.0f}s", flush=True)

# ── a6 分解（目标价空间 = 目标价 / 价格；把「目标价变化」和「价格变化」拆开）──────────────
DB = "/Users/louis/MyProjects/Database/data"
tp = pd.read_csv(f"{DB}/analyst/target_price.csv", index_col=0)
tp.index = pd.to_datetime(tp.index, format="mixed")
tp = tp.sort_index().resample("ME").last().reindex(index=IDX, columns=COLS)
close_m = to_monthly(load_data(["close"], start=START, end=END)["close"]).reindex(index=IDX, columns=COLS)
D6 = {"a6x_now": tp / close_m - 1,                       # 复现 a6：当月目标价 / 当月价
      "a6x_tp_stale": tp.shift(1) / close_m - 1,         # 上月目标价 / 当月价（只有价格是新的）
      "a6x_p_stale": tp / close_m.shift(1) - 1,          # 当月目标价 / 上月价（只有目标价是新的）
      "a6x_tp_rev": tp / tp.shift(1) - 1}                # 目标价月度修正
for k in list(D6):
    D6[k] = preprocess(D6[k].replace([np.inf, -np.inf], np.nan)).reindex(index=IDX, columns=COLS)
C.update(D6)

# ── 覆盖率：t 月末股票池内有值的比例 ──────────────────────────────────────
cov = pd.DataFrame({n: (f.notna() & P).sum(1) / P.sum(1) for n, f in C.items()})
cov.to_csv(O / "coverage.csv", encoding="utf-8-sig")

# ── 方向：只用 2007–2018 的 IC 符号 ───────────────────────────────────────
ICS = {n: calc_ic(f, fwd, method="spearman") for n, f in C.items()}
dirs = {n: int(np.sign(seg(ic, "2007–2018").mean()) or 1) for n, ic in ICS.items()}
pd.Series(dirs, name="dir").to_csv(O / "dirs.csv", encoding="utf-8-sig")
print(f"[ic] {time.time()-t0:.0f}s", flush=True)

# ── 单因子 ───────────────────────────────────────────────────────────────
rows, decay = {}, {}
for n, f in C.items():
    ic, d = ICS[n], dirs[n]
    c = cov[n]
    r = {"起": c[c > 0].index.min().strftime("%Y-%m") if (c > 0).any() else "",
         "覆盖 2007–12": c.loc[:"2012"].mean(), "覆盖 2013–18": c.loc["2013":"2018"].mean(),
         "覆盖 2019 起": c.loc["2019":].mean(), "方向(07–18)": d}
    ew = group_return(f, fwd, n_groups=5)["LS"] * d
    vw = group_return(f, fwd, n_groups=5, weights=capw)["LS"] * d
    for s in SEGS:
        x = seg(ic, s).dropna()
        r[f"IC {s}"], r[f"ICIR {s}"], r[f"月数 {s}"] = x.mean(), ir(x), len(x)
        r[f"EW夏普 {s}"], r[f"VW夏普 {s}"] = sharpe(seg(ew, s)), sharpe(seg(vw, s))
    r["EW年化LS(%)"] = ew.dropna().mean() * 1200
    sk = calc_ic(f, fwd_skip, method="spearman")
    d1 = calc_ic(f, fwd_day1, method="spearman")
    r["IC 跳过首日"], r["ICIR 跳过首日"] = sk.mean(), ir(sk)
    r["IC 仅首日"], r["ICIR 仅首日"] = d1.mean(), ir(d1)
    r["EW夏普 跳过首日"] = sharpe(group_return(f, fwd_skip, n_groups=5)["LS"] * d)
    rows[n] = r
    decay[n] = {f"IC lag{k}": calc_ic(f.shift(k), fwd, method="spearman").mean() for k in range(4)}
    decay[n].update({f"ICIR lag{k}": ir(calc_ic(f.shift(k), fwd, method="spearman")) for k in range(4)})
    print(f"  {n}  ICIR {r['ICIR 全样本']:+.3f}  EW {r['EW夏普 全样本']:.2f}  {time.time()-t0:.0f}s", flush=True)
# 参照：既有因子的 IC 衰减（判断「滞后即失效」是否只是短周期信号的正常衰减）
for n in ["reversal_20", "turnover_20_neutral", "rmax1_21"]:
    decay[f"[参照] {n}"] = {f"IC lag{k}": calc_ic(R[n].shift(k), fwd, method="spearman").mean() for k in range(4)}
    decay[f"[参照] {n}"].update({f"ICIR lag{k}": ir(calc_ic(R[n].shift(k), fwd, method="spearman"))
                                for k in range(4)})
pd.DataFrame(rows).T.to_csv(O / "single.csv", encoding="utf-8-sig")
pd.DataFrame(decay).T.to_csv(O / "ic_decay.csv", encoding="utf-8-sig")
print(f"[single] {time.time()-t0:.0f}s", flush=True)

# ── 秩相关（池内，月度截面 Spearman 均值；只在 g off 跑，g 对相关性影响很小）───────────────
if args.g == "off":
    def prank(x, m):
        return x.where(m).rank(axis=1)
    corr = {}
    for n, f in C.items():
        corr[n] = {}
        for r_, g_ in R.items():
            m = P & f.notna() & g_.notna()
            ok = m.sum(1) >= 50
            a, b = prank(f, m)[ok], prank(g_, m)[ok]
            corr[n][r_] = a.corrwith(b, axis=1).mean()
    pd.DataFrame(corr).T.to_csv(O / "corr.csv", encoding="utf-8-sig")
    print(f"[corr] {time.time()-t0:.0f}s", flush=True)

# ── FM：秩 → [-1,1]（池内），控制合成池 10 因子；两版：控制缺失剔除（同 11-17）/ 控制缺失按中位（0）──────
EXTRA = {"l2_limit_up_cnt_20": ["rmax1_21"], "l3_limit_down_cnt_20": ["rmax1_21"],
         "a4_ep_fy1": ["ep", "est_pe_ftm"], "a4_ep_fy1_lag1": ["ep", "est_pe_ftm"],
         "a6_tp_upside": ["est_pe_ftm"]}
Y = fwd.where(P).values


def urank(df):
    x = df.where(P)
    return (x.rank(axis=1, pct=True) * 2 - 1).values


RK = {n: urank(v) for n, v in R.items()}


def fm(cand, ctrls, fill):
    X0 = urank(cand)
    Xs = [RK[c] for c in ctrls]
    b = np.full(len(IDX), np.nan)
    nobs = []
    for t in range(len(IDX)):
        y, x0 = Y[t], X0[t]
        cs = [x[t] for x in Xs]
        if fill:
            cs = [np.where(np.isnan(c), 0.0, c) for c in cs]
        ok = ~np.isnan(y) & ~np.isnan(x0)
        for c in cs:
            ok &= ~np.isnan(c)
        if ok.sum() < 50:
            continue
        A = np.column_stack([np.ones(ok.sum()), x0[ok]] + [c[ok] for c in cs])
        coef, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
        b[t] = coef[1]
        nobs.append(ok.sum())
    return pd.Series(b, index=IDX), (np.mean(nobs) if nobs else np.nan)


fmr = {}
for n, f in C.items():
    r = {}
    b0, _ = fm(f, [], False)
    r["单变量 t"] = nw_t(b0)
    for tag, fill in [("剔除", False), ("中位填补", True)]:
        b, nob = fm(f, POOL + EXTRA.get(n, []), fill)
        r[f"截面只数 {tag}"] = nob
        for s in SEGS:
            x = seg(b, s)
            r[f"b(%) {tag} {s}"] = x.mean() * 100
            r[f"t {tag} {s}"] = nw_t(x)
    r["额外控制"] = ",".join(EXTRA.get(n, []))
    fmr[n] = r
    print(f"  FM {n}: 单 {r['单变量 t']:.2f}  控(剔除) {r['t 剔除 全样本']:.2f}  控(填补) {r['t 中位填补 全样本']:.2f}",
          flush=True)
pd.DataFrame(fmr).T.to_csv(O / "fm.csv", encoding="utf-8-sig")
print(f"[done] g={args.g} {time.time()-t0:.0f}s → {O}", flush=True)
