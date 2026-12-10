"""候选因子的增量定价能力：Fama-MacBeth 回归，控制现有合成池 10 因子。

    r_{i,t+1} = a_t + b_t · cand_{i,t} + Σ c_{k,t} · ctrl_{k,i,t} + e
每月截面 OLS（各变量截面秩 → [-1,1]，与 ML 同口径，系数可比），b_t 取时间序列均值，NW 6 阶 t。
同时报不加控制的单变量 FM。样本：候选与全部控制变量非空、且在组建日股票池内（收益非空）。

用法：python scripts/fm_new_candidates.py --g off|on [--dir output/new_candidates_1116]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ap = argparse.ArgumentParser()
ap.add_argument("--g", choices=["on", "off"], required=True)
ap.add_argument("--dir", default="output/new_candidates_1116")
args = ap.parse_args()

from src.config import settings  # noqa: E402
settings.FORMATION_CONFIG["exclude_bottom_size"] = (args.g == "on")
from src.main import BACKTEST_CONFIG, CACHE_DIR  # noqa: E402
from src.backtest.engine import calc_monthly_returns  # noqa: E402

CTRL = ["turnover_20_neutral", "reversal_20", "roll_spread", "cs_spread", "amihud", "volatility_30",
        "overnight_ret", "size", "bm", "pe1"]          # 现有合成池
EXTRA = {"l2_limit_up_cnt_20": ["rmax1_21"], "l3_limit_down_cnt_20": ["rmax1_21"],
         "a4_ep_fy1": ["ep", "est_pe_ftm"], "a6_tp_upside": ["est_pe_ftm"]}   # 机制上最接近的既有因子

D = (ROOT / args.dir).resolve()


def rd(p):
    d = pd.read_csv(p, index_col=0)
    d.index = pd.to_datetime(d.index)
    return d


def unit_rank(d):
    return d.rank(axis=1, pct=True) * 2 - 1


ret = calc_monthly_returns(start=BACKTEST_CONFIG["start"], end=BACKTEST_CONFIG["end"], market="A")
fwd = ret.shift(-1)
ctrl = {k: unit_rank(rd(CACHE_DIR / f"{k}.csv")) for k in set(CTRL) | {x for v in EXTRA.values() for x in v}}


def nw_t(x, lags=6):
    x = x.dropna()
    n = len(x)
    if n < 12:
        return np.nan
    u = x - x.mean()
    s = (u ** 2).sum() / n
    for L in range(1, lags + 1):
        s += 2 * (1 - L / (lags + 1)) * (u[L:].values * u[:-L].values).sum() / n
    return x.mean() / np.sqrt(s / n)


def fm(y, xs):
    idx = y.index
    for x in xs.values():
        idx = idx.intersection(x.index)
    coefs, nobs = [], []
    for t in idx:
        cols = y.columns
        Y = y.loc[t]
        X = pd.DataFrame({k: v.loc[t].reindex(cols) for k, v in xs.items()})
        ok = Y.notna() & X.notna().all(axis=1)
        if ok.sum() < 50:
            continue
        A = np.column_stack([np.ones(ok.sum()), X[ok].values])
        b, *_ = np.linalg.lstsq(A, Y[ok].values, rcond=None)
        coefs.append(pd.Series(b[1:], index=X.columns, name=t))
        nobs.append(ok.sum())
    c = pd.DataFrame(coefs)
    return c, (np.mean(nobs) if nobs else np.nan)


rows = {}
for p in sorted((D / "factors").glob("*.csv")):
    nm = p.stem
    cand = unit_rank(rd(p))
    y = fwd.reindex(columns=cand.columns)
    c1, n1 = fm(y, {"cand": cand})
    xs = {"cand": cand, **{k: ctrl[k] for k in CTRL + EXTRA.get(nm, [])}}
    c2, n2 = fm(y, xs)
    rows[nm] = {"月数": len(c2), "截面只数": round(n2) if n2 == n2 else np.nan,
                "单变量 b(%)": c1["cand"].mean() * 100, "单变量 t": nw_t(c1["cand"]),
                "控制后 b(%)": c2["cand"].mean() * 100 if len(c2) else np.nan,
                "控制后 t": nw_t(c2["cand"]) if len(c2) else np.nan,
                "额外控制": ",".join(EXTRA.get(nm, []))}
    print(f"  {nm}: t 单 {rows[nm]['单变量 t']:.2f} → 控 {rows[nm]['控制后 t']:.2f}", flush=True)

res = pd.DataFrame(rows).T
out = D / f"g_{args.g}" / "fm.csv"
out.parent.mkdir(parents=True, exist_ok=True)
res.to_csv(out, encoding="utf-8-sig")
pd.set_option("display.width", 200)
print(f"\n规则 g = {args.g}；b = 秩 [-1,1] 从最低到最高的月收益差的一半（%）；NW 6 阶 t")
print("控制变量：合成池 10 因子" + "（部分候选另加机制最近的既有因子，见末列）")
print(res.to_string(float_format=lambda x: f"{x:.3f}"))
print(f"→ {out}")
