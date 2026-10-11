"""聚源估值新口径 6 个因子 + 股息率改源（dividend_yield → 财汇滚动，dividend_yield_last = 原 Choice）单因子回测。

复用 Quant 主流程函数（同 compare_turnover_ff.py），等权 / 市值加权并报，规则 g 按 settings 当前开关。
2026-10-10 方案见 docs/【方案】聚源估值新口径候选因子.md。
用法：python3 scripts/test_jydb_valuation.py [要强制重算的因子名 ...]
"""
import sys
sys.path.insert(0, "/Users/louis/MyProjects/Quant")
import pandas as pd

from src.main import _get_factor_func, _load_factor_cached, BACKTEST_CONFIG, _as_list, FACTOR_DIRECTIONS, formation_weights
from src.config.settings import FORMATION_CONFIG
from src.backtest.engine import calc_monthly_returns, group_return
from src.backtest.metrics import calc_ic, group_summary, ic_summary

NEW = ["ep_fwd_hist", "cfp_fwd_hist", "ncfp_ttm", "pe_rev_cagr3y", "dy_cal_lyr",   # dy_rpt_lyr 10-11 删除
       "dividend_yield"]   # dividend_yield_last 10-11 删除
REF = ["ep", "cfp", "sp", "est_peg"]          # 对照（读既有缓存）
start, end = BACKTEST_CONFIG["start"], BACKTEST_CONFIG["end"]
ng = _as_list(BACKTEST_CONFIG["n_groups"])[0]
force = set(sys.argv[1:]) | {"dividend_yield"}   # dividend_yield 数据源已换，旧缓存作废

ret = calc_monthly_returns(start=start, end=end, market="A")
fwd = ret.shift(-1)
cap_w = formation_weights(start=start, end=end, market="A")
rows, facs = {}, {}
for n in NEW + REF:
    f = _load_factor_cached(n, _get_factor_func(n), start, end, n in force, cache_prefix="")
    facs[n] = f
    d = FACTOR_DIRECTIONS.get(n, 1)
    ic = calc_ic(f, fwd, method="spearman")
    st = ic_summary(ic)
    r = {"方向": d, "月均只数": round(float(f.notna().sum(1).replace(0, float('nan')).mean())),
         "IC均值": st["IC均值"], "ICIR": st["ICIR"]}
    for tag, w in [("EW", None), ("VW", cap_w)]:
        s = group_summary(group_return(f, fwd, n_groups=ng, weights=w), freq=12)
        r[f"{tag} LS年化"] = s.loc["LS", "年化收益"] * d
        r[f"{tag} LS夏普"] = s.loc["LS", "夏普比率"] * d
    rows[n] = r

pd.set_option("display.width", 220)
print(f"\n区间 {start} ~ {end}，{ng} 分组；规则 g（剔最小 30%）= {FORMATION_CONFIG['exclude_bottom_size']}")
print("LS 已按 FACTOR_DIRECTIONS 翻转（正 = 按设定方向赚钱）\n")
print(pd.DataFrame(rows).T.to_string(float_format=lambda x: f"{x:.4f}"))

print("\n截面秩相关（月度 Spearman 均值）")
for a, b in [("ep_fwd_hist", "ep"), ("cfp_fwd_hist", "cfp"), ("ncfp_ttm", "cfp"), ("pe_rev_cagr3y", "ep"),
             ("dividend_yield", "dy_cal_lyr"),
             ]:
    fa, fb = facs[a].align(facs[b], join="inner")
    c = fa.T.rank().corrwith(fb.T.rank()).dropna()
    print(f"  {a:16s} vs {b:20s}: {c.mean():.3f}")
