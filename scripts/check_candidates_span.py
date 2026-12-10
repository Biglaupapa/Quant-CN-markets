"""候选因子加入合成池后的时间长度、覆盖率、分段夏普与月度多空差检验（2026-11-19，方案文档 §6.z）。只是分析。

    python scripts/check_candidates_span.py off|on
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path("/Users/louis/MyProjects/Quant"); sys.path.insert(0, str(ROOT))
g = sys.argv[1]
from src.config import settings
settings.FORMATION_CONFIG["exclude_bottom_size"] = (g == "on")
from src.main import BACKTEST_CONFIG, CACHE_DIR, COMBINE_FACTORS, FACTOR_DIRECTIONS
from src.backtest.engine import calc_monthly_returns, formation_pool, group_return
from src.backtest.metrics import sharpe_ratio
from src.strategy.combine_factors import align_factor_directions, restrict_to_pool, combine_factors
D = ROOT / "output/new_candidates_1116"
POOL = COMBINE_FACTORS["microstructure"] + COMBINE_FACTORS["fundamental"]
NEW = {"a1_rev": 1, "a2_net_up": 1, "a7_rating": -1, "l2_limit_up_cnt_20": -1}
S, E = BACKTEST_CONFIG["start"], BACKTEST_CONFIG["end"]
def rd(p):
    d = pd.read_csv(p, index_col=0); d.index = pd.to_datetime(d.index); return d
fwd = calc_monthly_returns(start=S, end=E, market="A").shift(-1)
pool = formation_pool(start=S, end=E, market="A")
F = {n: rd(CACHE_DIR / f"{n}.csv") for n in POOL}
IDX = F[POOL[0]].index
raw = {n: rd(D / "factors" / f"{n}.csv") for n in NEW}
print("列数：池因子", F[POOL[0]].shape[1], {n: raw[n].shape[1] for n in NEW})
print("列交集损失：", len(F[POOL[0]].columns.difference(raw["a1_rev"].columns)))
F.update({n: raw[n].reindex(IDX) for n in NEW})
STD = restrict_to_pool(F, pool)
DIRS = {**{n: FACTOR_DIRECTIONS[n] for n in POOL}, **NEW}
cb = combine_factors(align_factor_directions({k: STD[k] for k in POOL}, DIRS), "equal")
c4 = combine_factors(align_factor_directions({k: STD[k] for k in POOL + list(NEW)}, DIRS), "equal")
print("合成日期：基准", cb.index.min().date(), "~", cb.index.max().date(), len(cb), "｜ +4", c4.index.min().date(), "~", c4.index.max().date(), len(c4))
nb, n4 = cb.notna().sum(1), c4.notna().sum(1)
print("月均打分股票数：基准", int(nb.mean()), " +4", int(n4.mean()), " 最大差", int((nb - n4).abs().max()))
# 每年：新因子在股票池内覆盖率
cov = pd.DataFrame({n: STD[n].notna().sum(1) / nb for n in NEW}).loc[S:]
anyc = sum(STD[n].notna().astype(int) for n in ["a1_rev","a2_net_up","a7_rating"]).gt(0).sum(1) / nb
cov["分析师任一"] = anyc
print("\n新因子在股票池内覆盖率（年均）"); print(cov.groupby(cov.index.year).mean().round(2).to_string())
# 分段夏普
def ls(c): return group_return(c, fwd, n_groups=5)["LS"].dropna()
lb, l4 = ls(cb), ls(c4)
print("\n分段 EW 夏普（基准 → +4，Δ）")
for a, b in [("2007","2010"),("2011","2014"),("2015","2018"),("2019","2022"),("2023","2026"),("2007","2014"),("2015","2026")]:
    x, y = sharpe_ratio(lb.loc[a:b]), sharpe_ratio(l4.loc[a:b])
    print(f"  {a}-{b}: {x:.2f} → {y:.2f}  Δ{y-x:+.2f}  ({len(lb.loc[a:b])} 月)")
d = (l4 - lb).dropna()
print(f"\n月度 LS 差值：均值 {d.mean()*100:.2f}%/月, t(NW6) ", end="")
import statsmodels.api as sm
r = sm.OLS(d.values, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": 6}); print(f"{r.tvalues[0]:.2f}")
for a,b in [("2007","2014"),("2015","2026"),("2019","2026")]:
    dd=d.loc[a:b]; r=sm.OLS(dd.values,np.ones(len(dd))).fit(cov_type="HAC",cov_kwds={"maxlags":6}); print(f"  {a}-{b}: {dd.mean()*100:.2f}%/月 t {r.tvalues[0]:.2f}")
