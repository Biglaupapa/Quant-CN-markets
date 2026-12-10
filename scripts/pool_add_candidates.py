"""候选因子加入现有合成池（10 因子等权）的效果：逐个加入 + 5 个一起加入。

与 src.main 合成流程同口径：限定组建日股票池 → 池内去极值 / 标准化（#34）→ 方向对齐 → 等权。
新因子方向按经济含义预先设定（不看样本外）。报全样本 2007 起、2015 起（涨跌停数据起点）、ML 同期样本外 2019 起三段，EW / VW。
只是分析，不改 COMBINE_FACTORS。

    python scripts/pool_add_candidates.py --g off|on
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
from src.main import BACKTEST_CONFIG, CACHE_DIR, COMBINE_FACTORS, FACTOR_DIRECTIONS  # noqa: E402
from src.backtest.engine import calc_monthly_returns, formation_pool, formation_weights, group_return  # noqa: E402
from src.backtest.metrics import calc_ic, annualized_return, sharpe_ratio, max_drawdown  # noqa: E402
from src.strategy.combine_factors import align_factor_directions, restrict_to_pool, combine_factors  # noqa: E402

D = (ROOT / args.dir).resolve()
POOL = COMBINE_FACTORS["microstructure"] + COMBINE_FACTORS["fundamental"]
# 新因子方向（经济含义：预期上调 / 净上调 / 覆盖多 → 好；评级数值大 = 偏卖出、近期涨停多 → 差）
NEW = {"a1_rev": 1, "a2_net_up": 1, "a7_rating": -1, "a5_rating_cov_neutral": 1, "l2_limit_up_cnt_20": -1}
EXTRA = {"n3_nb_chg_q_lag1": 1}   # 北向：ML 中因缺失率被剔除，这里单独看（2017 起）
S, E = BACKTEST_CONFIG["start"], BACKTEST_CONFIG["end"]


def rd(p):
    d = pd.read_csv(p, index_col=0)
    d.index = pd.to_datetime(d.index)
    return d


ret = calc_monthly_returns(start=S, end=E, market="A")
fwd = ret.shift(-1)
pool = formation_pool(start=S, end=E, market="A")
capw = formation_weights(start=S, end=E, market="A")
F = {n: rd(CACHE_DIR / f"{n}.csv") for n in POOL}
# combine_factors 取各因子日期交集：新因子先对齐到池因子日期轴（缺的月份 = NaN），否则 l2（2015 起）会把整个合成截到 2015
IDX = F[POOL[0]].index
F.update({n: rd(D / "factors" / f"{n}.csv").reindex(IDX) for n in {**NEW, **EXTRA}})
DIRS = {**{n: FACTOR_DIRECTIONS[n] for n in POOL}, **NEW, **EXTRA}
STD = restrict_to_pool(F, pool)


def stats(comp, a):
    ic = calc_ic(comp, fwd, method="spearman").loc[a:].dropna()
    out = {"IC": ic.mean(), "ICIR": ic.mean() / ic.std()}
    for tag, w in [("EW", None), ("VW", capw)]:
        ls = group_return(comp, fwd, n_groups=5, weights=w)["LS"].loc[a:].dropna()
        out[f"{tag}年化"] = annualized_return(ls)      # 与框架 group_summary 同口径（几何年化）
        out[f"{tag}夏普"] = sharpe_ratio(ls)
        out[f"{tag}回撤"] = max_drawdown(ls)
    return out


variants = {"基准：10 因子": POOL}
for n in NEW:
    variants[f"+ {n}"] = POOL + [n]
variants["+ 5 个一起"] = POOL + list(NEW)
variants["+ 4 个（不含 a5）"] = POOL + [n for n in NEW if n != "a5_rating_cov_neutral"]
for n in EXTRA:
    variants[f"+ {n}（北向，2017 起）"] = POOL + [n]

rows = []
for name, names in variants.items():
    comp = combine_factors(align_factor_directions({k: STD[k] for k in names}, DIRS), weights="equal")
    for seg, a in [("全样本 2007 起", "2007-01-01"), ("2015 起（涨跌停数据起点）", "2015-01-01"),
                   ("样本外 2019 起", "2019-01-01")]:
        rows.append({"方案": name, "区间": seg, **stats(comp, a)})
    print(f"  {name} 完成", flush=True)

res = pd.DataFrame(rows)
base = res[res["方案"] == "基准：10 因子"].set_index("区间")
for c in ["ICIR", "EW夏普", "VW夏普"]:
    res[f"Δ{c}"] = res[c] - res["区间"].map(base[c])
out = D / f"g_{args.g}" / "pool_add.csv"
res.to_csv(out, index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
print(f"\n规则 g = {args.g}；合成池 10 因子等权 + 候选；5 分组")
print(res.round(3).to_string(index=False))
print(f"→ {out}")
