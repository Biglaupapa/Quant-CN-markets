"""候选因子复核（2026-12-10）公共部分：数据加载、方向、分段、NW t。只读框架，不写 output/cache/。

区间固定 2007-01 ~ 2026-10（与 output/new_candidates_1116/ 及 output/cache/ 末月一致，不随今天的 BACKTEST_END 变）。
候选因子矩阵直接读 output/new_candidates_1116/factors/（11-16 由 scripts/test_new_candidates.py --save 生成，不重建）。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

START, END = "2007-01-01", "2026-10-31"
CAND_DIR = ROOT / "output/new_candidates_1116/factors"
OUT = ROOT / "output/candidates_review_1210"
OUT.mkdir(parents=True, exist_ok=True)

SEGS = {"全样本": (None, None), "2007–2018": (None, "2018-12-31"),
        "2019 起": ("2019-01-01", None), "2023 起": ("2023-01-01", None)}

# 机制上可比的既有因子（相关性用）：合成池 10 个 + 5 个近邻
POOL = ["turnover_20_neutral", "reversal_20", "roll_spread", "cs_spread", "amihud", "volatility_30",
        "overnight_ret", "size", "bm", "pe1"]
NEIGH = ["rmax1_21", "turn_std_21", "ep", "est_pe_ftm", "momentum_12_1"]


def set_g(g):
    from src.config import settings
    settings.FORMATION_CONFIG["exclude_bottom_size"] = (g == "on")


def rd(p):
    d = pd.read_csv(p, index_col=0)
    d.index = pd.to_datetime(d.index)
    return d


def cand_names():
    return sorted(p.stem for p in CAND_DIR.glob("*.csv"))


def load_cands():
    return {n: rd(CAND_DIR / f"{n}.csv") for n in cand_names()}


def load_cache(names):
    from src.main import CACHE_DIR
    return {n: rd(CACHE_DIR / f"{n}.csv") for n in names}


def returns(g):
    """月度收益（框架口径）+ 跳过 t+1 月首个交易日的收益 + 首日收益。三者都只对 t 月末入池的股票有值。"""
    set_g(g)
    from src.backtest.engine import calc_monthly_returns, formation_pool, formation_weights
    from src.data.loader import load_data
    ret = calc_monthly_returns(start=START, end=END, market="A")
    close = load_data(["close_adj"], start=START, end=END)["close_adj"]
    cf = close.ffill(limit=5)                       # 首日停牌按最后价（与持有期停牌按最后价一致）
    first_day = close.index.to_series().groupby(close.index.to_period("M")).min()
    c_first = cf.loc[first_day.values]
    c_first.index = c_first.index + pd.offsets.MonthEnd(0)
    close_me = close.resample("ME").last().ffill(limit=1)
    c_first = c_first.reindex(index=close_me.index, columns=close_me.columns)
    mask = ret.notna()
    skip = (close_me / c_first - 1).where(mask)     # t+1 月：首日收盘 → 月末收盘
    day1 = (c_first / close_me.shift(1) - 1).where(mask)
    pool = formation_pool(start=START, end=END, market="A")
    capw = formation_weights(start=START, end=END, market="A")
    return ret, skip, day1, pool, capw


def seg(s, name):
    a, b = SEGS[name]
    return s.loc[a:b]


def nw_t(x, lags=6):
    x = pd.Series(x).dropna()
    n = len(x)
    if n < 12:
        return np.nan
    u = x.values - x.mean()
    s = (u ** 2).sum() / n
    for L in range(1, lags + 1):
        s += 2 * (1 - L / (lags + 1)) * (u[L:] * u[:-L]).sum() / n
    return x.mean() / np.sqrt(s / n)


def sharpe(ls):
    from src.backtest.metrics import sharpe_ratio
    ls = ls.dropna()
    return sharpe_ratio(ls) if len(ls) >= 12 else np.nan


def ir(ic):
    ic = ic.dropna()
    return ic.mean() / ic.std() if len(ic) >= 12 else np.nan
