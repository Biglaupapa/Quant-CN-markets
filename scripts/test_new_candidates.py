"""新增 Database 数据的候选因子单因子测试（不进框架、不写 output/cache/）。

方案：docs/【方案】分析师预期与成交笔数候选因子.md（T1/T2、A1–A7）、
      docs/【方案】外资持股与涨跌停候选因子.md（N1–N3、L2/L3）。
因子在本脚本内构建，复用框架的股票池、收益、分组、IC、预处理函数。

用法：python scripts/test_new_candidates.py --g off|on [--out output/new_candidates_1116]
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
ap.add_argument("--out", default="output/new_candidates_1116")
ap.add_argument("--save", action="store_true", help="把候选因子矩阵存到 <out>/factors/")
args = ap.parse_args()

from src.config import settings  # noqa: E402
settings.FORMATION_CONFIG["exclude_bottom_size"] = (args.g == "on")

from src.main import BACKTEST_CONFIG, CACHE_DIR  # noqa: E402
from src.backtest.engine import calc_monthly_returns, group_return, formation_weights  # noqa: E402
from src.backtest.metrics import calc_ic, group_summary, ic_summary  # noqa: E402
from src.data.loader import load_data, to_monthly  # noqa: E402
from src.data.universe import build_investable_mask, apply_universe  # noqa: E402
from src.factors.base import preprocess  # noqa: E402

DB = Path("/Users/louis/MyProjects/Database/data")
START, END = BACKTEST_CONFIG["start"], BACKTEST_CONFIG["end"]
NG = 5
MINP = settings.MIN_ROLLING_VALID_DAYS
OUT = (ROOT / args.out / f"g_{args.g}").resolve()
OUT.mkdir(parents=True, exist_ok=True)


def rd(rel):
    d = pd.read_csv(DB / rel, index_col=0, low_memory=False)
    d.index = pd.to_datetime(d.index, format="mixed")
    return d.sort_index()


def me(d):
    """月频表（月末最后交易日标签）→ 日历月末标签，与框架一致。"""
    return d.resample("ME").last()


ret = calc_monthly_returns(start=START, end=END, market="A")
fwd = ret.shift(-1)
cap_w = formation_weights(start=START, end=END, market="A")
COLS = ret.columns

mask_d = build_investable_mask(start=START, end=END, freq="D")
base = load_data(["amt", "volume", "close", "neg_market_value", "market_value"], start=START, end=END)
log_negmv = np.log(to_monthly(apply_universe(base["neg_market_value"], mask_d)).replace(0, np.nan))
mv_m = to_monthly(base["market_value"]).replace(0, np.nan)
close_m = to_monthly(base["close"])

F = {}       # name -> 月度因子（已预处理）
NOTE = {}

# ───────────────────────── T1 / T2 成交笔数 ─────────────────────────
tc = rd("trade_count/trade_count.csv").reindex(index=base["amt"].index, columns=base["amt"].columns)
tc = tc.where(tc > 0)
for nm, num in [("t1_amt_per_trade", base["amt"]), ("t2_vol_per_trade", base["volume"])]:
    x = apply_universe(num / tc, mask_d)
    raw = to_monthly(x.rolling(20, min_periods=MINP).mean())
    F[nm] = preprocess(raw)
    F[nm + "_neutral"] = preprocess(raw, neutralize="size", log_mktcap=log_negmv)
    NOTE[nm] = "20 日均值，原始"
    NOTE[nm + "_neutral"] = "20 日均值，对 log 流通市值中性化"

# ───────────────────────── A1–A7 分析师 ─────────────────────────
A = lambda f: me(rd(f"analyst/{f}.csv")).reindex(columns=COLS)  # noqa: E731
fy1 = A("est_net_profit_fy1")
cy = {k: A(f"{k}_cy") for k in ["est_net_profit", "est_net_profit_std", "est_inst_num",
                                  "est_np_up_num", "est_np_down_num"]}
py = {k: A(f"{k}_py").reindex(index=fy1.index) for k in cy}

# 1–3 月逐只判断 FY1 属于 py 还是 cy；4–12 月用 cy
q1 = pd.Series(fy1.index.month <= 3, index=fy1.index)
is_py = (fy1.sub(py["est_net_profit"]).abs() <= 1e-6 * fy1.abs().clip(lower=1)) & q1.values[:, None]
is_cy = (fy1.sub(cy["est_net_profit"]).abs() <= 1e-6 * fy1.abs().clip(lower=1))
use_py = is_py  # 两者都相等时归 py（1–3 月 FY1 绝大多数是上一年）
M = {k: cy[k].where(~use_py, py[k]) for k in cy}
amb = (fy1.notna() & ~is_py & ~is_cy & q1.values[:, None]).sum().sum()
NOTE["_splice"] = f"1–3 月 FY1 既不等于 py 也不等于 cy 的格数：{int(amb)}"

# FY1 对应的财年标签：年份 − use_py
fy_year = pd.DataFrame(np.repeat(fy1.index.year.values[:, None], fy1.shape[1], 1),
                       index=fy1.index, columns=COLS) - use_py.astype(int)
fy_year = fy_year.where(fy1.notna())
same_fy = fy_year.eq(fy_year.shift(1))

# A1 预期修正：ΔFY1 / |FY1_{t-1}|；另一版 ΔFY1 / 总市值（避免分母接近 0）
d_fy1 = (fy1 - fy1.shift(1)).where(same_fy)
a1 = d_fy1 / fy1.shift(1).abs().where(fy1.shift(1).abs() > 0)
F["a1_rev"] = preprocess(a1)
F["a1_rev_mv"] = preprocess(d_fy1 / mv_m.reindex_like(fy1))
NOTE["a1_rev"] = "ΔFY1/|FY1(t-1)|，年度切换月不差分"
NOTE["a1_rev_mv"] = "ΔFY1/总市值，年度切换月不差分"

# A2 净上调比例
n_inst = M["est_inst_num"]
up = M["est_np_up_num"].where(n_inst.notna()).fillna(0).where(n_inst.notna())
dn = M["est_np_down_num"].where(n_inst.notna()).fillna(0).where(n_inst.notna())
F["a2_net_up"] = preprocess((up - dn) / n_inst.where(n_inst > 0))
NOTE["a2_net_up"] = "(调高−调低)/预测家数，按 FY1 归属拼 py/cy"

# A3 分歧度：std / |mean|，家数 ≥ 3；|mean| 低于截面 5% 分位剔除
mu = M["est_net_profit"].abs()
thr = mu.where(n_inst >= 3).quantile(0.05, axis=1)
a3 = (M["est_net_profit_std"] / mu).where((n_inst >= 3) & mu.gt(thr, axis=0))
F["a3_disp"] = preprocess(a3)
NOTE["a3_disp"] = "std/|mean|，家数≥3，|mean| 低于截面 5% 分位剔除"

# A4 预期 EP
F["a4_ep_fy1"] = preprocess(fy1 / mv_m.reindex_like(fy1))
NOTE["a4_ep_fy1"] = "FY1 净利润 / 总市值"

# A5 覆盖度（市值中性化）
ri = A("rating_inst_num")
F["a5_cov_neutral"] = preprocess(np.log1p(n_inst), neutralize="size", log_mktcap=log_negmv)
F["a5_rating_cov_neutral"] = preprocess(np.log1p(ri), neutralize="size", log_mktcap=log_negmv)
NOTE["a5_cov_neutral"] = "log(1+预测家数)，流通市值中性化；仅有覆盖股票"
NOTE["a5_rating_cov_neutral"] = "log(1+评级家数)，流通市值中性化；仅有覆盖股票"

# A6 目标价空间
tp = A("target_price")
F["a6_tp_upside"] = preprocess(tp / close_m.reindex_like(tp) - 1)
NOTE["a6_tp_upside"] = "目标价 / 不复权收盘 − 1"

# A7 评级（1=买入…5=卖出，数值越小越看好）
ra = A("rating_avg")
F["a7_rating"] = preprocess(ra)
F["a7_rating_chg"] = preprocess(ra - ra.shift(1))
NOTE["a7_rating"] = "综合评级水平（1 买入 … 5 卖出）"
NOTE["a7_rating_chg"] = "综合评级月度变化"

# 前视对照：分析师因子整体滞后 1 个月
for k in ["a1_rev", "a2_net_up", "a4_ep_fy1", "a6_tp_upside", "a7_rating_chg"]:
    F[k + "_lag1"] = F[k].shift(1)
    NOTE[k + "_lag1"] = "同上，滞后 1 个月（前视对照）"

# ───────────────────────── N1–N3 北向 ─────────────────────────
nb = rd("northbound/northbound_free_float_pct.csv").reindex(columns=COLS)
nb_m = nb[nb.index <= "2024-07-31"].resample("ME").last()
nb_q = nb[nb.index.is_quarter_end | (nb.index.month.isin([3, 6, 9, 12]) &
                                      (nb.index.to_series().dt.days_in_month - nb.index.day <= 4))]
nb_q = nb_q.resample("QE").last()
for lag in [0, 1]:
    s = f"_lag{lag}"
    F["n1_nb_hold" + s] = preprocess(nb_m.shift(lag))
    F["n2_nb_chg_1m" + s] = preprocess((nb_m - nb_m.shift(1)).shift(lag))
    q = (nb_q - nb_q.shift(1))
    q.index = q.index + pd.offsets.MonthEnd(0)
    qm = q.reindex(ret.index).ffill(limit=2)          # 季末值用于其后 3 个组建日
    F["n3_nb_chg_q" + s] = preprocess(qm.shift(lag))
    NOTE["n1_nb_hold" + s] = f"月末占自由流通 %，至 2024-07，滞后 {lag} 月"
    NOTE["n2_nb_chg_1m" + s] = f"月度占比变化（pp），至 2024-07，滞后 {lag} 月"
    NOTE["n3_nb_chg_q" + s] = f"季度占比变化（pp），季末值沿用 3 个月，滞后 {lag} 月"

# ───────────────────────── L2 / L3 涨跌停 ─────────────────────────
for nm, f in [("l2_limit_up_cnt_20", "is_limit_up"), ("l3_limit_down_cnt_20", "is_limit_down")]:
    raw = rd(f"limit/{f}.csv").reindex(columns=COLS)
    hit = raw.eq("是").astype(float).where(raw.notna())
    cnt = hit.rolling(20, min_periods=MINP).sum()
    F[nm] = to_monthly(cnt)          # 离散计数，不做 z-score（与 f_score 同样按秩分组）
    NOTE[nm] = "过去 20 交易日涨停/跌停天数，2015 起"

# ───────────────────────── 评估 ─────────────────────────
REF = ["size", "turnover_20_neutral", "amihud", "reversal_20", "ep", "est_pe_ftm"]
refs = {}
for r in REF:
    d = pd.read_csv(CACHE_DIR / f"{r}.csv", index_col=0)
    d.index = pd.to_datetime(d.index)
    refs[r] = d


def xcorr(a, b):
    a, b = a.align(b, join="inner")
    a, b = a.where(b.notna()), b.where(a.notna())
    c = a.rank(axis=1).corrwith(b.rank(axis=1), axis=1)
    return c.dropna().mean()


def evaluate(f, fwd_):
    ic = calc_ic(f, fwd_, method="spearman")
    st = ic_summary(ic)
    d = np.sign(st["IC均值"]) or 1
    row = {"月数": int(ic.notna().sum()),
           "起": ic.dropna().index.min().strftime("%Y-%m") if ic.notna().any() else "",
           "月均只数": round(float(f.where(fwd_.notna()).notna().sum(1).replace(0, np.nan).mean())),
           "IC": st["IC均值"], "ICIR": st["ICIR"], "t(IC)": st["ICIR"] * np.sqrt(ic.notna().sum())}
    for tag, w in [("EW", None), ("VW", cap_w)]:
        gr = group_return(f, fwd_, n_groups=NG, weights=w)
        gr["LS"] = gr["LS"] * d                      # 翻到「做多好的一端」后再算全部指标（含回撤）
        s = group_summary(gr, freq=12)
        row[f"{tag}_LS年化"] = s.loc["LS", "年化收益"]
        row[f"{tag}_LS夏普"] = s.loc["LS", "夏普比率"]
        if tag == "EW":
            row["EW_LS回撤"] = s.loc["LS", "最大回撤"]
    for r in ["size", "turnover_20_neutral", "amihud"]:
        row[f"ρ_{r}"] = xcorr(f, refs[r])
    return row


if args.save:   # 因子矩阵存档（与 output/cache/ 同格式），供 FM 回归 / ML 读取；因子值不依赖规则 g
    fd = (ROOT / args.out / "factors").resolve()
    fd.mkdir(parents=True, exist_ok=True)
    for nm, f in F.items():
        f.reindex(columns=COLS).to_csv(fd / f"{nm}.csv")

rows = {}
for nm, f in F.items():
    f = f.reindex(columns=COLS)
    print(f"  评估 {nm} ...", flush=True)
    rows[nm] = evaluate(f, fwd)
    rows[nm]["说明"] = NOTE.get(nm, "")

# 有覆盖股票池内的对照：既有因子限定在 FY1 非空的股票上
cov = fy1.notna()
for r in REF:
    nm = f"[对照·有覆盖] {r}"
    rows[nm] = evaluate(refs[r].where(cov.reindex_like(refs[r]).fillna(False)), fwd)
    rows[nm]["说明"] = "既有因子，限定为 FY1 有值的股票"
for r in REF:
    nm = f"[对照·全市场] {r}"
    rows[nm] = evaluate(refs[r], fwd)
    rows[nm]["说明"] = "既有因子缓存（未重算）"

res = pd.DataFrame(rows).T
res.to_csv(OUT / "summary.csv", encoding="utf-8-sig")
pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 40)
print(f"\n区间 {START} ~ {END}，{NG} 分组；规则 g（剔最小 30%）= {args.g}")
print("LS 按各自 IC 方向翻转（正 = 做多好的一端）；ρ 为与既有因子的月度截面秩相关均值")
print(NOTE["_splice"])
print(res.drop(columns="说明").to_string(float_format=lambda x: f"{x:.3f}"))
print(f"\n→ {OUT / 'summary.csv'}")
