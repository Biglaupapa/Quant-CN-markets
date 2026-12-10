"""规则 c 门槛改为 min(15, 当月全市场交易日数)（2026-12-10）的核对：各月股票池数量，改前 / 改后对比。

    python -B scripts/check_rule_c.py save before   # 改代码前跑，存改前数量
    python -B scripts/check_rule_c.py save after    # 改代码后跑
    python -B scripts/check_rule_c.py compare
输出 output/rule_c_1210/。
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
O = ROOT / "output/rule_c_1210"
O.mkdir(parents=True, exist_ok=True)

if sys.argv[1] == "save":
    from src.config import settings
    from src.data.universe import build_formation_mask
    from src.data.loader import load_data
    out = {}
    for g in [False, True]:
        m = build_formation_mask("2005-01-01", None, config={"exclude_bottom_size": g})
        out[f"g_{'on' if g else 'off'}"] = m.sum(axis=1)
    lsy = {"sample": "lsy", "exclude_bottom_size": True}          # ch_builder / replicate_lsy 的口径同 g 开
    st = pd.to_numeric(load_data(["trade_status"])["trade_status"].stack(), errors="coerce").unstack()
    td = (st == 1).any(axis=1)
    out["全市场交易日数"] = td.groupby(td.index.to_period("M")).sum().to_timestamp("M").reindex(out["g_off"].index)
    out["日度索引行数"] = st.index.to_series().groupby(st.index.to_period("M")).size().to_timestamp("M").reindex(out["g_off"].index)
    pd.DataFrame(out).to_csv(O / f"pool_counts_{sys.argv[2]}.csv", encoding="utf-8-sig")
    print(pd.DataFrame(out).tail(14).to_string())
else:
    b = pd.read_csv(O / "pool_counts_before.csv", index_col=0, parse_dates=True)
    a = pd.read_csv(O / "pool_counts_after.csv", index_col=0, parse_dates=True)
    df = pd.DataFrame({"全市场交易日数": a["全市场交易日数"], "门槛": a["全市场交易日数"].clip(upper=15),
                       "g关 改前": b["g_off"], "g关 改后": a["g_off"], "g开 改前": b["g_on"], "g开 改后": a["g_on"]})
    df["g关 变化"] = df["g关 改后"] - df["g关 改前"]
    df["g开 变化"] = df["g开 改后"] - df["g开 改前"]
    low = df[df["门槛"] < 15]
    low.to_csv(O / "months_below_15.csv", encoding="utf-8-sig")
    print("门槛 < 15 的月份：\n", low.to_string())
    other = df[(df["门槛"] >= 15) & ((df["g关 变化"] != 0) | (df["g开 变化"] != 0))]
    print(f"\n门槛 = 15 但池子数量有变化的月份数：{len(other)}")
    if len(other):
        print(other.to_string())
