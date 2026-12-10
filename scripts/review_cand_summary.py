"""候选因子复核④：汇总表（读 review_cand_metrics / review_cand_pool 的输出）→ output/candidates_review_1210/summary.csv"""
import pandas as pd
from review_cand_common import OUT

S = {g: pd.read_csv(OUT / f"g_{g}/single.csv", index_col=0) for g in ["off", "on"]}
F = {g: pd.read_csv(OUT / f"g_{g}/fm.csv", index_col=0) for g in ["off", "on"]}
P = {g: pd.read_csv(OUT / f"g_{g}/pool_add.csv") for g in ["off", "on"]}
C = pd.read_csv(OUT / "g_off/corr.csv", index_col=0)
rows = {}
for n in S["off"].index:
    if n.startswith("a6x_"):
        continue
    r = {"起": S["off"].loc[n, "起"], "覆盖(池内,2019起)": S["off"].loc[n, "覆盖 2019 起"]}
    for g in ["off", "on"]:
        r[f"ICIR g{g}"] = S[g].loc[n, "ICIR 全样本"]
        r[f"EW夏普 g{g}"] = S[g].loc[n, "EW夏普 全样本"]
    r["ICIR 2019起"] = S["off"].loc[n, "ICIR 2019 起"]
    r["ICIR 2023起"] = S["off"].loc[n, "ICIR 2023 起"]
    r["ICIR 跳过首日"] = S["off"].loc[n, "ICIR 跳过首日"]
    for g in ["off", "on"]:
        r[f"FM t 控池(剔除) g{g}"] = F[g].loc[n, "t 剔除 全样本"]
        r[f"FM t 控池(中位) g{g}"] = F[g].loc[n, "t 中位填补 全样本"]
    r["FM t 2019起"] = F["off"].loc[n, "t 中位填补 2019 起"]
    r["FM t 2023起"] = F["off"].loc[n, "t 中位填补 2023 起"]
    for g in ["off", "on"]:
        p = P[g].set_index(["方案", "区间"])
        r[f"Δ池夏普 g{g}"] = p.loc[(f"+ {n}", "全样本"), "ΔEW夏普"]
        r[f"Δ池夏普 2019起 g{g}"] = p.loc[(f"+ {n}", "2019 起"), "ΔEW夏普"]
    r["Δ池夏普 2023起 goff"] = P["off"].set_index(["方案", "区间"]).loc[(f"+ {n}", "2023 起"), "ΔEW夏普"]
    c = C.loc[n].dropna()
    k = c.abs().idxmax()
    r["相关最高的既有因子"] = f"{k} {c[k]:+.2f}"
    rows[n] = r
df = pd.DataFrame(rows).T
df.to_csv(OUT / "summary.csv", encoding="utf-8-sig")
pd.set_option("display.width", 400, "display.max_columns", 40)
print(df.to_string(float_format=lambda x: f"{x:.2f}"))
