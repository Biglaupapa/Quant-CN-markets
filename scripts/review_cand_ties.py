"""候选因子复核③：a1 / l2 等的并列值规模（ML 伪象的来源），只统计不建模。

    python -B scripts/review_cand_ties.py   → output/candidates_review_1210/ties.csv
"""
import pandas as pd
from review_cand_common import OUT, load_cands, returns

ret, *_ , pool, _ = returns("off")
P = pool.reindex(index=ret.index, columns=ret.columns).fillna(False).astype(bool)
rows = {}
for n, f in load_cands().items():
    f = f.reindex(index=ret.index, columns=ret.columns).where(P)
    nn = f.notna().sum(1)
    mode_share = f.apply(lambda r: r.value_counts(normalize=True).iloc[0] if r.notna().sum() else float("nan"), axis=1)
    cov = nn / P.sum(1)
    ok = nn > 0
    rows[n] = {"众数占有值比例（均值）": mode_share[ok].mean(), "众数占比 最小": mode_share[ok].min(),
               "众数占比 最大": mode_share[ok].max(),
               "覆盖率 1–3 月": cov[ok & (cov.index.month <= 3)].mean(),
               "覆盖率 4–12 月": cov[ok & (cov.index.month > 3)].mean(),
               "覆盖率 月度极差（均值, 逐年）": cov[ok].groupby(cov[ok].index.year).agg(lambda x: x.max() - x.min()).mean()}
pd.DataFrame(rows).T.to_csv(OUT / "ties.csv", encoding="utf-8-sig")
print(pd.DataFrame(rows).T.round(3).to_string())
