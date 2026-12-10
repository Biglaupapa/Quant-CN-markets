"""规则 c 改动（2026-12-10）对合成基准（10 因子等权，5 分组）的影响估算：改前读 candidates_review_1210 的 pool_ls.csv（改前代码），改后现算。"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from review_cand_common import POOL, load_cache, returns, sharpe, set_g, START, END
for g in ["off", "on"]:
    set_g(g)
    from src.main import FACTOR_DIRECTIONS
    from src.backtest.engine import group_return
    from src.strategy.combine_factors import align_factor_directions, restrict_to_pool, combine_factors
    ret, _, _, pool, _ = returns(g)
    F = restrict_to_pool(load_cache(POOL), pool)
    c = combine_factors(align_factor_directions(F, {n: FACTOR_DIRECTIONS[n] for n in POOL}), "equal")
    new = group_return(c, ret.shift(-1), n_groups=5)["LS"]
    old = pd.read_csv(ROOT / f"output/candidates_review_1210/g_{g}/pool_ls.csv", index_col=0, parse_dates=True)["基准"]
    diff = (new - old).abs()
    print(f"g {g}: 月数 {old.notna().sum()} → {new.notna().sum()}；2026-02 组建月多空 改前 {old.get(pd.Timestamp('2026-02-28'))} 改后 {new.loc['2026-02-28']:.4f}；"
          f"其余月最大差 {diff.drop(pd.Timestamp('2026-02-28'), errors='ignore').max():.2e}；"
          f"全样本夏普 {sharpe(old):.3f} → {sharpe(new):.3f}；2023 起 {sharpe(old.loc['2023':]):.3f} → {sharpe(new.loc['2023':]):.3f}")
