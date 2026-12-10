"""ML 增量检验：B110 基线 vs B110 + 候选因子，同批、同设置，只差特征集。

不写 output/cache/：建一个合并目录（output/cache/*.csv 软链接 + 候选因子矩阵），
把 src.ml.dataset.CACHE_DIR 指过去。合成基准（benchmark.py）仍读 output/cache/，不受影响。

    python scripts/run_ml_candidates.py --g off --add a1_rev,l2_limit_up_cnt_20 --out <dir> -- --full --models ...
    --add 为空 = 基线（B110）。
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--g", choices=["on", "off"], required=True)
ap.add_argument("--add", default="")
ap.add_argument("--cand-dir", default="output/new_candidates_1116/factors")
ap.add_argument("--out", required=True)
args, rest = ap.parse_known_args()
if rest and rest[0] == "--":
    rest = rest[1:]

from src.config import settings  # noqa: E402
settings.FORMATION_CONFIG["exclude_bottom_size"] = (args.g == "on")

base = (ROOT / "output/ml/b110_features_20261005.txt").read_text().split(",")
base = [b.strip() for b in base if b.strip()]
add = [a for a in args.add.split(",") if a]
feats = base + [a for a in add if a not in base]

out = (ROOT / args.out).resolve()
out.mkdir(parents=True, exist_ok=True)
merged = out / "_feature_cache"
merged.mkdir(exist_ok=True)
for p in (ROOT / "output/cache").glob("*.csv"):
    link = merged / p.name
    if not link.exists():
        link.symlink_to(p)
for a in add:
    src = (ROOT / args.cand_dir / f"{a}.csv").resolve()
    if not src.exists():
        sys.exit(f"候选因子文件不存在：{src}")
    link = merged / f"{a}.csv"
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(src)

import src.ml.dataset as ds  # noqa: E402
ds.CACHE_DIR = merged
(out / "features.txt").write_text(",".join(feats))
print(f"[run_ml_candidates] g={args.g}  特征 {len(base)} + {len(add)} = {len(feats)}  新增={add}  out={out}")

import src.ml.run as r  # noqa: E402
r.OUT_DIR = out
sys.exit(r.main(rest + ["--features", ",".join(feats)]))
