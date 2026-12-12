#!/bin/zsh
# 会计块对照实验：A = 59 个量价 / 估值特征 vs B = 固定 110 特征（+48 会计块等，2026-11-02 定），完整网格
#
# 唯一变量是特征集，其余（样本划分、模型、随机种子、评估口径）完全一致。
# 关键看 EW-Sign —— 它权重恒等权、不学习，它的涨幅 = 纯粹的「特征更宽」效应；
# 与 LGBM / OLS-H 涨幅之差 = 学习的净贡献。
# 样本划分、特征历史门槛等见 src/ml/run.py 的 ML_CONFIG（现行：LWZ 2022 的 9 / 3 年，样本外 2019 起）。
#
#   ./run_ml_compare.sh                 # g 关（主框架默认），9 线程
#   ./run_ml_compare.sh on              # g 开（剔 A 股市值最小 30%）
#   ./run_ml_compare.sh off 6 15        # 6 线程、窗口间散热 15 秒（机器发烫时用）
#   ./run_ml_compare.sh off 9 0 B       # 只跑 B（A 已跑过时用；A / B 结果分在两个时间戳目录，需手动对照）
#
# 长任务请接电源或用 caffeinate -i ./run_ml_compare.sh（机器睡眠会让任务停摆，见 CLAUDE.md 待办 #28）

set -e
cd /Users/louis/MyProjects/Quant
PY=/Users/louis/MyProjects/venv/bin/python
G=${1:-off}
JOBS=${2:-9}
COOL=${3:-0}
PARTS=${4:-AB}          # 只跑一部分：A / B / AB
LOG=output/ml/compare_$(date +%m%d_%H%M)_g$G
mkdir -p $LOG

# 2026-12-12（窗口规范 / 动量族 A / 改名）：A 59 → 58、B 110 → 109，旧清单留作历史对照
BASE=$(cat output/ml/a_features_20261212.txt)
# 不传 --features 时默认取全部启用因子的缓存（现 115 个），B 必须显式固定为这 109 个
B110=$(cat output/ml/b_features_20261212.txt)
# ⚠️ 必须用数组：zsh 不对未加引号的标量做词分割（bash 会），
#    写成 ARGS="..." 再 $ARGS 会被当成单个参数整体传进去，argparse 全部报错。
ARGS=(--full --jobs $JOBS --cooldown $COOL)

if [[ $PARTS == *A* ]]; then
  echo "[$(date +%H:%M)] A：59 特征（量价 / 估值块），g $G"
  $PY scripts/run_g_variant.py ml --g $G --out $LOG/A59 -- $ARGS --features "$BASE" > $LOG/A59.log 2>&1
fi

if [[ $PARTS == *B* ]]; then
  echo "[$(date +%H:%M)] B：固定 110 特征（+ 会计块），g $G"
  $PY scripts/run_g_variant.py ml --g $G --out $LOG/B -- $ARGS --features "$B110" > $LOG/B.log 2>&1
fi

echo "[$(date +%H:%M)] 完成 → $LOG"
[[ -f $LOG/A59/model_summary.csv && -f $LOG/B/model_summary.csv ]] && \
  paste <(echo "── A 59"; cat $LOG/A59/model_summary.csv) <(echo "── B"; cat $LOG/B/model_summary.csv)
exit 0
