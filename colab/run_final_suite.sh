#!/bin/bash
# Final-sprint experiment runner for Colab A100.
# Usage: bash colab/run_final_suite.sh <stage>
#   stage=full1   : core 100ep conditions (5 seeds) + diagnostic snapshots on seed 3 (a new run; seed 0 of teacher_pg and random exists from the midterm)
#   stage=full2   : shuffled (needs teacher_pg) + per-image teachers & upgrades (100ep, 5 seeds)
#   stage=short1  : 30ep BN conditions + order/contrast ablations + teachers (5 seeds)
#   stage=short2  : 30ep GroupNorm & per-image conditions (4 parallel to avoid OOM, 5 seeds)
#   stage=diag    : counterfactual 16-arm reward diagnostics on saved snapshots
#   stage=collect : aggregate summaries, 95% CI digest, paired diffs, and curves
set -e
STAGE=${1:-all}
D=/content/drive/MyDrive/auto-curriculum
DATA=/content/data
SEEDS="0 1 2 3 4"
SNAP_EPOCHS="0,1,5,10,20,30,50,75,100"
cd /content/autofocus-curriculum

run_batch() {
  local B=$1 P=$2; shift 2
  for c in "$@"; do for s in $SEEDS; do echo "$c $s"; done; done | xargs -P "$P" -L 1 bash -c '
    out='"$D"'/results/'"$B"'/$0/$1; log='"$D"'/logs/'"$B"'_$0_$1.log
    [ -f "$out/probe.json" ] && exit 0
    extra=""
    if [ "'"$B"'" = "full" ] && [ "$1" = "3" ]; then
      case "$0" in
        teacher_pg|teacher_rpg|teacher_tpg|random) extra="--save-epochs '"$SNAP_EPOCHS"'" ;;
      esac
    fi
    python -m src.train --config configs/'"$B"'/$0_s$1.json --data-dir '"$DATA"' --out-dir "$out" --resume $extra > "$log" 2>&1 &&
    python -m src.eval --ckpt "$out/last.pt" --data-dir '"$DATA"' --out "$out/eval.json" >> "$log" 2>&1 &&
    python -m src.probe --ckpt "$out/last.pt" --data-dir '"$DATA"' --out "$out/probe.json" >> "$log" 2>&1
  '
}

if [ "$STAGE" = "full1" ] || [ "$STAGE" = "all" ]; then
  echo "=== STAGE full1: core 100ep (5 seeds, 6 parallel) ==="
  run_batch full 6 sharp staircase shuffled_staircase reverse random teacher_pg teacher_spg teacher_rpg teacher_tpg teacher_alp random_blur
fi

if [ "$STAGE" = "full2" ] || [ "$STAGE" = "all" ]; then
  echo "=== STAGE full2: shuffled + per-image 100ep (5 seeds, 4 parallel) ==="
  run_batch full 6 shuffled
  run_batch full 4 random_image teacher_pg_image teacher_rpg_image
fi

if [ "$STAGE" = "short1" ] || [ "$STAGE" = "all" ]; then
  echo "=== STAGE short1: 30ep BN suite (5 seeds, 6 parallel) ==="
  run_batch short 6 sharp staircase shuffled_staircase reverse staircase_f025 staircase_f075 \
    random random_blur random_contrast teacher_pg teacher_spg teacher_rpg teacher_tpg teacher_alp
  run_batch short 6 shuffled
fi

if [ "$STAGE" = "short2" ] || [ "$STAGE" = "all" ]; then
  echo "=== STAGE short2: 30ep per-image & GroupNorm ablations (5 seeds, 4 parallel) ==="
  run_batch short 4 random_image random_contrast_image teacher_pg_image teacher_rpg_image \
    sharp_gn random_gn random_contrast_gn teacher_pg_gn
fi

if [ "$STAGE" = "diag" ] || [ "$STAGE" = "all" ]; then
  echo "=== STAGE diag: counterfactual 16-arm reward diagnostics ==="
  for c in teacher_pg teacher_rpg teacher_tpg random; do
    out=$D/results/full/$c/3
    [ -f "$out/reward_diag.json" ] && continue
    [ -f "$out/last.pt" ] || continue
    python -m src.diagnose_rewards --run-dir "$out" --data-dir "$DATA" --n-batches 8
  done
fi

if [ "$STAGE" = "collect" ] || [ "$STAGE" = "all" ]; then
  echo "=== STAGE collect: summaries, 95% CIs, paired diffs, curves ==="
  [ -d "$D/results/short" ] && python -m src.collect --results "$D/results/short" --epochs 30 > "$D/results/short_summary.json"
  [ -d "$D/results/full" ]  && python -m src.collect --results "$D/results/full"  --epochs 100 > "$D/results/full_summary.json"
  python -m src.digest --results "$D/results" --paired > "$D/results/final_digest.json"
  python -m src.blur_curve --results "$D/results" > "$D/results/final_curves.json"
  echo "collected into $D/results/"
fi
