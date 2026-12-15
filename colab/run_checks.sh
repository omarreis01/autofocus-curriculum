#!/bin/bash
# Usage: colab/run_checks.sh <ckpt_root> <out_root> [parallel]
# Evaluation-only checks on saved checkpoints <ckpt_root>/<budget>/<condition>/<seed>/last.pt:
#   BatchNorm runs: eval with training BN statistics (eval_bn_none.json) and with each test set's own
#   statistics (eval_bn_test.json), first-layer BN contrast check (bn_contrast.json).
#   100-epoch runs: matched-eps attack sweep, plus transfer from the sharp run of the same seed (attacks.json).
# Skips outputs that exist. DATA defaults to /content/data. ATTACK_SEEDS (default "0 1 2 3 4") and
# ATTACK_ARGS (e.g. "--eps 1,2,4,8,16 --restarts 2") narrow the attack sweep.
C=$1; O=$2; P=${3:-3}; DATA=${DATA:-/content/data}
cd "$(dirname "$0")/.."
shopt -s nullglob
mkdir -p "$O"
for ck in "$C"/*/*/*/last.pt; do
  d=${ck%/last.pt}; rel=${d#"$C"/}; out=$O/$rel
  IFS=/ read -r b c s <<< "$rel"
  mkdir -p "$out"
  if ! grep -q '"norm": "gn"' "configs/$b/${c}_s$s.json"; then
    [ -f "$out/eval_bn_none.json" ] || echo "python -m src.eval --ckpt $ck --data-dir $DATA --bn-mode none --out $out/eval_bn_none.json"
    [ -f "$out/eval_bn_test.json" ] || echo "python -m src.eval --ckpt $ck --data-dir $DATA --bn-mode test --out $out/eval_bn_test.json"
    [ -f "$out/bn_contrast.json" ] || echo "python -m src.bn_contrast --ckpt $ck --data-dir $DATA --out $out/bn_contrast.json"
  fi
  if [ "$b" = full ] && [[ " ${ATTACK_SEEDS:-0 1 2 3 4} " == *" $s "* ]]; then
    src=$C/full/sharp/$s/last.pt; tf=""
    [ "$c" != sharp ] && [ -f "$src" ] && tf="--transfer-from $src"
    [ -f "$out/attacks.json" ] || echo "python -m src.probe --attacks --ckpt $ck --data-dir $DATA $tf ${ATTACK_ARGS:-} --out $out/attacks.json"
  fi
done > "$O/jobs.txt"
echo "$(wc -l < "$O/jobs.txt") jobs" >> "$O/checks.log"
xargs -P "$P" -d '\n' -I{} bash -c '{} >> '"$O"'/checks.log 2>&1 || echo "FAILED: {}" >> '"$O"'/checks.log' < "$O/jobs.txt"
echo "CHECKS DONE" >> "$O/checks.log"
