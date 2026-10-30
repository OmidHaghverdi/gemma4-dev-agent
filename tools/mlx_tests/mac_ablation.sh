#!/bin/sh
# Memory ablation of the Mac LoRA trainer for the paper (run on the Mac, from the repo root, with the venv).
# usage: sh tools/mlx_tests/mac_ablation.sh   -> runs/ablation/<setup>_<len>.log + runs/ablation/summary.txt
# Waits until no other mlx_train_lora run is active, then probes (3 longest examples <= len, no adapter saved):
#   current   : this commit (layer-by-layer backward, chunked forward)      2k 4k 8k 12k 16k
#   blockwise : ff9f312 trainer (blockwise attention, one autograd graph)   2k 4k   (8.2k measured: 22.7 GB)
#   fused     : ff9f312 trainer with --attn-block 0 (vocab fix only)        2k 4k
#   mlx_lm    : mlx_lm.lora with the same config (full-vocab loss)          2k      (4k measured: OOM)
# Larger lengths for the old setups are skipped: they exceed the ~17.8 GB GPU limit and swap for hours.
set -u
cd "$(dirname "$0")/../.."
OUT=runs/ablation
OLD=$(mktemp -d)
mkdir -p "$OUT"
# "[m]" keeps the pattern from matching a parent shell whose command line holds this text
while pgrep -f "tools/[m]lx_train_lora.py" >/dev/null; do sleep 60; done
git show ff9f312:tools/mlx_train_lora.py > "$OLD/mlx_train_lora.py"
git show ff9f312:tools/mlx_chunked_attention.py > "$OLD/mlx_chunked_attention.py"
P="--iters 3 --longest-first --steps-per-eval 1000 --val-batches 1"
run() {  # name len command...
  name=$1; n=$2; shift 2
  echo "== $name $n $(date)" | tee -a "$OUT/summary.txt"
  "$@" > "$OUT/${name}_$n.log" 2>&1
  echo "   exit $?; $(grep -E 'train loss|Peak mem|Error|error' "$OUT/${name}_$n.log" | tail -3 | tr '\n' ' ')" | tee -a "$OUT/summary.txt"
}
for n in 2048 4096 8192 12288 16384; do
  run current $n python3 tools/mlx_train_lora.py -c tools/mlx_lora_e4b.yaml $P --max-seq-length $n
done
for n in 2048 4096; do
  run blockwise $n python3 "$OLD/mlx_train_lora.py" -c tools/mlx_lora_e4b.yaml $P --max-seq-length $n
  run fused $n python3 "$OLD/mlx_train_lora.py" -c tools/mlx_lora_e4b.yaml $P --max-seq-length $n --attn-block 0
done
run mlx_lm 2048 python3 -m mlx_lm.lora -c tools/mlx_lora_e4b.yaml --iters 3 --max-seq-length 2048 \
  --steps-per-report 1 --steps-per-eval 1000 --val-batches 1 --adapter-path "$OLD/mlx_lm_adapter"
echo "done $(date)" | tee -a "$OUT/summary.txt"
rm -rf "$OLD"
