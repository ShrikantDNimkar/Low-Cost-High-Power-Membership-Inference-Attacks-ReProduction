#!/bin/bash
# Run all attacks on the trained Purchase-100 model set, with the paper's
# Purchase-100 settings (official attack_configs of research/2024_rmia):
# offline_a=0.2, temperature=2.0, plain softmax signal.
# Usage: bash scripts/attack_purchase100.sh [LOGDIR] [OUTDIR]

set -e
LOGDIR=${1:-exp/purchase100}
OUTDIR=${2:-results/purchase100}
WORKERS=${3:-0}   # 0 = auto (all cores, memory-capped); 1 = serial

python main.py --logdir "$LOGDIR" --target-idx 0 --num-ref-models 1 2 4 8 \
    --out "$OUTDIR" --workers "$WORKERS" \
    --offline-a 0.2 --temperature 2.0 --signal softmax
