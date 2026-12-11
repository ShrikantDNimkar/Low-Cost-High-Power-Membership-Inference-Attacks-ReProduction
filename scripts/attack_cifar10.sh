#!/bin/bash
# Run all attacks on a trained CIFAR-10 (or CIFAR-100) model set, with the
# paper's per-dataset signal settings.
# Usage: bash scripts/attack_cifar10.sh [LOGDIR] [OUTDIR] [NUM_AUGMENTATIONS] [WORKERS] [OFFLINE_A] [TEMPERATURE] [SIGNAL]
#   bash scripts/attack_cifar10.sh exp/cifar10 results/cifar10 18              # CIFAR-10 (defaults below)
#   bash scripts/attack_cifar10.sh exp/cifar100 results/cifar100 18 0 0.6 1.0  # CIFAR-100
# (NUM_AUGMENTATIONS requires models trained with AUGMENTS=18; it enables the
#  paper's augmented RMIA/LiRA variants)
#
# Paper settings (official attack_configs of research/2024_rmia):
#   CIFAR-10 : offline_a=0.3, temperature=2.0, signal=sm_taylor (m=0.6, n=4)
#   CIFAR-100: offline_a=0.6, temperature=1.0, signal=sm_taylor (m=0.6, n=4)

set -e
LOGDIR=${1:-exp/cifar10}
OUTDIR=${2:-results/cifar10}
NAUG=${3:-1}
WORKERS=${4:-0}            # 0 = auto (all cores, memory-capped); 1 = serial
OFFLINE_A=${5:-0.3}        # official CIFAR-10 value (pass 0.6 for CIFAR-100)
TEMPERATURE=${6:-2.0}      # official CIFAR-10 value (pass 1.0 for CIFAR-100)
SIGNAL=${7:-sm_taylor}     # official signal for both CIFAR datasets

python main.py --logdir "$LOGDIR" --target-idx all --num-ref-models 1 2 4 8 \
    --out "$OUTDIR" --num-augmentations "$NAUG" --workers "$WORKERS" \
    --offline-a "$OFFLINE_A" --temperature "$TEMPERATURE" --signal "$SIGNAL" \
    --taylor-m 0.6 --taylor-n 4
