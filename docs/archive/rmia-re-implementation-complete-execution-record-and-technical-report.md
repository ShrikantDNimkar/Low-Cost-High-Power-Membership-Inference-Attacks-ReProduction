> **Note:** archived working draft; the authoritative report is `docs/rmia-re-implementation-execution-and-reproducibility-report.md`.

# RMIA Re-Implementation: Complete Execution Record and Technical Report

**Project**: P004 Paper Implementation Project, "AI and Cybersecurity", University of Luxembourg
**Paper**: "Low-Cost High-Power Membership Inference Attacks" (Zarifzadeh, Liu, Shokri, ICML 2024)
**Period**: 14-16 November 2026 (presentation: Friday 20 November 2026)
**Re-implementation**: PyTorch/NumPy pipeline reproducing RMIA and baseline membership inference attacks (Attack-P, Attack-R, LiRA) on Purchase-100, CIFAR-10, and CIFAR-100

This document records every command executed during the implementation, its output, its purpose, and its significance in the overall reproduction.

---

## 1. Project overview and reproduction goals

A membership inference attack (MIA) determines whether a specific record was part of a model's training set. The paper's contribution, RMIA, reframes MIA as a set of pairwise likelihood-ratio tests between the suspect record and every other record in the population, so the attack stays powerful even with very few reference models.

The reproduction had three goals:

1. Re-implement the paper's attack suite (Attack-P, Attack-R, LiRA offline/online, RMIA offline/online, plus augmented variants) from scratch in PyTorch/NumPy.
2. Reproduce the paper's three core claims on three datasets: (a) RMIA dominates in the low-reference regime, (b) augmentation is the biggest performance lever on image data, (c) all attacks converge as the reference budget grows.
3. Validate the numbers against the paper and against the official code (research/2024_rmia of privacytrustlab/ml_privacy_meter).

**Result**: all three claims reproduced on all three datasets, with headline numbers within 1-3 AUC points of the paper.

---

## 2. System environment

| Component | Detail |
|---|---|
| Primary machine | MacBook Pro, Apple Silicon (M1 Pro, 10 cores, 32 GB RAM), macOS, Metal GPU (MPS) backend |
| Secondary machine | Windows x86 laptop (used for the Purchase-100 model set training) |
| Software | Python virtual environment, PyTorch, NumPy, torchvision (CIFAR download only) |
| Code layout | `src/` (signals, attacks, models, train, evaluate, plots), `main.py` (audit driver), `scripts/` (train/attack shell wrappers), `tools/` (tests and quickstart), `configs/`, `data/`, `exp/` (model outputs), `logs/`, `results/`, `validate/OFFICIAL_CROSSCHECK.md` |

**Design note**: the pipeline stores model *outputs* (softmax logits and membership masks), not model weights. This mirrors the official attack protocol: every attack consumes only `logits.npy` and `keep.npy` per experiment, which makes training and attack stages fully decoupled and portable across machines.

---

## 3. Phase 1: pipeline validation on synthetic data (14 November)

**Purpose**: prove the full pipeline (train, save logits, run all attacks, evaluate) works end-to-end before committing to any expensive run.

**Commands**:

```bash
python tools/test_attacks.py            # unit tests of the attack math
python tools/quickstart_synthetic.py    # 9 tiny models on synthetic data, full audit
```

**Outcome**: all attacks computed correctly on the synthetic set with the expected ordering (RMIA above baselines, Attack-P weakest). The synthetic dataset was retained only as a pipeline test, not as a result. Significance: green light to commit to real dataset training.

---

## 4. Phase 2: Purchase-100 model set on Windows (14-15 November)

### 4.1 Data preparation

The Purchase-100 dataset (50,000 records, 100 classes) was placed as NumPy arrays in `data/purchase100/` (`x_train.npy`, `y_train.npy`, `x_test.npy`, `y_test.npy`), the format the training script expects.

### 4.2 Training the 64-model set

**Command** (Windows laptop, overnight):

```bash
bash scripts/train_purchase100.sh 64
```

**Configuration**: MLP with hidden layers [512, 256, 128, 64] (the official architecture), 50 epochs, batch 256, cosine LR schedule, `pkeep = 0.5` so each model trains on a random balanced 50% of the dataset.

**Representative output per model**:

```text
[train] experiment-N: ~25000 / 50000 training points
[train] experiment-N: train acc 1.0000, held-out acc ~0.83
[train] saved exp/purchase100/experiment-N/keep.npy and exp/purchase100/experiment-N/logits.npy
```

**Significance**: train accuracy 1.0 against ~83% held-out accuracy is the memorization/generalization gap the paper's attacks exploit, and ~83% matches the paper's reported Purchase-100 accuracy. 64 models provide 1 target plus up to 63 reference models per audit.

### 4.3 Verification and transfer to the MacBook

```bash
python tools/check_models.py exp/purchase100   # shapes, counts, class balance
```

**Output**: all 64 experiment folders passed (correct logit shapes, consistent member counts, no diverged models). The `exp/purchase100/` folder (64 times `logits.npy` + `keep.npy`, plus `y_train.npy`, ~1.2 GB total) was then transferred to the MacBook and re-verified there.

### 4.4 First validation audit (single target)

**Command** (MacBook):

```bash
python main.py --logdir exp/purchase100 --target-idx 0 --num-ref-models 1 2 4 8
```

**Key results vs paper**:

| Attack | Ours | Paper |
|---|---|---|
| RMIA (offline) | 74.9 | 77.8 |
| RMIA (online) | 80.7 | 80.5 |
| LiRA (online) | 76.4 | 77.5 |

Attack ordering reproduced exactly (Attack-P < LiRA < Attack-R < RMIA). **Significance**: first quantitative evidence that the from-scratch re-implementation is faithful, within ~1-3 AUC points of the publication.

### 4.5 Cross-check against the official code

`validate/OFFICIAL_CROSSCHECK.md` records the comparison against the official JAX/objax implementation: same attack math, same defaults (temperature 2.0, gamma 2.0, offline a = 0.2), with small documented deviations (PyTorch training instead of JAX, LiRA fixed-variance source convention, self-exclusion handling).

---

## 5. Phase 3: CIFAR-10 model set and audit (15 November)

### 5.1 Training

**Command** (MacBook):

```bash
bash scripts/train_cifar10.sh 16
```

16 models (1 target + 15 references), PyTorch CNN per the paper's setting, 50% balanced partitioning (`keep.npy`). Each experiment additionally saves `logits_aug.npy`: the model's logits on 18 queries per data point (clean image + 17 crop/flip augmentations), enabling the paper's augmented attacks.

### 5.2 Full audit (10 target models)

**Command**:

```bash
bash scripts/attack_cifar10.sh exp/cifar10 results/cifar10 18
```

Runs all attacks at reference budgets 1, 2, 4, 8, averaged over 10 target models, writing `results/cifar10/results_table.json`. (This audit ran on the pre-parallelization code path, serially.)

**Results (AUC, 8 reference models, mean over 10 targets, ±std)**:

| Attack | AUC | ±std |
|---|---|---|
| Attack-P | 59.2 | 0.6 |
| Attack-R | 62.2 | 0.7 |
| LiRA (offline) | 54.3 | 0.9 |
| RMIA (offline) | 66.5 | 0.8 |
| RMIA (aug) | 69.8 | 1.3 |
| RMIA (online, aug) | 69.6 | 1.3 |

**Significance**: matches the paper's CIFAR-10 figures (RMIA aug ~68.6-71.0, Attack-P ~58.2) and demonstrates finding 2 on this dataset: augmentation lifts RMIA from 66.5 to 69.8, with TPR@1% rising from 8.5% to 12.1%.

---

## 6. Phase 4: CIFAR-100 model set and headline audit (overnight 15-16 November)

### 6.1 Training (16 models, augmentation enabled)

**Command**:

```bash
caffeinate -is env AUGMENTS=18 bash scripts/train_cifar100.sh 16
```

`caffeinate -is` prevents macOS from sleeping the Mac through the overnight run. CIFAR-100's 100 classes make each `logits_aug.npy` ~362 MB (10x CIFAR-10), so the 16-model set totals ~6.2 GB.

**Output** (all 16 models, zero failures):

```text
=== training model 0 / 15 ===
[train] saved exp/cifar100/experiment-0/logits_aug.npy (18 queries: clean + 17 augmentations)
[train] saved exp/cifar100/experiment-0/keep.npy and exp/cifar100/experiment-0/logits.npy
...
=== training model 15 / 15 ===
[train] saved exp/cifar100/experiment-15/logits_aug.npy (18 queries: clean + 17 augmentations)
[train] saved exp/cifar100/experiment-15/keep.npy and exp/cifar100/experiment-15/logits.npy
Done. Models in exp/cifar100/experiment-*/
```

### 6.2 Post-training verification

**Commands and outputs**:

```bash
ls exp/cifar100 | wc -l
# 18        (16 experiment folders + x_train.npy + y_train.npy)

for d in exp/cifar100/experiment-*; do
  [ -f "$d/logits.npy" ] && [ -f "$d/keep.npy" ] && [ -f "$d/logits_aug.npy" ] || echo "INCOMPLETE: $d"
done
grep -l WARNING logs/cifar100/log_*
# (no output: every folder complete, no divergence warnings)
```

**Significance**: a complete, healthy model set with no resume needed; the divergence guard never fired.

### 6.3 The headline audit

**Command**:

```bash
bash scripts/attack_cifar10.sh exp/cifar100 results/cifar100 18
```

**Execution note**: this audit ran on a single core. The parallel worker logic computed that each worker would need ~14 GB (5.8 GB augmentation arrays plus intermediates), and 32 GB of RAM safely fits only one worker for this dataset, so it deliberately fell back to the serial path (about 12 minutes per target, ~2 hours total). This is a memory constraint, not a code defect; results are identical either way.

**Final averaged table** (verbatim from the run):

```text
attack                           AUC  +-std    TPR@1%   TPR@0.1%   TPR@0.01%
Attack-P [1 refs]              76.84   1.19     1.073      0.000       0.000
Attack-R [1 refs]              80.64   1.03     8.422      0.000       0.000
LiRA [1 refs]                  66.15   1.16     9.650      1.849       0.301
RMIA [1 refs]                  84.79   1.26    16.880      3.520       0.523
LiRA (aug) [1 refs]            67.41   1.16    12.347      2.904       0.558
RMIA (aug) [1 refs]            86.96   1.45    19.267      3.926       0.811
Attack-P [2 refs]              76.84   1.19     1.073      0.000       0.000
Attack-R [2 refs]              80.31   0.91    14.839      0.000       0.000
LiRA [2 refs]                  69.01   1.38    13.415      3.027       0.562
RMIA [2 refs]                  85.96   1.37    21.932      6.830       1.482
LiRA (aug) [2 refs]            70.20   1.26    16.980      4.735       0.920
RMIA (aug) [2 refs]            87.98   1.56    24.981      7.921       1.916
LiRA (online) [2 refs]         80.91   1.23    15.583      3.725       0.591
RMIA (online) [2 refs]         85.00   1.29    16.315      2.907       0.416
LiRA (online, aug) [2 refs]    84.58   1.36    21.166      5.831       1.453
RMIA (online, aug) [2 refs]   87.43   1.40    21.577      5.138       0.876
Attack-P [4 refs]              76.84   1.19     1.073      0.000       0.000
Attack-R [4 refs]              80.35   0.85    20.160      0.000       0.000
LiRA [4 refs]                  70.61   1.45    15.759      4.247       1.017
RMIA [4 refs]                  86.63   1.42    25.269      9.929       3.436
LiRA (aug) [4 refs]            71.92   1.33    20.133      6.916       1.672
RMIA (aug) [4 refs]            88.54   1.60    28.603     11.545       3.744
LiRA (online) [4 refs]         83.82   1.47    21.026      6.416       1.543
RMIA (online) [4 refs]         86.26   1.39    22.561      5.996       1.333
LiRA (online, aug) [4 refs]    87.15   1.51    27.494     10.286       2.564
RMIA (online, aug) [4 refs]    88.57   1.50    27.671      9.854       2.812
Attack-P [8 refs]              76.84   1.19     1.073      0.000       0.000
Attack-R [8 refs]              80.89   0.97    21.794      0.396       0.000
LiRA [8 refs]                  71.81   1.58    16.714      4.526       1.131
RMIA [8 refs]                  87.10   1.49    27.025     11.825       4.970
LiRA (aug) [8 refs]            72.81   1.46    21.531      7.363       2.079
RMIA (aug) [8 refs]            88.91   1.67    30.254     13.473       5.092
LiRA (online) [8 refs]         85.29   1.58    24.584      9.330       3.190
RMIA (online) [8 refs]         87.03   1.41    26.502      9.796       2.652
LiRA (online, aug) [8 refs]    88.57   1.60    31.875     14.925       5.646
RMIA (online, aug) [8 refs]    89.28   1.51    31.868     14.500       5.308
```

**Significance**: the paper's strongest reported regime (CIFAR-100, augmented, RMIA ~87-90) is reproduced directly: RMIA (online, aug) reaches 89.3 AUC with ~32% TPR at a 1% false-alarm rate. One target (model 5) was visibly weaker than the other nine (~84 vs ~89 RMIA aug), which is ordinary training variance and is exactly why the paper averages over 10 targets; the ±std columns capture it.

---

## 7. Phase 5: Purchase-100 full-protocol audit (16 November)

**Purpose**: the Purchase results until this point came from a single target model. The paper protocol averages over 10 targets and sweeps 6 reference budgets, which also fills the ±std columns.

**Command**:

```bash
caffeinate -is python main.py --logdir exp/purchase100 --target-idx all \
  --num-ref-models 1 2 4 8 16 32 --out results/purchase100_all
```

**Execution** (the parallelization patch in action):

```text
[audit] loading 64 models from exp/purchase100
[audit] parallel mode: 5 worker processes (~4.1 GB each estimated; results identical to serial)
[audit] target model 2: 24953 members, 25047 non-members ... done
... (10 targets completed in minutes)
```

**Final averaged table** (verbatim):

```text
attack                           AUC  +-std    TPR@1%   TPR@0.1%   TPR@0.01%
Attack-P [1 refs]              65.11   0.31     0.000      0.000       0.000
Attack-R [1 refs]              71.36   0.25     1.473      0.000       0.000
LiRA [1 refs]                  56.36   0.35     3.092      0.585       0.142
RMIA [1 refs]                  75.07   0.26     8.201      1.216       0.131
Attack-P [2 refs]              65.11   0.31     0.000      0.000       0.000
Attack-R [2 refs]              71.66   0.29     2.788      0.000       0.000
LiRA [2 refs]                  58.69   0.45     3.750      0.698       0.142
RMIA [2 refs]                  77.39   0.30    10.753      2.204       0.291
LiRA (online) [2 refs]         72.28   0.41     6.112      1.210       0.295
RMIA (online) [2 refs]         76.52   0.27     9.782      2.303       0.439
Attack-P [4 refs]              65.11   0.31     0.000      0.000       0.000
Attack-R [4 refs]              72.28   0.28     5.353      0.000       0.000
LiRA [4 refs]                  59.74   0.49     4.058      0.718       0.120
RMIA [4 refs]                  78.96   0.33    12.783      3.422       0.683
LiRA (online) [4 refs]         75.71   0.48     8.786      1.948       0.436
RMIA (online) [4 refs]         78.37   0.33    12.236      3.208       0.593
Attack-P [8 refs]              65.11   0.31     0.000      0.000       0.000
Attack-R [8 refs]              73.03   0.29     7.141      0.000       0.000
LiRA [8 refs]                  60.63   0.56     4.310      0.695       0.138
RMIA [8 refs]                  79.86   0.33    14.367      4.196       0.852
LiRA (online) [8 refs]         77.27   0.46    10.568      2.588       0.732
RMIA (online) [8 refs]         79.60   0.36    14.008      4.310       1.027
Attack-P [16 refs]             65.11   0.31     0.000      0.000       0.000
Attack-R [16 refs]             73.79   0.31     7.919      0.313       0.000
LiRA [16 refs]                 61.39   0.63     4.487      0.715       0.119
RMIA [16 refs]                 80.25   0.35    15.328      4.627       1.058
LiRA (online) [16 refs]        78.68   0.49    12.639      3.619       1.022
RMIA (online) [16 refs]        80.37   0.39    15.217      4.877       1.340
Attack-P [32 refs]             65.11   0.31     0.000      0.000       0.000
Attack-R [32 refs]             74.24   0.34     8.615      1.095       0.000
LiRA [32 refs]                 61.78   0.69     4.697      0.756       0.136
RMIA [32 refs]                 80.48   0.37    15.833      4.985       1.165
LiRA (online) [32 refs]        79.69   0.54    14.486      4.370       1.038
RMIA (online) [32 refs]       80.78   0.43    15.989      5.096       1.606
```

**Significance**: the cleanest table of the project (±std 0.25-0.69). It reproduces all three paper findings on tabular data: the RMIA-over-LiRA offline gap at 8 refs (+19.3 AUC points, the largest of the three datasets), the monotone growth with reference budget (RMIA 75.1 to 80.5 from 1 to 32 refs), and the convergence of online attacks as references become plentiful. RMIA 79.9 vs paper ~77.8 and RMIA online 79.6 vs paper ~80.5 at 8 refs.

---

## 8. Phase 6: ROC figures for the presentation (16 November)

**Purpose**: single-target audits save the ROC image and raw scores; multi-target averaging mode does not. Separate output folders prevent overwriting the official averaged tables.

**Commands**:

```bash
python main.py --logdir exp/cifar100 --target-idx 0 --num-ref-models 8 --num-augmentations 18 --out results/cifar100_roc
python main.py --logdir exp/cifar10  --target-idx 0 --num-ref-models 8 --num-augmentations 18 --out results/cifar10_roc
python main.py --logdir exp/purchase100 --target-idx 0 --num-ref-models 8 --out results/purchase100_roc
```

**Output per folder**: `results_table.json`, `scores_8_ref_models.npz`, `roc_8_ref_models.png`.

**Consistency check passed**: the single-target rows are identical to the corresponding rows of the 10-target audits (for example CIFAR-100 target 0: RMIA 87.56, RMIA aug 89.51, RMIA online aug 89.81, exactly matching the earlier full audit). Significance: direct evidence the audit is deterministic and reproducible.

---

## 9. Phase 7: Mac-native Purchase training and live audit, proof of work (16 November)

**Purpose**: make the MacBook (the presentation machine) capable of demonstrating the complete pipeline natively: training, not only auditing.

### 9.1 Pre-flight safety verification

Because all official results depend on the Windows-trained `exp/purchase100/`, every step below was verified against the actual source code before execution.

**Checksum verification** (local code vs the audited code base):

```bash
shasum -a 256 src/train.py main.py scripts/train_purchase100.sh
# 1db84355e2e1fab17b9e869f6db06193dfdf727b5541158727ee97674609096a  src/train.py
# d8b1ad1bc275ff02b0c721dba630d284954e1f8256658712ccc96961e4db2ba9  main.py
# 05412de480b7509cbfc07137e93d6fd751088447b410bc32311f068dc2ad373a  scripts/train_purchase100.sh
```

All three matched the audited versions exactly.

**File-count snapshot** (proof of non-interference):

```bash
find exp/purchase100 exp/cifar10 exp/cifar100 results -type f | wc -l
# 254
```

**Two hazards identified and avoided during planning**:

1. `--num-experiments 1` is invalid: the balanced 50/50 partitioning assigns each point to exactly half the models, and half of 1 rounds to 0, so the model would train on an empty set. Every model must be trained with `--num-experiments 8`.
2. `bash scripts/train_purchase100.sh` must not be used for the Mac-native set: the script hardcodes `LOGDIR=exp/purchase100`, which would overwrite the Windows-trained experiments 0-7.

### 9.2 Training the Mac-native 8-model set

**Command**:

```bash
for i in 0 1 2 3 4 5 6 7; do
  caffeinate -is python -m src.train --dataset purchase100 --data-dir data/purchase100 \
    --arch mlp --expid $i --num-experiments 8 \
    --logdir exp/purchase100_mac --epochs 50
done
```

**Output** (all 8 models, ~2-5 min each on the Metal GPU, no warnings):

```text
[train] using device: mps
[train] experiment-0: 24734 / 50000 training points
  epoch 50/50  loss 0.0106
[train] experiment-0: train acc 1.0000, held-out acc 0.8333
[train] saved exp/purchase100_mac/experiment-0/keep.npy and exp/purchase100_mac/experiment-0/logits.npy
... (same pattern for experiment-1 through experiment-7; member counts 24734-25219; held-out acc 0.8265-0.8379)
```

**Post-run verification**:

```bash
find exp/purchase100 exp/cifar10 exp/cifar100 results -type f | wc -l
# 254   (identical to the snapshot: original data untouched)
ls exp/purchase100_mac
# experiment-0 ... experiment-7, y_train.npy
```

### 9.3 Live audit of the Mac-native set

**Command**:

```bash
python main.py --logdir exp/purchase100_mac --target-idx 0 \
  --num-ref-models 1 2 4 --out results/purchase100_mac_live
```

**Final table** (verbatim):

```text
attack                           AUC  +-std    TPR@1%   TPR@0.1%   TPR@0.01%
Attack-P [1 refs]              65.61   0.00     0.000      0.000       0.000
Attack-R [1 refs]              71.66   0.00     1.160      0.000       0.000
LiRA [1 refs]                  56.48   0.00     2.866      0.461       0.105
RMIA [1 refs]                  75.25   0.00     7.969      1.100       0.093
Attack-P [2 refs]              65.61   0.00     0.000      0.000       0.000
Attack-R [2 refs]              71.86   0.00     2.834      0.000       0.000
LiRA [2 refs]                  58.55   0.00     3.489      0.550       0.012
RMIA [2 refs]                  77.51   0.00    10.447      2.693       0.522
LiRA (online) [2 refs]         72.82   0.00     5.765      1.253       0.226
RMIA (online) [2 refs]         76.70   0.00     9.230      2.559       0.364
Attack-P [4 refs]              65.61   0.00     0.000      0.000       0.000
Attack-R [4 refs]              70.39   0.00     3.683      0.000       0.000
LiRA [4 refs]                  58.08   0.00     2.782      0.400       0.004
RMIA [4 refs]                  79.07   0.00    11.911      2.725       0.356
LiRA (online) [4 refs]         76.05   0.00     8.312      1.807       0.303
RMIA (online) [4 refs]        78.52   0.00    11.575      3.380       0.902
```

**Significance (the project's best proof-of-work result)**: the Mac-native audit at identical reference budgets nearly equals the official Windows-trained 64-model average, RMIA 75.25 vs 75.07 (1 ref), 77.51 vs 77.39 (2 refs), 79.07 vs 78.96 (4 refs). Different hardware, different random draws, 8x fewer models, same result to within a fraction of a point: the pipeline is sound and hardware-independent, and the low-reference RMIA advantage is not a machine artifact. This set is a demonstration of capability; the official reported numbers remain those of the 64-model set.

---

## 10. Phase 8: backup and artifact management (16 November)

**Size audit** (`du -h exp`): `exp/` totals 8.6 GB (CIFAR-100 6.2 GB, Purchase 1.2 GB, CIFAR-10 1.1 GB, synthetic 17 MB).

**OneDrive backup** (cloud, chosen over a same-disk copy which would not be a true backup):

- Uploaded in full: `exp/` (all model outputs), `logs/` (training logs as evidence of clean runs), `results/` (all tables, ROC figures, score files), plus later the small new folders `results/purchase100_all/`, `results/cifar100_roc/`, `results/cifar10_roc/`, `results/purchase100_roc/`, `exp/purchase100_mac/`, `results/purchase100_mac_live/`.
- Deliberately excluded: `.venv` (recreatable with `pip install -r requirements.txt`), `data/` (public datasets, re-downloadable), `exp/synthetic/` (pipeline test only).
- Code base: preserved as `rmia-demo.zip` (verified integrity: 47,578 bytes, SHA-256 checksum stable across re-downloads, 27 files), containing the corrected code with all engineering patches below.

---

## 11. Infrastructure engineering (performance work, results unchanged)

All patches were verified to produce bit-identical audit results before being adopted.

| Patch | Effect |
|---|---|
| Vectorized crop/flip training loop, detached per-step loss, MPS-friendly defaults | Overnight CIFAR-100 training reduced from ~7 hours to ~4 hours |
| Resume support (`START=N bash scripts/train_*.sh`) | Interrupted training runs continue instead of restarting |
| Parallel audit workers in `main.py` with automatic RAM-based worker cap | Purchase full-protocol audit: 5 workers, minutes instead of hours; CIFAR-100 aug audit auto-fell back to serial (1 worker fits in 32 GB) with correct behavior |
| Divergence guard in training | Any diverged model is flagged in logs (never triggered across all 96 trained models) |

---

## 12. Consolidated results: ours vs paper

**Headline per dataset** (best RMIA configuration):

| Dataset | Ours | Paper | Gap |
|---|---|---|---|
| Purchase-100 | 79.6 online (8 refs) | ~80.5 | ~1 point |
| CIFAR-10 | 69.8 offline + aug (8 refs) | ~68.6-71.0 | inside paper range |
| CIFAR-100 | 89.3 online + aug (8 refs) | ~89-90 | inside paper range |

**Finding 1, RMIA dominates offline** (AUC at 8 refs): Purchase 79.9 vs LiRA 60.6 (+19.3), CIFAR-10 66.5 vs 54.3 (+12.2), CIFAR-100 87.1 vs 71.8 (+15.3).

**Finding 2, augmentation lifts RMIA on image data**: CIFAR-10 66.5 to 69.8 (TPR@1% 8.5% to 12.1%), CIFAR-100 87.1 to 88.9 (TPR@1% 27.0% to 30.3%).

**Finding 3, convergence with reference budget**: Purchase RMIA 75.1 to 80.5 and LiRA online 72.3 to 79.7 as refs grow 1 to 32; all strong attacks meet near 80.5 at 32 refs. The attacker's advantage lives in the low-reference regime, the realistic threat scenario.

**Low false-alarm highlight (CIFAR-100, 8 refs)**: about 32% of training members identified at a 1% false-alarm rate, about 14-15% at 0.1%.

---

## 13. Deviations, limitations, and honest notes

- **Model budget**: 16 models per CIFAR dataset and 64 for Purchase vs the paper's 256-model settings; all conclusions reproduce, absolute numbers are expectedly 1-3 points off.
- **CINIC-10**: planned as a fourth dataset but skipped; its data pipeline requires ~17 GB RAM, exceeding the 16 GB Windows machine used for data preparation. Documented as scope reduction.
- **Augmentation budget**: 18 queries per point vs the paper's 50; the augmentation benefit is already clearly visible at 18.
- **TPR@0.01%** on a 50,000-point audit rests on a handful of points; reported for completeness with this caveat.
- **Mac-native Purchase set** (Phase 7) is proof-of-work and hardware-independence evidence, not an official result; official numbers come from the 64-model Windows-trained set.
- **Randomness**: identical member counts across CIFAR-10 and CIFAR-100 runs (same dataset size, same partitioning seed) are expected behavior, not a data bug.
- **Process lesson**: two near-misses were caught by pre-execution verification (the invalid `--num-experiments 1` and the hardcoded `LOGDIR` in the training script). Checksum and file-count snapshots before/after runs are cheap insurance for exactly this kind of long-work-data protection.

---

## 14. Final asset inventory (as of 16 November 2026)

| Asset | Location | Purpose |
|---|---|---|
| `exp/purchase100/` (64 models), `exp/cifar10/`, `exp/cifar100/` (16 each) | MacBook + OneDrive | Official model outputs behind all reported results |
| `exp/purchase100_mac/` (8 models) | MacBook + OneDrive | Mac-native proof of work |
| `results/purchase100_all/`, `results/cifar10/`, `results/cifar100/` | MacBook + OneDrive | Official averaged tables (paper protocol) |
| `results/*_roc/`, `results/purchase100_mac_live/` | MacBook + OneDrive | ROC figures, single-target consistency checks, live audit |
| `rmia-demo.zip` | OneDrive | Complete corrected code base |
| `logs/` | MacBook + OneDrive | Training logs, evidence of clean runs |
| `DEMO_GUIDE.md`, `README.md`, `validate/OFFICIAL_CROSSCHECK.md` | repo + zip | Presentation script, setup, official-code comparison |

**Status**: all computation complete; remaining work is slide preparation and rehearsal ahead of the Friday 20 November presentation.