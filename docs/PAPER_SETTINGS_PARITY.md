# Paper settings parity (Tier 0)

Per-dataset audit settings extracted verbatim from the official attack
configurations of privacytrustlab/ml_privacy_meter, research/2024_rmia
(commit d3273416), files attack_configs/{purchase100,cifar10,cifar100,cinic10}/*_ref_models.yaml.

| Setting | Purchase-100 | CIFAR-10 | CIFAR-100 | CINIC-10 |
|---|---|---|---|---|
| offline_a | 0.2 | 0.3 | 0.6 | 0.3 |
| signal | softmax_relative | sm_taylor_softmax_relative | sm_taylor_softmax_relative | sm_taylor_softmax_relative |
| temperature | 2.0 | 2.0 | 1.0 | 2.0 |
| taylor_m | - | 0.6 | 0.6 | 0.6 |
| taylor_n | - | 4 | 4 | 4 |
| augmentation | none | 18 queries | 18 queries | 18 queries |
| gamma | 2.0 | 2.0 | 2.0 | 2.0 |
| proportiontocut | 0.2 | 0.2 | 0.2 | 0.2 |
| training epochs | 50 | 100 | 100 | 100 |

The SM-Taylor-Softmax signal (`sm_taylor_softmax_relative`) is implemented
in src/signals.py as `sm_taylor_softmax_signal`: an exact NumPy port of the
official signals.py metric `taylor-soft-margin` (function `convert_signals`),
with `get_taylor` as the truncated exponential.

## Auditing each dataset with paper settings

    # Purchase-100 (plain softmax, a=0.2, T=2.0)
    bash scripts/attack_purchase100.sh exp/purchase100 results/purchase100

    # CIFAR-10 (SM-Taylor-Softmax, a=0.3, T=2.0)
    bash scripts/attack_cifar10.sh exp/cifar10 results/cifar10 18

    # CIFAR-100 (SM-Taylor-Softmax, a=0.6, T=1.0)
    bash scripts/attack_cifar10.sh exp/cifar100 results/cifar100 18 0 0.6 1.0

No retraining is needed for this parity pass: every audit recomputes its
signals from the saved logits (`exp/*/experiment-*/logits*.npy`).

Earlier project runs used a fixed `offline_a = 0.2` and plain softmax with
temperature 2.0 on every dataset; this change closes that gap. The expected
effect is to move the reported numbers toward the paper's exact values
(Purchase-100 RMIA offline 77.8 at 1 ref / 81.94 at 4 refs, online 83.90 at
254 refs; CIFAR-10 68.6-71.0 augmented; CIFAR-100 89.8-91.0 augmented).
