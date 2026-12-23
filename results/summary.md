| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials) |
|---|---|---|---|---|---|---|
| gelu | 10 | 89.93 ± 0.23 | [89.77, 90.10] | 67 | 0 | 88.46 / 85.56 |
| prelu | 10 | 89.66 ± 0.28 | [89.46, 89.87] | 95 | 0 | 87.88 / 85.00 |
| relu | 10 | 89.53 ± 0.25 | [89.35, 89.71] | 67 | 0 | 87.34 / 84.56 |
| swish_b | 10 | 89.58 ± 0.17 | [89.46, 89.70] | 100 | 0 | 88.26 / 85.15 |

Difference vs `relu` (accuracy points; Welch; Holm over 3 comparisons; TOST margin ±0.5 pp)

| Arm | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| gelu | +0.40 | [+0.18, +0.63] | +1.68 | 0.0015 | 0.0045 | 0.1926 | no |
| prelu | +0.14 | [-0.12, +0.39] | +0.51 | 0.2720 | 0.5441 | 0.0036 | yes |
| swish_b | +0.05 | [-0.15, +0.26] | +0.24 | 0.5967 | 0.5967 | 0.0001 | yes |
