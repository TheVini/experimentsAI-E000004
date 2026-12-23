# E000004 — Learnable per-neuron activation functions vs fixed ReLU/GELU on CIFAR-10

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000004 |
| Techniques | learnable activation functions, PReLU, learnable Swish, equivalence testing |
| References | [1], [2], [3], [4], [5], [6], [7] |
| Pros / cons | + GELU: +0.40 pp over ReLU at no cost; PReLU and learnable Swish are equivalent to ReLU within +-0.5 pp / − Learnable activations: no detectable gain and 42-49% slower per run; Rational arm dropped (untrainable as designed, 11x slower) |
| Potential benefits | None for learnable activations in small BN CNNs; a fixed GELU is a free small gain |
| Processing time | 01:44:17 |
| Conclusion | Per-neuron PReLU and learnable Swish are equivalent to ReLU (within 0.5 pp) at 42-49% more time; GELU gives +0.4 pp |
| Concluded on | 2026-12-19 |
| Fields that may benefit | deep learning architecture design |
| Relevance at conclusion | 1.90 |
| Relevance at last commit | 1.85 |
| DOI (Zenodo) | [10.5281/zenodo.25572940](https://doi.org/10.5281/zenodo.25572940) (all versions); v1.0.0: [10.5281/zenodo.25572941](https://doi.org/10.5281/zenodo.25572941) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000004](https://huggingface.co/datasets/Vigomba/experimentsAI-E000004) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-19 · ERS at conclusion: 1.90 · ERS at last commit: 1.85 · Total processing time: 1.7 h (all runs in `logs/runs.jsonl`, including smoke tests and the aborted `rational` trials)

## 1. Intention and hypothesis

Trainable activations (PReLU, learnable-β Swish, rational/Padé units, and many others) are well studied, and the literature often reports small gains
over ReLU with differing tuning effort and a handful of seeds (see References). This experiment asks, under one strict protocol (equal tuning
budget, 10 seeds, pre-registered statistics), whether **per-neuron learnable activations** (PReLU and learnable Swish) beat a **fixed ReLU baseline** in a small CIFAR-10 CNN, and whether a
fixed alternative (GELU) is already as good, i.e. whether the learnable ones add anything beyond choosing a better fixed activation.

- **H1:** the mean CIFAR-10 test accuracy of each of GELU, per-neuron PReLU and per-neuron learnable Swish differs from
  ReLU by at least **0.5 percentage point** (minimum effect of interest, two-sided; smaller than E000001-E000003's 1.0 pp because activation effects are expected to be small).
- **H0 (equivalence version):** a difference beyond ±0.5 pp is rejected only if TOST at α = 0.05 shows the true difference lies within ±0.5 pp; otherwise "inconclusive".
- **Pre-registered on 2026-12-19**, by the git commit whose message starts with `E000004 pre-registration`, before any tuning or final run
  (a 1-epoch smoke test may precede it; logged, counted, accuracy unused).

## 2. Methodology

### 2.1 Data
CIFAR-10 (50 000/10 000), per-channel normalization, reflect-pad-4 crop + horizontal flip. Tuning on a fixed 45 000/5 000 split (permutation seed 12345);
the test set is used only in the final runs.

### 2.2 Models
The same small CNN as E000001-E000003: conv3×3(64) - conv3×3(64)+pool - conv3×3(128)+pool - conv3×3(128)+pool - global average pool - two 256-wide
linear layers (with BN) - linear classifier. **The activation after every BN (4 conv blocks + 2 head layers) is the thing under test:**

| Arm | Activation |
|---|---|
| `relu` (baseline) | ReLU |
| `gelu` | GELU (fixed) |
| `prelu` | per-neuron PReLU: one learnable negative slope per channel/unit, init 0.25 |
| `swish_b` | per-neuron x·σ(βx), one learnable β per channel/unit, init 1 |

Parameter overhead: PReLU/Swish add 1 parameter per neuron (+896 in total, 0.25% of the 363k-parameter network). Compute overhead is
measured and reported as seconds per run. Architecture, schedule, epochs and batch size are identical across arms.

### 2.3 Parameters
AdamW, OneCycle schedule (15% warm-up), batch 256, bf16 autocast, channels-last.
**Weight decay is applied only to parameters with ≥ 2 dimensions (conv kernels, linear weights), identically in all arms; BN parameters, biases and activation parameters are not decayed.**
Tuned (same space for every arm): peak learning rate log-U[3e-4, 1e-2], weight decay log-U[1e-5, 1e-1], head-init multiplier log-U[0.1, 3].
**Equal tuning budget:** 12 random-search trials per arm, trial *i* uses the same sampled values in every arm (sampler seed 20261219), 15 epochs on the 45k/5k split, one seed (1000),
selection by validation accuracy. Final runs: 30 epochs.

### 2.4 Metrics
**Primary (one):** CIFAR-10 test accuracy (%) after the last epoch. **Secondary:** seconds per run, divergence count, tuning spread, and (exploratory) the learned activation parameters.

### 2.5 Procedure
Tune 4 arms (48 trials) → run each arm's best configuration with 10 seeds (0-9) on the full training set, test once at the end → `scripts/analyze.py`.
Diverged runs are scored at chance (10%) and counted; no run is discarded; all runs are in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std and 95% t-interval. Each other arm vs `relu`: Welch two-sample t-test (two-sided), difference with 95% CI, Cohen's d (pooled SD). **Confirmatory family = 3 comparisons**
(`gelu`, `prelu`, `swish_b` vs `relu`), Holm-corrected at α = 0.05; TOST with margin ±0.5 pp for each (the analysis script's default margin of 1.0 pp is overridden to 0.5 pp for this experiment).
Fixed interpretation: Holm-significant and |Δ| ≥ 0.5 pp → difference; TOST significant → equivalent; neither → inconclusive. Everything else is exploratory.

### 2.7 Reproduce
```bash
cd experiments/E000004-learnable-activations
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

### 2.9 Deviation from the pre-registration (recorded before any final run)
The pre-registered fifth arm, `rational` (per-neuron rational activation P₅/(1+|Q₄|), numerator initialised to a polynomial fit of ReLU, denominator 0), was **dropped on 2026-12-19
after 3 of its 12 tuning trials**: each 15-epoch trial took 382 s against 30-45 s for the other arms (an unfused elementwise implementation; the remaining 9 trials and 10 final runs would have
needed ≈ 3 more hours), and all three trials ended at chance level on validation (9.66%), consistent with the unbounded polynomial initialisation being unstable. The three aborted trial files are kept in
`results/aborted_rational/` and their time is counted in `logs/runs.jsonl`. The confirmatory family is therefore **3 comparisons** (`gelu`, `prelu`, `swish_b` vs `relu`), and no claim is made about rational/Padé activations.
All other design choices are unchanged; the 4 remaining arms had 12 tuning trials each before the final stage started.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan (with the 3-arm deviation of section 2.9). Test accuracy after the last epoch, 10 seeds per arm, best configuration per arm from 12 tuning trials.

### 3.1 Main result

| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val |
|---|---|---|---|---|---|---|
| relu (baseline) | 10 | 89.53 ± 0.25 | [89.35, 89.71] | 67 | 0 | 87.34 / 84.56 |
| gelu | 10 | 89.93 ± 0.23 | [89.77, 90.10] | 67 | 0 | 88.46 / 85.56 |
| prelu (per-neuron) | 10 | 89.66 ± 0.28 | [89.46, 89.87] | 95 | 0 | 87.88 / 85.00 |
| swish_b (per-neuron β) | 10 | 89.58 ± 0.17 | [89.46, 89.70] | 100 | 0 | 88.26 / 85.15 |

Difference vs `relu` (accuracy points; Welch two-sided; Holm over 3 comparisons; TOST margin ±0.5 pp):

| Arm | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Verdict |
|---|---|---|---|---|---|---|---|
| gelu | +0.40 | [+0.18, +0.63] | +1.68 | 0.0015 | 0.0045 | 0.193 | inconclusive (significant but below the 0.5 pp minimum effect; equivalence not shown) |
| prelu | +0.14 | [−0.12, +0.39] | +0.51 | 0.272 | 0.544 | 0.0036 | **equivalent** to ReLU within ±0.5 pp |
| swish_b | +0.05 | [−0.15, +0.26] | +0.24 | 0.597 | 0.597 | 0.00014 | **equivalent** to ReLU within ±0.5 pp |

**Verdict under the pre-registered rules:** learnable per-neuron PReLU and learnable-β Swish are equivalent to fixed ReLU (within ±0.5 pp) at equal tuning budget. GELU gives a small, statistically reliable gain (+0.40 pp) that is just below the pre-registered minimum effect, so it is inconclusive by the rules. The learnable activations cost about 42-49% more time per run (95-100 s vs 67 s) in this unfused PyTorch implementation, with 0.25% more parameters.

### 3.2 Exploratory
- Because the same shared trial draw won for `relu`, `gelu` and `prelu` (a coincidence of the shared sampler), their final configurations are identical; `swish_b` selected another draw.
- GELU was also the best fixed or learnable arm in tuning (88.46% best validation accuracy against 87.34% for ReLU).

### 3.3 Negative and unexpected findings
- The learnable activations add nothing detectable over ReLU in this setup; a plain fixed GELU does at least as well.
- The pre-registered `rational` arm was not testable: slow and untrainable as designed (section 2.9). A properly initialised Padé unit (denominator fit, not zero) and a fused implementation would be needed; no conclusion about rational activations is drawn.

### 3.4 Threats to validity
1. One small CNN, one dataset, 30 epochs, BN after every convolution: BN already makes ReLU networks flexible, which may leave little for learnable activations to add; larger networks or no-BN settings could differ.
2. The ±0.5 pp equivalence margin was fixed in advance; with σ ≈ 0.25 pp and n = 10 it is only just resolvable, and the GELU effect (+0.40) is close to it.
3. Weight decay was not applied to activation parameters (same rule for every arm); other optimizer settings for the learnable parameters (separate learning rate, initialization) were not tuned.
4. 12 tuning trials per arm, one seed; the tuned optimum of each arm has noise of the order of the effects reported.
5. The rational activation arm was dropped (2.9), so the "learnable" family is represented only by two simple parameterizations.
6. Not bit-deterministic; single machine.

### 3.5 Findings registered
- **F-010 (null, equivalence shown):** per-neuron PReLU vs ReLU on CIFAR-10 CNN: Δ = +0.14 pp (95% CI [−0.12, +0.39], n = 10 seeds per arm, d = +0.51, Holm p = 0.54, TOST ±0.5 pp p = 0.0036).
- **F-011 (null, equivalence shown):** per-neuron learnable-β Swish vs ReLU: Δ = +0.05 pp (95% CI [−0.15, +0.26], d = +0.24, Holm p = 0.60, TOST ±0.5 pp p = 1.4e−4); 49% slower per run.
- **F-012 (small positive, inconclusive vs margin):** GELU vs ReLU: Δ = +0.40 pp (95% CI [+0.18, +0.63], d = +1.68, Holm p = 0.0045, TOST p = 0.19).

## 4. Paper draft

**Abstract.** Learnable activation functions are widely proposed as drop-in improvements over ReLU, usually with a few seeds and unequal tuning. In a small CIFAR-10 CNN, with equal tuning budget (12 random-search trials per arm), 10 seeds and pre-registered tests (Welch, Holm, TOST), per-neuron PReLU and per-neuron learnable-β Swish are statistically equivalent to ReLU within ±0.5 pp (differences +0.14 and +0.05 pp) while costing 42-49% more training time. A fixed GELU is slightly better than ReLU (+0.40 pp, 95% CI 0.18 to 0.63). A rational-function arm could not be trained as designed and is excluded. In this setting a good fixed activation is as useful as learnable ones.

**Introduction.** PReLU, learnable Swish and rational/Padé units add per-neuron or per-layer parameters to the nonlinearity [1-4]. Results in the literature differ by architecture and tuning effort, and often report one or few seeds. We provide a controlled, pre-registered comparison in a small setting.

**Related work.** Swish found by automated search [2]; Padé activation units [1] and orthogonal-Padé units [3]; trainable ErfAct/Pserf and other trainable families [4, 5].

**Methods / Results.** See sections 2-3.

**Discussion.** With BN after every layer and a tuned optimizer, the network recovers the benefit of a flexible activation through its other parameters, which is a plausible reason for the equivalence. We did not test this mechanism. The extra cost of learnable activations is real in eager PyTorch.

**Conclusion.** For small BN-equipped CNNs, prefer a fixed GELU/ReLU; learnable per-neuron slopes or β add cost without detectable benefit. Next steps: a properly initialised fused rational unit, larger models, and no-BN settings.

## 5. Relevance score

Both dates: 2026-12-19. ERS = **1.90** (N 0.5, E 3.5, R 2.5, TRL 3 → T 1.25, A 1, C 2.5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 0.5 | PReLU, learnable Swish, PAU and many trainable activations are published [1-5]; this is a re-test of known methods with a stricter protocol. 3 web queries, abstract-level reading. |
| E evidence | 3.5 | 10 seeds per arm. Outcome: per-neuron PReLU (+0.14 pp, 95% CI -0.12 to +0.39) and learnable Swish (+0.05 pp, CI -0.15 to +0.26) are shown equivalent to ReLU within 0.5 pp (TOST p = 0.0036 and 1.4e-4); GELU +0.40 pp (d = 1.68, Holm p = 0.0045) is a reliable gain but below the pre-registered 0.5 pp minimum and not equivalent (TOST p = 0.19), so inconclusive by the rules. Two equivalences plus one reliable small effect give 3.5; one dataset and architecture and one dropped arm keep it from 4. |
| R reproducibility | 2.5 | Code, pinned `uv.lock`, logs, one-command script; not run from a fresh clone, not bit-deterministic; the script still mentions only the 4 retained arms. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept. |
| A applicability | 1 | Practical conclusion is "do not bother with learnable activations here"; GELU's +0.4 pp is a free but small gain. |
| C timeliness | 2.5 | Activation-function research is active but mostly incremental; niche relative to architecture/optimizer topics. |

Search queries: "learnable activation functions per-neuron PReLU Swish trainable rational activation comparison CIFAR-10 CNN"; "Padé activation units learnable rational activation functions deep networks"; "Searching for activation functions Swish automated search Ramachandran; GELU vs ReLU controlled comparison seeds".

## 6. References

Ordered from most to least relevant. Seen as search results (titles and abstracts), not read in full.

1. Molina, Schramowski, Kersting, *Padé Activation Units: End-to-end Learning of Flexible Activation Functions in Deep Networks*, ICLR 2020, arXiv:1907.06732 — closest prior work on learnable (rational) activations; its CIFAR-10 tables compare PReLU and Swish.
2. Ramachandran, Zoph, Le, *Searching for Activation Functions*, arXiv:1710.05941 — Swish; note that its experiments reused ReLU-tuned hyperparameters.
3. *Orthogonal-Padé Activation Functions: Trainable Activation functions for smooth and faster convergence in deep networks*, arXiv:2106.09693.
4. *ErfAct and Pserf: Non-monotonic Smooth Trainable Activation Functions*, arXiv:2109.04386.
5. *P+RSigELU* and related trainable activation families, Neural Computing and Applications (doi 10.1007/s00521-024-09538-9; exact title not verified).
6. K. He et al., *Delving Deep into Rectifiers* (PReLU), 2015, and D. Hendrycks, K. Gimpel, *Gaussian Error Linear Units (GELUs)*, 2016 — background knowledge, not retrieved in this session.
7. A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009 — CIFAR-10.
