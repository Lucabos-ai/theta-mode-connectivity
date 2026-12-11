# Crossing the Loss Barrier in Latent Weight Space?
### Benchmarking Linear Mode Connectivity in `weightspacelabs/theta-3B` Against Algebraic Permutation Alignment

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](pyproject.toml)
[![Weights & Biases](https://img.shields.io/badge/Weights_%26_Biases-Public_Workspace-FFBE00.svg)](https://wandb.ai/holdenzerega-lucabos-ai/theta-latent-mode-connectivity)

This repository contains a **pre-registered, contamination-free empirical study** ($N = 10$ pairs per cell, **780 interpolation trajectories**, **5,608 full CIFAR-10 evaluations**, Holm–Bonferroni family-wise error control) testing whether traversing the latent space of **Weight Space Labs' Theta** (`theta-200M`, `theta-1B`, `theta-3B`) linearizes mode connectivity between neural networks.

* **Pre-Registered Protocol:** [`docs/experiment_protocol.md`](docs/experiment_protocol.md)
* **Machine-Readable Confirmatory Tests:** [`results/statistical_tests.json`](results/statistical_tests.json) & [`results/cell_summary_table.csv`](results/cell_summary_table.csv)
* **Public Weights & Biases Workspace:** [`theta-latent-mode-connectivity`](https://wandb.ai/holdenzerega-lucabos-ai/theta-latent-mode-connectivity) ([780-Trajectory Grid Run `ik60rgzs`](https://wandb.ai/holdenzerega-lucabos-ai/theta-latent-mode-connectivity/runs/ik60rgzs) | [Statistical Tables & Figures Run `agp7ep8v`](https://wandb.ai/holdenzerega-lucabos-ai/theta-latent-mode-connectivity/runs/agp7ep8v))

---

## Executive Summary & Four Empirical Findings

![Mode Connectivity Curves](results/figures/fig1_mode_connectivity_curves.png)

### 1. The Reconstruction–Convexity Scaling Paradox ($H_4$ vs. $H_2$)
As `Theta` scales **15$\times$** from `216M` (`theta-200M`) $\to$ `942M` (`theta-1B`) $\to$ `3.27B` (`theta-3B`) parameters on strictly held-out checkpoints (`eval-zoo-resnet18-cifar10` and `eval-zoo-vit-cifar10`, zero overlap with Theta's 50k pretraining corpus):
* **Zero-shot endpoint reconstruction ($H_4$) improves dramatically:** unseen 21.3M-parameter `ViT-Small` reconstruction jumps **`+41.07 pp`** (`34.30%` $\to$ `65.16%` $\to$ **`75.37%`**, $p_{\text{Holm}} = 0.0293$, $10/10$ pairs), and `ResNet-18` (post-`BN-Reset`) rises **`+5.26 pp`** (`82.00%` $\to$ `84.50%` $\to$ **`87.26%`**, $p_{\text{Holm}} = 0.0293$, $10/10$ pairs).
* **Global latent geodesic convexity ($H_2$) *degrades* with scale:** At `theta-200M`, LAPE-aligned latent traversal (`REBASIN + THETA-PREC-SHELL`) retains **`78.2%`** of above-chance endpoint accuracy ($R_{\text{acc}}(0.5) = 0.782$, `66.1%` midpoint accuracy). At `theta-3B`, decoder weight-chord curvature nearly doubles ($\kappa_{\text{chord}}(0.5): 0.65 \to 1.18\text{–}1.52$), and midpoint retention drops to **`19.9%`** ($R_{\text{acc}}(0.5) = 0.199$). Even when two `ViT-Small` checkpoints already reside in the **exact same linearly connected weight basin** (Regime II, where flat weight averaging between `theta-3B`'s own decoded endpoints `DEC-W-LERP(3B)` achieves **`100.8%` retention** with **zero** loss barrier), traversing `theta-3B`'s latent space induces a **`-86.0 pp` retention collapse** ($R_{\text{acc}}(0.5) = 0.148$, $p_{\text{Holm}} = 0.0293$, $10/10$ pairs).

![Scaling and H2 Decomposition](results/figures/fig2_h2_decomposition_and_scaling.png)

### 2. LAPE Coordinate Pinning vs. Discrete Neuron Permutations (`Git Re-Basin`)
Because `wsl-theta` slices weights into 256-float row chunks conditioned on explicit `[row, col]` sinusoidal positions + LAPE embeddings across 2,048-token windows, unaligned latent interpolation across independent seeds (`Regime I`) cannot match permuted hidden units—collapsing to random chance ($R_{\text{acc}}(0.5) = 0.0007$ on ResNet-18; `-0.0009` on ViT-Small). By contrast, exact 12-group `fp32` Pearson **Activation Matching (`REBASIN + W-LERP`)** lifts disjoint-seed ResNet-18 midpoint accuracy from **`20.59%` $\to$ `81.51%`** ($R_{\text{acc}}(0.5) = 0.871$; functional invariance `< 9.6e-6` max logit diff).

### 3. Hidden `softplus` Posterior Precision & the Architectural Split on Shell Normalization ($H_3$)
Auditing `wsl-theta` revealed that `NormalGaussianSampler` contains a trained uncertainty projection head (`fc_std`) unused during standard `pipeline.encode()`. Using the Bayesian Law of Total Variance ($\mathbb{E}[\mu^2] + \mathbb{E}[\sigma^2] = 0.9965$ on `theta-3B`) and the exact KL stationary ceiling ($\max \text{fc\_std}(h) = 0.54296875 = \text{bf16}(\ln(e-1)) = \text{softplus}^{-1}(1.0)$ across all three backbones), we proved $\sigma(h) = \text{softplus}(\text{fc\_std}(h))$. Testing $H_3$ at `theta-3B` exposed two sharp geometric effects:
* **Unweighted `THETA-SLERP(3B)` does *not* outperform `THETA-LERP(3B)`:** Simply inflating orthogonal tokens back onto the prior hypersphere without precision weighting increases nonlinear decoder weight-chord bend $\kappa_{\text{chord}}(0.5)$ (`0.95` $\to$ `1.08` on ViT R1; `1.44` $\to$ `1.52` on ViT R2), leaving `THETA-SLERP(3B)` slightly below `THETA-LERP(3B)` (`0.037` vs. `0.049` on ResNet-18 R2, $p_{\text{Holm}} = 0.320$; `0.148` vs. `0.194` on ViT R2, $p_{\text{Holm}} = 0.193$).
* **Architectural split on shell-normalized precision (`THETA-PREC-SHELL` vs. `THETA-PREC-EUCLID`):** Weighting coordinates by inverse posterior variance $\tau = \text{softplus}(\text{fc\_std}(h))^{-2}$ consistently improves midpoint retention, but shell projection depends on normalization:
  * **BN-calibrated `ResNet-18`:** `THETA-PREC-SHELL(3B)` boosts Regime II midpoint retention **7.5$\times$** over unweighted `THETA-SLERP(3B)` (`0.037` $\to$ **`0.279`**, outperforming `THETA-PREC-EUCLID(3B)`'s `0.215` by **`+6.35 pp`**, $p_{\text{raw}} = 0.0195$, $p_{\text{Holm}} = 0.0781$; and lifting `REBASIN + THETA(3B)` from `0.118` $\to$ `0.199`), because `BN-Reset` recalibrates layerwise activation scales after prior-shell decoding.
  * **Stateless Pre-LN `ViT-Small`:** On Regime II, **`THETA-PREC-EUCLID(3B)` (`0.222`) significantly outperforms `THETA-PREC-SHELL(3B)` (`0.169`, $p_{\text{raw}} = 0.00391$, $p_{\text{Holm}} = 0.0293$)** because there is no `BN-Reset` step to absorb the sharper decoder weight-chord bend induced at the prior shell ($\kappa_{\text{chord}}(0.5) = 1.516$ vs. `1.428`).

![Anti-Mode-Jumping and Geometry](results/figures/fig3_anti_mode_jumping_and_geometry.png)

### 4. Practical Open-Source Bug Discovered: Unconstrained BatchNorm `running_var` $\to$ `NaN` Inference
`ThetaTokenizer` tokenizes floating-point BatchNorm `running_mean` and `running_var` buffers alongside weights and reconstructs them through an unconstrained linear output head. On `theta-3B`, reconstructed ResNet-18 endpoints contain small **negative `running_var` entries** (`min = -0.0172 < -1e-5`), causing `rsqrt(running_var + eps)` in `F.batch_norm` to emit **`NaN` logits (`10.00%` accuracy)** out-of-the-box. Recomputing cumulative `fp32` BatchNorm running statistics over 2,048 training images (**`BN-Reset`**, weights frozen) immediately restores **`87.26%` test accuracy**.

![Activation Variance Collapse and BN Bug](results/figures/fig4_vcr_and_bn_bug.png)

---

## Confirmatory Statistical Summary ($N = 10$ Pairs/Cell, Holm–Bonferroni Controlled)

All tests are exact two-sided paired Wilcoxon signed-rank tests ($p_{\min} = 2/2^{10} = 0.001953$). For Regime I's balanced 10-cycle `{(0,1), ..., (9,0)}`, every significant result also excludes `0` under **delete-1-seed node jackknife 95% CIs** and **10,000-resample dyadic node-cluster bootstrap CIs**, with **100% sign agreement** across the two vertex-disjoint 5-matchings ($M_{\text{even}}, M_{\text{odd}}$).

| Test ID | Cell | Metric | Treatment Arm | Control Arm | Treat Mean | Ctrl Mean | Paired Diff [95% CI] | $p_{\text{raw}}$ | $p_{\text{Holm}}$ |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`H2_RN18_R1_unaligned`** | RN18 R1 | $R_{\text{acc}}(0.5)$ | `THETA-SLERP(3B)` | `DEC-W-LERP(3B)` | `0.0007` | `0.0536` | `-0.0529 [-0.063, -0.041]` | `0.00195` | **`0.0293`** |
| **`H2_RN18_R1_rebasin`** | RN18 R1 | $R_{\text{acc}}(0.5)$ | `REBASIN+THETA-SLERP(3B)` | `REBASIN+DEC-W-LERP(3B)` | `0.1177` | `0.8467` | `-0.7290 [-0.749, -0.710]` | `0.00195` | **`0.0293`** |
| **`H2_RN18_R2`** | RN18 R2 | $R_{\text{acc}}(0.5)$ | `THETA-SLERP(3B)` | `DEC-W-LERP(3B)` | `0.0370` | `0.6973` | `-0.6603 [-0.728, -0.583]` | `0.00195` | **`0.0293`** |
| **`H2_ViT_R1`** | ViT R1 | $R_{\text{acc}}(0.5)$ | `THETA-SLERP(3B)` | `DEC-W-LERP(3B)` | `-0.0009` | `0.0736` | `-0.0745 [-0.096, -0.052]` | `0.00195` | **`0.0293`** |
| **`H2_ViT_R2`** | ViT R2 | $R_{\text{acc}}(0.5)$ | `THETA-SLERP(3B)` | `DEC-W-LERP(3B)` | `0.1477` | `1.0078` | `-0.8602 [-0.897, -0.823]` | `0.00195` | **`0.0293`** |
| **`H1_RN18_R1_rebasin`** | RN18 R1 | $R_{\text{acc}}(0.5)$ | `REBASIN+THETA-SLERP(3B)` | `W-LERP` | `0.1177` | `0.1290` | `-0.0113 [-0.031, +0.009]` | `0.37500` | `0.3750` |
| **`H1_ViT_R1`** | ViT R1 | $R_{\text{acc}}(0.5)$ | `THETA-SLERP(3B)` | `W-LERP` | `-0.0009` | `0.0475` | `-0.0484 [-0.076, -0.023]` | `0.01367` | `0.0684` |
| **`H1_RN18_R2`** | RN18 R2 | $R_{\text{acc}}(0.5)$ | `THETA-SLERP(3B)` | `W-LERP` | `0.0370` | `0.7440` | `-0.7070 [-0.758, -0.651]` | `0.00195` | **`0.0293`** |
| **`H1_ViT_R2`** | ViT R2 | $R_{\text{acc}}(0.5)$ | `THETA-SLERP(3B)` | `W-LERP` | `0.1477` | `0.9869` | `-0.8392 [-0.876, -0.804]` | `0.00195` | **`0.0293`** |
| **`H3_RN18_R2_slerp`** | RN18 R2 | $R_{\text{acc}}(0.5)$ | `THETA-SLERP(3B)` | `THETA-LERP(3B)` | `0.0370` | `0.0489` | `-0.0119 [-0.026, -0.000]` | `0.16016` | `0.3203` |
| **`H3_ViT_R2_slerp`** | ViT R2 | $R_{\text{acc}}(0.5)$ | `THETA-SLERP(3B)` | `THETA-LERP(3B)` | `0.1477` | `0.1941` | `-0.0464 [-0.097, -0.007]` | `0.06445` | `0.1934` |
| **`H3_RN18_R2_prec`** | RN18 R2 | $R_{\text{acc}}(0.5)$ | `THETA-PREC-SHELL(3B)` | `THETA-PREC-EUCLID(3B)` | `0.2788` | `0.2153` | `+0.0635 [+0.025, +0.099]` | `0.01953` | `0.0781` |
| **`H3_ViT_R2_prec`** | ViT R2 | $R_{\text{acc}}(0.5)$ | `THETA-PREC-SHELL(3B)` | `THETA-PREC-EUCLID(3B)` | `0.1692` | `0.2222` | `-0.0529 [-0.097, -0.022]` | `0.00391` | **`0.0293`** |
| **`H4_RN18_R1_scale`** | RN18 R1 | Endpoint Acc | `THETA(3B)` | `THETA(200M)` | `87.26%` | `82.00%` | `+5.26 pp [+4.90, +5.66]` | `0.00195` | **`0.0293`** |
| **`H4_ViT_R1_scale`** | ViT R1 | Endpoint Acc | `THETA(3B)` | `THETA(200M)` | `75.37%` | `34.30%` | `+41.07 pp [+39.06, +43.08]` | `0.00195` | **`0.0293`** |

> *Footnote (Aligned Baseline Comparison):* Per pre-registered $H_1$, `H1_RN18_R1_rebasin` tests `REBASIN+THETA-SLERP(3B)` against unaligned `W-LERP`; compared directly against neuron-aligned `REBASIN+W-LERP`, midpoint accuracy is **`19.10%` vs. `81.51%`** (**`-62.41 pp`**, 95% CI `[-63.84, -61.03] pp`, two-sided Wilcoxon $p = 0.00195$, $10/10$ pairs; `REBASIN_vs_THETA_RN18_R1_acc05` in [`results/statistical_tests.json`](results/statistical_tests.json)).

---

## Reproducing the Experiment

Managed with [`uv`](https://docs.astral.sh/uv/) (Python 3.12+; runs natively on Apple Silicon `mps` or NVIDIA `cuda`):

```bash
# 1. Install locked environment
uv sync

# 2. Instant offline verification (<3s, no GPU/checkpoints/W&B login required):
#    Regenerates statistical_tests.json, cell_summary_table.csv, and all 4 PDF/PNG figures from committed Parquet files
uv run python scripts/step3_analyze_and_plot.py

# 3. Full end-to-end GPU pipeline reproduction (NVIDIA CUDA or Apple Silicon MPS):
uv run python scripts/step0_benchmark.py
uv run python scripts/step1a_lr_sweep.py
uv run python scripts/step1b_prepare_endpoints.py
uv run python scripts/run_autonomous_pipeline.py
```

## Repository Structure

```text
theta-mode-connectivity/
├── docs/
│   ├── experiment_protocol.md               # Pre-registered hypotheses, equations & Step 0/1A gate record
│   └── linkedin_article.md                  # Publication-ready article summarizing methodology & findings
├── results/
│   ├── figures/                             # 4 vector PDF + 300-DPI PNG figures
│   ├── cell_summary_table.csv               # Aggregated mean/std metrics across all 78 (arch, regime, arm) cells
│   ├── grid_points.parquet                  # All 5,608 CIFAR-10 evaluation points across 780 trajectories
│   ├── trajectory_summaries.parquet         # All 780 trajectory-level ceiling-proof summaries (+ .csv)
│   ├── resnet18_endpoint_bn_diagnostics.json# 3-scale raw unconstrained running_var vs BN-Reset summary
│   ├── statistical_tests.json               # Wilcoxon, Holm-Bonferroni, dyadic jackknife/bootstrap & M_even/M_odd checks
│   ├── step0_audit.json                     # Container symmetry (0.0 diff), negative running_var audit & timings
│   ├── step1a_calibration.json              # Bayesian softplus proof for fc_std & Regime II escape-LR sweep
│   └── step1b_endpoints_summary.json        # REBASIN max logit diffs (7.6e-6 - 9.5e-6) & Regime II pair drops
├── scripts/
│   ├── step0_benchmark.py
│   ├── step1a_lr_sweep.py
│   ├── step1b_prepare_endpoints.py
│   ├── step2_run_grid.py
│   ├── step3_analyze_and_plot.py
│   ├── sync_public_wandb.py
│   └── run_autonomous_pipeline.py
└── src/theta_mode_connectivity/
    ├── data.py                              # Pinned uoft-cs/cifar10 fp32 evaluator, CUDA/MPS auto-detect & BN-Reset
    ├── diagnostics.py                       # R_acc(0.5), B_loss, ensemble ceiling, loyalty & layerwise VCR
    ├── interpolation.py                     # fp64-trig rowwise/tokenwise SLERP, prec_shell & symmetric side-channels
    ├── models.py                            # Held-out CIFAR ResNet-18 & timm ViT-Small constructors
    └── rebasin.py                           # 12-group fp32 ResNet-18 Pearson Activation Matching (Git Re-Basin)
```
