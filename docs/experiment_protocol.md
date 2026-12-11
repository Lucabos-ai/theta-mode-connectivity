# Pre-Registered Experimental Protocol (v2.1 — Post-Step-0 & Step-1A Gate Locked)

**Title:** *Crossing the Loss Barrier in Latent Weight Space: Benchmarking Linear Mode Connectivity in `theta-3B` Against Algebraic Permutation Alignment*

---

## 1. Motivation & Literature Grounding

When two neural networks $\theta_A, \theta_B$ of identical architecture are trained independently from different random initializations, linear interpolation in raw parameter space—$\theta(\alpha) = (1-\alpha)\theta_A + \alpha\theta_B$—almost universally collapses toward random-chance accuracy at $\alpha = 0.5$, exhibiting a steep **loss barrier** (Frankle et al., 2020). Prior work attributes this barrier to:
1. **Discrete Permutation Symmetries** of hidden units across layers, addressable via combinatorial activation or weight matching (*Git Re-Basin*; Ainsworth et al., ICLR 2023; Entezari et al., ICLR 2022).
2. **Internal Activation Variance Collapse** at interpolation midpoints, particularly in BatchNorm networks (Jordan et al., ICLR 2023).
3. **LMC Stability Horizon in Shared-Basin Bifurcation**, where branches split *after* early-epoch turbulence remain linearly mode-connected (*Model Soups*; Wortsman et al., ICML 2022), whereas branches kicked out of a basin via high-LR re-warming can diverge across distinct sub-basins while preserving causal neuron ancestry (Frankle et al., ICML 2020).

**The Open Scientific Question:**  
Weight Space Labs' **Theta** (`theta-200M`, `theta-1B`, `theta-3B`) trains a conditional Transformer Variational Autoencoder (VAE) directly on 50,000 open-weight networks, mapping row-wise 256-weight slices pinned to `[row, col]` **LAPE** (Layer-Architecture Prompt Encoding) indices into 128-d variational latent tokens across 2,048-token windows. Two fundamental questions arise:
1. **Without prior alignment:** Does traversing Theta's latent manifold linearize mode connectivity directly, or does LAPE's coordinate-pinned `[row, col]` indexing prevent cross-neuron matching across disjoint seeds?
2. **After discrete permutation alignment (`REBASIN + THETA`):** Once discrete neuron permutations are resolved via activation matching, a non-trivial *continuous* barrier remains. Does Theta's learned decoder curve around this residual barrier relative to flat weight-space interpolation between the *exact same reconstructed endpoints* (`DEC-W-LERP`), or does nonlinear decoder curvature push latent chords off-manifold?

> [!IMPORTANT]
> **Ceiling-Proof Pre-Registration:** Because lossy VAE compression degrades endpoints toward the random-chance ceiling on 10-class CIFAR-10 ($\text{Acc} = 10\%$, $\mathcal{L} = \ln 10 \approx 2.3026$), comparing raw intrinsic barriers across methods with *different* endpoint losses can manufacture artificial barrier reductions. Therefore, **$H_2$ (`THETA` vs. `DEC-W-LERP`, which share identical reconstructed endpoints $\hat{\theta}_A, \hat{\theta}_B$)** is elevated to our **primary test of learned manifold curvature**, complemented by chance-normalized retention $R_{\text{acc}}(0.5)$ and total oracle barrier $\mathcal{B}_{\text{total}}$.

---

## 2. Pre-Registered Hypotheses & Multiplicity Correction

Confirmatory tests use exact **two-sided paired Wilcoxon signed-rank tests** across **$N = 10$ pairs** per `(architecture, regime)` cell ($p_{\min} = 2/2^{10} \approx 0.001953$), with **Holm–Bonferroni step-down family-wise error rate control** ($\alpha_{\text{FWER}} = 0.05$) across the 15-test confirmatory family spanning $H_1\text{–}H_4$ (plus $10{,}000$-resample bootstrap 95% CIs). For Regime I's balanced 2-regular 10-cycle `{(0,1), ..., (9,0)}` over the 10 held-out seeds, we additionally require and report **delete-1-seed node jackknife 95% CIs**, **node-level dyadic cluster bootstrap 95% CIs** ($10{,}000$ resamples), and **sign consistency across the two strictly vertex-disjoint 5-matchings** ($M_{\text{even}}, M_{\text{odd}}$):

* **$H_2$ [PRIMARY — Nonlinear Decoder Manifold Curvature vs. VAE Smoothing]:** At identical `bf16`-reconstructed endpoints $(\hat{\theta}_A, \hat{\theta}_B)$, latent traversal (`THETA-SLERP` / `REBASIN+THETA-SLERP`) achieves higher chance-normalized midpoint retention $R_{\text{acc}}(0.5)$ and lower intrinsic loss barrier $\mathcal{B}_{\text{loss}}$ than flat weight-space LERP between those exact reconstructed endpoints (`DEC-W-LERP` / `REBASIN+DEC-W-LERP`).
* **$H_1$ [Practical End-to-End Retention vs. Raw Weight LERP]:** `THETA-3B` (`THETA-SLERP` and `REBASIN+THETA-SLERP`) improves $R_{\text{acc}}(0.5)$ relative to unaligned `W-LERP` (and is benchmarked head-to-head against `REBASIN+W-LERP` as a secondary diagnostic).
* **$H_3$ [Tokenwise Hyperspherical & Posterior Precision Geometry]:** Because independent seeds exhibit nearly orthogonal 128-d tokens ($\cos \approx 0.02\text{–}0.03$), Euclidean `THETA-LERP` and `THETA-PREC-EUCLID` shrink midpoint token norms by $\approx 29\%$ off the $\mathcal{N}(0, I_{128})$ prior shell (White, 2016). We test (a) whether unweighted **Per-Token 128-d `THETA-SLERP`** outperforms `THETA-LERP`, and (b) whether **Shell-Normalized Posterior Precision Interpolation (`THETA-PREC-SHELL`, $\tau = \text{softplus}(\text{fc\_std}(h))^{-2}$)** outperforms unnormalized **`THETA-PREC-EUCLID`**.
* **$H_4$ [Foundation Model Scaling]:** Under uniform `bf16` backbone precision, endpoint reconstruction accuracy increases (equivalently, reconstruction tax $\Delta_{\text{rec}}^{\text{acc}}$ decreases) and latent midpoint retention $R_{\text{acc}}(0.5)$ is tracked across `theta-200M` $\rightarrow$ `theta-1B` $\rightarrow$ `theta-3B`.

---

## 3. Experimental Design, Zoo Hygiene & Unconfounded Controls

```mermaid
flowchart TD
    Z["Held-Out Eval Zoos (10 Distinct Official Seeds/Arch)"] --> R1["ResNet-18 CIFAR-10 (11.2M, CNN + BatchNorm)"]
    Z --> R2["ViT-Small CIFAR-10 (21.3M, Pre-LN Transformer)"]
    R1 --> G1["Regime I: Balanced 10-Cycle Disjoint Seed Pairs"]
    R2 --> G1
    R1 --> G2["Regime II: N=10 High-LR Re-Warm Bifurcation Pairs"]
    R2 --> G2
    G1 --> U["Unaligned Arms: W-LERP, W-SLERP, DEC-W-LERP, THETA-{LERP, SLERP, PREC-SHELL, PREC-EUCLID}"]
    G1 --> A["Aligned Arms (12-Group Activation Matching): REBASIN + {W-LERP, DEC-W-LERP, THETA-SLERP, THETA-PREC-SHELL}"]
    G2 --> U
    U --> N["Normalization & Diagnostics: Raw NaN Audit + BN-Reset (fp32) + Layerwise VCR"]
    A --> N
    N --> E["Tiered 13-pt / 5-pt Alpha Grid -> Loyalty, Ensemble Ceiling, Holm-Bonferroni + Public W&B"]
```

### 3.1 Contamination-Free Subject Models & Strict Zoo Hygiene
All base checkpoints come strictly from Weight Space Labs' held-out evaluation datasets (**zero overlap** with Theta's 50,000-model pretraining corpus):
1. **`weightspacelabs/eval-zoo-resnet18-cifar10`** (10 official seeds `model_00..model_09`, converged `epoch_050`, CIFAR-stem `3x3 s1 p1` ResNet-18, `11.17M` params, `22` windows / `44,601` valid tokens).
2. **`weightspacelabs/eval-zoo-vit-cifar10`** (10 official seeds `model_00..model_09`, converged `epoch_100`, `timm` Pre-LayerNorm `vit_small_patch16_224` with `img_size=32, patch_size=4`, `21.34M` params, `50` windows / `102,163` valid tokens).

**Verified Zoo Hygiene Rules:**
* **Distinct Training Runs Only:** Every Regime I pair $(i, (i+1) \bmod 10)$ connects two distinct random-seed training runs at their final converged epoch—never two epoch snapshots of one trajectory.
* **Matched Performance & Scale:** Across all 10 official seeds, oracle test accuracies lie within a tight band (`91.85%–92.41%` on ResNet-18; `85.01%–85.82%` on ViT-Small, well inside $\le 2.0\%$), and global parameter $L_2$ norms vary by $< 2\%$ (well inside $\pm 15\%$).

### 3.2 Comparison Arms & Exact Mathematical Definitions

All geometric interpolation, permutation matching, `BN-Reset`, and CIFAR-10 test evaluations run strictly in **`torch.float32`** (`fp32`), with spherical trig and precision weighting computed in **`torch.float64`** (`fp64`) on CPU before casting back to `fp32`/latent dtype to eliminate 1-ULP endpoint drift.

| Arm ID | Alignment | Exact Interpolation Rule | Purpose |
| :--- | :--- | :--- | :--- |
| **`W-LERP`** | Unaligned | $(1-\alpha)\theta_A + \alpha\theta_B$ | Standard model-soup baseline |
| **`W-SLERP`** | Unaligned | Per-output-neuron/filter SLERP on $\ge 2\text{D}$ weights; LERP on 1D biases & norm $(\gamma, \beta)$ | Scale-aware weight merging |
| **`DEC-W-LERP`** | Unaligned | $(1-\alpha)\hat{\theta}_A + \alpha\hat{\theta}_B$, where $\hat{\theta}_k = \mathcal{D}(\mathcal{E}(\theta_k))$ | **Primary $H_2$ Control:** identical endpoints to `THETA`; isolates VAE smoothing |
| **`THETA-LERP`** | Unaligned | $\mathcal{D}\big((1-\alpha)\mu_A + \alpha\mu_B\big)$ | Euclidean latent chord across `[T, 128]` posterior means |
| **`THETA-SLERP`** | Unaligned | Tokenwise SLERP on each 128-d token $\mu^{(t)} \in \mathbb{R}^{128}$ (fallback to LERP if $|\cos\omega| \ge 0.9995$ or $\|\mu^{(t)}\|_2 \le 10^{-8}$) | Preserves tokenwise $\mathcal{N}(0, I_{128})$ prior-shell radius |
| **`THETA-PREC-EUCLID`** | Unaligned | Coordinatewise $\tilde{\mu}(\alpha) = \frac{(1-\alpha)\tau_A \odot \mu_A + \alpha\tau_B \odot \mu_B}{(1-\alpha)\tau_A + \alpha\tau_B}$, with $\tau_k = \text{softplus}(\text{fc\_std}(h_k))^{-2}$ | Ablation: precision weighting without shell rescaling |
| **`THETA-PREC-SHELL`** | Unaligned | Rescales each 128-d token $\tilde{\mu}^{(t)}(\alpha)$ of `THETA-PREC-EUCLID` to target shell radius $\big((1-\alpha)\|\mu_A^{(t)}\|_2 + \alpha\|\mu_B^{(t)}\|_2\big)$ | **Primary $H_3$ Precision Arm:** downweights uncertain coordinates while preserving prior radius |
| **`REBASIN + W-LERP`** | Aligned ($\pi$) | $(1-\alpha)\theta_A + \alpha\pi(\theta_B)$ | Gold-standard 12-group algebraic permutation baseline |
| **`REBASIN + DEC-W-LERP`** | Aligned ($\pi$) | $(1-\alpha)\hat{\theta}_A + \alpha\widehat{\pi(\theta_B)}$, where $\pi(\theta_B)$ is re-encoded fresh via `pipeline.encode()` | **Primary Aligned $H_2$ Control** after fixing LAPE coordinate correspondence |
| **`REBASIN + THETA-{SLERP,PREC-SHELL}`** | Aligned ($\pi$) | $\mathcal{D}\big(\text{Interp}(\mathcal{E}(\theta_A), \mathcal{E}(\pi(\theta_B)); \alpha)\big)$ | Tests whether Theta linearizes the residual continuous barrier *after* discrete alignment |

#### Container Symmetry, Permutation Invariance & `BN-Reset` Rules
* **Container Symmetry Gate (Verified `0.00e+00` across all 122 ResNet-18 & 152 ViT-Small keys on `200M/1B/3B`):**
  $$\max_{k} \big\| \mathcal{D}(\text{Interp}(e_A, e_B; 1.0))[k] - \mathcal{D}(e_B)[k] \big\|_\infty < 10^{-6} \quad \text{and} \quad \max_{k} \big\| \mathcal{D}(\text{Interp}(e_A, e_B; 0.0))[k] - \mathcal{D}(e_A)[k] \big\|_\infty < 10^{-6}$$
* **12-Group ResNet-18 Activation Matching ($\pi$):** Exact `fp64`-accumulated Pearson cross-correlation across 2,048 stratified CIFAR-10 calibration images (up to $2.1 \times 10^6$ spatial samples/channel) covering all 4 residual stream groups (`res1..res4`) and all 8 internal `BasicBlock` bottleneck groups (`b1_0..b4_1`), solved via `scipy.optimize.linear_sum_assignment`. Hard invariance gate before fresh `pipeline.encode()`:
  $$\max_{x \in \mathcal{D}_{\text{check}}} \big\| f_{\pi(\theta_B)}(x) - f_{\theta_B}(x) \big\|_\infty < 10^{-4} \quad (\text{observed } 7.63 \times 10^{-6}\text{ to }9.54 \times 10^{-6}\text{ across all 10 pairs})$$
* **`BN-Reset` (Strictly Distinguished from `REPAIR`):** Recomputes cumulative momentum-free (`momentum=None`) `fp32` BatchNorm `running_mean` and `running_var` over 2,048 deterministic CIFAR-10 training images with all learnable parameters frozen and no added affine layers.

---

## 4. Pre-Registered Metric Equations (Full 10,000-Image CIFAR-10 Test Set)

1. **Chance-Normalized Midpoint Retention ($R_{\text{acc}}(0.5)$ — Ceiling-Proof Primary Metric):**
   $$R_{\text{acc}}(0.5) = \frac{\text{Acc}(\gamma(0.5)) - 0.10}{\frac{1}{2}\big(\text{Acc}(\gamma(0)) + \text{Acc}(\gamma(1))\big) - 0.10}$$
   *(Equals $1.0$ when the midpoint retains 100% of above-chance endpoint accuracy; $0.0$ when the midpoint collapses to 10% random chance, invariant to endpoint reconstruction accuracy.)*

2. **Intrinsic Loss & Accuracy Barriers ($\mathcal{B}_{\text{loss}}, \mathcal{B}_{\text{acc}}$ — Relative to Path's Own Endpoints):**
   $$\mathcal{B}_{\text{loss}}(\gamma) = \max_{\alpha \in [0, 1]} \Big[ \mathcal{L}(\gamma(\alpha)) - \big((1-\alpha)\mathcal{L}(\gamma(0)) + \alpha\mathcal{L}(\gamma(1))\big) \Big]$$
   $$\mathcal{B}_{\text{acc}}(\gamma) = \max_{\alpha \in [0, 1]} \Big[ \big((1-\alpha)\text{Acc}(\gamma(0)) + \alpha\text{Acc}(\gamma(1))\big) - \text{Acc}(\gamma(\alpha)) \Big]$$

3. **Total Oracle Loss & Accuracy Barriers ($\mathcal{B}_{\text{total}}^{\text{loss}}, \mathcal{B}_{\text{total}}^{\text{acc}}$ — Relative to Uncompressed True Endpoints $\theta_A, \theta_B$):**
   $$\mathcal{B}_{\text{total}}^{\text{loss}}(\gamma) = \max_{\alpha \in [0, 1]} \Big[ \mathcal{L}(\gamma(\alpha)) - \big((1-\alpha)\mathcal{L}(\theta_A) + \alpha\mathcal{L}(\theta_B)\big) \Big]$$

4. **Endpoint Reconstruction Tax ($\Delta_{\text{rec}}^{\text{acc}}, \Delta_{\text{rec}}^{\text{loss}}$):**
   $$\Delta_{\text{rec}}^{\text{acc}}(\gamma) = \frac{1}{2}\big(\text{Acc}(\theta_A) + \text{Acc}(\theta_B)\big) - \frac{1}{2}\big(\text{Acc}(\gamma(0)) + \text{Acc}(\gamma(1))\big)$$

5. **2-Model Functional Probability Ensemble Ceiling ($p_{\text{ens}}$):**
   $$p_{\text{ens}}(y \mid x) = \frac{1}{2} p_{\gamma(0)}(y \mid x) + \frac{1}{2} p_{\gamma(1)}(y \mid x)$$
   logged for both raw oracle pairs $(\theta_A, \theta_B)$ and reconstructed endpoint pairs $(\hat{\theta}_A, \hat{\theta}_B)$.

6. **Disagreement-Subset Endpoint Loyalty & Off-Manifold Third-Class Rate (Anti-Mode-Jumping Diagnostic):**
   Let $\mathcal{S}_{\text{dis}} = \{x \in \mathcal{D}_{\text{test}} : \hat{y}_{\gamma(0)}(x) \neq \hat{y}_{\gamma(1)}(x)\}$. Across the 13-point midpoint-densified $\alpha$-grid:
   $$L_A(\alpha) = \frac{1}{|\mathcal{S}_{\text{dis}}|} \sum_{x \in \mathcal{S}_{\text{dis}}} \mathbb{I}\big[\hat{y}_{\gamma(\alpha)}(x) = \hat{y}_{\gamma(0)}(x)\big], \quad L_B(\alpha) = \frac{1}{|\mathcal{S}_{\text{dis}}|} \sum_{x \in \mathcal{S}_{\text{dis}}} \mathbb{I}\big[\hat{y}_{\gamma(\alpha)}(x) = \hat{y}_{\gamma(1)}(x)\big]$$
   $$\text{Abstain}_{\text{other}}(\alpha) = 1 - L_A(\alpha) - L_B(\alpha)$$
   *(Distinguishes discrete step-function basin-snapping between $\alpha = 0.46875$ and $0.53125$ from smooth off-manifold diversion into third classes.)*

7. **Chord-Normalized Decoder Weight Deviation ($\kappa_{\text{chord}}(\alpha)$):**
   $$\kappa_{\text{chord}}(\alpha) = \frac{\big\|\gamma(\alpha) - \big((1-\alpha)\hat{\theta}_A + \alpha\hat{\theta}_B\big)\big\|_2}{\frac{1}{2}\|\hat{\theta}_A - \hat{\theta}_B\|_2}$$

8. **Tokenwise Latent Norm Ratio ($\rho_{\text{norm}}(\alpha)$):**
   $$\rho_{\text{norm}}(\alpha) = \frac{1}{T_{\text{valid}}} \sum_{t=1}^{T_{\text{valid}}} \frac{\|\mu^{(t)}(\alpha)\|_2}{(1-\alpha)\|\mu_A^{(t)}\|_2 + \alpha\|\mu_B^{(t)}\|_2}$$

9. **Layerwise Activation Variance Collapse Ratio ($\text{VCR}_\ell(0.5)$):**
   $$\text{VCR}_\ell(0.5) = \frac{\text{Var}[h_\ell(x; \gamma(0.5))]}{\frac{1}{2}\big(\text{Var}[h_\ell(x; \gamma(0))] + \text{Var}[h_\ell(x; \gamma(1))]\big)}$$

---

## 5. Locked Step 0 & Step 1A Calibration Gate Safeguards

1. **Uniform `bf16` Backbone Precision + `fp32` Geometry/Eval:** Verified `theta-200M` `bf16` parity against `fp32` on `model_00` (`81.03%` vs. `80.92%` on ResNet-18 `BN-Reset`; `40.67%` vs. `39.64%` on ViT-Small). All three backbones (`200M`, `1B`, `3B`) run in `bf16` for `encode`/`decode`, while all interpolation math, Activation Matching, `BN-Reset`, and CIFAR-10 evaluations run strictly in `fp32`.
2. **Exact `NormalGaussianSampler.fc_std` Parameterization:** Empirically proved $\sigma(h) = \text{softplus}(\text{fc\_std}(h))$ across all three backbones (`results/step1a_calibration.json`): passive KL dimensions saturate at $\max \text{fc\_std}(h) = 0.54296875 = \text{bf16}(\ln(e-1)) = \text{softplus}^{-1}(1.0)$, the Law of Total Variance holds on `theta-3B` ($\mathbb{E}[\mu^2] + \mathbb{E}[\text{softplus}(s)^2] = 0.9965$ vs. $> 1.34$ under exponential parameterizations), and `softplus` preserves the highest accuracy under reparameterization noise injection (`79.32%` vs. `78.57%` / `75.44%`).
3. **Step 1A Regime II Escape-LR Sweep & Pre-LN ViT Attention-Collapse Cliff (`results/step1a_calibration.json`):**
   * **ResNet-18 (`epoch_050` ancestor, SGD + cosine re-warm):** At `lr_peak = 0.55` (`5` epochs, `hold_frac = 0.12`), branches re-converge to `86.87%` with a `9.55%` `BN-Reset` `W-LERP(0.5)` drop; at **`lr_peak = 0.72`** (`5` epochs, `hold_frac = 0.12`), branches re-converge to `84.56%` (`84.98%` mean across all $N=10$ pairs) with a **`24.07%` `BN-Reset` `W-LERP(0.5)` drop** (`19.17%` mean across $N=10$ pairs)—cleanly inside the pre-registered `15–40%` moderate-barrier target band.
   * **Pre-LN ViT-Small (`epoch_100` ancestor, AdamW + cosine re-warm):** Sweeping `lr_peak` across `{2.0e-3, 3.2e-3, 4.5e-3, 5.6e-3, 7.5e-3, 1.1e-2}` revealed a sharp **attention-collapse cliff** rather than an intermediate barrier plateau:
     * `lr_peak = 2.0e-3` (5 ep): endpoints `84.51%`, `W-LERP(0.5)` `85.72%` (`drop = -1.21%`).
     * `lr_peak = 3.2e-3` (5 ep): endpoints `83.00%`, `W-LERP(0.5)` `83.44%` (`drop = -0.44%`).
     * **`lr_peak = 4.5e-3` (4 ep, `hold_frac = 0.08`, selected):** endpoints `78.16%` (`78.22%` mean across $N=10$ pairs), `W-LERP(0.5)` `76.36%` (`77.33%` mean across $N=10$ pairs, `drop = +0.90%`–`+1.80%`).
     * `lr_peak = 5.6e-3` (4 ep, `hold_frac = 0.08`): endpoints degrade to `69.01%`, yet `W-LERP(0.5)` remains linearly connected at `67.59%` (`drop = +1.42%`).
     * `lr_peak = 7.5e-3` / `1.1e-2` (3 ep, `hold_frac = 0.18`): self-attention destabilizes abruptly (`26.97%` / `23.45%` endpoint accuracy).
     * **Scientific utility:** Selecting `lr_peak = 4.5e-3` right above the cliff yields non-trivially displaced ViT checkpoints that still reside inside a **single convex linearly connected weight basin** (`DEC-W-LERP(3B)` retention `1.008`, `0.00` loss barrier), providing an even cleaner "smoking-gun" test of whether `theta-3B`'s latent manifold preserves convexity inside an already-flat basin.
4. **Unconstrained BatchNorm `running_var` VAE Guard (`results/resnet18_endpoint_bn_diagnostics.json`):** `theta-3B` decodes small negative `running_var` channels (`min = -0.0156` on Regime I endpoints; `-0.0172` in Step 0), triggering `NaN` in uncalibrated `F.batch_norm` (`30%` endpoint `NaN` rate). `BN-Reset` is primary for all ResNet-18 confirmatory tests; uncalibrated negative channel counts and pre-clamp `NaN` flags are logged alongside a `running_var.clamp_(min=1e-4)` diagnostic.
5. **Tiered Grid Schedule (780 Total Trajectories / 5,608 Evaluations):**
   * **13-pt densified grid** (`{0, 0.125, 0.25, 0.375, 0.4375, 0.46875, 0.5, 0.53125, 0.5625, 0.625, 0.75, 0.875, 1.0}`) across all $N=10$ pairs for weight-space baselines (`W-LERP`, `W-SLERP`, `REBASIN+W-LERP`), `DEC-W-LERP(200M)` & `REBASIN+DEC-W-LERP(200M)`, and `theta-200M` (`THETA-LERP`, `THETA-SLERP`, `REBASIN+THETA-SLERP`), plus the $N=3$ anti-mode-jumping subset (`pairs 0, 3, 6`) on `theta-3B` (`DEC-W-LERP`, `REBASIN+DEC-W-LERP`, `THETA-LERP`, `THETA-SLERP`, `REBASIN+THETA-SLERP`).
   * **5-pt grid** (`{0, 0.25, 0.5, 0.75, 1.0}`, reusing cached endpoints) across all $N=10$ pairs on `theta-1B` and the remaining 7 pairs on `theta-3B` for `DEC-W-LERP`, `REBASIN+DEC-W-LERP`, `THETA-LERP`, `THETA-SLERP`, and `REBASIN+THETA-SLERP` (plus 5-pt `THETA-PREC-SHELL` on `pairs 0, 3, 6` across all 3 scales).
   * **Midpoint (`alpha = 0.50`, with cached `0.0, 1.0` endpoints)** across all $N=10$ pairs across `200M/1B/3B` for `THETA-PREC-SHELL`, `THETA-PREC-EUCLID`, and `REBASIN+THETA-PREC-SHELL`.
