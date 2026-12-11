# Upstream Community Note for `weightspacelabs/theta-3B` (Hugging Face Discussion / GitHub Issue)

**Where to post:** `https://huggingface.co/weightspacelabs/theta-3B/discussions` (click **New discussion**)

**Suggested Title:**  
`Empirical Study on Held-Out Zoos: Negative BatchNorm running_var -> NaN Fix, Hidden softplus fc_std Precision Head, & Latent Mode Connectivity Scaling (200M -> 3B)`

---

### Copy-Paste Body

Congrats on releasing **Theta** (`200M`, `1B`, `3B`)! Seeing zero-shot unseen 21.3M-parameter `ViT-Small` reconstruction jump **+41.1 percentage points** (`34.30%` → `65.16%` → **`75.37%`** vs. `85.36%` oracle) across strictly held-out `eval-zoo-vit-cifar10` checkpoints is genuinely impressive.

We just ran a pre-registered benchmark (**780 trajectories / 5,608 full CIFAR-10 evaluations**, N = 10 pairs/cell, Holm–Bonferroni controlled) studying linear vs. latent mode connectivity across `theta-200M`, `theta-1B`, and `theta-3B` on `eval-zoo-resnet18-cifar10` and `eval-zoo-vit-cifar10`. Sharing three practical findings from auditing `wsl-theta==1.0.2` that may be useful upstream:

#### 1. Unconstrained BatchNorm `running_var` Decoding Can Emit `NaN` on ConvNets (`theta-3B`)
Because `ThetaTokenizer` packs floating-point BatchNorm `running_mean` and `running_var` buffers alongside learnable weights and reconstructs them via an unconstrained linear projection, `theta-3B` occasionally decodes slightly negative `running_var` entries on `eval-zoo-resnet18-cifar10` (e.g., `min = -0.0172 < -1e-5` on `model_00`, and `30%` of the 10 held-out seeds). In `eval()` mode, `F.batch_norm` computes `rsqrt(running_var + 1e-5)`, producing **`NaN` logits (`10.0%` test accuracy)** out of the box.
* **Workaround / Upstream Suggestion:** Recomputing cumulative momentum-free `fp32` BatchNorm running statistics over 2,048 calibration images (`BN-Reset`, weights frozen) takes ~0.2s and restores **`87.26%` mean test accuracy** across all 10 held-out seeds (`vs. 92.12%` oracle). Upstream, applying `softplus` / `clamp(min=eps)` to `running_var` buffer slices during `to_state_dict()` (or excluding non-parameter BN running buffers from tokenization when calibration data is available) would prevent silent `NaN` evaluation out of the box.

#### 2. `NormalGaussianSampler.fc_std` Encodes Actionable `softplus` Posterior Precision
While `NormalGaussianSampler.forward()` currently returns `self.fc_mean(x)` deterministically during inference, the trained `fc_std` head in all three checkpoints (`200M`, `1B`, `3B`) holds well-calibrated inverse-softplus posterior scale (`σ(h) = softplus(fc_std(h))`—verified via the exact passive-dimension KL ceiling `max fc_std(h) = 0.54296875 = bf16(ln(e - 1)) = softplus⁻¹(1.0)` and `E[μ²] + E[softplus(s)²] = 0.9965` on `theta-3B`).
* **Utility for Downstream Users:** Exposing optional `posterior_std = F.softplus(sampler.fc_std(h))` in `EncodedModel` enables inverse-variance precision weighting (`τ = σ⁻²`) for off-endpoint latent operations—lifting `theta-3B` midpoint retention **7.5×** on bifurcated ResNet-18 (`0.037` → `0.279` with hyperspherical shell normalization) and significantly improving Pre-LN ViT latent midpoints (`p_Holm = 0.0293`).

#### 3. Inverse Scaling of Global Latent Convexity (`200M` → `3B`)
Comparing latent interpolation against an identical-endpoint **Decoded-Weight LERP** control (`(1 - α)·θ̂_A + α·θ̂_B`) and 12-group `fp32` **Git Re-Basin** neuron alignment (`< 9.6e-6` logit invariance) revealed an interesting scaling trade-off: while pointwise reconstruction improves monotonically from `200M` → `3B`, normalized decoder weight-chord curvature (`κ_chord(0.5)`) roughly doubles and midpoint retention drops (`0.782` at `200M` → `0.199` at `3B` on Re-Basin-aligned ResNet-18; and `1.008` → `0.148` even between two ViT checkpoints inside the *same* linearly connected weight basin). Pointwise reconstruction + Gaussian KL sharpens local nonlinear charts at 3B scale without regularizing chords between charts—suggesting geodesic/functional midpoint regularization or latent flow bridges on frozen Theta latents as a promising next step for latent model merging.

Full reproducible code (`uv`), pre-registered protocol, raw Parquet logs, and figures:
* **GitHub:** https://github.com/Lucabos-ai/theta-mode-connectivity
* **Public W&B Workspace:** https://wandb.ai/holdenzerega-lucabos-ai/theta-latent-mode-connectivity
