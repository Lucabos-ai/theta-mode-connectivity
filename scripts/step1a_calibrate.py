"""Step 1A: Verify theta-200M bf16 parity, empirically identify fc_std parameterization,
and calibrate Regime II 5-epoch cosine high-LR re-warm on model_00."""

from __future__ import annotations

import copy
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from theta import WeightSpacePipeline
from torchvision import transforms

from theta_mode_connectivity import (
    bn_reset_fp32,
    detect_device,
    empty_device_cache,
    evaluate_model_fp32,
    interpolate_weights_fp32,
    load_cifar10_tensors,
    load_zoo_model,
    make_subject_model,
)
from theta_mode_connectivity.data import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    HF_CIFAR10_REPO,
    HF_CIFAR10_REVISION,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


def load_full_train_tensors(data_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    cache_pt = data_dir / "cifar10_full_train_fp32.pt"
    if cache_pt.is_file():
        d = torch.load(cache_pt, map_location="cpu", weights_only=True)
        return d["train_x"], d["train_y"]
    tfm = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)]
    )
    ds = load_dataset(HF_CIFAR10_REPO, revision=HF_CIFAR10_REVISION)["train"]
    train_x = torch.stack([tfm(img) for img in ds["img"]], dim=0).to(torch.float32)
    train_y = torch.tensor(ds["label"], dtype=torch.long)
    torch.save({"train_x": train_x, "train_y": train_y}, cache_pt)
    return train_x, train_y


def gpu_augment_cifar_batch(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Vectorized 4px reflect-pad random 32x32 crop + 50% horizontal flip on CPU/MPS."""
    # Perform index generation with CPU generator for strict cross-device reproducibility
    b = x.shape[0]
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")  # [B, 3, 40, 40]
    top = torch.randint(0, 9, (b,), generator=gen, device="cpu")
    left = torch.randint(0, 9, (b,), generator=gen, device="cpu")
    flip = torch.rand((b,), generator=gen, device="cpu") < 0.5

    # Pure torch.gather 2D crop (100% native MPS kernel, unambiguous [B, 3, 32, 32] layout)
    ar32 = torch.arange(32, device=x.device)
    row_idx = top.to(x.device).unsqueeze(1) + ar32.unsqueeze(0)  # [B, 32]
    col_idx = left.to(x.device).unsqueeze(1) + ar32.unsqueeze(0)  # [B, 32]
    h_cropped = torch.gather(
        padded, dim=2, index=row_idx[:, None, :, None].expand(b, 3, 32, 40)
    )
    crops = torch.gather(
        h_cropped, dim=3, index=col_idx[:, None, None, :].expand(b, 3, 32, 32)
    )

    flip_mask = flip.to(x.device)[:, None, None, None]
    crops = torch.where(flip_mask, crops.flip(-1), crops)
    return crops


def train_rewarm_branch(
    base_sd: dict[str, torch.Tensor],
    arch: str,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    lr_peak: float,
    seed: int,
    epochs: int = 5,
    device: str | None = None,
) -> nn.Module:
    dev = torch.device(detect_device() if device is None else device)
    model = make_subject_model(arch)  # type: ignore[arg-type]
    model.load_state_dict(copy.deepcopy(base_sd), strict=True)
    model = model.to(device=dev, dtype=torch.float32).train()

    gen = torch.Generator(device="cpu").manual_seed(seed)
    n = train_x.shape[0]

    if arch == "resnet18":
        batch_size = 256
        optimizer: torch.optim.Optimizer = torch.optim.SGD(
            model.parameters(), lr=lr_peak, momentum=0.9, weight_decay=5e-4
        )
        label_smoothing = 0.0
        grad_clip = None
    else:
        batch_size = 512
        # Match recipe.json: no weight decay on biases, norms, pos_embed, cls_token
        decay_params = []
        no_decay_params = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or name.endswith(".bias") or "pos_embed" in name or "cls_token" in name:
                no_decay_params.append(p)
            else:
                decay_params.append(p)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": 0.05},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=lr_peak,
        )
        label_smoothing = 0.1
        grad_clip = 1.0

    steps_per_epoch = n // batch_size
    total_steps = epochs * steps_per_epoch
    warmup_steps = steps_per_epoch  # 1 epoch linear warmup, 4 epochs cosine to 0

    step_idx = 0
    for _ep in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for s in range(steps_per_epoch):
            if step_idx < warmup_steps:
                lr = lr_peak * float(step_idx + 1) / float(max(warmup_steps, 1))
            else:
                prog = float(step_idx - warmup_steps) / float(
                    max(total_steps - warmup_steps, 1)
                )
                lr = lr_peak * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            idx = perm[s * batch_size : (s + 1) * batch_size]
            bx_cpu = train_x[idx]
            by = train_y[idx].to(dev)
            bx = gpu_augment_cifar_batch(bx_cpu.to(dev), gen)

            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = F.cross_entropy(logits, by, label_smoothing=label_smoothing)
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            step_idx += 1

    return model.eval().cpu()


def audit_fc_std_and_200m_bf16(
    cifar: Any, rn_a: nn.Module, vit_a: nn.Module, device: str
) -> dict[str, Any]:
    out: dict[str, Any] = {"fc_std_parameterization": {}, "theta_200m_bf16": {}}

    for tag, repo_id in [
        ("theta-200M", "weightspacelabs/theta-200M"),
        ("theta-1B", "weightspacelabs/theta-1B"),
        ("theta-3B", "weightspacelabs/theta-3B"),
    ]:
        print(f"\n--- Inspecting {tag} in bf16 ---")
        pipe = WeightSpacePipeline.from_pretrained(repo_id)
        pipe.model = pipe.model.to(device=device, dtype=torch.bfloat16).eval()

        sampler = pipe.model.autoencoder.sampler
        captured: list[tuple[torch.Tensor, torch.Tensor]] = []

        def pre_hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            h = inputs[0].detach()
            with torch.no_grad():
                mu = sampler.fc_mean(h).float().cpu()
                raw_s = sampler.fc_std(h).float().cpu()
                captured.append((mu, raw_s))

        handle = sampler.register_forward_pre_hook(pre_hook)
        try:
            enc_rn = pipe.encode(rn_a, batch_size=32)
        finally:
            handle.remove()

        # Stack valid tokens only (44,601 tokens for ResNet-18)
        mu_all = torch.cat([m.reshape(-1, m.shape[-1]) for m, _ in captured], dim=0)[:44601]
        s_all = torch.cat([s.reshape(-1, s.shape[-1]) for _, s in captured], dim=0)[:44601]

        # Test Law of Total Variance: E[mu^2] + E[sigma^2] ~ 1.0 under standard N(0, I) VAE prior
        e_mu2 = float(mu_all.pow(2).mean().item())
        var_exp_2s = float(torch.exp(2.0 * s_all).mean().item())       # s = log_std -> sigma = exp(s)
        var_exp_s = float(torch.exp(s_all).mean().item())              # s = log_var -> sigma = exp(0.5*s)
        var_softplus = float(F.softplus(s_all).pow(2).mean().item())   # s -> sigma = softplus(s)

        # Check passive dimensions (lowest 10% Var_t(mu_{t,d}) across tokens)
        dim_mu_var = mu_all.var(dim=0)
        passive_dims = torch.argsort(dim_mu_var)[:13]
        passive_s_median = float(s_all[:, passive_dims].median().item())
        passive_s_max = float(s_all[:, passive_dims].max().item())
        passive_mu_var = float(dim_mu_var[passive_dims].mean().item())

        # Correlation between tokenwise |mu| and s
        corr_mu2_s = float(
            torch.corrcoef(torch.stack([mu_all.pow(2).flatten(), s_all.flatten()]))[0, 1].item()
        )

        entry = {
            "E_mu2": e_mu2,
            "implied_E_sigma2_for_unit_prior": 1.0 - e_mu2,
            "cand_log_std_E_exp2s": var_exp_2s,
            "cand_log_std_total_var": e_mu2 + var_exp_2s,
            "cand_log_var_E_exps": var_exp_s,
            "cand_log_var_total_var": e_mu2 + var_exp_s,
            "cand_softplus_E_sp2": var_softplus,
            "cand_softplus_total_var": e_mu2 + var_softplus,
            "passive_13dims_mu_var": passive_mu_var,
            "passive_13dims_s_median": passive_s_median,
            "passive_13dims_s_max": passive_s_max,
            "corr_mu2_vs_s": corr_mu2_s,
        }
        print(f"  {tag} fc_std diagnostic: {json.dumps(entry, indent=4)}")
        out["fc_std_parameterization"][tag] = entry

        if tag == "theta-200M":
            # 1) Verify theta-200M bf16 reconstruction parity against fp32
            dec_rn = pipe.decode(enc_rn, batch_size=32)
            m_rn = make_subject_model("resnet18")
            m_rn.load_state_dict(copy.deepcopy(dec_rn.state_dict), strict=True)
            bn_reset_fp32(m_rn, cifar.calib_x, device=device)
            ev_rn = evaluate_model_fp32(m_rn, cifar.test_x, cifar.test_y, device=device)

            enc_vit = pipe.encode(vit_a, batch_size=32)
            dec_vit = pipe.decode(enc_vit, batch_size=32)
            m_vit = make_subject_model("vit_small")
            m_vit.load_state_dict(copy.deepcopy(dec_vit.state_dict), strict=True)
            ev_vit = evaluate_model_fp32(m_vit, cifar.test_x, cifar.test_y, device=device)

            out["theta_200m_bf16"] = {
                "resnet18_bn_reset_acc_bf16": ev_rn.acc,
                "resnet18_bn_reset_acc_fp32_step0": 0.8092,
                "resnet18_bn_reset_loss_bf16": ev_rn.loss,
                "vit_small_acc_bf16": ev_vit.acc,
                "vit_small_acc_fp32_step0": 0.3964,
                "vit_small_loss_bf16": ev_vit.loss,
            }
            print(f"  theta-200M bf16 parity: {json.dumps(out['theta_200m_bf16'], indent=4)}")

            # 2) Reparameterization noise injection test on theta-200M ResNet-18: z = mu + eps * sigma
            gen = torch.Generator(device="cpu").manual_seed(42)
            s_windows = []
            # Re-collect per-window s including padding
            captured_win: list[torch.Tensor] = []

            def win_hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                with torch.no_grad():
                    captured_win.append(sampler.fc_std(inputs[0].detach()).float().cpu())

            h2 = sampler.register_forward_pre_hook(win_hook)
            try:
                _ = pipe.encode(rn_a, batch_size=32)
            finally:
                h2.remove()
            s_cat = torch.cat(captured_win, dim=0)  # [22, 2048, 128]
            eps_noise = [torch.randn(z.shape, generator=gen, dtype=torch.float32) for z in enc_rn.latents]

            noise_res = {}
            for cname, fn in [
                ("log_std_exp_s", lambda s: torch.exp(s)),
                ("log_var_exp_0.5s", lambda s: torch.exp(0.5 * s)),
                ("softplus_s", lambda s: F.softplus(s)),
            ]:
                noisy_latents = [
                    (z.float() + 0.5 * e * fn(s_cat[i])).to(z.dtype)
                    for i, (z, e) in enumerate(zip(enc_rn.latents, eps_noise, strict=True))
                ]
                from theta import EncodedModel

                dec_n = pipe.decode(
                    EncodedModel(latents=noisy_latents, state_dict=enc_rn.state_dict),
                    batch_size=32,
                )
                mn = make_subject_model("resnet18")
                mn.load_state_dict(copy.deepcopy(dec_n.state_dict), strict=True)
                bn_reset_fp32(mn, cifar.calib_x, device=device)
                ev_n = evaluate_model_fp32(mn, cifar.test_x, cifar.test_y, device=device)
                noise_res[cname] = {"bn_reset_acc": ev_n.acc, "bn_reset_loss": ev_n.loss}
            out["fc_std_parameterization"]["theta-200M_noise_injection_0.5eps"] = noise_res
            print(f"  Noise injection check: {json.dumps(noise_res, indent=4)}")

        del pipe
        gc.collect()
        empty_device_cache()

    return out


def calibrate_regime2_lr(
    cifar: Any,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    rn_a: nn.Module,
    vit_a: nn.Module,
    device: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {"resnet18": [], "vit_small": []}

    print("\n=== Calibrating Regime II 5-Epoch Re-Warm LR on model_00 ===")
    rn_sd = {k: v.detach().cpu() for k, v in rn_a.state_dict().items()}
    for lr_peak in [0.02, 0.035, 0.05]:
        t0 = time.perf_counter()
        br_a = train_rewarm_branch(rn_sd, "resnet18", train_x, train_y, lr_peak, seed=1001, epochs=5, device=device)
        br_b = train_rewarm_branch(rn_sd, "resnet18", train_x, train_y, lr_peak, seed=2001, epochs=5, device=device)
        bn_reset_fp32(br_a, cifar.calib_x, device=device)
        bn_reset_fp32(br_b, cifar.calib_x, device=device)
        ev_a = evaluate_model_fp32(br_a, cifar.test_x, cifar.test_y, device=device)
        ev_b = evaluate_model_fp32(br_b, cifar.test_x, cifar.test_y, device=device)

        mid = make_subject_model("resnet18")
        mid.load_state_dict(interpolate_weights_fp32(br_a.cpu().state_dict(), br_b.cpu().state_dict(), 0.5, mode="lerp"))
        ev_mid_raw = evaluate_model_fp32(mid, cifar.test_x, cifar.test_y, device=device)
        bn_reset_fp32(mid, cifar.calib_x, device=device)
        ev_mid_bn = evaluate_model_fp32(mid, cifar.test_x, cifar.test_y, device=device)

        ep_mean = 0.5 * (ev_a.acc + ev_b.acc)
        drop_bn = ep_mean - ev_mid_bn.acc
        drop_raw = ep_mean - ev_mid_raw.acc
        elapsed = time.perf_counter() - t0
        rec = {
            "lr_peak": lr_peak,
            "acc_A": ev_a.acc,
            "acc_B": ev_b.acc,
            "endpoint_mean_acc": ep_mean,
            "w_lerp_05_raw_acc": ev_mid_raw.acc,
            "w_lerp_05_bn_reset_acc": ev_mid_bn.acc,
            "drop_raw": drop_raw,
            "drop_bn_reset": drop_bn,
            "pair_train_sec": elapsed,
        }
        out["resnet18"].append(rec)
        print(
            f"  [ResNet-18 lr={lr_peak}] A={ev_a.acc:.2%}, B={ev_b.acc:.2%}, "
            f"W-LERP(0.5) raw={ev_mid_raw.acc:.2%} (drop={drop_raw:.2%}), "
            f"BN-Reset={ev_mid_bn.acc:.2%} (drop={drop_bn:.2%}) [{elapsed:.1f}s]"
        )

    vit_sd = {k: v.detach().cpu() for k, v in vit_a.state_dict().items()}
    for lr_peak in [4e-4, 7e-4, 1.0e-3]:
        t0 = time.perf_counter()
        br_a = train_rewarm_branch(vit_sd, "vit_small", train_x, train_y, lr_peak, seed=3001, epochs=5, device=device)
        br_b = train_rewarm_branch(vit_sd, "vit_small", train_x, train_y, lr_peak, seed=4001, epochs=5, device=device)
        ev_a = evaluate_model_fp32(br_a, cifar.test_x, cifar.test_y, device=device)
        ev_b = evaluate_model_fp32(br_b, cifar.test_x, cifar.test_y, device=device)

        mid = make_subject_model("vit_small")
        mid.load_state_dict(interpolate_weights_fp32(br_a.cpu().state_dict(), br_b.cpu().state_dict(), 0.5, mode="lerp"))
        ev_mid = evaluate_model_fp32(mid, cifar.test_x, cifar.test_y, device=device)
        ep_mean = 0.5 * (ev_a.acc + ev_b.acc)
        drop = ep_mean - ev_mid.acc
        elapsed = time.perf_counter() - t0
        rec = {
            "lr_peak": lr_peak,
            "acc_A": ev_a.acc,
            "acc_B": ev_b.acc,
            "endpoint_mean_acc": ep_mean,
            "w_lerp_05_acc": ev_mid.acc,
            "drop": drop,
            "pair_train_sec": elapsed,
        }
        out["vit_small"].append(rec)
        print(
            f"  [ViT-Small lr={lr_peak}] A={ev_a.acc:.2%}, B={ev_b.acc:.2%}, "
            f"W-LERP(0.5)={ev_mid.acc:.2%} (drop={drop:.2%}) [{elapsed:.1f}s]"
        )

    return out


def main() -> None:
    device = detect_device()
    cifar = load_cifar10_tensors(DATA_DIR, n_calib=2048, calib_seed=20261210)
    train_x, train_y = load_full_train_tensors(DATA_DIR)
    rn_a = load_zoo_model("resnet18", 0)
    vit_a = load_zoo_model("vit_small", 0)

    audit = audit_fc_std_and_200m_bf16(cifar, rn_a, vit_a, device=device)
    lr_cal = calibrate_regime2_lr(cifar, train_x, train_y, rn_a, vit_a, device=device)

    res = {"audit": audit, "regime2_lr_calibration": lr_cal}
    out_path = RESULTS_DIR / "step1a_calibration.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nSaved Step 1A calibration to {out_path}")


if __name__ == "__main__":
    main()
