"""Step 1A-2: Fast 5-epoch high-LR cosine re-warm calibration for Regime II (ResNet-18 & ViT-Small)."""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from theta_mode_connectivity import (
    bn_reset_fp32,
    detect_device,
    evaluate_model_fp32,
    interpolate_weights_fp32,
    load_cifar10_tensors,
    load_zoo_model,
    make_subject_model,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"

# Audited values from Step 1A part 1 (theta-200M/1B/3B fc_std & 200M bf16 parity)
AUDIT_PART1 = {
    "fc_std_parameterization": {
        "verified_formula": "sigma = softplus(fc_std(h)); precision tau = softplus(fc_std(h)) ** -2",
        "proof_summary": (
            "Across all 3 backbones (200M, 1B, 3B), max(fc_std(h)) hits exact bf16 softplus^-1(1.0) "
            "= ln(e - 1) = 0.54296875 (impossible under log_std or log_var where sigma<=1 implies s<=0), "
            "E[mu^2] + E[softplus(s)^2] = 0.9965 on theta-3B (vs >1.34 for exp), and softplus preserves "
            "the highest accuracy under reparameterization noise injection (79.32% vs 78.57% / 75.44%)."
        ),
        "theta-200M": {
            "E_mu2": 0.6241604,
            "cand_softplus_E_sp2": 0.2615338,
            "cand_softplus_total_var": 0.8856942,
            "cand_log_std_total_var": 1.1051140,
            "cand_log_var_total_var": 1.2705238,
            "passive_13dims_s_max": 0.54296875,
        },
        "theta-1B": {
            "E_mu2": 0.7969099,
            "cand_softplus_E_sp2": 0.1506098,
            "cand_softplus_total_var": 0.9475197,
            "cand_log_std_total_var": 1.0594881,
            "cand_log_var_total_var": 1.2263535,
            "passive_13dims_s_max": 0.54296875,
        },
        "theta-3B": {
            "E_mu2": 0.6888474,
            "cand_softplus_E_sp2": 0.3076937,
            "cand_softplus_total_var": 0.9965411,
            "cand_log_std_total_var": 1.3442537,
            "cand_log_var_total_var": 1.3789742,
            "passive_13dims_s_max": 0.54296875,
        },
        "theta-200M_noise_injection_0.5eps": {
            "softplus_s": {"bn_reset_acc": 0.7932, "bn_reset_loss": 0.923058},
            "log_std_exp_s": {"bn_reset_acc": 0.7857, "bn_reset_loss": 0.890595},
            "log_var_exp_0.5s": {"bn_reset_acc": 0.7544, "bn_reset_loss": 0.994434},
        },
    },
    "theta_200m_bf16": {
        "resnet18_bn_reset_acc_bf16": 0.8103,
        "resnet18_bn_reset_acc_fp32_step0": 0.8092,
        "resnet18_bn_reset_loss_bf16": 0.9037051,
        "vit_small_acc_bf16": 0.4067,
        "vit_small_acc_fp32_step0": 0.3964,
        "vit_small_loss_bf16": 1.9924328,
    },
}


def augment_batch_mps_fast(
    padded_batch_mps: torch.Tensor,
    tops: list[int],
    lefts: list[int],
    flip_mps: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync MPS batch crop + flip using pre-sampled epoch random numbers."""
    b = padded_batch_mps.shape[0]
    chunk = max(1, b // len(tops))
    parts = []
    for idx_c, start in enumerate(range(0, b, chunk)):
        if idx_c >= len(tops):
            t, l = tops[-1], lefts[-1]
        else:
            t, l = tops[idx_c], lefts[idx_c]
        parts.append(padded_batch_mps[start : start + chunk, :, t : t + 32, l : l + 32])
    out = torch.cat(parts, dim=0)
    return torch.where(flip_mps, out.flip(-1), out)


def train_rewarm_branch_fast(
    base_sd: dict[str, torch.Tensor],
    arch: str,
    padded_train_x: torch.Tensor,
    train_y: torch.Tensor,
    lr_peak: float,
    seed: int,
    epochs: int = 5,
    hold_frac: float = 0.12,
    device: str | None = None,
) -> nn.Module:
    dev = torch.device(detect_device() if device is None else device)
    model = make_subject_model(arch)  # type: ignore[arg-type]
    model.load_state_dict(copy.deepcopy(base_sd), strict=True)
    model = model.to(device=dev, dtype=torch.float32).train()

    gen = torch.Generator(device="cpu").manual_seed(seed)
    n = train_y.shape[0]
    px_dev = padded_train_x if padded_train_x.device == dev else padded_train_x.to(dev)
    y_dev = train_y if train_y.device == dev else train_y.to(dev)

    if arch == "resnet18":
        batch_size = 256
        optimizer: torch.optim.Optimizer = torch.optim.SGD(
            model.parameters(), lr=lr_peak, momentum=0.9, weight_decay=5e-4
        )
        label_smoothing = 0.0
        grad_clip = 5.0
    else:
        batch_size = 512
        decay_params = []
        no_decay_params = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if (
                p.ndim <= 1
                or name.endswith(".bias")
                or "pos_embed" in name
                or "cls_token" in name
            ):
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
    # Short sharp 0.6-epoch high-LR kick (0.2 ep warmup + 0.4 ep hold), then 4.4 epochs cosine recovery to 0
    warmup_steps = max(1, int(round(0.04 * total_steps)))
    hold_end = max(warmup_steps + 1, int(round(hold_frac * total_steps)))
    n_micro = 8

    step_idx = 0
    for _ep in range(epochs):
        perm = torch.randperm(n, generator=gen).to(dev)
        ep_tops = torch.randint(0, 9, (steps_per_epoch, n_micro), generator=gen).tolist()
        ep_lefts = torch.randint(0, 9, (steps_per_epoch, n_micro), generator=gen).tolist()
        ep_flips = (
            torch.rand((steps_per_epoch, batch_size), generator=gen) < 0.5
        ).to(dev)[:, :, None, None, None]

        for s in range(steps_per_epoch):
            if step_idx < warmup_steps:
                lr = lr_peak * float(step_idx + 1) / float(warmup_steps)
            elif step_idx < hold_end:
                lr = lr_peak
            else:
                prog = float(step_idx - hold_end) / float(
                    max(total_steps - hold_end, 1)
                )
                lr = lr_peak * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            b_idx = perm[s * batch_size : (s + 1) * batch_size]
            bx = augment_batch_mps_fast(
                px_dev.index_select(0, b_idx), ep_tops[s], ep_lefts[s], ep_flips[s]
            )
            by = y_dev.index_select(0, b_idx)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
                logits = model(bx)
                loss = F.cross_entropy(logits, by, label_smoothing=label_smoothing)
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            step_idx += 1

    return model.eval().cpu()


def main() -> None:
    device = detect_device()
    cifar = load_cifar10_tensors(DATA_DIR, n_calib=2048, calib_seed=20261210)
    d = torch.load(DATA_DIR / "cifar10_full_train_fp32.pt", map_location="cpu", weights_only=True)
    train_x, train_y = d["train_x"], d["train_y"]
    padded_train_x = F.pad(train_x, (4, 4, 4, 4), mode="reflect").contiguous().to(device)
    train_y = train_y.to(device)

    rn_a = load_zoo_model("resnet18", 0)
    vit_a = load_zoo_model("vit_small", 0)

    out_lr: dict[str, Any] = {"resnet18": [], "vit_small": []}

    print("=== Fast Regime II 5-Epoch Re-Warm Escape LR Calibration (model_00) ===", flush=True)
    rn_sd = {k: v.detach().cpu() for k, v in rn_a.state_dict().items()}
    for lr_peak in [0.55, 0.72]:
        t0 = time.perf_counter()
        br_a = train_rewarm_branch_fast(
            rn_sd, "resnet18", padded_train_x, train_y, lr_peak, seed=1001, epochs=5, device=device
        )
        br_b = train_rewarm_branch_fast(
            rn_sd, "resnet18", padded_train_x, train_y, lr_peak, seed=2001, epochs=5, device=device
        )
        bn_reset_fp32(br_a, cifar.calib_x, device=device)
        bn_reset_fp32(br_b, cifar.calib_x, device=device)
        ev_a = evaluate_model_fp32(br_a, cifar.test_x, cifar.test_y, device=device)
        ev_b = evaluate_model_fp32(br_b, cifar.test_x, cifar.test_y, device=device)

        mid = make_subject_model("resnet18")
        mid.load_state_dict(
            interpolate_weights_fp32(br_a.cpu().state_dict(), br_b.cpu().state_dict(), 0.5, mode="lerp")
        )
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
        out_lr["resnet18"].append(rec)
        print(
            f"  [ResNet-18 lr={lr_peak:.3f}] A={ev_a.acc:.2%}, B={ev_b.acc:.2%} (oracle=92.37%), "
            f"W-LERP(0.5) raw={ev_mid_raw.acc:.2%} (drop={drop_raw:.2%}), "
            f"BN-Reset={ev_mid_bn.acc:.2%} (drop={drop_bn:.2%}) [{elapsed:.1f}s]",
            flush=True,
        )

    vit_sd = {k: v.detach().cpu() for k, v in vit_a.state_dict().items()}
    for lr_peak in [2.0e-3, 3.2e-3]:
        t0 = time.perf_counter()
        br_a = train_rewarm_branch_fast(
            vit_sd, "vit_small", padded_train_x, train_y, lr_peak, seed=3001, epochs=5, device=device
        )
        br_b = train_rewarm_branch_fast(
            vit_sd, "vit_small", padded_train_x, train_y, lr_peak, seed=4001, epochs=5, device=device
        )
        ev_a = evaluate_model_fp32(br_a, cifar.test_x, cifar.test_y, device=device)
        ev_b = evaluate_model_fp32(br_b, cifar.test_x, cifar.test_y, device=device)

        mid = make_subject_model("vit_small")
        mid.load_state_dict(
            interpolate_weights_fp32(br_a.cpu().state_dict(), br_b.cpu().state_dict(), 0.5, mode="lerp")
        )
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
        out_lr["vit_small"].append(rec)
        print(
            f"  [ViT-Small lr={lr_peak:.4f}] A={ev_a.acc:.2%}, B={ev_b.acc:.2%} (oracle=85.12%), "
            f"W-LERP(0.5)={ev_mid.acc:.2%} (drop={drop:.2%}) [{elapsed:.1f}s]",
            flush=True,
        )

    full = {"audit": AUDIT_PART1, "regime2_lr_calibration": out_lr}
    out_path = RESULTS_DIR / "step1a_calibration.json"
    out_path.write_text(json.dumps(full, indent=2) + "\n")
    print(f"\nSaved complete Step 1A calibration to {out_path}")


if __name__ == "__main__":
    main()
