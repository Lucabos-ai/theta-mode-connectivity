"""Ceiling-proof trajectory metrics, anti-mode-jumping loyalty, and layerwise activation variance."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from theta import EncodedModel

from .data import detect_device


@torch.no_grad()
def compute_layerwise_activation_variance_fp32(
    model: nn.Module,
    arch: str,
    calib_x: torch.Tensor,
    device: torch.device | str | None = None,
    n_samples: int = 1024,
    batch_size: int = 256,
) -> dict[str, float]:
    """Compute per-block post-layer activation variance in fp32 for ResNet-18 or Pre-LN ViT-Small."""
    dev = torch.device(detect_device() if device is None else device)
    mod = model.to(device=dev, dtype=torch.float32).eval()
    x = calib_x[:n_samples]

    taps: list[tuple[str, nn.Module, bool]] = []
    if arch == "resnet18":
        taps = [
            ("stem_bn1", mod.bn1, True),
            ("layer1.0", mod.layer1[0], False),
            ("layer1.1", mod.layer1[1], False),
            ("layer2.0", mod.layer2[0], False),
            ("layer2.1", mod.layer2[1], False),
            ("layer3.0", mod.layer3[0], False),
            ("layer3.1", mod.layer3[1], False),
            ("layer4.0", mod.layer4[0], False),
            ("layer4.1", mod.layer4[1], False),
        ]
    elif arch == "vit_small":
        for idx, blk in enumerate(mod.blocks):
            taps.append((f"blocks.{idx:02d}", blk, False))
        taps.append(("final_norm", mod.norm, False))
    else:
        raise ValueError(f"Unsupported arch for variance audit: {arch!r}")

    sum_x: dict[str, torch.Tensor] = {}
    sum_x2: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {name: 0 for name, _, _ in taps}

    handles = []

    def make_hook(name: str, apply_relu: bool) -> Any:
        def _hook(_m: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            act = torch.relu(out.float()) if apply_relu else out.float()
            if act.ndim == 4:
                # [B, C, H, W] -> [C, B*H*W]
                flat = act.permute(1, 0, 2, 3).reshape(act.shape[1], -1).detach().cpu().to(torch.float64)
            elif act.ndim == 3:
                # [B, T, C] -> [C, B*T]
                flat = act.permute(2, 0, 1).reshape(act.shape[2], -1).detach().cpu().to(torch.float64)
            else:
                flat = act.T.detach().cpu().to(torch.float64)
            if name not in sum_x:
                sum_x[name] = torch.zeros(flat.shape[0], dtype=torch.float64)
                sum_x2[name] = torch.zeros(flat.shape[0], dtype=torch.float64)
            sum_x[name] += flat.sum(dim=1)
            sum_x2[name] += flat.pow(2).sum(dim=1)
            counts[name] += int(flat.shape[1])

        return _hook

    for name, submod, apply_relu in taps:
        handles.append(submod.register_forward_hook(make_hook(name, apply_relu)))

    try:
        for start in range(0, x.shape[0], batch_size):
            bx = x[start : start + batch_size].to(device=dev, dtype=torch.float32)
            _ = mod(bx)
    finally:
        for h in handles:
            h.remove()

    variances: dict[str, float] = {}
    for name, _, _ in taps:
        c = float(max(counts[name], 1))
        mean = sum_x[name] / c
        var_per_channel = (sum_x2[name] / c - mean.pow(2)).clamp(min=0.0)
        variances[name] = float(var_per_channel.mean().item())
    return variances


def compute_vcr_summary(
    var_mid: dict[str, float],
    var_0: dict[str, float],
    var_1: dict[str, float],
) -> dict[str, Any]:
    """Compute layerwise Variance Collapse Ratio VCR_l(0.5) = Var(0.5) / (0.5*(Var(0)+Var(1)))."""
    per_layer: dict[str, float] = {}
    for k in var_mid:
        denom = 0.5 * (var_0[k] + var_1[k])
        per_layer[k] = var_mid[k] / max(denom, 1e-12)
    vals = list(per_layer.values())
    return {
        "per_layer_vcr": per_layer,
        "min_vcr": min(vals),
        "mean_vcr": sum(vals) / len(vals),
        "last_block_vcr": vals[-1],
    }


def compute_ensemble_ceiling(
    probs_0: torch.Tensor,
    probs_1: torch.Tensor,
    targets: torch.Tensor,
) -> dict[str, float]:
    """2-model functional probability ensemble 0.5 * (p_0 + p_1)."""
    p_ens = (0.5 * probs_0.float() + 0.5 * probs_1.float()).clamp(min=1e-12)
    preds = p_ens.argmax(dim=-1)
    acc = float((preds == targets.cpu()).float().mean().item())
    nll = float(F.nll_loss(torch.log(p_ens), targets.cpu(), reduction="mean").item())
    return {"ensemble_acc": acc, "ensemble_loss": nll}


def compute_disagreement_loyalty(
    preds_alpha: torch.Tensor,
    preds_0: torch.Tensor,
    preds_1: torch.Tensor,
) -> dict[str, float]:
    """Fraction of predictions matching endpoint 0 vs endpoint 1 on their disagreement subset."""
    p_a = preds_alpha.cpu()
    p0 = preds_0.cpu()
    p1 = preds_1.cpu()
    dis_mask = p0 != p1
    n_dis = int(dis_mask.sum().item())
    dis_rate = n_dis / float(max(p0.numel(), 1))
    if n_dis == 0:
        return {
            "disagreement_count": 0,
            "disagreement_rate": 0.0,
            "loyalty_a": 0.5,
            "loyalty_b": 0.5,
            "abstain_other": 0.0,
        }
    la = float((p_a[dis_mask] == p0[dis_mask]).float().mean().item())
    lb = float((p_a[dis_mask] == p1[dis_mask]).float().mean().item())
    return {
        "disagreement_count": n_dis,
        "disagreement_rate": dis_rate,
        "loyalty_a": la,
        "loyalty_b": lb,
        "abstain_other": max(0.0, 1.0 - la - lb),
    }


def compute_chord_normalized_deviation(
    sd_alpha: dict[str, torch.Tensor],
    sd_end_0: dict[str, torch.Tensor],
    sd_end_1: dict[str, torch.Tensor],
    alpha: float,
) -> float:
    """||theta(alpha) - ((1-alpha)*theta_0 + alpha*theta_1)||_2 / (0.5 * ||theta_0 - theta_1||_2)."""
    a = float(alpha)
    dev_sq = 0.0
    end_diff_sq = 0.0
    for k, v0 in sd_end_0.items():
        if not v0.is_floating_point() or "running_" in k:
            continue
        t0 = v0.detach().cpu().float()
        t1 = sd_end_1[k].detach().cpu().float()
        ta = sd_alpha[k].detach().cpu().float()
        diff_chord = ta - ((1.0 - a) * t0 + a * t1)
        diff_end = t0 - t1
        dev_sq += float(torch.dot(diff_chord.reshape(-1), diff_chord.reshape(-1)).item())
        end_diff_sq += float(torch.dot(diff_end.reshape(-1), diff_end.reshape(-1)).item())
    half_dist = 0.5 * math.sqrt(max(end_diff_sq, 1e-24))
    return math.sqrt(dev_sq) / half_dist


def compute_tokenwise_norm_ratio(
    enc_alpha: EncodedModel,
    enc_a: EncodedModel,
    enc_b: EncodedModel,
    alpha: float,
    valid_tokens: int,
) -> float:
    """Mean over valid tokens of ||z_t(alpha)||_2 / ((1-a)*||z_{A,t}||_2 + a*||z_{B,t}||_2)."""
    a = float(alpha)
    za = torch.cat([z.detach().cpu().float() for z in enc_a.latents], dim=0)[:valid_tokens]
    zb = torch.cat([z.detach().cpu().float() for z in enc_b.latents], dim=0)[:valid_tokens]
    zt = torch.cat([z.detach().cpu().float() for z in enc_alpha.latents], dim=0)[:valid_tokens]

    na = torch.linalg.vector_norm(za, dim=-1)
    nb = torch.linalg.vector_norm(zb, dim=-1)
    nt = torch.linalg.vector_norm(zt, dim=-1)
    denom = ((1.0 - a) * na + a * nb).clamp(min=1e-8)
    return float((nt / denom).mean().item())


def summarize_trajectory_metrics(
    points: list[dict[str, Any]],
    oracle_acc_a: float,
    oracle_loss_a: float,
    oracle_acc_b: float,
    oracle_loss_b: float,
    chance_acc: float = 0.10,
) -> dict[str, float]:
    """Compute ceiling-proof trajectory summary metrics from sorted alpha evaluation points."""
    by_alpha = {round(float(p["alpha"]), 6): p for p in points}
    p0 = by_alpha[0.0]
    p1 = by_alpha[1.0]
    p05 = by_alpha[0.5]

    acc_0, loss_0 = float(p0["acc"]), float(p0["loss"])
    acc_1, loss_1 = float(p1["acc"]), float(p1["loss"])
    acc_05, loss_05 = float(p05["acc"]), float(p05["loss"])

    end_mean_acc = 0.5 * (acc_0 + acc_1)
    end_mean_loss = 0.5 * (loss_0 + loss_1)
    oracle_mean_acc = 0.5 * (oracle_acc_a + oracle_acc_b)
    oracle_mean_loss = 0.5 * (oracle_loss_a + oracle_loss_b)

    # Chance-Normalized Midpoint Retention R_acc(0.5)
    denom_chance = max(end_mean_acc - chance_acc, 1e-8)
    r_acc_05 = (acc_05 - chance_acc) / denom_chance
    r_acc_oracle_05 = (acc_05 - chance_acc) / max(oracle_mean_acc - chance_acc, 1e-8)

    b_loss = 0.0
    b_acc = 0.0
    b_total_loss = 0.0
    b_total_acc = 0.0
    for p in points:
        a = float(p["alpha"])
        la = float(p["loss"])
        aa = float(p["acc"])
        lin_loss = (1.0 - a) * loss_0 + a * loss_1
        lin_acc = (1.0 - a) * acc_0 + a * acc_1
        ora_loss = (1.0 - a) * oracle_loss_a + a * oracle_loss_b
        ora_acc = (1.0 - a) * oracle_acc_a + a * oracle_acc_b

        b_loss = max(b_loss, la - lin_loss)
        b_acc = max(b_acc, lin_acc - aa)
        b_total_loss = max(b_total_loss, la - ora_loss)
        b_total_acc = max(b_total_acc, ora_acc - aa)

    return {
        "acc_0": acc_0,
        "acc_1": acc_1,
        "acc_05": acc_05,
        "loss_0": loss_0,
        "loss_1": loss_1,
        "loss_05": loss_05,
        "endpoint_mean_acc": end_mean_acc,
        "endpoint_mean_loss": end_mean_loss,
        "oracle_mean_acc": oracle_mean_acc,
        "oracle_mean_loss": oracle_mean_loss,
        "delta_rec_acc": oracle_mean_acc - end_mean_acc,
        "delta_rec_loss": end_mean_loss - oracle_mean_loss,
        "r_acc_05": r_acc_05,
        "r_acc_oracle_05": r_acc_oracle_05,
        "b_loss_intrinsic": b_loss,
        "b_acc_intrinsic": b_acc,
        "b_loss_total_oracle": b_total_loss,
        "b_acc_total_oracle": b_total_acc,
        "b_loss_mid05_intrinsic": loss_05 - end_mean_loss,
        "b_acc_mid05_intrinsic": end_mean_acc - acc_05,
    }
