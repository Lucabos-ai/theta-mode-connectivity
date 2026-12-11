"""Exact fp32 Activation Matching & BN-Folded Weight Matching (Git Re-Basin) for CIFAR ResNet-18."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from .data import detect_device


def _solve_lap(sim: torch.Tensor) -> torch.Tensor:
    """Maximize trace(P @ sim^T), returning permutation indices perm such that B_aligned[i] = B[perm[i]]."""
    cost = -sim.detach().cpu().to(torch.float64).numpy()
    row_ind, col_ind = linear_sum_assignment(cost)
    # row_ind is 0..C-1 in sorted order; col_ind[i] is the B-channel matched to A-channel i
    order = np.argsort(row_ind)
    perm = col_ind[order]
    return torch.tensor(perm, dtype=torch.long)


@torch.no_grad()
def compute_resnet18_activation_matching_fp32(
    model_a: nn.Module,
    model_b: nn.Module,
    calib_x: torch.Tensor,
    device: torch.device | str | None = None,
    batch_size: int = 256,
) -> dict[str, torch.Tensor]:
    """Compute exact 12-group permutations aligning model_b's neurons to model_a via fp32 activations.

    Covers all 4 residual stream groups (res1..res4) and all 8 internal BasicBlock groups (b1_0..b4_1).
    Accumulates uncentered and centered (Pearson) cross-correlations in fp64 on CPU across all
    spatial locations of calib_x (e.g. 2048 images -> up to 2.1M spatial samples per channel).
    """
    dev = torch.device(detect_device() if device is None else device)
    ma = model_a.to(device=dev, dtype=torch.float32).eval()
    mb = model_b.to(device=dev, dtype=torch.float32).eval()

    # Map group_name -> list of module hooks whose post-ReLU activations share that channel index
    # Note: In torchvision BasicBlock, self.relu is called twice (after bn1 and after residual add!).
    # So we hook bn1 (applying F.relu to bn1 output) for internal block bottleneck,
    # and we hook the BasicBlock output itself for the residual stream!
    group_dims = {
        "res1": 64,
        "b1_0": 64,
        "b1_1": 64,
        "res2": 128,
        "b2_0": 128,
        "b2_1": 128,
        "res3": 256,
        "b3_0": 256,
        "b3_1": 256,
        "res4": 512,
        "b4_0": 512,
        "b4_1": 512,
    }

    sum_ab: dict[str, torch.Tensor] = {
        g: torch.zeros((d, d), dtype=torch.float64) for g, d in group_dims.items()
    }
    sum_a: dict[str, torch.Tensor] = {
        g: torch.zeros((d,), dtype=torch.float64) for g, d in group_dims.items()
    }
    sum_b: dict[str, torch.Tensor] = {
        g: torch.zeros((d,), dtype=torch.float64) for g, d in group_dims.items()
    }
    sum_a2: dict[str, torch.Tensor] = {
        g: torch.zeros((d,), dtype=torch.float64) for g, d in group_dims.items()
    }
    sum_b2: dict[str, torch.Tensor] = {
        g: torch.zeros((d,), dtype=torch.float64) for g, d in group_dims.items()
    }
    counts: dict[str, int] = {g: 0 for g in group_dims}

    buf_a: dict[str, list[torch.Tensor]] = {g: [] for g in group_dims}
    buf_b: dict[str, list[torch.Tensor]] = {g: [] for g in group_dims}

    def attach_hooks(mod: nn.Module, store: dict[str, list[torch.Tensor]]) -> list[Any]:
        handles = []

        def make_hook(gname: str, apply_relu: bool) -> Any:
            def _hook(_m: nn.Module, _inp: Any, out: torch.Tensor) -> None:
                act = torch.relu(out.float()) if apply_relu else out.float()
                # Flatten [B, C, H, W] -> [C, B*H*W]
                flat = act.permute(1, 0, 2, 3).reshape(act.shape[1], -1).detach().cpu()
                store[gname].append(flat)

            return _hook

        # Stem + Stage 1 residual taps
        handles.append(mod.bn1.register_forward_hook(make_hook("res1", True)))
        handles.append(mod.layer1[0].register_forward_hook(make_hook("res1", False)))
        handles.append(mod.layer1[1].register_forward_hook(make_hook("res1", False)))
        handles.append(mod.layer1[0].bn1.register_forward_hook(make_hook("b1_0", True)))
        handles.append(mod.layer1[1].bn1.register_forward_hook(make_hook("b1_1", True)))

        # Stage 2
        handles.append(mod.layer2[0].register_forward_hook(make_hook("res2", False)))
        handles.append(mod.layer2[1].register_forward_hook(make_hook("res2", False)))
        handles.append(mod.layer2[0].bn1.register_forward_hook(make_hook("b2_0", True)))
        handles.append(mod.layer2[1].bn1.register_forward_hook(make_hook("b2_1", True)))

        # Stage 3
        handles.append(mod.layer3[0].register_forward_hook(make_hook("res3", False)))
        handles.append(mod.layer3[1].register_forward_hook(make_hook("res3", False)))
        handles.append(mod.layer3[0].bn1.register_forward_hook(make_hook("b3_0", True)))
        handles.append(mod.layer3[1].bn1.register_forward_hook(make_hook("b3_1", True)))

        # Stage 4
        handles.append(mod.layer4[0].register_forward_hook(make_hook("res4", False)))
        handles.append(mod.layer4[1].register_forward_hook(make_hook("res4", False)))
        handles.append(mod.layer4[0].bn1.register_forward_hook(make_hook("b4_0", True)))
        handles.append(mod.layer4[1].bn1.register_forward_hook(make_hook("b4_1", True)))

        return handles

    ha = attach_hooks(ma, buf_a)
    hb = attach_hooks(mb, buf_b)
    try:
        n = calib_x.shape[0]
        for start in range(0, n, batch_size):
            for g in group_dims:
                buf_a[g].clear()
                buf_b[g].clear()
            bx = calib_x[start : start + batch_size].to(device=dev, dtype=torch.float32)
            _ = ma(bx)
            _ = mb(bx)
            for g in group_dims:
                for fa, fb in zip(buf_a[g], buf_b[g], strict=True):
                    fa64 = fa.to(torch.float64)
                    fb64 = fb.to(torch.float64)
                    sum_ab[g] += fa64 @ fb64.T
                    sum_a[g] += fa64.sum(dim=1)
                    sum_b[g] += fb64.sum(dim=1)
                    sum_a2[g] += fa64.pow(2).sum(dim=1)
                    sum_b2[g] += fb64.pow(2).sum(dim=1)
                    counts[g] += int(fa64.shape[1])
    finally:
        for h in ha + hb:
            h.remove()

    perms: dict[str, torch.Tensor] = {}
    for g in group_dims:
        cnt = float(max(counts[g], 1))
        mean_a = sum_a[g] / cnt
        mean_b = sum_b[g] / cnt
        cov = (sum_ab[g] / cnt) - torch.outer(mean_a, mean_b)
        std_a = torch.sqrt((sum_a2[g] / cnt - mean_a.pow(2)).clamp(min=1e-12))
        std_b = torch.sqrt((sum_b2[g] / cnt - mean_b.pow(2)).clamp(min=1e-12))
        corr = cov / torch.outer(std_a, std_b)
        perms[g] = _solve_lap(corr)

    return perms


def permute_resnet18_state_dict(
    sd: dict[str, torch.Tensor], perms: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Apply exact algebraic channel permutations pi(theta_B) to a CIFAR ResNet-18 state dict."""
    out = {k: v.detach().cpu().clone() for k, v in sd.items()}

    def perm_bn(prefix: str, p: torch.Tensor) -> None:
        for suffix in ("weight", "bias", "running_mean", "running_var"):
            key = f"{prefix}.{suffix}"
            if key in out:
                out[key] = out[key].index_select(0, p)

    def perm_conv(
        key: str, p_out: torch.Tensor | None, p_in: torch.Tensor | None
    ) -> None:
        w = out[key]
        if p_out is not None:
            w = w.index_select(0, p_out)
        if p_in is not None:
            w = w.index_select(1, p_in)
        out[key] = w

    # Stem -> res1 (RGB inputs = None)
    perm_conv("conv1.weight", perms["res1"], None)
    perm_bn("bn1", perms["res1"])

    stages = [
        (1, "res1", "res1", "b1_0", "b1_1", False),
        (2, "res1", "res2", "b2_0", "b2_1", True),
        (3, "res2", "res3", "b3_0", "b3_1", True),
        (4, "res3", "res4", "b4_0", "b4_1", True),
    ]

    for stage_idx, p_in_stage, p_res_stage, p_b0, p_b1, has_down in stages:
        # Block 0
        perm_conv(f"layer{stage_idx}.0.conv1.weight", perms[p_b0], perms[p_in_stage])
        perm_bn(f"layer{stage_idx}.0.bn1", perms[p_b0])
        perm_conv(f"layer{stage_idx}.0.conv2.weight", perms[p_res_stage], perms[p_b0])
        perm_bn(f"layer{stage_idx}.0.bn2", perms[p_res_stage])
        if has_down:
            perm_conv(
                f"layer{stage_idx}.0.downsample.0.weight",
                perms[p_res_stage],
                perms[p_in_stage],
            )
            perm_bn(f"layer{stage_idx}.0.downsample.1", perms[p_res_stage])

        # Block 1
        perm_conv(f"layer{stage_idx}.1.conv1.weight", perms[p_b1], perms[p_res_stage])
        perm_bn(f"layer{stage_idx}.1.bn1", perms[p_b1])
        perm_conv(f"layer{stage_idx}.1.conv2.weight", perms[p_res_stage], perms[p_b1])
        perm_bn(f"layer{stage_idx}.1.bn2", perms[p_res_stage])

    # Classifier head: output classes (dim 0) fixed, input features (dim 1) permuted by res4
    out["fc.weight"] = out["fc.weight"].index_select(1, perms["res4"])
    # fc.bias unchanged (indexed by output classes 0..9)
    return out


@torch.no_grad()
def verify_functional_invariance_fp32(
    model_orig: nn.Module,
    model_perm: nn.Module,
    x_check: torch.Tensor,
    device: torch.device | str | None = None,
) -> float:
    """Return max_abs_diff(logits(orig), logits(perm)) in fp32."""
    dev = torch.device(detect_device() if device is None else device)
    m1 = model_orig.to(device=dev, dtype=torch.float32).eval()
    m2 = model_perm.to(device=dev, dtype=torch.float32).eval()
    bx = x_check.to(device=dev, dtype=torch.float32)
    l1 = m1(bx).float().cpu()
    l2 = m2(bx).float().cpu()
    return float((l1 - l2).abs().max().item())
