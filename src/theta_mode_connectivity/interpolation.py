"""fp32 weight-space and Theta latent-space interpolation operators."""

from __future__ import annotations

from typing import Literal

import torch
from theta import EncodedModel

LatentInterpMode = Literal["lerp", "token_slerp", "prec_shell", "prec_euclid"]


def rowwise_slerp_fp32(
    u: torch.Tensor,
    v: torch.Tensor,
    alpha: float,
    dot_threshold: float = 0.9995,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Row-wise SLERP using float64 spherical trig and returning float32/orig_dtype.

    Using float64 for unit-normalization and trig eliminates 1-ULP endpoint drift
    at alpha in {0.0, 1.0} without requiring an endpoint short-circuit hack.
    """
    orig_device = u.device
    orig_dtype = u.dtype
    target_dtype = (
        torch.float32
        if orig_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        else orig_dtype
    )
    u64 = u.detach().cpu().to(torch.float64)
    v64 = v.detach().cpu().to(torch.float64)
    a = float(alpha)

    lerp_out = (1.0 - a) * u64 + a * v64

    norm_u = torch.linalg.vector_norm(u64, dim=-1, keepdim=True)
    norm_v = torch.linalg.vector_norm(v64, dim=-1, keepdim=True)
    valid_norm = (norm_u > eps) & (norm_v > eps)

    u_hat = u64 / torch.clamp(norm_u, min=eps)
    v_hat = v64 / torch.clamp(norm_v, min=eps)

    dot = (u_hat * v_hat).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    use_slerp = valid_norm & (dot.abs() < dot_threshold)

    omega = torch.acos(dot.clamp(-0.999999999999, 0.999999999999))
    sin_omega = torch.sin(omega).clamp(min=1e-15)

    coeff_u = torch.sin((1.0 - a) * omega) / sin_omega
    coeff_v = torch.sin(a * omega) / sin_omega
    dir_interp = coeff_u * u_hat + coeff_v * v_hat
    target_norm = (1.0 - a) * norm_u + a * norm_v
    slerp_out = dir_interp * target_norm

    out = torch.where(use_slerp, slerp_out, lerp_out)
    res = out.to(torch.float32)
    if target_dtype != torch.float64:
        res = res.to(target_dtype)
    return res.to(orig_device)


def interpolate_state_dict_metadata_fp32(
    sd_a: dict[str, torch.Tensor],
    sd_b: dict[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    """Symmetrically interpolate reference state_dict fields (floats and integer buffers)."""
    if list(sd_a.keys()) != list(sd_b.keys()):
        raise ValueError("State dict key ordering mismatch between endpoint A and B")

    a = float(alpha)
    out: dict[str, torch.Tensor] = {}
    for key in sd_a:
        ta = sd_a[key].detach().cpu()
        tb = sd_b[key].detach().cpu()
        if ta.shape != tb.shape or ta.dtype != tb.dtype:
            raise ValueError(
                f"Shape/dtype mismatch for {key}: {ta.shape}/{ta.dtype} vs {tb.shape}/{tb.dtype}"
            )
        if ta.is_floating_point():
            val = (1.0 - a) * ta.to(torch.float32) + a * tb.to(torch.float32)
            out[key] = val.to(dtype=ta.dtype)
        elif ta.dtype == torch.bool:
            out[key] = tb.clone() if a >= 0.5 else ta.clone()
        else:
            # Integer scalar/buffer (e.g., BatchNorm num_batches_tracked)
            val = torch.round(
                (1.0 - a) * ta.to(torch.float64) + a * tb.to(torch.float64)
            )
            out[key] = val.to(dtype=ta.dtype)
    return out


def interpolate_encoded_fp32(
    enc_a: EncodedModel,
    enc_b: EncodedModel,
    alpha: float,
    mode: LatentInterpMode = "lerp",
    prec_a: list[torch.Tensor] | None = None,
    prec_b: list[torch.Tensor] | None = None,
) -> EncodedModel:
    """Interpolate two Theta EncodedModel containers symmetrically in fp32."""
    if len(enc_a.latents) != len(enc_b.latents):
        raise ValueError(
            f"Window count mismatch: {len(enc_a.latents)} vs {len(enc_b.latents)}"
        )

    a = float(alpha)
    new_latents: list[torch.Tensor] = []

    for idx, (za, zb) in enumerate(zip(enc_a.latents, enc_b.latents, strict=True)):
        orig_dtype = za.dtype
        za32 = za.to(torch.float32)
        zb32 = zb.to(torch.float32)

        if mode == "lerp":
            z_interp = (1.0 - a) * za32 + a * zb32
        elif mode == "token_slerp":
            z_interp = rowwise_slerp_fp32(za32, zb32, alpha=a)
        elif mode in ("prec_shell", "prec_euclid"):
            if prec_a is None or prec_b is None:
                raise ValueError(f"prec_a and prec_b are required for {mode!r} mode")
            za64 = za.detach().cpu().to(torch.float64)
            zb64 = zb.detach().cpu().to(torch.float64)
            pa64 = prec_a[idx].detach().cpu().to(torch.float64).clamp(min=1e-12)
            pb64 = prec_b[idx].detach().cpu().to(torch.float64).clamp(min=1e-12)
            denom = ((1.0 - a) * pa64 + a * pb64).clamp(min=1e-15)
            z_euclid = ((1.0 - a) * pa64 * za64 + a * pb64 * zb64) / denom
            if mode == "prec_shell":
                norm_a = torch.linalg.vector_norm(za64, dim=-1, keepdim=True)
                norm_b = torch.linalg.vector_norm(zb64, dim=-1, keepdim=True)
                target_r = (1.0 - a) * norm_a + a * norm_b
                norm_e = torch.linalg.vector_norm(z_euclid, dim=-1, keepdim=True)
                z64 = torch.where(
                    norm_e > 1e-12,
                    z_euclid * (target_r / norm_e.clamp(min=1e-15)),
                    z_euclid,
                )
            else:
                z64 = z_euclid
            z_interp = z64.to(torch.float32)
        else:
            raise ValueError(f"Unknown latent interpolation mode: {mode!r}")

        new_latents.append(z_interp.to(orig_dtype))

    ref_sd = interpolate_state_dict_metadata_fp32(
        enc_a.state_dict, enc_b.state_dict, alpha=a
    )
    return EncodedModel(latents=new_latents, state_dict=ref_sd)


def interpolate_weights_fp32(
    sd_a: dict[str, torch.Tensor],
    sd_b: dict[str, torch.Tensor],
    alpha: float,
    mode: Literal["lerp", "neuron_slerp"] = "lerp",
) -> dict[str, torch.Tensor]:
    """Weight-space LERP or structured per-neuron/per-filter SLERP in fp32."""
    a = float(alpha)
    out = interpolate_state_dict_metadata_fp32(sd_a, sd_b, alpha=a)
    if mode == "lerp":
        return out
    if mode != "neuron_slerp":
        raise ValueError(f"Unknown weight interpolation mode: {mode!r}")

    for key, ta in sd_a.items():
        if not ta.is_floating_point() or "running_" in key or ta.ndim < 2:
            # 1D biases, LayerNorm/BatchNorm scales/shifts, and running stats stay linear
            continue
        tb = sd_b[key]
        out_channels = ta.shape[0]
        ua = ta.to(torch.float32).reshape(out_channels, -1)
        ub = tb.to(torch.float32).reshape(out_channels, -1)
        merged = rowwise_slerp_fp32(ua, ub, alpha=a).reshape(ta.shape).to(ta.dtype)
        out[key] = merged
    return out
