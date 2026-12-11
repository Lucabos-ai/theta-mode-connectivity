"""Step 0C: Container/symmetry audit, 200M/1B/3B zero-shot reconstruction, and MPS timing."""

from __future__ import annotations

import copy
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from theta import EncodedModel, WeightSpacePipeline

from theta_mode_connectivity import (
    bn_reset_fp32,
    detect_device,
    empty_device_cache,
    evaluate_model_fp32,
    interpolate_encoded_fp32,
    interpolate_weights_fp32,
    load_cifar10_tensors,
    load_zoo_model,
    make_subject_model,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


def mps_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()


def max_state_dict_abs_diff(
    sd1: dict[str, torch.Tensor], sd2: dict[str, torch.Tensor]
) -> tuple[float, str]:
    max_diff = 0.0
    worst_key = ""
    if set(sd1.keys()) != set(sd2.keys()):
        raise ValueError("State dict keys differ!")
    for k in sd1:
        t1 = sd1[k].detach().cpu()
        t2 = sd2[k].detach().cpu()
        if t1.dtype != t2.dtype or t1.shape != t2.shape:
            raise ValueError(f"Mismatch on {k}: {t1.shape}/{t1.dtype} vs {t2.shape}/{t2.dtype}")
        diff = float((t1.to(torch.float64) - t2.to(torch.float64)).abs().max().item())
        if diff > max_diff:
            max_diff = diff
            worst_key = k
    return max_diff, worst_key


def relative_weight_rmse(
    sd_hat: dict[str, torch.Tensor], sd_true: dict[str, torch.Tensor]
) -> float:
    err_sq = 0.0
    true_sq = 0.0
    for k, v in sd_true.items():
        if not v.is_floating_point() or "running_" in k:
            continue
        vh = sd_hat[k].detach().cpu().to(torch.float64)
        vt = v.detach().cpu().to(torch.float64)
        err_sq += float((vh - vt).pow(2).sum().item())
        true_sq += float(vt.pow(2).sum().item())
    return math.sqrt(err_sq / max(true_sq, 1e-12))


def min_bn_running_var(sd: dict[str, torch.Tensor]) -> float | None:
    vals = [
        float(v.float().min().item())
        for k, v in sd.items()
        if "running_var" in k and v.is_floating_point()
    ]
    return min(vals) if vals else None


def inspect_sampler_fc_std(
    pipeline: WeightSpacePipeline, model_in: torch.nn.Module
) -> dict[str, Any]:
    """Check whether NormalGaussianSampler.fc_std holds trained posterior scale parameters."""
    sampler = pipeline.model.autoencoder.sampler
    if sampler is None:
        return {"has_sampler": False}

    captured: dict[str, torch.Tensor] = {}

    def pre_hook(_mod: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        h = inputs[0].detach()
        with torch.no_grad():
            captured["mu"] = sampler.fc_mean(h).float().cpu()
            captured["raw_std_head"] = sampler.fc_std(h).float().cpu()

    handle = sampler.register_forward_pre_hook(pre_hook)
    try:
        _ = pipeline.encode(model_in, batch_size=32)
    finally:
        handle.remove()

    w_mean_norm = float(sampler.fc_mean.weight.float().norm().item())
    b_mean_norm = float(sampler.fc_mean.bias.float().norm().item())
    w_std_norm = float(sampler.fc_std.weight.float().norm().item())
    b_std_norm = float(sampler.fc_std.bias.float().norm().item())

    raw_s = captured["raw_std_head"]
    mu = captured["mu"]
    return {
        "has_sampler": True,
        "fc_mean_weight_l2": w_mean_norm,
        "fc_mean_bias_l2": b_mean_norm,
        "fc_std_weight_l2": w_std_norm,
        "fc_std_bias_l2": b_std_norm,
        "mu_stats": {
            "min": float(mu.min().item()),
            "mean": float(mu.mean().item()),
            "std": float(mu.std().item()),
            "max": float(mu.max().item()),
            "token_l2_mean": float(mu.norm(dim=-1).mean().item()),
        },
        "fc_std_output_stats": {
            "min": float(raw_s.min().item()),
            "p05": float(torch.quantile(raw_s.flatten(), 0.05).item()),
            "median": float(raw_s.median().item()),
            "mean": float(raw_s.mean().item()),
            "p95": float(torch.quantile(raw_s.flatten(), 0.95).item()),
            "max": float(raw_s.max().item()),
            "std": float(raw_s.std().item()),
        },
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = detect_device()
    print(f"Running Step 0 benchmark on device={device!r}")

    print("\n1. Loading CIFAR-10 tensors (fp32)...")
    t0 = time.perf_counter()
    cifar = load_cifar10_tensors(DATA_DIR, n_calib=2048, calib_seed=20261210)
    print(
        f"Loaded CIFAR-10 test={tuple(cifar.test_x.shape)}, calib={tuple(cifar.calib_x.shape)} "
        f"in {time.perf_counter() - t0:.2f}s"
    )

    print("\n2. Evaluating Oracle Endpoints & Raw W-LERP(0.5) Baseline...")
    rn_a = load_zoo_model("resnet18", 0)
    rn_b = load_zoo_model("resnet18", 1)
    vit_a = load_zoo_model("vit_small", 0)
    vit_b = load_zoo_model("vit_small", 1)

    mps_sync()
    t_eval = time.perf_counter()
    rn_a_res = evaluate_model_fp32(rn_a, cifar.test_x, cifar.test_y, device=device)
    mps_sync()
    rn_eval_sec = time.perf_counter() - t_eval
    rn_b_res = evaluate_model_fp32(rn_b, cifar.test_x, cifar.test_y, device=device)

    mps_sync()
    t_eval = time.perf_counter()
    vit_a_res = evaluate_model_fp32(vit_a, cifar.test_x, cifar.test_y, device=device)
    mps_sync()
    vit_eval_sec = time.perf_counter() - t_eval
    vit_a_ls = evaluate_model_fp32(
        vit_a, cifar.test_x, cifar.test_y, device=device, label_smoothing=0.1
    )
    vit_b_res = evaluate_model_fp32(vit_b, cifar.test_x, cifar.test_y, device=device)

    print(
        f"  ResNet-18 model_00: acc={rn_a_res.acc:.4%} (parquet=92.3700%), "
        f"loss={rn_a_res.loss:.6f} (parquet=0.296027) [{rn_eval_sec:.3f}s]"
    )
    print(f"  ResNet-18 model_01: acc={rn_b_res.acc:.4%}, loss={rn_b_res.loss:.6f}")
    print(
        f"  ViT-Small model_00: acc={vit_a_res.acc:.4%} (parquet=85.1100%), "
        f"ce_loss={vit_a_res.loss:.6f}, ls0.1_loss={vit_a_ls.loss:.6f} (parquet=0.605247) [{vit_eval_sec:.3f}s]"
    )
    print(f"  ViT-Small model_01: acc={vit_b_res.acc:.4%}, ce_loss={vit_b_res.loss:.6f}")

    # Quick check of raw W-LERP(0.5) on Pair (0, 1)
    rn_mid = make_subject_model("resnet18")
    rn_mid.load_state_dict(
        interpolate_weights_fp32(rn_a.state_dict(), rn_b.state_dict(), 0.5, mode="lerp")
    )
    rn_mid_raw = evaluate_model_fp32(rn_mid, cifar.test_x, cifar.test_y, device=device)
    bn_reset_fp32(rn_mid, cifar.calib_x, device=device)
    rn_mid_bn = evaluate_model_fp32(rn_mid, cifar.test_x, cifar.test_y, device=device)

    vit_mid = make_subject_model("vit_small")
    vit_mid.load_state_dict(
        interpolate_weights_fp32(vit_a.state_dict(), vit_b.state_dict(), 0.5, mode="lerp")
    )
    vit_mid_raw = evaluate_model_fp32(vit_mid, cifar.test_x, cifar.test_y, device=device)
    print(
        f"  Pair(0,1) W-LERP(0.5): ResNet-18 raw_acc={rn_mid_raw.acc:.4%}, "
        f"bn_reset_acc={rn_mid_bn.acc:.4%} | ViT raw_acc={vit_mid_raw.acc:.4%}"
    )

    # Return subject models to CPU before pipeline calls
    rn_a = rn_a.cpu()
    rn_b = rn_b.cpu()
    vit_a = vit_a.cpu()
    vit_b = vit_b.cpu()

    report: dict[str, Any] = {
        "device": device,
        "torch_version": torch.__version__,
        "eval_timing_sec": {
            "resnet18_cifar10_test_10k": rn_eval_sec,
            "vit_small_cifar10_test_10k": vit_eval_sec,
        },
        "oracle_endpoints": {
            "resnet18_model_00": {"acc": rn_a_res.acc, "loss": rn_a_res.loss},
            "resnet18_model_01": {"acc": rn_b_res.acc, "loss": rn_b_res.loss},
            "vit_small_model_00": {
                "acc": vit_a_res.acc,
                "loss": vit_a_res.loss,
                "loss_ls01": vit_a_ls.loss,
            },
            "vit_small_model_01": {"acc": vit_b_res.acc, "loss": vit_b_res.loss},
            "pair01_w_lerp_05": {
                "resnet18_raw_acc": rn_mid_raw.acc,
                "resnet18_bn_reset_acc": rn_mid_bn.acc,
                "vit_small_raw_acc": vit_mid_raw.acc,
            },
        },
        "backbones": {},
    }

    backbones = [
        ("theta-200M", "weightspacelabs/theta-200M"),
        ("theta-1B", "weightspacelabs/theta-1B"),
        ("theta-3B", "weightspacelabs/theta-3B"),
    ]

    for tag, repo_id in backbones:
        print("\n" + "=" * 80)
        print(f"3. BENCHMARKING BACKBONE: {repo_id}")
        print("=" * 80)
        t_load = time.perf_counter()
        pipe = WeightSpacePipeline.from_pretrained(repo_id)
        default_param_dtype = str(next(pipe.model.parameters()).dtype)
        n_params = sum(p.numel() for p in pipe.model.parameters())
        pipe = pipe.to(device)
        mps_sync()
        load_sec = time.perf_counter() - t_load
        print(
            f"  Loaded {tag} ({n_params/1e6:.1f}M params, default_dtype={default_param_dtype}, "
            f"use_amp={pipe.config['use_amp']}) onto {device} in {load_sec:.2f}s"
        )

        # Audit container & sampler fc_std once (on 200M and 3B)
        sampler_audit = inspect_sampler_fc_std(pipe, rn_a)
        print(
            f"  Sampler audit: fc_mean_w_norm={sampler_audit['fc_mean_weight_l2']:.4f}, "
            f"fc_std_w_norm={sampler_audit['fc_std_weight_l2']:.4f}, "
            f"fc_std_out_mean={sampler_audit['fc_std_output_stats']['mean']:.4f} "
            f"(std={sampler_audit['fc_std_output_stats']['std']:.4f}, "
            f"range=[{sampler_audit['fc_std_output_stats']['min']:.4f}, {sampler_audit['fc_std_output_stats']['max']:.4f}])"
        )

        bb_entry: dict[str, Any] = {
            "repo_id": repo_id,
            "num_parameters": n_params,
            "default_param_dtype": default_param_dtype,
            "load_sec": load_sec,
            "sampler_audit": sampler_audit,
            "architectures": {},
        }

        for arch_name, mod_a, mod_b, oracle_res in [
            ("resnet18", rn_a, rn_b, rn_a_res),
            ("vit_small", vit_a, vit_b, vit_a_res),
        ]:
            print(f"\n  --- Architecture: {arch_name} ---")
            # Warmup + encode A
            _ = pipe.encode(mod_a, batch_size=32)
            mps_sync()
            t_enc = time.perf_counter()
            enc_a = pipe.encode(mod_a, batch_size=32)
            mps_sync()
            enc_sec = time.perf_counter() - t_enc

            enc_b = pipe.encode(mod_b, batch_size=32)
            mps_sync()

            # Inspect windows & padding
            windows_info = pipe.prepare_state(
                {k: v.detach().cpu() for k, v in mod_a.state_dict().items()}
            )
            valid_tokens = sum(int(w.mask.any(dim=-1).sum().item()) for w in windows_info)
            total_window_tokens = sum(int(z.shape[0]) for z in enc_a.latents)
            padded_tokens = total_window_tokens - valid_tokens

            za_stack = torch.stack(enc_a.latents).float()
            zb_stack = torch.stack(enc_b.latents).float()
            cos_ab = float(
                torch.nn.functional.cosine_similarity(za_stack, zb_stack, dim=-1)
                .mean()
                .item()
            )
            print(
                f"    Container: {len(enc_a.latents)} windows x {tuple(enc_a.latents[0].shape)} "
                f"(dtype={enc_a.latents[0].dtype}), valid_tokens={valid_tokens}, "
                f"padded_tokens={padded_tokens}, mean_token_cos(A,B)={cos_ab:.4f}"
            )

            # Decode A (timed after 1 warmup decode on B)
            dec_b = pipe.decode(enc_b, batch_size=32)
            mps_sync()
            t_dec = time.perf_counter()
            dec_a = pipe.decode(enc_a, batch_size=32)
            mps_sync()
            dec_sec = time.perf_counter() - t_dec

            # Symmetry audit (with intentional integer buffer perturbation on ResNet-18!)
            enc_b_stress = EncodedModel(
                latents=[z.clone() for z in enc_b.latents],
                state_dict=copy.deepcopy(enc_b.state_dict),
            )
            for k, v in enc_b_stress.state_dict.items():
                if not v.is_floating_point():
                    enc_b_stress.state_dict[k] = v + 1234
            dec_b_stress = pipe.decode(enc_b_stress, batch_size=32)

            sym_results: dict[str, Any] = {}
            for mode in ("lerp", "token_slerp"):
                interp_0 = interpolate_encoded_fp32(enc_a, enc_b_stress, 0.0, mode=mode)  # type: ignore[arg-type]
                interp_1 = interpolate_encoded_fp32(enc_a, enc_b_stress, 1.0, mode=mode)  # type: ignore[arg-type]
                dec_0 = pipe.decode(interp_0, batch_size=32)
                dec_1 = pipe.decode(interp_1, batch_size=32)
                diff_0, key_0 = max_state_dict_abs_diff(dec_0.state_dict, dec_a.state_dict)
                diff_1, key_1 = max_state_dict_abs_diff(
                    dec_1.state_dict, dec_b_stress.state_dict
                )
                assert diff_0 < 1e-6, f"Symmetry alpha=0 failed ({mode}): {diff_0} on {key_0}"
                assert diff_1 < 1e-6, f"Symmetry alpha=1 failed ({mode}): {diff_1} on {key_1}"
                sym_results[mode] = {
                    "alpha_0_max_abs_diff": diff_0,
                    "alpha_0_worst_key": key_0,
                    "alpha_1_max_abs_diff": diff_1,
                    "alpha_1_worst_key": key_1,
                }
            print(
                f"    Symmetry gate PASSED (<1e-6): "
                f"LERP(a=0:{sym_results['lerp']['alpha_0_max_abs_diff']:.2e}, a=1:{sym_results['lerp']['alpha_1_max_abs_diff']:.2e}), "
                f"Token-SLERP(a=0:{sym_results['token_slerp']['alpha_0_max_abs_diff']:.2e}, a=1:{sym_results['token_slerp']['alpha_1_max_abs_diff']:.2e})"
            )

            # Evaluate reconstructed endpoint A
            rec_mod = make_subject_model(arch_name)  # type: ignore[arg-type]
            min_rv = min_bn_running_var(dec_a.state_dict)
            # Check if any running_var < 0 before clamping vs raw
            sd_to_load = copy.deepcopy(dec_a.state_dict)
            neg_rv_count = 0
            for k, v in sd_to_load.items():
                if "running_var" in k and v.is_floating_point():
                    neg_rv_count += int((v < 0).sum().item())
            rec_mod.load_state_dict(sd_to_load, strict=True)
            raw_rec_eval = evaluate_model_fp32(
                rec_mod, cifar.test_x, cifar.test_y, device=device
            )

            bn_rec_acc = None
            bn_rec_loss = None
            if arch_name == "resnet18":
                rec_mod_bn = make_subject_model("resnet18")
                rec_mod_bn.load_state_dict(copy.deepcopy(dec_a.state_dict), strict=True)
                bn_reset_fp32(rec_mod_bn, cifar.calib_x, device=device)
                bn_eval = evaluate_model_fp32(
                    rec_mod_bn, cifar.test_x, cifar.test_y, device=device
                )
                bn_rec_acc = bn_eval.acc
                bn_rec_loss = bn_eval.loss

            rel_rmse = relative_weight_rmse(dec_a.state_dict, mod_a.state_dict())

            # Quick midpoint sanity check (alpha=0.5 token_slerp)
            enc_mid = interpolate_encoded_fp32(enc_a, enc_b, 0.5, mode="token_slerp")
            dec_mid = pipe.decode(enc_mid, batch_size=32)
            mid_min_rv = min_bn_running_var(dec_mid.state_dict)
            mid_neg_rv = sum(
                int((v < 0).sum().item())
                for k, v in dec_mid.state_dict.items()
                if "running_var" in k and v.is_floating_point()
            )

            print(
                f"    Timing ({device}): encode={enc_sec:.3f}s, decode={dec_sec:.3f}s | "
                f"rel_weight_RMSE={rel_rmse:.4f}"
            )
            if arch_name == "resnet18":
                print(
                    f"    Zero-shot Reconstruction: oracle={oracle_res.acc:.4%} -> "
                    f"raw={raw_rec_eval.acc:.4%} (loss={raw_rec_eval.loss:.4f}, min_rv={min_rv:.5f}, neg_rv={neg_rv_count}), "
                    f"BN-Reset={bn_rec_acc:.4%} (loss={bn_rec_loss:.4f}) | "
                    f"mid(0.5) min_rv={mid_min_rv:.5f} (neg_rv={mid_neg_rv})"
                )
            else:
                print(
                    f"    Zero-shot Reconstruction: oracle={oracle_res.acc:.4%} -> "
                    f"raw={raw_rec_eval.acc:.4%} (loss={raw_rec_eval.loss:.4f})"
                )

            bb_entry["architectures"][arch_name] = {
                "num_windows": len(enc_a.latents),
                "window_shape": list(enc_a.latents[0].shape),
                "latent_dtype": str(enc_a.latents[0].dtype),
                "valid_tokens": valid_tokens,
                "padded_tokens": padded_tokens,
                "mean_token_cosine_ab": cos_ab,
                "encode_sec": enc_sec,
                "decode_sec": dec_sec,
                "symmetry": sym_results,
                "rel_weight_rmse": rel_rmse,
                "oracle_acc": oracle_res.acc,
                "oracle_loss": oracle_res.loss,
                "reconstructed_raw_acc": raw_rec_eval.acc,
                "reconstructed_raw_loss": raw_rec_eval.loss,
                "reconstructed_bn_reset_acc": bn_rec_acc,
                "reconstructed_bn_reset_loss": bn_rec_loss,
                "min_running_var_endpoint": min_rv,
                "neg_running_var_count_endpoint": neg_rv_count,
                "min_running_var_mid05": mid_min_rv,
                "neg_running_var_count_mid05": mid_neg_rv,
            }

        # For theta-3B, if default_param_dtype is float32, also benchmark bfloat16 decode speed & accuracy!
        if tag == "theta-3B" and default_param_dtype == "torch.float32":
            print("\n  --- Benchmarking theta-3B in bfloat16 on MPS (speed vs accuracy check) ---")
            pipe.model = pipe.model.to(dtype=torch.bfloat16)
            mps_sync()
            bf16_stats: dict[str, Any] = {}
            for arch_name, mod_a in [("resnet18", rn_a), ("vit_small", vit_a)]:
                _ = pipe.encode(mod_a, batch_size=32)
                mps_sync()
                t_e = time.perf_counter()
                e_a = pipe.encode(mod_a, batch_size=32)
                mps_sync()
                e_sec = time.perf_counter() - t_e

                _ = pipe.decode(e_a, batch_size=32)
                mps_sync()
                t_d = time.perf_counter()
                d_a = pipe.decode(e_a, batch_size=32)
                mps_sync()
                d_sec = time.perf_counter() - t_d

                m_rec = make_subject_model(arch_name)  # type: ignore[arg-type]
                m_rec.load_state_dict(copy.deepcopy(d_a.state_dict), strict=True)
                ev_raw = evaluate_model_fp32(m_rec, cifar.test_x, cifar.test_y, device=device)
                ev_bn_acc = None
                if arch_name == "resnet18":
                    bn_reset_fp32(m_rec, cifar.calib_x, device=device)
                    ev_bn_acc = evaluate_model_fp32(
                        m_rec, cifar.test_x, cifar.test_y, device=device
                    ).acc
                print(
                    f"    [theta-3B bf16] {arch_name}: encode={e_sec:.3f}s, decode={d_sec:.3f}s, "
                    f"raw_acc={ev_raw.acc:.4%}, bn_reset_acc={ev_bn_acc}"
                )
                bf16_stats[arch_name] = {
                    "encode_sec": e_sec,
                    "decode_sec": d_sec,
                    "reconstructed_raw_acc": ev_raw.acc,
                    "reconstructed_raw_loss": ev_raw.loss,
                    "reconstructed_bn_reset_acc": ev_bn_acc,
                }
            bb_entry["bf16_mps_benchmark"] = bf16_stats

        report["backbones"][tag] = bb_entry
        del pipe
        gc.collect()
        empty_device_cache()

    out_path = RESULTS_DIR / "step0_audit.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved Step 0 audit report to {out_path}")


if __name__ == "__main__":
    main()
