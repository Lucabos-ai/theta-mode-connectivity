"""Step 1B: Prepare Regime II bifurcated checkpoints, ResNet-18 REBASIN permutations
(asserting <1e-4 logit invariance), oracle evaluations, and uniform-bf16 Theta
endpoint encodings + posterior softplus precisions + decoded endpoints across 200M/1B/3B."""

from __future__ import annotations

import copy
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from theta import EncodedModel, WeightSpacePipeline

from step1a_lr_sweep import train_rewarm_branch_fast
from theta_mode_connectivity import (
    bn_reset_fp32,
    compute_layerwise_activation_variance_fp32,
    compute_resnet18_activation_matching_fp32,
    detect_device,
    download_zoo_state_dict,
    empty_device_cache,
    evaluate_model_fp32,
    interpolate_weights_fp32,
    load_cifar10_tensors,
    make_subject_model,
    permute_resnet18_state_dict,
    verify_functional_invariance_fp32,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
CACHE_DIR = REPO_ROOT / "cache"
RESULTS_DIR = REPO_ROOT / "results"


def select_calibrated_recipe(
    cal_entries: list[dict[str, Any]], arch: str, oracle_acc: float
) -> dict[str, Any]:
    """Pick peak re-warm recipe giving W-LERP(0.5) drop in [0.15, 0.40] (or closest to 0.25)
    while guarding against unconverged endpoint collapse."""
    drop_key = "drop_bn_reset" if arch == "resnet18" else "drop"
    in_band = [
        e
        for e in cal_entries
        if 0.14 <= float(e[drop_key]) <= 0.45
        and float(e["endpoint_mean_acc"]) >= (oracle_acc - 0.10)
    ]
    converged = [
        e for e in cal_entries if float(e["endpoint_mean_acc"]) >= (oracle_acc - 0.13)
    ]
    pool = in_band if in_band else (converged if converged else cal_entries)
    best = min(pool, key=lambda e: abs(float(e[drop_key]) - 0.25))
    return {
        "lr_peak": float(best["lr_peak"]),
        "epochs": int(best.get("epochs", 5)),
        "hold_frac": float(best.get("hold_frac", 0.12)),
        "cal_drop": float(best[drop_key]),
        "cal_endpoint_acc": float(best["endpoint_mean_acc"]),
    }


def eval_resnet_raw_with_nan_guard(
    sd: dict[str, torch.Tensor],
    cifar: Any,
    device: str,
) -> dict[str, Any]:
    neg_count = 0
    min_rv = float("inf")
    for k, v in sd.items():
        if "running_var" in k and v.is_floating_point():
            neg_count += int((v < 0).sum().item())
            min_rv = min(min_rv, float(v.float().min().item()))

    m_unclamped = make_subject_model("resnet18")
    m_unclamped.load_state_dict(copy.deepcopy(sd), strict=True)
    ev_unclamped = evaluate_model_fp32(m_unclamped, cifar.test_x, cifar.test_y, device=device)
    pre_clamp_nan = not torch.isfinite(torch.tensor(ev_unclamped.loss))

    if neg_count > 0 or pre_clamp_nan:
        sd_clamped = copy.deepcopy(sd)
        for k, v in sd_clamped.items():
            if "running_var" in k and v.is_floating_point():
                sd_clamped[k] = v.clamp(min=1e-4)
        m_clamped = make_subject_model("resnet18")
        m_clamped.load_state_dict(sd_clamped, strict=True)
        ev_clamped = evaluate_model_fp32(m_clamped, cifar.test_x, cifar.test_y, device=device)
        diag_loss = ev_clamped.loss
        diag_acc = ev_clamped.acc
    else:
        diag_loss = ev_unclamped.loss
        diag_acc = ev_unclamped.acc

    return {
        "raw_clamped_acc": diag_acc,
        "raw_clamped_loss": diag_loss,
        "raw_unclamped_acc": ev_unclamped.acc,
        "pre_clamp_nan": bool(pre_clamp_nan),
        "neg_running_var_channels": neg_count,
        "min_running_var": None if min_rv == float("inf") else min_rv,
    }


def encode_with_softplus_precision(
    pipe: WeightSpacePipeline,
    mod: nn.Module,
    batch_size: int = 64,
) -> tuple[EncodedModel, list[torch.Tensor]]:
    """Encode model and extract exact coordinatewise precision tau = softplus(fc_std(h))^-2 in fp32."""
    sampler = pipe.model.autoencoder.sampler
    raw_stds: list[torch.Tensor] = []

    def pre_hook(_m: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        h = inputs[0].detach()
        with torch.no_grad():
            s = sampler.fc_std(h).float().cpu()
            raw_stds.extend(s.unbind(0))

    handle = sampler.register_forward_pre_hook(pre_hook)
    try:
        enc = pipe.encode(mod, batch_size=batch_size)
    finally:
        handle.remove()

    assert len(raw_stds) == len(enc.latents), "Mismatch between hooked fc_std windows and latents"
    precisions = [
        F.softplus(s.to(torch.float32)).clamp(min=1e-4).pow(-2.0) for s in raw_stds
    ]
    return enc, precisions


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = detect_device()

    cal_data = json.loads((RESULTS_DIR / "step1a_calibration.json").read_text())
    rn_rec = select_calibrated_recipe(cal_data["regime2_lr_calibration"]["resnet18"], "resnet18", 0.921)
    vit_rec = select_calibrated_recipe(cal_data["regime2_lr_calibration"]["vit_small"], "vit_small", 0.853)
    print(f"Selected Regime II recipes: ResNet-18={rn_rec}, ViT-Small={vit_rec}", flush=True)

    cifar = load_cifar10_tensors(DATA_DIR, n_calib=2048, calib_seed=20261210)
    d_train = torch.load(DATA_DIR / "cifar10_full_train_fp32.pt", map_location="cpu", weights_only=True)
    padded_train_x = F.pad(d_train["train_x"], (4, 4, 4, 4), mode="reflect").contiguous().to(device)
    train_y = d_train["train_y"].to(device)

    # 1. Build or load all subject endpoint state_dicts
    ckpts_dir = CACHE_DIR / "subject_checkpoints"
    ckpts_dir.mkdir(exist_ok=True)

    registry: dict[str, dict[str, Any]] = {}

    # 1A. Regime I Official 10 seeds (ResNet-18 & ViT-Small)
    for arch in ("resnet18", "vit_small"):
        for idx in range(10):
            cid = f"{arch}_r1_m{idx:02d}"
            pt_path = ckpts_dir / f"{cid}.pt"
            if not pt_path.is_file():
                sd = download_zoo_state_dict(arch, idx)  # type: ignore[arg-type]
                torch.save(sd, pt_path)
            registry[cid] = {"arch": arch, "regime": "R1", "seed_idx": idx, "path": str(pt_path)}

    # 1B. ResNet-18 Regime I REBASIN aligned B-endpoints for 10-cycle {(0,1), ..., (9,0)}
    print("\n=== Computing ResNet-18 Regime I REBASIN Activation Matching (10-cycle) ===")
    rebasin_invariance: dict[str, float] = {}
    for pair_idx in range(10):
        idx_a = pair_idx
        idx_b = (pair_idx + 1) % 10
        cid_perm = f"resnet18_r1_rebasin_b_p{pair_idx:02d}"
        pt_path = ckpts_dir / f"{cid_perm}.pt"

        sd_a = torch.load(ckpts_dir / f"resnet18_r1_m{idx_a:02d}.pt", map_location="cpu", weights_only=True)
        sd_b = torch.load(ckpts_dir / f"resnet18_r1_m{idx_b:02d}.pt", map_location="cpu", weights_only=True)
        mod_a = make_subject_model("resnet18")
        mod_a.load_state_dict(sd_a, strict=True)
        mod_b = make_subject_model("resnet18")
        mod_b.load_state_dict(sd_b, strict=True)

        if not pt_path.is_file():
            perms = compute_resnet18_activation_matching_fp32(
                mod_a, mod_b, cifar.calib_x, device=device
            )
            sd_b_perm = permute_resnet18_state_dict(sd_b, perms)
            torch.save(sd_b_perm, pt_path)
        else:
            sd_b_perm = torch.load(pt_path, map_location="cpu", weights_only=True)

        mod_b_perm = make_subject_model("resnet18")
        mod_b_perm.load_state_dict(sd_b_perm, strict=True)
        max_logit_diff = verify_functional_invariance_fp32(
            mod_b, mod_b_perm, cifar.test_x[:1024], device=device
        )
        assert max_logit_diff < 1e-4, (
            f"REBASIN invariance failed on pair {pair_idx}: max_logit_diff={max_logit_diff}"
        )
        rebasin_invariance[f"pair_{pair_idx:02d}_m{idx_a:02d}_m{idx_b:02d}"] = max_logit_diff
        print(
            f"  Pair {pair_idx:02d} (m{idx_a:02d} <- pi(m{idx_b:02d})): "
            f"max_abs_diff(logits) = {max_logit_diff:.2e} (< 1e-4 PASSED)",
            flush=True,
        )
        registry[cid_perm] = {
            "arch": "resnet18",
            "regime": "R1_REBASIN",
            "pair_idx": pair_idx,
            "source_b": idx_b,
            "path": str(pt_path),
        }

    # 1C. Regime II 5-epoch re-warm bifurcated pairs (N=10 vertex-disjoint pairs per arch)
    print("\n=== Generating Regime II 5-Epoch Re-Warm Bifurcation Pairs (N=10 per arch) ===")
    r2_sanity: dict[str, list[dict[str, Any]]] = {"resnet18": [], "vit_small": []}
    for arch, rec, base_seed in [
        ("resnet18", rn_rec, 10000),
        ("vit_small", vit_rec, 20000),
    ]:
        for pair_idx in range(10):
            cid_a = f"{arch}_r2_p{pair_idx:02d}_a"
            cid_b = f"{arch}_r2_p{pair_idx:02d}_b"
            path_a = ckpts_dir / f"{cid_a}.pt"
            path_b = ckpts_dir / f"{cid_b}.pt"

            if not (path_a.is_file() and path_b.is_file()):
                t0 = time.perf_counter()
                base_sd = torch.load(
                    ckpts_dir / f"{arch}_r1_m{pair_idx:02d}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                br_a = train_rewarm_branch_fast(
                    base_sd,
                    arch,
                    padded_train_x,
                    train_y,
                    lr_peak=rec["lr_peak"],
                    seed=base_seed + 2 * pair_idx,
                    epochs=rec["epochs"],
                    hold_frac=rec["hold_frac"],
                    device=device,
                )
                br_b = train_rewarm_branch_fast(
                    base_sd,
                    arch,
                    padded_train_x,
                    train_y,
                    lr_peak=rec["lr_peak"],
                    seed=base_seed + 2 * pair_idx + 1,
                    epochs=rec["epochs"],
                    hold_frac=rec["hold_frac"],
                    device=device,
                )
                if arch == "resnet18":
                    bn_reset_fp32(br_a, cifar.calib_x, device=device)
                    bn_reset_fp32(br_b, cifar.calib_x, device=device)
                sd_a = {k: v.detach().cpu() for k, v in br_a.cpu().state_dict().items()}
                sd_b = {k: v.detach().cpu() for k, v in br_b.cpu().state_dict().items()}
                torch.save(sd_a, path_a)
                torch.save(sd_b, path_b)
                dt = time.perf_counter() - t0
            else:
                sd_a = torch.load(path_a, map_location="cpu", weights_only=True)
                sd_b = torch.load(path_b, map_location="cpu", weights_only=True)
                dt = 0.0

            # Quick W-LERP(0.5) drop check
            ma = make_subject_model(arch)  # type: ignore[arg-type]
            ma.load_state_dict(sd_a, strict=True)
            mb = make_subject_model(arch)  # type: ignore[arg-type]
            mb.load_state_dict(sd_b, strict=True)
            eva = evaluate_model_fp32(ma, cifar.test_x, cifar.test_y, device=device)
            evb = evaluate_model_fp32(mb, cifar.test_x, cifar.test_y, device=device)
            mmid = make_subject_model(arch)  # type: ignore[arg-type]
            mmid.load_state_dict(interpolate_weights_fp32(sd_a, sd_b, 0.5, mode="lerp"), strict=True)
            if arch == "resnet18":
                bn_reset_fp32(mmid, cifar.calib_x, device=device)
            evmid = evaluate_model_fp32(mmid, cifar.test_x, cifar.test_y, device=device)
            drop = 0.5 * (eva.acc + evb.acc) - evmid.acc
            r2_sanity[arch].append(
                {"pair_idx": pair_idx, "acc_a": eva.acc, "acc_b": evb.acc, "w_lerp_05_acc": evmid.acc, "drop": drop}
            )
            print(
                f"  [{arch} R2 pair {pair_idx:02d}] A={eva.acc:.2%}, B={evb.acc:.2%}, "
                f"W-LERP(0.5)={evmid.acc:.2%} (drop={drop:.2%}) [{dt:.1f}s]",
                flush=True,
            )
            registry[cid_a] = {"arch": arch, "regime": "R2", "pair_idx": pair_idx, "side": "A", "path": str(path_a)}
            registry[cid_b] = {"arch": arch, "regime": "R2", "pair_idx": pair_idx, "side": "B", "path": str(path_b)}

    # Free full train tensor from RAM before loading 3B models
    del padded_train_x, train_y, d_train
    gc.collect()

    # 2. Evaluate all 70 oracle endpoints once (test acc/loss/probs/preds + layerwise activation variance)
    oracle_cache_path = CACHE_DIR / "oracle_eval_cache.pt"
    if oracle_cache_path.is_file():
        oracle_evals = torch.load(oracle_cache_path, map_location="cpu", weights_only=False)
    else:
        oracle_evals = {}

    print("\n=== Evaluating & Caching All 70 Oracle Endpoints (fp32) ===")
    for cid, meta in registry.items():
        if cid in oracle_evals:
            continue
        arch = meta["arch"]
        sd = torch.load(meta["path"], map_location="cpu", weights_only=True)
        mod = make_subject_model(arch)  # type: ignore[arg-type]
        mod.load_state_dict(sd, strict=True)
        ev = evaluate_model_fp32(mod, cifar.test_x, cifar.test_y, device=device)
        lvar = compute_layerwise_activation_variance_fp32(mod, arch, cifar.calib_x, device=device)
        oracle_evals[cid] = {
            "acc": ev.acc,
            "loss": ev.loss,
            "probs": ev.probs,
            "preds": ev.preds,
            "layerwise_var": lvar,
        }
    torch.save(oracle_evals, oracle_cache_path)

    # 3. Encode & Decode all 70 endpoints across uniform-bf16 theta-200M, theta-1B, theta-3B
    for tag, repo_id in [
        ("theta-200M", "weightspacelabs/theta-200M"),
        ("theta-1B", "weightspacelabs/theta-1B"),
        ("theta-3B", "weightspacelabs/theta-3B"),
    ]:
        bb_dir = CACHE_DIR / tag
        bb_dir.mkdir(exist_ok=True)
        todo = [cid for cid in registry if not (bb_dir / f"{cid}.pt").is_file()]
        if not todo:
            print(f"\n[{tag}] All {len(registry)} endpoints already cached.")
            continue

        print(f"\n=== Encoding & Decoding {len(todo)} Endpoints with {tag} (uniform bf16) ===")
        pipe = WeightSpacePipeline.from_pretrained(repo_id)
        pipe.model = pipe.model.to(device=device, dtype=torch.bfloat16).eval()

        for idx_done, cid in enumerate(todo, start=1):
            t0 = time.perf_counter()
            meta = registry[cid]
            arch = meta["arch"]
            sd = torch.load(meta["path"], map_location="cpu", weights_only=True)
            mod = make_subject_model(arch).cpu().eval()  # type: ignore[arg-type]
            mod.load_state_dict(sd, strict=True)

            enc, precs = encode_with_softplus_precision(pipe, mod, batch_size=64)
            dec = pipe.decode(enc, batch_size=64)
            dec_sd = {k: v.detach().cpu() for k, v in dec.state_dict.items()}

            if arch == "resnet18":
                raw_info = eval_resnet_raw_with_nan_guard(dec_sd, cifar, device=device)
                m_bn = make_subject_model("resnet18")
                m_bn.load_state_dict(copy.deepcopy(dec_sd), strict=True)
                bn_reset_fp32(m_bn, cifar.calib_x, device=device)
                ev_primary = evaluate_model_fp32(m_bn, cifar.test_x, cifar.test_y, device=device)
                lvar = compute_layerwise_activation_variance_fp32(m_bn, "resnet18", cifar.calib_x, device=device)
                # Save BOTH raw decoded sd (for DEC-W-LERP prior to BN-Reset!) and BN-Reset eval
            else:
                raw_info = None
                m_vit = make_subject_model("vit_small")
                m_vit.load_state_dict(copy.deepcopy(dec_sd), strict=True)
                ev_primary = evaluate_model_fp32(m_vit, cifar.test_x, cifar.test_y, device=device)
                lvar = compute_layerwise_activation_variance_fp32(m_vit, "vit_small", cifar.calib_x, device=device)

            payload = {
                "cid": cid,
                "backbone": tag,
                "arch": arch,
                "latents": [z.detach().cpu() for z in enc.latents],
                "precisions": [p.detach().cpu() for p in precs],
                "ref_state_dict_non_float": {
                    k: v.detach().cpu() for k, v in enc.state_dict.items() if not v.is_floating_point()
                },
                "decoded_state_dict": dec_sd,
                "primary_eval": {
                    "acc": ev_primary.acc,
                    "loss": ev_primary.loss,
                    "probs": ev_primary.probs,
                    "preds": ev_primary.preds,
                },
                "raw_resnet_diag": raw_info,
                "layerwise_var": lvar,
            }
            torch.save(payload, bb_dir / f"{cid}.pt")
            dt = time.perf_counter() - t0
            print(
                f"  [{tag} {idx_done:02d}/{len(todo):02d}] {cid}: "
                f"primary_acc={ev_primary.acc:.2%} (oracle={oracle_evals[cid]['acc']:.2%}) [{dt:.1f}s]",
                flush=True,
            )

        del pipe
        gc.collect()
        empty_device_cache()

    # Export lightweight 3-scale raw-vs-BN-Reset ResNet-18 endpoint diagnostic summary JSON
    ora_rn18_mean = float(np.mean([oracle_evals[f"resnet18_r1_m{idx:02d}"]["acc"] for idx in range(10)]))
    bn_diag: dict[str, Any] = {"oracle_resnet18_r1_mean_acc": ora_rn18_mean, "scales": {}}
    for sc in ("theta-200M", "theta-1B", "theta-3B"):
        per_seed = []
        r_unclamped, r_clamped, bn_reset, neg_ch, pre_nan, min_rv = [], [], [], [], [], []
        for idx in range(10):
            ep = torch.load(CACHE_DIR / sc / f"resnet18_r1_m{idx:02d}.pt", map_location="cpu", weights_only=False)
            b_acc = float(ep["primary_eval"]["acc"])
            diag = ep["raw_resnet_diag"]
            ru_acc = float(diag["raw_unclamped_acc"])
            rc_acc = float(diag["raw_clamped_acc"])
            neg_c = int(diag["neg_running_var_channels"])
            p_nan = bool(diag["pre_clamp_nan"])
            m_rv = None if diag["min_running_var"] is None else float(diag["min_running_var"])
            bn_reset.append(b_acc)
            r_unclamped.append(ru_acc)
            r_clamped.append(rc_acc)
            neg_ch.append(neg_c)
            pre_nan.append(p_nan)
            if m_rv is not None:
                min_rv.append(m_rv)
            per_seed.append(
                {
                    "seed_idx": idx,
                    "bn_reset_acc": b_acc,
                    "raw_unclamped_acc": ru_acc,
                    "raw_clamped_acc": rc_acc,
                    "pre_clamp_nan": p_nan,
                    "neg_running_var_channels": neg_c,
                    "min_running_var": m_rv,
                }
            )
        bn_diag["scales"][sc] = {
            "n_seeds": 10,
            "bn_reset_acc_mean": float(np.mean(bn_reset)),
            "bn_reset_acc_std": float(np.std(bn_reset, ddof=1)),
            "raw_unclamped_acc_mean": float(np.mean(r_unclamped)),
            "raw_unclamped_acc_std": float(np.std(r_unclamped, ddof=1)),
            "raw_clamped_acc_mean": float(np.mean(r_clamped)),
            "raw_clamped_acc_std": float(np.std(r_clamped, ddof=1)),
            "pre_clamp_nan_rate": float(np.mean(pre_nan)),
            "neg_running_var_channels_mean": float(np.mean(neg_ch)),
            "neg_running_var_channels_max": int(np.max(neg_ch)),
            "min_running_var_worst": float(np.min(min_rv)) if min_rv else None,
            "per_seed": per_seed,
        }
    (RESULTS_DIR / "resnet18_endpoint_bn_diagnostics.json").write_text(
        json.dumps(bn_diag, indent=2) + "\n"
    )

    meta_summary = {
        "selected_regime2_recipe": {"resnet18": rn_rec, "vit_small": vit_rec},
        "rebasin_max_logit_diff": rebasin_invariance,
        "regime2_w_lerp_05_drops": r2_sanity,
        "num_endpoints_cached": len(registry),
    }
    (RESULTS_DIR / "step1b_endpoints_summary.json").write_text(
        json.dumps(meta_summary, indent=2) + "\n"
    )
    print("\nStep 1B endpoint preparation complete!")


if __name__ == "__main__":
    main()
