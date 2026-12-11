"""Step 2: Execute the approved tiered mode-connectivity grid across
weight-space baselines, DEC-W-LERP controls, REBASIN aligned arms, and uniform-bf16
Theta (200M, 1B, 3B) latent arms, logging incrementally to disk and Weights & Biases."""

from __future__ import annotations

import copy
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import wandb
from theta import EncodedModel, WeightSpacePipeline
from theta.windowing import Window, to_state_dict

from step1b_prepare_endpoints import eval_resnet_raw_with_nan_guard
from theta_mode_connectivity import (
    bn_reset_fp32,
    compute_chord_normalized_deviation,
    compute_disagreement_loyalty,
    compute_ensemble_ceiling,
    compute_layerwise_activation_variance_fp32,
    compute_tokenwise_norm_ratio,
    compute_vcr_summary,
    detect_device,
    empty_device_cache,
    evaluate_model_fp32,
    interpolate_encoded_fp32,
    interpolate_weights_fp32,
    load_cifar10_tensors,
    make_subject_model,
    summarize_trajectory_metrics,
)
from theta_mode_connectivity.interpolation import interpolate_state_dict_metadata_fp32

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
CACHE_DIR = REPO_ROOT / "cache"
RESULTS_DIR = REPO_ROOT / "results"
WANDB_PROJECT = "theta-latent-mode-connectivity"

ALPHA_13 = [
    0.0,
    0.125,
    0.25,
    0.375,
    0.4375,
    0.46875,
    0.5,
    0.53125,
    0.5625,
    0.625,
    0.75,
    0.875,
    1.0,
]
ALPHA_5 = [0.0, 0.25, 0.5, 0.75, 1.0]
ALPHA_MID_ONLY = [0.0, 0.5, 1.0]
SUBSET_3_PAIRS = {0, 3, 6}

VALID_TOKENS = {"resnet18": 44601, "vit_small": 102163}


class FastArchDecoder:
    """Precomputes static window positions/masks/LAPE signals once per architecture,
    verified bit-identical (0.0 diff) to WeightSpacePipeline.decode()."""

    def __init__(
        self,
        pipe: WeightSpacePipeline,
        template_sd: dict[str, torch.Tensor],
        batch_size: int = 64,
    ) -> None:
        self.pipe = pipe
        self.batch_size = batch_size
        clean_sd = {k: v.detach().cpu() for k, v in template_sd.items()}
        self.windows = pipe.prepare_state(clean_sd)
        self.stacked_pos = torch.stack([w.pos for w in self.windows])
        self.stacked_signals = {
            name: torch.stack([w.signals[name] for w in self.windows])
            for name in self.windows[0].signals
        }

    @torch.inference_mode()
    def decode(
        self,
        latents: list[torch.Tensor],
        ref_sd: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        decoded = self.pipe.model.decode(
            torch.stack(latents),
            self.stacked_pos,
            signals=self.stacked_signals,
            batch_size=self.batch_size,
        )
        return to_state_dict(
            [
                Window(tokens=val, mask=w.mask, pos=w.pos)
                for val, w in zip(decoded, self.windows, strict=True)
            ],
            ref_sd,
            self.pipe.tokenizer,
        )


def build_template_sd(
    decoded_sd: dict[str, torch.Tensor], non_float: dict[str, torch.Tensor], orig_keys: list[str]
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k in orig_keys:
        if k in non_float:
            out[k] = non_float[k]
        else:
            out[k] = decoded_sd[k]
    return out


def evaluate_interpolated_state_dict(
    sd: dict[str, torch.Tensor],
    arch: str,
    alpha: float,
    end0_sd: dict[str, torch.Tensor],
    end1_sd: dict[str, torch.Tensor],
    end0_eval: dict[str, Any],
    end1_eval: dict[str, Any],
    end0_lvar: dict[str, float],
    end1_lvar: dict[str, float],
    cifar: Any,
    device: str,
    token_norm_ratio: float | None = None,
) -> dict[str, Any]:
    """Evaluate a single alpha point in fp32 (including BN-Reset, raw NaN guard, loyalty, chord dev, and midpoint VCR)."""
    a_round = round(float(alpha), 6)
    if a_round == 0.0:
        loyalty = compute_disagreement_loyalty(
            end0_eval["preds"], end0_eval["preds"], end1_eval["preds"]
        )
        raw_diag = end0_eval.get("raw_resnet_diag")
        return {
            "alpha": 0.0,
            "acc": float(end0_eval["acc"]),
            "loss": float(end0_eval["loss"]),
            "raw_clamped_acc": None if raw_diag is None else raw_diag["raw_clamped_acc"],
            "raw_clamped_loss": None if raw_diag is None else raw_diag["raw_clamped_loss"],
            "pre_clamp_nan": False if raw_diag is None else raw_diag["pre_clamp_nan"],
            "neg_running_var_channels": 0 if raw_diag is None else raw_diag["neg_running_var_channels"],
            "chord_norm_dev": 0.0,
            "token_norm_ratio": 1.0 if token_norm_ratio is not None else None,
            "vcr_min": 1.0,
            "vcr_mean": 1.0,
            "vcr_last": 1.0,
            **loyalty,
        }
    if a_round == 1.0:
        loyalty = compute_disagreement_loyalty(
            end1_eval["preds"], end0_eval["preds"], end1_eval["preds"]
        )
        raw_diag = end1_eval.get("raw_resnet_diag")
        return {
            "alpha": 1.0,
            "acc": float(end1_eval["acc"]),
            "loss": float(end1_eval["loss"]),
            "raw_clamped_acc": None if raw_diag is None else raw_diag["raw_clamped_acc"],
            "raw_clamped_loss": None if raw_diag is None else raw_diag["raw_clamped_loss"],
            "pre_clamp_nan": False if raw_diag is None else raw_diag["pre_clamp_nan"],
            "neg_running_var_channels": 0 if raw_diag is None else raw_diag["neg_running_var_channels"],
            "chord_norm_dev": 0.0,
            "token_norm_ratio": 1.0 if token_norm_ratio is not None else None,
            "vcr_min": 1.0,
            "vcr_mean": 1.0,
            "vcr_last": 1.0,
            **loyalty,
        }

    if arch == "resnet18":
        if a_round == 0.5:
            raw_diag = eval_resnet_raw_with_nan_guard(sd, cifar, device=device)
        else:
            neg_c = sum(
                int((v < 0).sum().item())
                for k, v in sd.items()
                if "running_var" in k and v.is_floating_point()
            )
            raw_diag = {
                "raw_clamped_acc": None,
                "raw_clamped_loss": None,
                "pre_clamp_nan": bool(neg_c > 0),
                "neg_running_var_channels": neg_c,
            }
        mod = make_subject_model("resnet18")
        mod.load_state_dict(copy.deepcopy(sd), strict=True)
        bn_reset_fp32(mod, cifar.calib_x, device=device)
        ev = evaluate_model_fp32(mod, cifar.test_x, cifar.test_y, device=device)
    else:
        raw_diag = None
        mod = make_subject_model("vit_small")
        mod.load_state_dict(copy.deepcopy(sd), strict=True)
        ev = evaluate_model_fp32(mod, cifar.test_x, cifar.test_y, device=device)

    loyalty = compute_disagreement_loyalty(ev.preds, end0_eval["preds"], end1_eval["preds"])
    chord_dev = compute_chord_normalized_deviation(sd, end0_sd, end1_sd, alpha=alpha)

    vcr_min = None
    vcr_mean = None
    vcr_last = None
    if a_round == 0.5:
        lvar_mid = compute_layerwise_activation_variance_fp32(mod, arch, cifar.calib_x, device=device)
        vcr = compute_vcr_summary(lvar_mid, end0_lvar, end1_lvar)
        vcr_min = vcr["min_vcr"]
        vcr_mean = vcr["mean_vcr"]
        vcr_last = vcr["last_block_vcr"]

    return {
        "alpha": float(alpha),
        "acc": float(ev.acc),
        "loss": float(ev.loss),
        "raw_clamped_acc": None if raw_diag is None else raw_diag["raw_clamped_acc"],
        "raw_clamped_loss": None if raw_diag is None else raw_diag["raw_clamped_loss"],
        "pre_clamp_nan": False if raw_diag is None else raw_diag["pre_clamp_nan"],
        "neg_running_var_channels": 0 if raw_diag is None else raw_diag["neg_running_var_channels"],
        "chord_norm_dev": chord_dev,
        "token_norm_ratio": token_norm_ratio,
        "vcr_min": vcr_min,
        "vcr_mean": vcr_mean,
        "vcr_last": vcr_last,
        **loyalty,
    }


def pair_endpoint_ids(arch: str, regime: str, pair_idx: int, aligned: bool) -> tuple[str, str]:
    if regime == "R1":
        cid_a = f"{arch}_r1_m{pair_idx:02d}"
        if aligned:
            assert arch == "resnet18"
            cid_b = f"resnet18_r1_rebasin_b_p{pair_idx:02d}"
        else:
            cid_b = f"{arch}_r1_m{(pair_idx + 1) % 10:02d}"
        return cid_a, cid_b
    if regime == "R2":
        assert not aligned
        return f"{arch}_r2_p{pair_idx:02d}_a", f"{arch}_r2_p{pair_idx:02d}_b"
    raise ValueError(f"Unknown regime: {regime!r}")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = detect_device()
    cifar = load_cifar10_tensors(DATA_DIR, n_calib=2048, calib_seed=20261210)
    cifar.test_x = cifar.test_x.to(device=device, dtype=torch.float32)
    cifar.test_y = cifar.test_y.to(device=device)
    cifar.calib_x = cifar.calib_x.to(device=device, dtype=torch.float32)
    ckpts_dir = CACHE_DIR / "subject_checkpoints"
    oracle_evals = torch.load(CACHE_DIR / "oracle_eval_cache.pt", map_location="cpu", weights_only=False)

    # Load & self-heal incremental JSONL progress if resuming after pause/sleep
    points_json_path = RESULTS_DIR / "grid_points_progress.jsonl"
    summaries_json_path = RESULTS_DIR / "trajectory_summaries_progress.jsonl"
    completed_trajs: set[str] = set()
    valid_summaries: dict[str, str] = {}
    if summaries_json_path.is_file():
        for line in summaries_json_path.read_text(errors="ignore").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
                tid = row["traj_id"]
                valid_summaries[tid] = json.dumps(row)
                completed_trajs.add(tid)
            except Exception:
                continue
        tmp_s = summaries_json_path.with_suffix(".jsonl.tmp")
        tmp_s.write_text("\n".join(valid_summaries.values()) + ("\n" if valid_summaries else ""))
        tmp_s.replace(summaries_json_path)

    if points_json_path.is_file():
        kept_pts: list[str] = []
        seen_pt_keys: set[tuple[str, float]] = set()
        for line in points_json_path.read_text(errors="ignore").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
                tid = row["traj_id"]
                key = (tid, round(float(row["alpha"]), 6))
                if tid in completed_trajs and key not in seen_pt_keys:
                    seen_pt_keys.add(key)
                    kept_pts.append(json.dumps(row))
            except Exception:
                continue
        tmp_p = points_json_path.with_suffix(".jsonl.tmp")
        tmp_p.write_text("\n".join(kept_pts) + ("\n" if kept_pts else ""))
        tmp_p.replace(points_json_path)

    print(f"Starting Step 2 grid execution ({len(completed_trajs)} trajectories already cached).", flush=True)

    wb_run = wandb.init(
        project=WANDB_PROJECT,
        name="step2-tiered-grid-offline-resilient",
        group="confirmatory-v2",
        job_type="grid_eval",
        mode=os.environ.get("WANDB_MODE", "offline"),
        dir=str(REPO_ROOT),
        settings=wandb.Settings(
            host=device,
            program="scripts/step2_run_grid.py",
            program_relpath="scripts/step2_run_grid.py",
            program_abspath="scripts/step2_run_grid.py",
            x_executable="python",
            x_disable_meta=True,
            x_disable_machine_info=True,
            x_disable_stats=True,
            disable_code=True,
            ignore_globs=("wandb-metadata.json",),
        ),
        config={
            "device": device,
            "backbone_dtype": "bfloat16",
            "math_eval_dtype": "float32",
            "alpha_13": ALPHA_13,
            "alpha_5": ALPHA_5,
            "subset_3_pairs": sorted(SUBSET_3_PAIRS),
            "n_pairs_per_cell": 10,
            "local_files_only": True,
        },
    )

    def record_trajectory(
        traj_id: str,
        meta: dict[str, Any],
        pts: list[dict[str, Any]],
        ora_a: dict[str, Any],
        ora_b: dict[str, Any],
        ens_oracle: dict[str, float],
        ens_endpoint: dict[str, float],
    ) -> None:
        pts_sorted = sorted(pts, key=lambda x: x["alpha"])
        summ = summarize_trajectory_metrics(
            pts_sorted,
            oracle_acc_a=ora_a["acc"],
            oracle_loss_a=ora_a["loss"],
            oracle_acc_b=ora_b["acc"],
            oracle_loss_b=ora_b["loss"],
        )
        p05 = next(p for p in pts_sorted if round(p["alpha"], 6) == 0.5)
        full_summary = {
            "traj_id": traj_id,
            **meta,
            **summ,
            "oracle_ensemble_acc": ens_oracle["ensemble_acc"],
            "oracle_ensemble_loss": ens_oracle["ensemble_loss"],
            "endpoint_ensemble_acc": ens_endpoint["ensemble_acc"],
            "endpoint_ensemble_loss": ens_endpoint["ensemble_loss"],
            "chord_norm_dev_05": p05["chord_norm_dev"],
            "token_norm_ratio_05": p05["token_norm_ratio"],
            "vcr_min_05": p05["vcr_min"],
            "vcr_mean_05": p05["vcr_mean"],
            "vcr_last_05": p05["vcr_last"],
            "loyalty_a_05": p05["loyalty_a"],
            "loyalty_b_05": p05["loyalty_b"],
            "abstain_other_05": p05["abstain_other"],
            "disagreement_rate": p05["disagreement_rate"],
            "raw_clamped_acc_05": p05["raw_clamped_acc"],
            "pre_clamp_nan_any": any(bool(p["pre_clamp_nan"]) for p in pts_sorted),
            "max_neg_running_var_channels": max(int(p["neg_running_var_channels"]) for p in pts_sorted),
            "num_alpha_points": len(pts_sorted),
        }
        with points_json_path.open("a") as fp:
            for p in pts_sorted:
                fp.write(json.dumps({"traj_id": traj_id, **meta, **p}) + "\n")
        with summaries_json_path.open("a") as fs:
            fs.write(json.dumps(full_summary) + "\n")
        completed_trajs.add(traj_id)

        wb_run.log(
            {
                "traj_completed": len(completed_trajs),
                f"{meta['arch']}_{meta['regime']}/{meta['arm_label']}_acc05": summ["acc_05"],
                f"{meta['arch']}_{meta['regime']}/{meta['arm_label']}_r_acc05": summ["r_acc_05"],
                f"{meta['arch']}_{meta['regime']}/{meta['arm_label']}_b_loss": summ["b_loss_intrinsic"],
            }
        )

    # =========================================================================
    # PHASE A: Pure Weight-Space Baselines (W-LERP, W-SLERP, REBASIN+W-LERP)
    # =========================================================================
    print("\n=== Phase A: Weight-Space Baselines (13-pt across all N=10 pairs) ===")
    for arch in ("resnet18", "vit_small"):
        for regime in ("R1", "R2"):
            arms = [("W-LERP", False, "lerp"), ("W-SLERP", False, "neuron_slerp")]
            if arch == "resnet18" and regime == "R1":
                arms.append(("REBASIN+W-LERP", True, "lerp"))

            for arm_label, aligned, w_mode in arms:
                for pair_idx in range(10):
                    traj_id = f"{arch}__{regime}__p{pair_idx:02d}__{arm_label}"
                    if traj_id in completed_trajs:
                        continue
                    t0 = time.perf_counter()
                    cid_a, cid_b = pair_endpoint_ids(arch, regime, pair_idx, aligned)
                    sd_a = torch.load(ckpts_dir / f"{cid_a}.pt", map_location="cpu", weights_only=True)
                    sd_b = torch.load(ckpts_dir / f"{cid_b}.pt", map_location="cpu", weights_only=True)
                    ora_a = dict(oracle_evals[cid_a])
                    ora_b = dict(oracle_evals[cid_b])
                    if arch == "resnet18":
                        ora_a["raw_resnet_diag"] = {
                            "raw_clamped_acc": ora_a["acc"],
                            "raw_clamped_loss": ora_a["loss"],
                            "pre_clamp_nan": False,
                            "neg_running_var_channels": 0,
                        }
                        ora_b["raw_resnet_diag"] = {
                            "raw_clamped_acc": ora_b["acc"],
                            "raw_clamped_loss": ora_b["loss"],
                            "pre_clamp_nan": False,
                            "neg_running_var_channels": 0,
                        }

                    ens_ora = compute_ensemble_ceiling(ora_a["probs"], ora_b["probs"], cifar.test_y)
                    pts = []
                    for alpha in ALPHA_13:
                        sd_interp = (
                            sd_a
                            if alpha == 0.0
                            else (
                                sd_b
                                if alpha == 1.0
                                else interpolate_weights_fp32(sd_a, sd_b, alpha, mode=w_mode)  # type: ignore[arg-type]
                            )
                        )
                        pt = evaluate_interpolated_state_dict(
                            sd_interp,
                            arch=arch,
                            alpha=alpha,
                            end0_sd=sd_a,
                            end1_sd=sd_b,
                            end0_eval=ora_a,
                            end1_eval=ora_b,
                            end0_lvar=ora_a["layerwise_var"],
                            end1_lvar=ora_b["layerwise_var"],
                            cifar=cifar,
                            device=device,
                        )
                        pts.append(pt)

                    meta = {
                        "arch": arch,
                        "regime": regime,
                        "pair_idx": pair_idx,
                        "arm_label": arm_label,
                        "family": "weight_space",
                        "backbone": "none",
                        "aligned": aligned,
                    }
                    record_trajectory(traj_id, meta, pts, ora_a, ora_b, ens_ora, ens_ora)
                    p05 = next(p for p in pts if p["alpha"] == 0.5)
                    print(
                        f"  [{traj_id}] acc(0.5)={p05['acc']:.2%} [{time.perf_counter()-t0:.1f}s]",
                        flush=True,
                    )

    # =========================================================================
    # PHASE B: DEC-W-LERP Controls (Exact grid-matched to THETA per scale!)
    # =========================================================================
    print("\n=== Phase B: DEC-W-LERP & REBASIN+DEC-W-LERP Controls (Grid-Matched across N=10 pairs) ===", flush=True)
    for tag in ("theta-200M", "theta-1B", "theta-3B"):
        bb_dir = CACHE_DIR / tag
        for arch in ("resnet18", "vit_small"):
            for regime in ("R1", "R2"):
                dec_arms = [(f"DEC-W-LERP({tag})", False)]
                if arch == "resnet18" and regime == "R1":
                    dec_arms.append((f"REBASIN+DEC-W-LERP({tag})", True))

                for arm_label, aligned in dec_arms:
                    for pair_idx in range(10):
                        traj_id = f"{arch}__{regime}__p{pair_idx:02d}__{arm_label}"
                        if traj_id in completed_trajs:
                            continue
                        if tag == "theta-200M":
                            dec_grid = ALPHA_13
                        elif tag == "theta-1B":
                            dec_grid = ALPHA_5
                        else:
                            dec_grid = ALPHA_13 if pair_idx in SUBSET_3_PAIRS else ALPHA_5

                        t0 = time.perf_counter()
                        cid_a, cid_b = pair_endpoint_ids(arch, regime, pair_idx, aligned)
                        ora_a = oracle_evals[cid_a]
                        ora_b = oracle_evals[cid_b]
                        ep_a = torch.load(bb_dir / f"{cid_a}.pt", map_location="cpu", weights_only=False)
                        ep_b = torch.load(bb_dir / f"{cid_b}.pt", map_location="cpu", weights_only=False)

                        sd_hat_a = ep_a["decoded_state_dict"]
                        sd_hat_b = ep_b["decoded_state_dict"]
                        ev_a = {**ep_a["primary_eval"], "raw_resnet_diag": ep_a["raw_resnet_diag"]}
                        ev_b = {**ep_b["primary_eval"], "raw_resnet_diag": ep_b["raw_resnet_diag"]}

                        ens_ora = compute_ensemble_ceiling(ora_a["probs"], ora_b["probs"], cifar.test_y)
                        ens_ep = compute_ensemble_ceiling(ev_a["probs"], ev_b["probs"], cifar.test_y)

                        pts = []
                        for alpha in dec_grid:
                            sd_interp = (
                                sd_hat_a
                                if alpha == 0.0
                                else (
                                    sd_hat_b
                                    if alpha == 1.0
                                    else interpolate_weights_fp32(sd_hat_a, sd_hat_b, alpha, mode="lerp")
                                )
                            )
                            pt = evaluate_interpolated_state_dict(
                                sd_interp,
                                arch=arch,
                                alpha=alpha,
                                end0_sd=sd_hat_a,
                                end1_sd=sd_hat_b,
                                end0_eval=ev_a,
                                end1_eval=ev_b,
                                end0_lvar=ep_a["layerwise_var"],
                                end1_lvar=ep_b["layerwise_var"],
                                cifar=cifar,
                                device=device,
                            )
                            pts.append(pt)

                        meta = {
                            "arch": arch,
                            "regime": regime,
                            "pair_idx": pair_idx,
                            "arm_label": arm_label,
                            "family": "dec_w_lerp_control",
                            "backbone": tag,
                            "aligned": aligned,
                        }
                        record_trajectory(traj_id, meta, pts, ora_a, ora_b, ens_ora, ens_ep)
                        p05 = next(p for p in pts if p["alpha"] == 0.5)
                        print(
                            f"  [{traj_id}] acc(0.5)={p05['acc']:.2%} [{time.perf_counter()-t0:.1f}s]",
                            flush=True,
                        )

    # =========================================================================
    # PHASE C: Theta Latent Traversals (200M -> 1B -> 3B, uniform bf16)
    # =========================================================================
    orig_keys_by_arch = {
        arch: list(make_subject_model(arch).state_dict().keys())  # type: ignore[arg-type]
        for arch in ("resnet18", "vit_small")
    }

    for tag, repo_id in [
        ("theta-200M", "weightspacelabs/theta-200M"),
        ("theta-1B", "weightspacelabs/theta-1B"),
        ("theta-3B", "weightspacelabs/theta-3B"),
    ]:
        bb_dir = CACHE_DIR / tag

        # Build task list for this backbone to see if any remain
        bb_tasks: list[tuple[str, str, int, str, bool, str, list[float]]] = []
        for arch in ("resnet18", "vit_small"):
            for regime in ("R1", "R2"):
                for pair_idx in range(10):
                    if tag == "theta-200M":
                        main_grid = ALPHA_13
                    elif tag == "theta-1B":
                        main_grid = ALPHA_5
                    else:
                        # theta-3B: 13-pt on N=3 anti-mode-jumping subset, 5-pt on remaining 7 pairs
                        main_grid = ALPHA_13 if pair_idx in SUBSET_3_PAIRS else ALPHA_5

                    prec_grid = ALPHA_5 if pair_idx in SUBSET_3_PAIRS else ALPHA_MID_ONLY

                    bb_tasks.append((arch, regime, pair_idx, f"THETA-LERP({tag})", False, "lerp", main_grid))
                    bb_tasks.append((arch, regime, pair_idx, f"THETA-SLERP({tag})", False, "token_slerp", main_grid))
                    bb_tasks.append((arch, regime, pair_idx, f"THETA-PREC-SHELL({tag})", False, "prec_shell", prec_grid))
                    bb_tasks.append((arch, regime, pair_idx, f"THETA-PREC-EUCLID({tag})", False, "prec_euclid", ALPHA_MID_ONLY))

                    if arch == "resnet18" and regime == "R1":
                        bb_tasks.append(
                            (arch, regime, pair_idx, f"REBASIN+THETA-SLERP({tag})", True, "token_slerp", main_grid)
                        )
                        bb_tasks.append(
                            (arch, regime, pair_idx, f"REBASIN+THETA-PREC-SHELL({tag})", True, "prec_shell", ALPHA_MID_ONLY)
                        )

        pending = [
            t for t in bb_tasks if f"{t[0]}__{t[1]}__p{t[2]:02d}__{t[3]}" not in completed_trajs
        ]
        if not pending:
            print(f"\n=== Phase C [{tag}]: All trajectories already completed! ===")
            continue

        print(f"\n=== Phase C [{tag}]: Running {len(pending)} pending latent trajectories (uniform bf16, local_files_only=True) ===", flush=True)
        pipe = WeightSpacePipeline.from_pretrained(repo_id, local_files_only=True)
        pipe.model = pipe.model.to(device=device, dtype=torch.bfloat16).eval()

        fast_decoders: dict[str, FastArchDecoder] = {}
        for arch in ("resnet18", "vit_small"):
            sample_ep = torch.load(bb_dir / f"{arch}_r1_m00.pt", map_location="cpu", weights_only=False)
            tmpl_sd = build_template_sd(
                sample_ep["decoded_state_dict"],
                sample_ep["ref_state_dict_non_float"],
                orig_keys_by_arch[arch],
            )
            fd = FastArchDecoder(pipe, tmpl_sd, batch_size=64)
            # Verify bit-exact parity with WeightSpacePipeline.decode() on sample_ep
            check_sd = fd.decode(sample_ep["latents"], tmpl_sd)
            max_d = max(
                float((check_sd[k].to(torch.float64) - sample_ep["decoded_state_dict"][k].to(torch.float64)).abs().max().item())
                for k in tmpl_sd
            )
            assert max_d < 1e-6, f"FastArchDecoder parity check failed on {tag}/{arch}: {max_d}"
            fast_decoders[arch] = fd

        for idx_t, (arch, regime, pair_idx, arm_label, aligned, l_mode, alpha_grid) in enumerate(pending, start=1):
            traj_id = f"{arch}__{regime}__p{pair_idx:02d}__{arm_label}"
            t0 = time.perf_counter()
            cid_a, cid_b = pair_endpoint_ids(arch, regime, pair_idx, aligned)
            ora_a = oracle_evals[cid_a]
            ora_b = oracle_evals[cid_b]
            ep_a = torch.load(bb_dir / f"{cid_a}.pt", map_location="cpu", weights_only=False)
            ep_b = torch.load(bb_dir / f"{cid_b}.pt", map_location="cpu", weights_only=False)

            sd_hat_a = ep_a["decoded_state_dict"]
            sd_hat_b = ep_b["decoded_state_dict"]
            ev_a = {**ep_a["primary_eval"], "raw_resnet_diag": ep_a["raw_resnet_diag"]}
            ev_b = {**ep_b["primary_eval"], "raw_resnet_diag": ep_b["raw_resnet_diag"]}

            tmpl_a = build_template_sd(sd_hat_a, ep_a["ref_state_dict_non_float"], orig_keys_by_arch[arch])
            tmpl_b = build_template_sd(sd_hat_b, ep_b["ref_state_dict_non_float"], orig_keys_by_arch[arch])
            enc_a = EncodedModel(latents=ep_a["latents"], state_dict=tmpl_a)
            enc_b = EncodedModel(latents=ep_b["latents"], state_dict=tmpl_b)

            ens_ora = compute_ensemble_ceiling(ora_a["probs"], ora_b["probs"], cifar.test_y)
            ens_ep = compute_ensemble_ceiling(ev_a["probs"], ev_b["probs"], cifar.test_y)

            pts = []
            for alpha in alpha_grid:
                if alpha == 0.0:
                    pt = evaluate_interpolated_state_dict(
                        sd_hat_a,
                        arch=arch,
                        alpha=0.0,
                        end0_sd=sd_hat_a,
                        end1_sd=sd_hat_b,
                        end0_eval=ev_a,
                        end1_eval=ev_b,
                        end0_lvar=ep_a["layerwise_var"],
                        end1_lvar=ep_b["layerwise_var"],
                        cifar=cifar,
                        device=device,
                        token_norm_ratio=1.0,
                    )
                elif alpha == 1.0:
                    pt = evaluate_interpolated_state_dict(
                        sd_hat_b,
                        arch=arch,
                        alpha=1.0,
                        end0_sd=sd_hat_a,
                        end1_sd=sd_hat_b,
                        end0_eval=ev_a,
                        end1_eval=ev_b,
                        end0_lvar=ep_a["layerwise_var"],
                        end1_lvar=ep_b["layerwise_var"],
                        cifar=cifar,
                        device=device,
                        token_norm_ratio=1.0,
                    )
                else:
                    enc_interp = interpolate_encoded_fp32(
                        enc_a,
                        enc_b,
                        alpha=alpha,
                        mode=l_mode,  # type: ignore[arg-type]
                        prec_a=ep_a["precisions"],
                        prec_b=ep_b["precisions"],
                    )
                    tnorm = compute_tokenwise_norm_ratio(
                        enc_interp, enc_a, enc_b, alpha=alpha, valid_tokens=VALID_TOKENS[arch]
                    )
                    ref_meta_sd = interpolate_state_dict_metadata_fp32(tmpl_a, tmpl_b, alpha=alpha)
                    sd_dec = fast_decoders[arch].decode(enc_interp.latents, ref_meta_sd)
                    pt = evaluate_interpolated_state_dict(
                        sd_dec,
                        arch=arch,
                        alpha=alpha,
                        end0_sd=sd_hat_a,
                        end1_sd=sd_hat_b,
                        end0_eval=ev_a,
                        end1_eval=ev_b,
                        end0_lvar=ep_a["layerwise_var"],
                        end1_lvar=ep_b["layerwise_var"],
                        cifar=cifar,
                        device=device,
                        token_norm_ratio=tnorm,
                    )
                pts.append(pt)

            meta = {
                "arch": arch,
                "regime": regime,
                "pair_idx": pair_idx,
                "arm_label": arm_label,
                "family": "theta_latent",
                "backbone": tag,
                "latent_mode": l_mode,
                "aligned": aligned,
            }
            record_trajectory(traj_id, meta, pts, ora_a, ora_b, ens_ora, ens_ep)
            p05 = next(p for p in pts if round(p["alpha"], 6) == 0.5)
            print(
                f"  [{tag} {idx_t:03d}/{len(pending):03d}] {traj_id}: "
                f"acc(0.5)={p05['acc']:.2%}, R_acc(0.5)={0.0 if (0.5*(ev_a['acc']+ev_b['acc'])-0.1)<=0 else (p05['acc']-0.1)/(0.5*(ev_a['acc']+ev_b['acc'])-0.1):.3f}, "
                f"chord_dev={p05['chord_norm_dev']:.3f} [{time.perf_counter()-t0:.1f}s]",
                flush=True,
            )

        del pipe, fast_decoders
        gc.collect()
        empty_device_cache()

    # Export clean Parquet & CSV tables
    df_pts = pd.read_json(points_json_path, lines=True)
    df_sum = pd.read_json(summaries_json_path, lines=True)
    df_pts.to_parquet(RESULTS_DIR / "grid_points.parquet", index=False)
    df_sum.to_parquet(RESULTS_DIR / "trajectory_summaries.parquet", index=False)
    df_sum.to_csv(RESULTS_DIR / "trajectory_summaries.csv", index=False)

    wb_run.log(
        {
            "trajectory_summaries_table": wandb.Table(dataframe=df_sum),
            "grid_points_sample_table": wandb.Table(dataframe=df_pts),
        }
    )
    wb_run.finish()
    print(f"\nStep 2 complete! Saved {len(df_sum)} trajectories and {len(df_pts)} grid points.")


if __name__ == "__main__":
    main()
