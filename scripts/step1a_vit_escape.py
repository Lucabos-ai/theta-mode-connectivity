"""Quick 3-min ViT-Small 2-epoch high-LR escape calibration to break out of the -0.44% AdamW basin trap."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from step1a_lr_sweep import train_rewarm_branch_fast
from theta_mode_connectivity import (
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


def main() -> None:
    device = detect_device()
    cifar = load_cifar10_tensors(DATA_DIR, n_calib=2048, calib_seed=20261210)
    d = torch.load(DATA_DIR / "cifar10_full_train_fp32.pt", map_location="cpu", weights_only=True)
    padded_train_x = F.pad(d["train_x"], (4, 4, 4, 4), mode="reflect").contiguous().to(device)
    train_y = d["train_y"].to(device)

    vit_a = load_zoo_model("vit_small", 0)
    vit_sd = {k: v.detach().cpu() for k, v in vit_a.state_dict().items()}

    cal_path = RESULTS_DIR / "step1a_calibration.json"
    cal = json.loads(cal_path.read_text())

    for lr_peak in [0.0045, 0.0056]:
        t0 = time.perf_counter()
        br_a = train_rewarm_branch_fast(
            vit_sd, "vit_small", padded_train_x, train_y, lr_peak, seed=3001, epochs=4, hold_frac=0.08, device=device
        )
        br_b = train_rewarm_branch_fast(
            vit_sd, "vit_small", padded_train_x, train_y, lr_peak, seed=4001, epochs=4, hold_frac=0.08, device=device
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
            "epochs": 4,
            "hold_frac": 0.08,
            "acc_A": ev_a.acc,
            "acc_B": ev_b.acc,
            "endpoint_mean_acc": ep_mean,
            "w_lerp_05_acc": ev_mid.acc,
            "drop": drop,
            "pair_train_sec": elapsed,
        }
        cal["regime2_lr_calibration"]["vit_small"].append(rec)
        print(
            f"  [ViT-Small 3ep lr={lr_peak:.4f}] A={ev_a.acc:.2%}, B={ev_b.acc:.2%} (oracle=85.12%), "
            f"W-LERP(0.5)={ev_mid.acc:.2%} (drop={drop:.2%}) [{elapsed:.1f}s]",
            flush=True,
        )

    cal_path.write_text(json.dumps(cal, indent=2) + "\n")
    print("Updated step1a_calibration.json")


if __name__ == "__main__":
    main()
