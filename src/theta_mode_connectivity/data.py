"""Deterministic fp32 CIFAR-10 evaluation and BN-Reset utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
HF_CIFAR10_REPO = "uoft-cs/cifar10"
HF_CIFAR10_REVISION = "0b2714987fa478483af9968de7c934580d0bb9a2"


def detect_device() -> str:
    """Auto-detect accelerator device, preferring NVIDIA CUDA -> Apple MPS -> CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def empty_device_cache() -> None:
    """Release cached allocator memory on CUDA or MPS if available."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


@dataclass
class CIFAR10Tensors:
    test_x: torch.Tensor   # [10000, 3, 32, 32] float32
    test_y: torch.Tensor   # [10000] int64
    calib_x: torch.Tensor  # [n_calib, 3, 32, 32] float32
    calib_y: torch.Tensor  # [n_calib] int64


@dataclass
class EvalResult:
    loss: float
    acc: float
    probs: torch.Tensor  # [N, 10] float32 on CPU
    preds: torch.Tensor  # [N] int64 on CPU


def load_cifar10_tensors(
    data_dir: str | Path,
    n_calib: int = 2048,
    calib_seed: int = 20261210,
) -> CIFAR10Tensors:
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    cache_pt = root / f"cifar10_fp32_calib{n_calib}_seed{calib_seed}.pt"
    if cache_pt.is_file():
        cached = torch.load(cache_pt, map_location="cpu", weights_only=True)
        return CIFAR10Tensors(
            test_x=cached["test_x"],
            test_y=cached["test_y"],
            calib_x=cached["calib_x"],
            calib_y=cached["calib_y"],
        )

    tfm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    ds = load_dataset(HF_CIFAR10_REPO, revision=HF_CIFAR10_REVISION)
    train_split = ds["train"]
    test_split = ds["test"]

    test_x = torch.stack([tfm(img) for img in test_split["img"]], dim=0).to(
        torch.float32
    )
    test_y = torch.tensor(test_split["label"], dtype=torch.long)

    # Stratified deterministic calibration subset from training split (no augmentation)
    rng = np.random.default_rng(calib_seed)
    train_labels = list(train_split["label"])
    targets_np = np.asarray(train_labels)
    per_class = n_calib // 10
    rem = n_calib % 10
    chosen_indices: list[int] = []
    for cls in range(10):
        cls_idx = np.flatnonzero(targets_np == cls)
        take = per_class + (1 if cls < rem else 0)
        picked = rng.choice(cls_idx, size=take, replace=False)
        chosen_indices.extend(picked.tolist())
    rng.shuffle(chosen_indices)

    calib_subset = train_split.select(chosen_indices)
    calib_x = torch.stack([tfm(img) for img in calib_subset["img"]], dim=0).to(
        torch.float32
    )
    calib_y = torch.tensor(calib_subset["label"], dtype=torch.long)

    torch.save(
        {
            "test_x": test_x,
            "test_y": test_y,
            "calib_x": calib_x,
            "calib_y": calib_y,
        },
        cache_pt,
    )

    return CIFAR10Tensors(
        test_x=test_x,
        test_y=test_y,
        calib_x=calib_x,
        calib_y=calib_y,
    )


@torch.no_grad()
def evaluate_model_fp32(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device | str | None = None,
    batch_size: int = 1000,
    label_smoothing: float = 0.0,
) -> EvalResult:
    dev = torch.device(detect_device() if device is None else device)
    model = model.to(device=dev, dtype=torch.float32).eval()

    n = x.shape[0]
    x_dev = x if x.device == dev else x.to(device=dev, dtype=torch.float32)
    y_dev = y if y.device == dev else y.to(device=dev)

    logits_list: list[torch.Tensor] = []
    for start in range(0, n, batch_size):
        bx = x_dev[start : start + batch_size]
        logits_list.append(model(bx).float())

    # Single device->CPU synchronization across the entire 10k test set
    all_logits_dev = torch.cat(logits_list, dim=0)
    loss_val = float(
        F.cross_entropy(
            all_logits_dev, y_dev, reduction="mean", label_smoothing=label_smoothing
        ).item()
    )
    all_probs = F.softmax(all_logits_dev, dim=-1).cpu()
    all_preds = all_probs.argmax(dim=-1)
    y_cpu = y.cpu()
    acc_val = float((all_preds == y_cpu).float().mean().item())

    return EvalResult(
        loss=loss_val,
        acc=acc_val,
        probs=all_probs,
        preds=all_preds,
    )


@torch.no_grad()
def bn_reset_fp32(
    model: nn.Module,
    calib_x: torch.Tensor,
    device: torch.device | str | None = None,
    batch_size: int = 256,
) -> nn.Module:
    """Recompute exact fp32 cumulative BatchNorm running stats over calib_x with weights frozen.

    Strictly BN-Reset (no new affine wrappers; non-BN modules stay in eval mode).
    """
    dev = torch.device(detect_device() if device is None else device)
    model = model.to(device=dev, dtype=torch.float32).eval()

    bn_modules: list[tuple[nn.modules.batchnorm._BatchNorm, float | None]] = []
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm) and mod.track_running_stats:
            bn_modules.append((mod, mod.momentum))
            mod.reset_running_stats()
            mod.momentum = None  # cumulative exact mean/var across batches
            mod.train()

    if not bn_modules:
        return model

    n = calib_x.shape[0]
    for start in range(0, n, batch_size):
        bx = calib_x[start : start + batch_size].to(device=dev, dtype=torch.float32)
        _ = model(bx)

    for mod, orig_mom in bn_modules:
        mod.momentum = orig_mom
        mod.eval()

    return model
