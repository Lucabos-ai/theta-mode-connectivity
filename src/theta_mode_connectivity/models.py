"""Subject model constructors and Hugging Face eval-zoo checkpoint loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import timm
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torchvision.models import resnet18

ArchName = Literal["resnet18", "vit_small"]

ZOO_REPOS: dict[ArchName, str] = {
    "resnet18": "weightspacelabs/eval-zoo-resnet18-cifar10",
    "vit_small": "weightspacelabs/eval-zoo-vit-cifar10",
}

FINAL_EPOCHS: dict[ArchName, int] = {
    "resnet18": 50,
    "vit_small": 100,
}


def make_resnet18(num_classes: int = 10) -> torch.nn.Module:
    model = resnet18(weights=None, num_classes=num_classes)
    model.conv1 = torch.nn.Conv2d(
        3, 64, kernel_size=3, stride=1, padding=1, bias=False
    )
    model.maxpool = torch.nn.Identity()
    return model


def make_vit_small(num_classes: int = 10) -> torch.nn.Module:
    return timm.create_model(
        "vit_small_patch16_224",
        img_size=32,
        patch_size=4,
        num_classes=num_classes,
        drop_rate=0.0,
        drop_path_rate=0.1,
    )


def make_subject_model(arch: ArchName, num_classes: int = 10) -> torch.nn.Module:
    if arch == "resnet18":
        return make_resnet18(num_classes=num_classes)
    if arch == "vit_small":
        return make_vit_small(num_classes=num_classes)
    raise ValueError(f"Unsupported architecture: {arch!r}")


def download_zoo_state_dict(
    arch: ArchName,
    model_idx: int,
    epoch: int | None = None,
) -> dict[str, torch.Tensor]:
    if epoch is None:
        epoch = FINAL_EPOCHS[arch]
    repo_id = ZOO_REPOS[arch]
    filename = f"models/model_{model_idx:02d}/epoch_{epoch:03d}.safetensors"
    local_path = Path(
        hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
    )
    return load_file(local_path)


def load_zoo_model(
    arch: ArchName,
    model_idx: int,
    epoch: int | None = None,
) -> torch.nn.Module:
    model = make_subject_model(arch)
    sd = download_zoo_state_dict(arch, model_idx, epoch=epoch)
    model.load_state_dict(sd, strict=True)
    return model.eval()
