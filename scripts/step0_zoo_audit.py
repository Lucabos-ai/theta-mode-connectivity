"""Step 0B: Audit eval-zoo model.py, models.parquet, checkpoints.parquet, and weight norms."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file


def main() -> None:
    api = HfApi()
    print("=== All public weightspacelabs datasets ===")
    for ds in api.list_datasets(author="weightspacelabs"):
        print(f"  - {ds.id}")

    for repo_id, final_ep in [
        ("weightspacelabs/eval-zoo-resnet18-cifar10", 50),
        ("weightspacelabs/eval-zoo-vit-cifar10", 100),
    ]:
        print("\n" + "=" * 80)
        print(f"AUDIT: {repo_id}")
        print("=" * 80)
        model_py = Path(hf_hub_download(repo_id=repo_id, filename="model.py", repo_type="dataset"))
        print("--- model.py ---")
        print(model_py.read_text())

        models_pq = hf_hub_download(repo_id=repo_id, filename="models.parquet", repo_type="dataset")
        df_models = pd.read_parquet(models_pq)
        print(f"--- models.parquet (shape={df_models.shape}) ---")
        print(df_models.to_string())

        ckpts_pq = hf_hub_download(repo_id=repo_id, filename="checkpoints.parquet", repo_type="dataset")
        df_ckpts = pd.read_parquet(ckpts_pq)
        print(f"\n--- checkpoints.parquet columns: {list(df_ckpts.columns)} (rows={len(df_ckpts)}) ---")
        # Show epoch trajectory for model_00 at early epochs
        m0_mask = df_ckpts.iloc[:, 0].astype(str).str.contains("00|0", regex=True)
        print("Sample rows (first 8):")
        print(df_ckpts.head(8).to_string())

        # Download final epoch for all 10 models and compute exact fp32 global weight L2 norms + check non-float tensors
        print(f"\n--- Downloading all 10 final checkpoints (epoch_{final_ep:03d}) to check L2 norms & tensor dtypes ---")
        norms = []
        for idx in range(10):
            fname = f"models/model_{idx:02d}/epoch_{final_ep:03d}.safetensors"
            local_st = hf_hub_download(repo_id=repo_id, filename=fname, repo_type="dataset")
            sd = load_file(local_st)
            if idx == 0:
                non_floats = {k: (v.dtype, tuple(v.shape), v.tolist()) for k, v in sd.items() if not v.is_floating_point()}
                floats_1d = [k for k, v in sd.items() if v.is_floating_point() and v.ndim <= 1]
                buffers_like = [k for k in sd.keys() if "running_" in k or "tracked" in k]
                print(f"  Total tensors: {len(sd)}")
                print(f"  Non-floating tensors ({len(non_floats)}): {list(non_floats.items())[:5]}")
                print(f"  Running/tracked buffer keys ({len(buffers_like)}): {buffers_like[:6]}")
                print(f"  <=1D float tensor count: {len(floats_1d)} (e.g. {floats_1d[:6]})")

            # Compute global parameter L2 norm (excluding running_mean/running_var buffers vs all floats)
            param_sq = sum(
                float(v.float().pow(2).sum().item())
                for k, v in sd.items()
                if v.is_floating_point() and "running_" not in k
            )
            all_float_sq = sum(
                float(v.float().pow(2).sum().item())
                for k, v in sd.items()
                if v.is_floating_point()
            )
            norms.append((idx, math.sqrt(param_sq), math.sqrt(all_float_sq)))
        for idx, p_norm, f_norm in norms:
            print(f"  model_{idx:02d}: param_L2={p_norm:.4f}, all_float_L2={f_norm:.4f}")


if __name__ == "__main__":
    main()
