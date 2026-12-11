"""Step 0A: Inspect wsl-theta internals & Hugging Face eval-zoo dataset schemas."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import torch
from huggingface_hub import HfApi, hf_hub_download


def inspect_theta_package() -> None:
    print("=" * 80)
    print("1. PYTORCH & MPS ENVIRONMENT")
    print("=" * 80)
    print(f"torch.__version__: {torch.__version__}")
    print(f"mps.is_available(): {torch.backends.mps.is_available()}")
    print(f"mps.is_built(): {torch.backends.mps.is_built()}")

    print("\n" + "=" * 80)
    print("2. WSL-THETA PACKAGE STRUCTURE & SIGNATURES")
    print("=" * 80)
    import theta

    theta_dir = Path(inspect.getfile(theta)).parent
    print(f"theta module path: {theta_dir}")
    print(f"theta.__all__ / public attrs: {[a for a in dir(theta) if not a.startswith('_')]}")
    for py_file in sorted(theta_dir.rglob("*.py")):
        rel = py_file.relative_to(theta_dir)
        print(f"  - {rel} ({py_file.stat().st_size} bytes)")

    from theta import WeightSpacePipeline

    print("\nWeightSpacePipeline methods:")
    for name, member in inspect.getmembers(WeightSpacePipeline):
        if not name.startswith("_") or name in ("__init__",):
            if callable(member):
                try:
                    print(f"  def {name}{inspect.signature(member)}")
                except ValueError:
                    print(f"  def {name}(...)")


def inspect_eval_zoos() -> None:
    print("\n" + "=" * 80)
    print("3. HUGGING FACE EVAL-ZOO REPOSITORY SCHEMAS")
    print("=" * 80)
    api = HfApi()
    for repo_id in [
        "weightspacelabs/eval-zoo-resnet18-cifar10",
        "weightspacelabs/eval-zoo-vit-cifar10",
    ]:
        print(f"\n--- Dataset: {repo_id} ---")
        files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
        print(f"Total files: {len(files)}")
        for f in files[:35]:
            print(f"  {f}")
        if len(files) > 35:
            print(f"  ... ({len(files) - 35} more files) ...")
            for f in files[-10:]:
                print(f"  {f}")

        # Download README and any metadata/json/csv/parquet index files
        for meta_candidate in files:
            low = meta_candidate.lower()
            if (
                low.endswith(".md")
                or low.endswith(".json")
                or low.endswith(".csv")
                or (low.endswith(".parquet") and "meta" in low or "index" in low or len(files) <= 10)
            ):
                if low.endswith(".safetensors") or low.endswith(".pt"):
                    continue
                try:
                    local_path = hf_hub_download(
                        repo_id=repo_id,
                        filename=meta_candidate,
                        repo_type="dataset",
                    )
                    p = Path(local_path)
                    print(f"\n  [Downloaded {meta_candidate} -> {p.stat().st_size} bytes]")
                    if low.endswith((".md", ".json", ".csv")) and p.stat().st_size < 25_000:
                        text = p.read_text(errors="replace")
                        print(text[:3000])
                except Exception as exc:
                    print(f"  [Skipped {meta_candidate}: {exc}]")


if __name__ == "__main__":
    inspect_theta_package()
    inspect_eval_zoos()
