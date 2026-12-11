"""Offline-safe, lid-sleep-resilient autonomous supervisor for Step 2 -> Step 3 -> W&B Sync.

Holds zero Metal/MPS GPU state in the supervisor process: if closing/opening the MacBook lid
causes macOS Metal to reset the child GPU process on wake, this supervisor automatically
re-launches Step 2 from the exact last saved JSONL trajectory (up to 8 wake retries),
then executes Step 3 statistical analysis & figure generation, and opportunistically syncs
offline W&B runs if internet connectivity is present.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_BIN = sys.executable
STEP2_SCRIPT = REPO_ROOT / "scripts" / "step2_run_grid.py"
STEP3_SCRIPT = REPO_ROOT / "scripts" / "step3_analyze_and_plot.py"


def has_internet(host: str = "api.wandb.ai", port: int = 443, timeout: float = 3.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def main() -> None:
    max_retries = 8
    attempt = 0
    while True:
        attempt += 1
        print(
            f"\n[Supervisor] Launching Step 2 grid (attempt {attempt}/{max_retries})...",
            flush=True,
        )
        proc = subprocess.run([str(PYTHON_BIN), str(STEP2_SCRIPT)], cwd=str(REPO_ROOT))
        if proc.returncode == 0:
            print("[Supervisor] Step 2 completed successfully!", flush=True)
            break
        if attempt >= max_retries:
            print(
                f"[Supervisor] Step 2 exited with code {proc.returncode} after {max_retries} attempts.",
                flush=True,
            )
            sys.exit(proc.returncode)
        print(
            f"[Supervisor] Step 2 exited with code {proc.returncode} (likely macOS sleep/wake Metal reset). "
            f"Waiting 6s and resuming from cached JSONL progress...",
            flush=True,
        )
        time.sleep(6.0)

    print("\n[Supervisor] Launching Step 3 statistical analysis & figure generation...", flush=True)
    proc3 = subprocess.run([str(PYTHON_BIN), str(STEP3_SCRIPT)], cwd=str(REPO_ROOT))
    if proc3.returncode != 0:
        print(f"[Supervisor] Step 3 failed with exit code {proc3.returncode}", flush=True)
        sys.exit(proc3.returncode)
    print("[Supervisor] Step 3 statistical analysis and all 4 figures completed!", flush=True)

    if has_internet():
        print("\n[Supervisor] Internet detected — syncing offline W&B runs...", flush=True)
        wandb_dir = REPO_ROOT / "wandb"
        if wandb_dir.is_dir():
            for run_dir in sorted(wandb_dir.glob("offline-run-*")):
                subprocess.run([str(PYTHON_BIN), "-m", "wandb", "sync", str(run_dir)], cwd=str(REPO_ROOT))
        print("[Supervisor] W&B sync finished!", flush=True)
    else:
        print(
            "\n[Supervisor] Offline mode: all results, statistical tests, and PDF/PNG figures are saved in "
            f"{REPO_ROOT / 'results'}! Run `uv run wandb sync wandb/offline-run-*` once back on Wi-Fi.",
            flush=True,
        )


if __name__ == "__main__":
    main()
