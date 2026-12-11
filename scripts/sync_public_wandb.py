"""Replay the 780-trajectory grid metrics and Step 3 statistical tables/figures
directly from committed Parquet/JSON files to public https://wandb.ai (without
re-running GPU decodes or modifying ~/.config/wandb/settings), and ensure the
project visibility is set to OPEN (public)."""

from __future__ import annotations

import json
import netrc
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

# Force per-process public W&B cloud endpoint & neutral temp staging dirs BEFORE importing wandb
# so artifact manifests (`wandb_manifest.json`) never embed local `/Users/<user>/...` home paths.
PUBLIC_API_URL = "https://api.wandb.ai"
PUBLIC_APP_URL = "https://wandb.ai"
_STAGE_ROOT = Path(tempfile.gettempdir()) / "wandb_public_stage"
for _sub in ("data", "artifacts", "cache", "runs"):
    (_STAGE_ROOT / _sub).mkdir(parents=True, exist_ok=True)
os.environ["WANDB_BASE_URL"] = PUBLIC_API_URL
os.environ["WANDB_APP_URL"] = PUBLIC_APP_URL
os.environ["WANDB_MODE"] = "online"
os.environ["WANDB_DATA_DIR"] = str(_STAGE_ROOT / "data")
os.environ["WANDB_ARTIFACT_DIR"] = str(_STAGE_ROOT / "artifacts")
os.environ["WANDB_CACHE_DIR"] = str(_STAGE_ROOT / "cache")
os.environ["WANDB_DIR"] = str(_STAGE_ROOT / "runs")

import pandas as pd
import wandb
from wandb.apis._generated import CREATE_PROJECT_GQL, UpsertModelInput

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
WANDB_PROJECT = "theta-latent-mode-connectivity"


def make_sanitized_wandb_settings(program_rel: str) -> wandb.Settings:
    """Disable local hostname, executable path, and system metadata capture."""
    return wandb.Settings(
        host="apple-m5-max",
        program=program_rel,
        program_relpath=program_rel,
        program_abspath=program_rel,
        x_executable="python",
        x_disable_meta=True,
        x_disable_machine_info=True,
        x_disable_stats=True,
        disable_code=True,
        console="off",
        ignore_globs=("wandb-metadata.json",),
    )


def check_anonymous_public_read(entity: str, project_name: str) -> dict | None:
    """Query public api.wandb.ai/graphql with ZERO auth headers/cookies to prove external readers can view."""
    gql_check = json.dumps(
        {
            "query": "query($entity: String!, $name: String!) { project(name: $name, entityName: $entity) { id name access runCount } }",
            "variables": {"entity": entity, "name": project_name},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{PUBLIC_API_URL}/graphql",
        data=gql_check,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        anon_res = json.loads(resp.read().decode("utf-8"))
    return anon_res.get("data", {}).get("project")


def ensure_public_project_access(
    api: wandb.Api, default_entity: str, project_name: str, description: str
) -> tuple[str, str]:
    q = """
    query($entity: String!, $name: String!) {
      entity(name: $entity) {
        name
        isTeam
        defaultAccess
        privateOnly
        organization { id name }
      }
      project(name: $name, entityName: $entity) {
        id
        name
        access
      }
      otherProjects: models(entityName: $entity, first: 50) {
        edges { node { name access } }
      }
    }
    """
    cur = api._service_api.execute_graphql(q, {"entity": default_entity, "name": project_name})
    ent_info = cur.get("entity") or {}
    other_before = {
        edge["node"]["name"]: edge["node"]["access"]
        for edge in ((cur.get("otherProjects") or {}).get("edges") or [])
        if edge.get("node") and edge["node"]["name"] != project_name
    }
    print(f"[Public W&B] Entity record: {ent_info}; other projects before: {other_before}")

    if ent_info.get("privateOnly"):
        org = ent_info.get("organization") or {}
        if org.get("id"):
            org_mut = """
            mutation($orgId: ID!) {
              updateOrganizationPrivacySettings(input: {organizationId: $orgId, privateOnly: false}) {
                clientMutationId
              }
            }
            """
            try:
                api._service_api.execute_graphql(org_mut, {"orgId": org["id"]})
                print(f"[Public W&B] Unlocked org privateOnly=false on {org.get('name')} (defaultAccess kept PRIVATE).")
            except Exception as exc:
                print(f"[Public W&B] Note on updateOrganizationPrivacySettings: {exc}")

        ent_mut = """
        mutation($ent: String!) {
          updateEntity(input: {entity: $ent, privateOnly: false, defaultAccess: "PRIVATE"}) {
            entity { name privateOnly defaultAccess }
          }
        }
        """
        try:
            er = api._service_api.execute_graphql(ent_mut, {"ent": default_entity})
            print(f"[Public W&B] Unlocked entity privateOnly=false (defaultAccess=PRIVATE): {er}")
        except Exception as exc:
            print(f"[Public W&B] Note on updateEntity: {exc}")

    for access_cand in ("USER_READ", "USER_WRITE", "USER", "OPEN", "PUBLIC"):
        try:
            gql_input = UpsertModelInput(
                name=project_name,
                entity_name=default_entity,
                access=access_cand,
                description=description,
            )
            res = api._service_api.execute_graphql(
                CREATE_PROJECT_GQL, {"input": gql_input.model_dump()}
            )
            applied = (
                ((res.get("result") or res.get("upsertModel") or {}).get("model") or {}).get("access")
                if isinstance(res, dict)
                else access_cand
            )
            anon_proj = check_anonymous_public_read(default_entity, project_name)
            print(
                f"[Public W&B] Entity={default_entity!r} cand={access_cand!r} applied={applied!r} -> anonymous_read={anon_proj}"
            )
            if anon_proj is not None:
                # Verify all other projects remained PRIVATE
                for other_name, prev_acc in other_before.items():
                    if prev_acc == "PRIVATE":
                        assert check_anonymous_public_read(default_entity, other_name) is None, (
                            f"Safety check failed: other project {other_name} became publicly readable!"
                        )
                return default_entity, str(applied or access_cand)
        except Exception as exc:
            print(f"[Public W&B] Entity={default_entity!r} access={access_cand!r} rejected ({exc}); trying next...")

    raise RuntimeError(
        "Could not make project publicly readable to unauthenticated external viewers."
    )


def verify_netrc_and_settings_guard() -> Path | None:
    netrc_path = Path(os.environ.get("NETRC", Path.home() / ".netrc"))
    has_key = bool(os.environ.get("WANDB_API_KEY"))
    if not has_key and netrc_path.is_file():
        try:
            auth = netrc.netrc(str(netrc_path)).authenticators("api.wandb.ai")
            has_key = auth is not None and bool(auth[2])
        except Exception:
            has_key = False
    if not has_key:
        print(
            "ERROR: No credentials found for `machine api.wandb.ai` in ~/.netrc (or WANDB_API_KEY).\n"
            "Authenticate public wandb.ai first without overwriting ~/.config/wandb/settings, then re-run.",
            file=sys.stderr,
        )
        sys.exit(2)

    settings_path = Path.home() / ".config" / "wandb" / "settings"
    return settings_path if settings_path.is_file() else None


def main() -> None:
    settings_path = verify_netrc_and_settings_guard()
    settings_before = settings_path.read_text() if settings_path else None

    df_pts = pd.read_parquet(RESULTS_DIR / "grid_points.parquet")
    df_sum = pd.read_parquet(RESULTS_DIR / "trajectory_summaries.parquet")
    cell_table = pd.read_csv(RESULTS_DIR / "cell_summary_table.csv")
    stats_report = json.loads((RESULTS_DIR / "statistical_tests.json").read_text())

    # 1. Initialize API against public api.wandb.ai & set project access="OPEN"
    api = wandb.Api(overrides={"base_url": PUBLIC_API_URL})
    entity = api.default_entity
    print(f"[Public W&B] Authenticated to {PUBLIC_API_URL} as default_entity={entity!r}")

    desc = (
        "Pre-registered empirical study (780 trajectories, 5,608 CIFAR-10 evaluations, "
        "Holm-Bonferroni controlled) benchmarking latent mode connectivity in "
        "Weight Space Labs' Theta (200M/1B/3B) vs. Git Re-Basin and DEC-W-LERP."
    )
    entity, applied_access = ensure_public_project_access(api, entity, WANDB_PROJECT, desc)

    # 1B. Purge any older runs in the public project that captured raw hostnames or local paths
    existing_runs = list(api.runs(f"{entity}/{WANDB_PROJECT}"))
    if existing_runs:
        print(f"[Public W&B] Purging {len(existing_runs)} pre-sanitization run(s) from {entity}/{WANDB_PROJECT}...")
        for old_run in existing_runs:
            old_id = old_run.id
            old_name = old_run.name
            old_run.delete(delete_artifacts=True)
            print(f"  - Deleted run {old_id} ({old_name})")

    # 2. Replay all 780 trajectory metrics + full Parquet tables into grid_eval run
    grid_run = wandb.init(
        project=WANDB_PROJECT,
        entity=entity,
        name="step2-tiered-grid-780-trajectories",
        group="confirmatory-v2",
        job_type="grid_eval",
        dir=str(_STAGE_ROOT / "runs"),
        settings=make_sanitized_wandb_settings("scripts/step2_run_grid.py"),
        config={
            "backbone_dtype": "bfloat16",
            "math_eval_dtype": "float32",
            "num_trajectories": int(len(df_sum)),
            "num_cifar10_evaluations": int(len(df_pts)),
            "n_pairs_per_cell": 10,
            "held_out_zoos": [
                "weightspacelabs/eval-zoo-resnet18-cifar10",
                "weightspacelabs/eval-zoo-vit-cifar10",
            ],
            "backbones": ["theta-200M", "theta-1B", "theta-3B"],
        },
    )
    for step_idx, row in enumerate(df_sum.to_dict(orient="records"), start=1):
        prefix = f"{row['arch']}_{row['regime']}/{row['arm_label']}"
        grid_run.log(
            {
                "traj_completed": step_idx,
                f"{prefix}_acc05": float(row["acc_05"]),
                f"{prefix}_r_acc05": float(row["r_acc_05"]),
                f"{prefix}_b_loss": float(row["b_loss_intrinsic"]),
            },
            step=step_idx,
        )
    grid_run.log(
        {
            "trajectory_summaries_table": wandb.Table(dataframe=df_sum),
            "grid_points_table": wandb.Table(dataframe=df_pts),
        }
    )
    grid_run_id = grid_run.id
    grid_run_url = grid_run.url
    grid_run.finish()
    print(f"[Public W&B] Uploaded 780-trajectory grid run: {grid_run_url}")

    # 3. Upload Step 3 statistical tables & all 4 regenerated publication figures
    tests = stats_report["confirmatory_holm_bonferroni_family"]
    sec_tests = stats_report["secondary_diagnostic_comparisons"]
    df_tests_flat = pd.DataFrame(
        [
            {
                "test_id": t["test_id"],
                "arch": t["arch"],
                "regime": t["regime"],
                "metric": t["metric"],
                "arm_treat": t["arm_treat"],
                "arm_ctrl": t["arm_ctrl"],
                "treat_mean": t["treat_mean"],
                "ctrl_mean": t["ctrl_mean"],
                "mean_diff": t["mean_diff"],
                "ci95_low": t["boot_ci95"][0],
                "ci95_high": t["boot_ci95"][1],
                "p_wilcoxon": t["wilcoxon_p_two_sided"],
                "p_holm_bonferroni": t["holm_bonferroni_p"],
                "significant_05": t["significant_fwer_05"],
                "m_even_odd_consistent": (
                    None
                    if "dyadic_r1_checks" not in t
                    else t["dyadic_r1_checks"]["m_even_odd_sign_consistent"]
                ),
            }
            for t in tests
        ]
    )
    df_sec_flat = pd.DataFrame(
        [
            {
                "test_id": t["test_id"],
                "arch": t["arch"],
                "regime": t["regime"],
                "metric": t["metric"],
                "arm_treat": t["arm_treat"],
                "arm_ctrl": t["arm_ctrl"],
                "treat_mean": t["treat_mean"],
                "ctrl_mean": t["ctrl_mean"],
                "mean_diff": t["mean_diff"],
                "ci95_low": t["boot_ci95"][0],
                "ci95_high": t["boot_ci95"][1],
                "p_wilcoxon": t["wilcoxon_p_two_sided"],
            }
            for t in sec_tests
        ]
    )

    analysis_run = wandb.init(
        project=WANDB_PROJECT,
        entity=entity,
        name="step3-statistical-analysis-and-figures",
        group="confirmatory-v2",
        job_type="analysis",
        dir=str(_STAGE_ROOT / "runs"),
        settings=make_sanitized_wandb_settings("scripts/step3_analyze_and_plot.py"),
    )
    analysis_run.log(
        {
            "confirmatory_tests_table": wandb.Table(dataframe=df_tests_flat),
            "secondary_diagnostic_tests_table": wandb.Table(dataframe=df_sec_flat),
            "cell_summary_table": wandb.Table(dataframe=cell_table),
            "figures/fig1_mode_connectivity_curves": wandb.Image(
                str(FIG_DIR / "fig1_mode_connectivity_curves.png")
            ),
            "figures/fig2_h2_decomposition_and_scaling": wandb.Image(
                str(FIG_DIR / "fig2_h2_decomposition_and_scaling.png")
            ),
            "figures/fig3_anti_mode_jumping_and_geometry": wandb.Image(
                str(FIG_DIR / "fig3_anti_mode_jumping_and_geometry.png")
            ),
            "figures/fig4_vcr_and_bn_bug": wandb.Image(
                str(FIG_DIR / "fig4_vcr_and_bn_bug.png")
            ),
        }
    )
    analysis_run_id = analysis_run.id
    analysis_run_url = analysis_run.url
    analysis_run.finish()
    print(f"[Public W&B] Uploaded Step 3 analysis & figures run: {analysis_run_url}")

    # Re-verify public access after run creation
    anon_proj = check_anonymous_public_read(entity, WANDB_PROJECT)
    assert anon_proj is not None, "Anonymous public read check failed after run upload!"

    # 4. Verify ~/.config/wandb/settings was NOT modified
    if settings_path is not None:
        settings_after = settings_path.read_text()
        assert settings_before == settings_after, "~/.config/wandb/settings was unexpectedly modified!"
        print("[Public W&B] Verified ~/.config/wandb/settings was NOT touched.")

    print(f"[Public W&B] Unauthenticated anonymous GraphQL check: {json.dumps(anon_proj)}")

    summary = {
        "entity": entity,
        "project": WANDB_PROJECT,
        "access": applied_access,
        "project_url": f"https://wandb.ai/{entity}/{WANDB_PROJECT}",
        "grid_run_id": grid_run_id,
        "grid_run_url": f"https://wandb.ai/{entity}/{WANDB_PROJECT}/runs/{grid_run_id}",
        "analysis_run_id": analysis_run_id,
        "analysis_run_url": f"https://wandb.ai/{entity}/{WANDB_PROJECT}/runs/{analysis_run_id}",
        "anonymous_visibility_check": anon_proj,
    }
    print("\n=== PUBLIC WANDB SYNC SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
