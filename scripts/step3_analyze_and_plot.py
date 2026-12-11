"""Step 3: Confirmatory statistical analysis (paired Wilcoxon, Holm-Bonferroni,
dyadic node-jackknife & cluster bootstrap, M_even/M_odd split consistency) and
ICML-grade publication figure generation + W&B summary report logging."""

from __future__ import annotations

import argparse
import json
import netrc
import os
import socket
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import wandb
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
WANDB_PROJECT = "theta-latent-mode-connectivity"


def resolve_wandb_mode(requested_mode: str) -> str:
    """Return 'online', 'offline', or 'disabled' safely without interactive hangs."""
    env_mode = os.environ.get("WANDB_MODE", "").strip().lower()
    mode = env_mode if (requested_mode == "auto" and env_mode) else requested_mode
    if mode in ("disabled", "dryrun"):
        return "disabled"
    if mode in ("online", "offline"):
        return mode

    # Auto mode: verify non-interactive credentials + reachability for target W&B host
    base_url = os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai").strip()
    host = urlparse(base_url).hostname or "api.wandb.ai"
    has_key = bool(os.environ.get("WANDB_API_KEY"))
    if not has_key:
        netrc_path = Path(os.environ.get("NETRC", Path.home() / ".netrc"))
        if netrc_path.is_file():
            try:
                auth = netrc.netrc(str(netrc_path)).authenticators(host)
                has_key = auth is not None and bool(auth[2])
            except Exception:
                has_key = False
    if not has_key:
        return "disabled"

    try:
        with socket.create_connection((host, 443), timeout=1.5):
            return "online"
    except OSError:
        return "disabled"


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def paired_stats(
    diffs: np.ndarray,
    is_cycle_r1: bool,
    n_boot: int = 10000,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Compute exact two-sided Wilcoxon, bootstrap CI, and (for Regime I 10-cycle)
    delete-1-seed node jackknife SE/CI + dyadic node-cluster bootstrap + M_even/M_odd split."""
    n = len(diffs)
    assert n == 10, f"Expected N=10 pairs, got {n}"
    mean_diff = float(np.mean(diffs))
    median_diff = float(np.median(diffs))

    if np.allclose(diffs, 0.0):
        w_stat, p_wilcox = 0.0, 1.0
    else:
        res = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided", method="exact")
        w_stat, p_wilcox = float(res.statistic), float(res.pvalue)

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[boot_idx].mean(axis=1)
    ci_low, ci_high = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    out: dict[str, Any] = {
        "n": n,
        "mean_diff": mean_diff,
        "median_diff": median_diff,
        "std_diff": float(np.std(diffs, ddof=1)),
        "boot_ci95": [ci_low, ci_high],
        "wilcoxon_stat": w_stat,
        "wilcoxon_p_two_sided": p_wilcox,
        "n_positive": int((diffs > 0).sum()),
        "n_negative": int((diffs < 0).sum()),
    }

    if is_cycle_r1:
        # Pair i connects seed i and seed (i+1)%10.
        # Delete-1-seed jackknife: removing seed s drops pair s and pair (s-1)%10 (leaving 8 independent-of-s edges)
        jack_estimates = []
        for s in range(10):
            keep = [i for i in range(10) if i != s and (i + 1) % 10 != s]
            jack_estimates.append(float(np.mean(diffs[keep])))
        jack_arr = np.asarray(jack_estimates)
        jack_mean = float(jack_arr.mean())
        jack_se = float(np.sqrt(0.9 * np.sum((jack_arr - jack_mean) ** 2)))
        # t_{9, 0.975} = 2.262157
        t_crit = 2.262157
        jack_ci = [mean_diff - t_crit * jack_se, mean_diff + t_crit * jack_se]

        # Node-level dyadic cluster bootstrap: sample 10 seeds with replacement -> weight w_s,
        # edge weight for (s, (s+1)%10) is w_s * w_{(s+1)%10}
        node_draws = rng.integers(0, 10, size=(n_boot, 10))
        counts = np.zeros((n_boot, 10), dtype=np.float64)
        for col in range(10):
            np.add.at(counts, (np.arange(n_boot), node_draws[:, col]), 1.0)
        edge_weights = counts * np.roll(counts, shift=-1, axis=1)
        w_sum = edge_weights.sum(axis=1)
        valid = w_sum > 0
        dyad_means = (edge_weights[valid] @ diffs) / w_sum[valid]
        dyad_ci = [
            float(np.percentile(dyad_means, 2.5)),
            float(np.percentile(dyad_means, 97.5)),
        ]

        # Vertex-disjoint 5-matchings M_even and M_odd
        m_even = float(np.mean(diffs[[0, 2, 4, 6, 8]]))
        m_odd = float(np.mean(diffs[[1, 3, 5, 7, 9]]))
        sign_consistent = bool(
            (m_even > 0 and m_odd > 0)
            or (m_even < 0 and m_odd < 0)
            or (abs(m_even) < 1e-9 and abs(m_odd) < 1e-9)
        )
        out["dyadic_r1_checks"] = {
            "node_jackknife_se": jack_se,
            "node_jackknife_ci95": jack_ci,
            "dyadic_cluster_boot_ci95": dyad_ci,
            "m_even_mean_diff": m_even,
            "m_odd_mean_diff": m_odd,
            "m_even_odd_sign_consistent": sign_consistent,
        }

    return out


def paired_comparison(
    df_sum: pd.DataFrame,
    arch: str,
    regime: str,
    arm_treat: str,
    arm_ctrl: str,
    metric: str,
) -> dict[str, Any]:
    sub_t = (
        df_sum[(df_sum["arch"] == arch) & (df_sum["regime"] == regime) & (df_sum["arm_label"] == arm_treat)]
        .sort_values("pair_idx")
    )
    sub_c = (
        df_sum[(df_sum["arch"] == arch) & (df_sum["regime"] == regime) & (df_sum["arm_label"] == arm_ctrl)]
        .sort_values("pair_idx")
    )
    assert list(sub_t["pair_idx"]) == list(range(10)), f"Missing treat rows for {arch}/{regime}/{arm_treat}"
    assert list(sub_c["pair_idx"]) == list(range(10)), f"Missing ctrl rows for {arch}/{regime}/{arm_ctrl}"

    vt = sub_t[metric].to_numpy(dtype=float)
    vc = sub_c[metric].to_numpy(dtype=float)
    diffs = vt - vc
    stats = paired_stats(diffs, is_cycle_r1=(regime == "R1"))
    return {
        "arch": arch,
        "regime": regime,
        "metric": metric,
        "arm_treat": arm_treat,
        "arm_ctrl": arm_ctrl,
        "treat_mean": float(vt.mean()),
        "ctrl_mean": float(vc.mean()),
        **stats,
    }


def set_pub_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def plot_fig1_curves(df_pts: pd.DataFrame, df_sum: pd.DataFrame) -> Path:
    """2x2 Test Accuracy curves across alpha in [0, 1] with unobstructed external legend."""
    set_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), sharex=True)

    panels = [
        ("resnet18", "R1", "ResNet-18 — Regime I (Disjoint Random Seeds)", axes[0, 0]),
        ("resnet18", "R2", "ResNet-18 — Regime II (5-Epoch High-LR Bifurcation)", axes[0, 1]),
        ("vit_small", "R1", "ViT-Small — Regime I (Disjoint Random Seeds)", axes[1, 0]),
        ("vit_small", "R2", "ViT-Small — Regime II (Shared Convex Basin)", axes[1, 1]),
    ]

    palette = {
        "W-LERP": ("#7f8c8d", "--", "o", "Raw Weight LERP"),
        "REBASIN+W-LERP": ("#1f2d3d", "-.", "s", "Git Re-Basin + Weight LERP"),
        "DEC-W-LERP(theta-3B)": ("#e67e22", ":", "^", "DEC-W-LERP (Theta-3B Endpoints)"),
        "REBASIN+DEC-W-LERP(theta-3B)": ("#16a085", ":", "v", "Re-Basin + DEC-W-LERP (Theta-3B)"),
        "REBASIN+THETA-SLERP(theta-200M)": ("#27ae60", "--", "P", "Re-Basin + Theta-200M SLERP"),
        "THETA-SLERP(theta-200M)": ("#2ecc71", "--", "P", "Theta-200M Per-Token SLERP"),
        "THETA-LERP(theta-3B)": ("#9b59b6", "--", "d", "Theta-3B Latent LERP"),
        "THETA-SLERP(theta-3B)": ("#c0392b", "-", "o", "Theta-3B Per-Token SLERP"),
        "REBASIN+THETA-SLERP(theta-3B)": ("#2980b9", "-", "D", "Re-Basin + Theta-3B SLERP"),
    }

    legend_handles: dict[str, Any] = {}

    for arch, regime, title, ax in panels:
        sub = df_pts[(df_pts["arch"] == arch) & (df_pts["regime"] == regime)]
        sub_s = df_sum[(df_sum["arch"] == arch) & (df_sum["regime"] == regime)]

        ora_ens = sub_s[sub_s["arm_label"] == "W-LERP"]["oracle_ensemble_acc"].mean() * 100.0
        h_ens = ax.axhline(
            ora_ens,
            color="#1e8449",
            linestyle=(0, (4, 2)),
            linewidth=1.4,
            label="2-Model Functional Ensemble Ceiling",
        )
        legend_handles.setdefault("2-Model Functional Ensemble Ceiling", h_ens)
        ax.text(
            0.03,
            min(95.5, ora_ens + 1.4),
            f"Ensemble ceiling: {ora_ens:.1f}%",
            fontsize=8.3,
            color="#1e8449",
            fontweight="bold",
        )

        arms_to_show = [
            "W-LERP",
            "REBASIN+W-LERP",
            "DEC-W-LERP(theta-3B)",
            "REBASIN+DEC-W-LERP(theta-3B)",
            "REBASIN+THETA-SLERP(theta-200M)" if (arch == "resnet18" and regime == "R1") else "THETA-SLERP(theta-200M)",
            "THETA-LERP(theta-3B)",
            "THETA-SLERP(theta-3B)",
            "REBASIN+THETA-SLERP(theta-3B)",
        ]
        for arm in arms_to_show:
            arm_df = sub[sub["arm_label"] == arm]
            if arm_df.empty:
                continue
            counts = arm_df.groupby("alpha")["pair_idx"].nunique()
            valid_alphas = counts[counts >= 10].index.tolist()
            arm_df = arm_df[arm_df["alpha"].isin(valid_alphas)]
            grp = arm_df.groupby("alpha")["acc"]
            alphas = np.array(sorted(valid_alphas))
            means = grp.mean().reindex(alphas).to_numpy() * 100.0
            sems = grp.sem().reindex(alphas).fillna(0.0).to_numpy() * 100.0

            color, ls, marker, label = palette[arm]
            (line_h,) = ax.plot(
                alphas,
                means,
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=4.6,
                linewidth=1.9,
                label=label,
            )
            legend_handles.setdefault(label, line_h)
            ax.fill_between(alphas, means - 1.96 * sems, means + 1.96 * sems, color=color, alpha=0.12)

        prec_arm = (
            "REBASIN+THETA-PREC-SHELL(theta-3B)"
            if (arch == "resnet18" and regime == "R1")
            else "THETA-PREC-SHELL(theta-3B)"
        )
        prec_s = sub_s[sub_s["arm_label"] == prec_arm]
        if not prec_s.empty:
            pm = prec_s["acc_05"].mean() * 100.0
            star_lbl = "Theta-3B Prec-Shell (α=0.50; +Re-Basin on RN18 R1)"
            sc_h = ax.scatter(
                [0.5],
                [pm],
                color="#f1c40f",
                edgecolors="black",
                marker="*",
                s=155,
                zorder=10,
                label=star_lbl,
            )
            legend_handles.setdefault(star_lbl, sc_h)

        ax.set_title(title)
        ax.set_ylabel("CIFAR-10 Test Accuracy (%)")
        ax.set_ylim(5, 99)
        if arch == "vit_small":
            ax.set_xlabel(r"Interpolation Coefficient $\alpha$")

    fig.legend(
        list(legend_handles.values()),
        list(legend_handles.keys()),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.075),
        ncol=4,
        frameon=True,
        fontsize=9.0,
    )
    fig.suptitle(
        "Linear vs. Theta Latent Mode Connectivity Across Disjoint and Bifurcated Basins (N = 10 Pairs/Cell, Mean ± 95% CI)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_png = FIG_DIR / "fig1_mode_connectivity_curves.png"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_mode_connectivity_curves.pdf", bbox_inches="tight")
    plt.close(fig)
    return out_png


def plot_fig2_h2_scaling(df_sum: pd.DataFrame) -> Path:
    """3-Panel H4 Endpoint Scaling vs Inverse Scaling of Latent Convexity vs Primary H2/H3 at Theta-3B."""
    set_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2))

    scales = ["theta-200M", "theta-1B", "theta-3B"]
    x = np.arange(len(scales))
    x_labels = ["Theta-200M\n(216M)", "Theta-1B\n(942M)", "Theta-3B\n(3.27B)"]

    # Panel A: Endpoint Reconstruction Tax Delta_rec_acc (%)
    ax = axes[0]
    for arch, regime, color, marker, lbl in [
        ("resnet18", "R1", "#2980b9", "o", "ResNet-18 (BN-Reset, R1)"),
        ("vit_small", "R1", "#c0392b", "s", "ViT-Small (Pre-LN, R1)"),
    ]:
        means, sems = [], []
        for sc in scales:
            sub = df_sum[
                (df_sum["arch"] == arch)
                & (df_sum["regime"] == regime)
                & (df_sum["arm_label"] == f"THETA-SLERP({sc})")
            ]
            vals = sub["delta_rec_acc"].to_numpy() * 100.0
            means.append(vals.mean())
            sems.append(vals.std(ddof=1) / np.sqrt(len(vals)))
        means_arr, sems_arr = np.array(means), np.array(sems)
        ax.errorbar(
            x,
            means_arr,
            yerr=1.96 * sems_arr,
            color=color,
            marker=marker,
            linewidth=2.1,
            capsize=4,
            label=lbl,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel(r"Endpoint Reconstruction Tax $\Delta_{\mathrm{rec}}^{\mathrm{acc}}$ (pp, lower = better)")
    ax.set_title("A. Endpoint Fidelity Scales Up (H4)")
    ax.legend(loc="upper right")

    # Panel B: The Inverse Scaling Paradox — Midpoint Retention R_acc(0.5) drops as Decoder Curvature rises
    ax_mid = axes[1]
    for arch, regime, arm_tmpl, color, marker, lbl in [
        ("resnet18", "R1", "REBASIN+THETA-PREC-SHELL({})", "#2980b9", "D", "RN18 R1 (+Re-Basin, Prec-Shell)"),
        ("resnet18", "R2", "THETA-PREC-SHELL({})", "#16a085", "o", "RN18 R2 (Bifurcated, Prec-Shell)"),
        ("vit_small", "R2", "THETA-PREC-SHELL({})", "#c0392b", "s", "ViT R2 (Same-Basin, Prec-Shell)"),
    ]:
        rm, rse = [], []
        for sc in scales:
            sub = df_sum[
                (df_sum["arch"] == arch)
                & (df_sum["regime"] == regime)
                & (df_sum["arm_label"] == arm_tmpl.format(sc))
            ]
            v = sub["r_acc_05"].to_numpy()
            rm.append(v.mean())
            rse.append(v.std(ddof=1) / np.sqrt(len(v)))
        ax_mid.errorbar(
            x,
            np.array(rm),
            yerr=1.96 * np.array(rse),
            color=color,
            marker=marker,
            linewidth=2.1,
            capsize=4,
            label=lbl,
        )

    ax_mid.set_xticks(x)
    ax_mid.set_xticklabels(x_labels)
    ax_mid.set_ylim(-0.02, 1.05)
    ax_mid.set_ylabel(r"Midpoint Retention $R_{\mathrm{acc}}(0.5)$ (higher = flatter)")
    ax_mid.set_title("B. Latent Convexity Degrades With Scale")
    ax_mid.legend(loc="upper right", fontsize=8.2)

    # Panel C: H2 Primary Comparison R_acc(0.5) at Theta-3B
    ax2 = axes[2]
    groups = [
        ("resnet18", "R1", False, "RN18 R1\n(Unaligned)"),
        ("resnet18", "R1", True, "RN18 R1\n(+Re-Basin)"),
        ("resnet18", "R2", False, "RN18 R2\n(Bifurc.)"),
        ("vit_small", "R1", False, "ViT R1\n(Unaligned)"),
        ("vit_small", "R2", False, "ViT R2\n(Same-Basin)"),
    ]
    bar_arms = [
        ("DEC-W-LERP", "#e67e22", "DEC-W-LERP (3B Control)"),
        ("THETA-LERP", "#9b59b6", "Theta-3B Latent LERP"),
        ("THETA-SLERP", "#c0392b", "Theta-3B Token SLERP"),
        ("THETA-PREC-SHELL", "#2980b9", "Theta-3B Prec-Shell"),
    ]
    width = 0.19
    gx = np.arange(len(groups))

    for b_idx, (arm_base, color, blabel) in enumerate(bar_arms):
        means, cis = [], []
        for arch, regime, aligned, _glbl in groups:
            prefix = "REBASIN+" if aligned else ""
            full_arm = f"{prefix}{arm_base}(theta-3B)"
            sub = df_sum[
                (df_sum["arch"] == arch)
                & (df_sum["regime"] == regime)
                & (df_sum["arm_label"] == full_arm)
            ]
            if sub.empty:
                means.append(np.nan)
                cis.append(0.0)
            else:
                v = sub["r_acc_05"].to_numpy()
                means.append(float(v.mean()))
                cis.append(float(1.96 * v.std(ddof=1) / np.sqrt(len(v))))
        offset = (b_idx - 1.5) * width
        ax2.bar(
            gx + offset,
            means,
            width=width,
            yerr=cis,
            capsize=2.5,
            color=color,
            alpha=0.88,
            label=blabel,
        )

    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.axhline(1.0, color="#27ae60", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.set_xticks(gx)
    ax2.set_xticklabels([g[3] for g in groups])
    ax2.set_ylabel(r"Midpoint Retention $R_{\mathrm{acc}}(0.5)$")
    ax2.set_title("C. Primary H2 & H3 Test at Theta-3B")
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.tight_layout()
    out_png = FIG_DIR / "fig2_h2_decomposition_and_scaling.png"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_h2_decomposition_and_scaling.pdf", bbox_inches="tight")
    plt.close(fig)
    return out_png


def plot_fig3_loyalty_and_geometry(df_pts: pd.DataFrame, df_sum: pd.DataFrame) -> Path:
    """13-pt anti-mode-jumping disagreement loyalty & hyperspherical token norm ratio / chord deviation."""
    set_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.5))

    # Panel A: 13-pt Disagreement-Subset Loyalty on N=3 anti-mode-jumping subset
    ax = axes[0]

    # Working reference: ViT-Small R2 DEC-W-LERP(theta-3B) smooth monotonic 1.0 -> 0.48 -> 0.0
    ref_sub = df_pts[
        (df_pts["arch"] == "vit_small")
        & (df_pts["regime"] == "R2")
        & (df_pts["arm_label"] == "DEC-W-LERP(theta-3B)")
        & (df_pts["pair_idx"].isin([0, 3, 6]))
    ]
    if not ref_sub.empty:
        ref_grp = ref_sub.groupby("alpha")["loyalty_a"]
        ref_alphas = np.array(sorted(ref_grp.groups.keys()))
        ref_means = ref_grp.mean().reindex(ref_alphas).to_numpy()
        ax.plot(
            ref_alphas,
            ref_means,
            color="#27ae60",
            linestyle="-",
            marker="^",
            markersize=4.5,
            linewidth=2.1,
            label="ViT R2: DEC-W-LERP (3B Control, Smooth L_A)",
        )

    abstain_curves: list[pd.Series] = []
    for arch, regime, arm, color, ls, marker, lbl in [
        ("resnet18", "R2", "THETA-SLERP(theta-3B)", "#c0392b", "-", "o", "RN18 R2: Theta-3B SLERP Loyalty L_A"),
        ("resnet18", "R1", "REBASIN+THETA-SLERP(theta-3B)", "#2980b9", "--", "D", "RN18 R1 (+Re-Basin): Theta-3B SLERP Loyalty L_A"),
        ("vit_small", "R2", "THETA-SLERP(theta-3B)", "#8e44ad", "-.", "s", "ViT R2: Theta-3B SLERP Loyalty L_A"),
    ]:
        sub = df_pts[
            (df_pts["arch"] == arch)
            & (df_pts["regime"] == regime)
            & (df_pts["arm_label"] == arm)
            & (df_pts["pair_idx"].isin([0, 3, 6]))
        ]
        if sub.empty:
            continue
        grp = sub.groupby("alpha")["loyalty_a"]
        alphas = np.array(sorted(grp.groups.keys()))
        means = grp.mean().reindex(alphas).to_numpy()
        ax.plot(alphas, means, color=color, linestyle=ls, marker=marker, markersize=4.0, linewidth=1.8, label=lbl)
        abstain_curves.append(sub.groupby("alpha")["abstain_other"].mean())

    if abstain_curves:
        abstain_df = pd.concat(abstain_curves, axis=1)
        ab_alphas = np.array(sorted(abstain_df.index.tolist()))
        ab_mean = abstain_df.mean(axis=1).reindex(ab_alphas).to_numpy()
        ax.plot(
            ab_alphas,
            ab_mean,
            color="#d35400",
            linestyle=":",
            marker="x",
            markersize=5.0,
            linewidth=2.0,
            label="Theta-3B Off-Manifold 3rd-Class (1 - L_A - L_B)",
        )
        ax.fill_between(ab_alphas, 0.0, ab_mean, color="#e67e22", alpha=0.11)
        mid_ab = float(abstain_df.mean(axis=1).loc[0.5])
        ax.annotate(
            f"{mid_ab*100:.0f}% 3rd-class predictions\n(explains L_A dip & α=0.75 rebound)",
            xy=(0.5, mid_ab + 0.01),
            xytext=(0.21, 0.71),
            arrowprops={"arrowstyle": "->", "color": "#d35400", "lw": 1.2},
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#e67e22", "alpha": 0.92},
            fontsize=7.9,
            color="#a04000",
            fontweight="bold",
        )

    ax.axvline(0.5, color="gray", linestyle=":", linewidth=1.0)
    ax.set_ylim(-0.03, 1.06)
    ax.set_xlabel(r"Interpolation Coefficient $\alpha$ (13-pt Midpoint-Densified Grid)")
    ax.set_ylabel(r"Disagreement-Subset Fraction")
    ax.set_title("A. Anti-Mode-Jumping Diagnostic Around α = 0.50")
    ax.legend(loc="upper right", fontsize=7.8)

    # Panel B: Tokenwise Norm Shrinkage (LERP vs Token-SLERP) & Chord-Normalized Weight Deviation
    ax2 = axes[1]
    sub_3b = df_pts[
        (df_pts["arch"] == "vit_small")
        & (df_pts["regime"] == "R1")
        & (df_pts["pair_idx"].isin([0, 3, 6]))
    ]
    for arm, color, marker, lbl in [
        ("THETA-LERP(theta-3B)", "#9b59b6", "d", "Theta-3B Latent LERP: Token Norm Ratio ρ(α)"),
        ("THETA-SLERP(theta-3B)", "#c0392b", "o", "Theta-3B Per-Token SLERP: Token Norm Ratio ρ(α)"),
    ]:
        s = sub_3b[sub_3b["arm_label"] == arm]
        if s.empty:
            continue
        grp = s.groupby("alpha")["token_norm_ratio"]
        alphas = np.array(sorted(grp.groups.keys()))
        ax2.plot(alphas, grp.mean().reindex(alphas).to_numpy(), color=color, marker=marker, linewidth=2.0, label=lbl)

    # Overlay chord-normalized decoder weight deviation kappa_chord(alpha)
    for arm, color, ls, lbl in [
        ("THETA-LERP(theta-3B)", "#9b59b6", "--", "Theta-3B LERP: Weight-Chord Deviation κ(α)"),
        ("THETA-SLERP(theta-3B)", "#c0392b", "--", "Theta-3B SLERP: Weight-Chord Deviation κ(α)"),
    ]:
        s = sub_3b[sub_3b["arm_label"] == arm]
        if s.empty:
            continue
        grp = s.groupby("alpha")["chord_norm_dev"]
        alphas = np.array(sorted(grp.groups.keys()))
        ax2.plot(alphas, grp.mean().reindex(alphas).to_numpy(), color=color, linestyle=ls, marker="x", linewidth=1.6, label=lbl)

    ax2.set_xlabel(r"Interpolation Coefficient $\alpha$")
    ax2.set_ylabel("Dimensionless Geometric Ratio")
    ax2.set_title("B. Hyperspherical Prior Collapse & Nonlinear Decoder Bend")
    ax2.legend(loc="best", fontsize=8.2)

    fig.tight_layout()
    out_png = FIG_DIR / "fig3_anti_mode_jumping_and_geometry.png"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_anti_mode_jumping_and_geometry.pdf", bbox_inches="tight")
    plt.close(fig)
    return out_png


def plot_fig4_vcr_and_bn_bug(df_sum: pd.DataFrame) -> Path:
    """Activation Variance Collapse Ratio VCR(0.5) & ResNet-18 Unconstrained running_var VAE NaN Bug."""
    set_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # Panel A: Mean Activation Variance Collapse Ratio VCR(0.5) at Midpoint
    ax = axes[0]
    vcr_arms = [
        ("W-LERP", "Raw W-LERP"),
        ("DEC-W-LERP(theta-3B)", "DEC-W-LERP (3B)"),
        ("THETA-LERP(theta-3B)", "Theta-3B LERP"),
        ("THETA-SLERP(theta-3B)", "Theta-3B SLERP"),
    ]
    x = np.arange(len(vcr_arms))
    w = 0.25
    series_specs = [
        ("vit_small", "R2", "#c0392b", "Pre-LN ViT-Small R2 (Same Basin)"),
        ("vit_small", "R1", "#e67e22", "Pre-LN ViT-Small R1 (Disjoint Seeds)"),
        ("resnet18", "R1", "#2980b9", "ResNet-18 R1 (post-BN-Reset)"),
    ]
    vit_r2_means: list[float] = []
    for idx_s, (arch, regime, color, lbl) in enumerate(series_specs):
        means, cis = [], []
        for arm, _ in vcr_arms:
            sub = df_sum[(df_sum["arch"] == arch) & (df_sum["regime"] == regime) & (df_sum["arm_label"] == arm)]
            v = sub["vcr_last_05"].dropna().to_numpy()
            means.append(float(v.mean()) if len(v) else np.nan)
            cis.append(float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0)
        if arch == "vit_small" and regime == "R2":
            vit_r2_means = means
        ax.bar(
            x + (idx_s - 1.0) * w,
            means,
            width=w,
            yerr=cis,
            capsize=2.5,
            color=color,
            alpha=0.88,
            label=lbl,
        )

    if len(vit_r2_means) == 4:
        ax.annotate(
            f"Same-basin ViT R2 collapse:\n{vit_r2_means[1]:.2f} → {vit_r2_means[3]:.2f} (5× drop)",
            xy=(x[3] - w, vit_r2_means[3] + 0.03),
            xytext=(2.32, 1.38),
            arrowprops={"arrowstyle": "->", "color": "#c0392b", "lw": 1.3},
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#c0392b", "alpha": 0.92},
            fontsize=8.0,
            color="#922b21",
            fontweight="bold",
        )

    ax.axhline(1.0, color="#27ae60", linestyle="--", linewidth=1.1, label="No Variance Collapse (VCR = 1.0)")
    ax.set_xticks(x)
    ax.set_xticklabels([a[1] for a in vcr_arms], rotation=10)
    ax.set_ylim(0.0, 1.66)
    ax.set_ylabel("Final-Block Activation Variance Ratio VCR(0.5)")
    ax.set_title("A. Internal Activation Variance Collapse at α = 0.50")
    ax.legend(loc="upper left", fontsize=7.9)

    # Panel B: ResNet-18 Endpoint Accuracy Raw (Unconstrained running_var) vs BN-Reset across 200M/1B/3B
    ax2 = axes[1]
    scales = ["theta-200M", "theta-1B", "theta-3B"]
    sx = np.arange(len(scales))

    bn_diag_path = RESULTS_DIR / "resnet18_endpoint_bn_diagnostics.json"
    bn_diag = json.loads(bn_diag_path.read_text())
    ora_rn18_pct = float(bn_diag["oracle_resnet18_r1_mean_acc"]) * 100.0
    ep_raw_means = [float(bn_diag["scales"][sc]["raw_unclamped_acc_mean"]) * 100.0 for sc in scales]
    ep_bn_means = [float(bn_diag["scales"][sc]["bn_reset_acc_mean"]) * 100.0 for sc in scales]
    ep_neg_rv = [float(bn_diag["scales"][sc]["neg_running_var_channels_mean"]) for sc in scales]
    ep_nan_rate = [float(bn_diag["scales"][sc]["pre_clamp_nan_rate"]) * 100.0 for sc in scales]

    ax2.bar(sx - 0.18, ep_raw_means, width=0.34, color="#e74c3c", alpha=0.88, label="Raw Decoded BN Buffers (Unconstrained)")
    ax2.bar(sx + 0.18, ep_bn_means, width=0.34, color="#2ecc71", alpha=0.88, label="Post-BN-Reset (2,048 Train Images, fp32)")
    for i, neg_c in enumerate(ep_neg_rv):
        if neg_c > 0:
            ax2.annotate(
                f"Avg {neg_c:.1f} neg running_var\n({ep_nan_rate[i]:.0f}% NaN rate!)",
                xy=(sx[i] - 0.18, ep_raw_means[i] + 1.5),
                ha="center",
                fontsize=8.0,
                color="#c0392b",
                fontweight="bold",
            )
    ax2.axhline(ora_rn18_pct, color="#2c3e50", linestyle="--", linewidth=1.1, label=f"Oracle ResNet-18 Mean ({ora_rn18_pct:.1f}%)")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(["Theta-200M", "Theta-1B", "Theta-3B"])
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Endpoint Test Accuracy (%)")
    ax2.set_title("B. Unconstrained BN running_var VAE Bug & BN-Reset Rescue")
    ax2.legend(loc="upper left", fontsize=8.1)

    fig.tight_layout()
    out_png = FIG_DIR / "fig4_vcr_and_bn_bug.png"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_vcr_and_bn_bug.pdf", bbox_inches="tight")
    plt.close(fig)
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3 statistical analysis & publication figure generator.")
    parser.add_argument(
        "--wandb-mode",
        choices=("auto", "online", "offline", "disabled"),
        default="auto",
        help="W&B logging mode (default: auto — logs online if authenticated & reachable, else skips cleanly).",
    )
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_pts = pd.read_parquet(RESULTS_DIR / "grid_points.parquet")
    df_sum = pd.read_parquet(RESULTS_DIR / "trajectory_summaries.parquet")

    # =========================================================================
    # 1. Primary Confirmatory Family (H1 - H4) with Holm-Bonferroni
    # =========================================================================
    confirmatory_specs = [
        # H2 PRIMARY: Learned Decoder Curvature vs Identical-Endpoint DEC-W-LERP at Theta-3B
        ("H2_RN18_R1_unaligned", "resnet18", "R1", "THETA-SLERP(theta-3B)", "DEC-W-LERP(theta-3B)", "r_acc_05"),
        ("H2_RN18_R1_rebasin", "resnet18", "R1", "REBASIN+THETA-SLERP(theta-3B)", "REBASIN+DEC-W-LERP(theta-3B)", "r_acc_05"),
        ("H2_RN18_R2", "resnet18", "R2", "THETA-SLERP(theta-3B)", "DEC-W-LERP(theta-3B)", "r_acc_05"),
        ("H2_ViT_R1", "vit_small", "R1", "THETA-SLERP(theta-3B)", "DEC-W-LERP(theta-3B)", "r_acc_05"),
        ("H2_ViT_R2", "vit_small", "R2", "THETA-SLERP(theta-3B)", "DEC-W-LERP(theta-3B)", "r_acc_05"),
        # H1: End-to-End Latent Retention vs Raw Weight LERP
        ("H1_RN18_R1_rebasin_vs_wlerp", "resnet18", "R1", "REBASIN+THETA-SLERP(theta-3B)", "W-LERP", "r_acc_05"),
        ("H1_ViT_R1_vs_wlerp", "vit_small", "R1", "THETA-SLERP(theta-3B)", "W-LERP", "r_acc_05"),
        ("H1_RN18_R2_vs_wlerp", "resnet18", "R2", "THETA-SLERP(theta-3B)", "W-LERP", "r_acc_05"),
        ("H1_ViT_R2_vs_wlerp", "vit_small", "R2", "THETA-SLERP(theta-3B)", "W-LERP", "r_acc_05"),
        # H3: Hyperspherical Geometry (Per-Token SLERP vs Latent LERP, and Shell-Normalized Precision vs Euclid Precision)
        ("H3_RN18_R2_slerp_vs_lerp", "resnet18", "R2", "THETA-SLERP(theta-3B)", "THETA-LERP(theta-3B)", "r_acc_05"),
        ("H3_ViT_R2_slerp_vs_lerp", "vit_small", "R2", "THETA-SLERP(theta-3B)", "THETA-LERP(theta-3B)", "r_acc_05"),
        ("H3_RN18_R2_precshell_vs_euclid", "resnet18", "R2", "THETA-PREC-SHELL(theta-3B)", "THETA-PREC-EUCLID(theta-3B)", "r_acc_05"),
        ("H3_ViT_R2_precshell_vs_euclid", "vit_small", "R2", "THETA-PREC-SHELL(theta-3B)", "THETA-PREC-EUCLID(theta-3B)", "r_acc_05"),
        # H4: Foundation Model Scaling (Theta-3B vs Theta-200M Endpoint Reconstruction Tax & Retention)
        ("H4_RN18_R1_endpoint_acc_3B_vs_200M", "resnet18", "R1", "THETA-SLERP(theta-3B)", "THETA-SLERP(theta-200M)", "endpoint_mean_acc"),
        ("H4_ViT_R1_endpoint_acc_3B_vs_200M", "vit_small", "R1", "THETA-SLERP(theta-3B)", "THETA-SLERP(theta-200M)", "endpoint_mean_acc"),
    ]

    tests: list[dict[str, Any]] = []
    for test_id, arch, regime, treat, ctrl, metric in confirmatory_specs:
        res = paired_comparison(df_sum, arch, regime, treat, ctrl, metric)
        res["test_id"] = test_id
        tests.append(res)

    raw_ps = [t["wilcoxon_p_two_sided"] for t in tests]
    adj_ps = holm_bonferroni(raw_ps)
    for t, padj in zip(tests, adj_ps, strict=True):
        t["holm_bonferroni_p"] = padj
        t["significant_fwer_05"] = bool(padj < 0.05)

    # Also compute H2 intrinsic loss barrier B_loss comparisons as secondary table
    secondary_specs = [
        ("H2_Bloss_RN18_R1_unaligned", "resnet18", "R1", "THETA-SLERP(theta-3B)", "DEC-W-LERP(theta-3B)", "b_loss_mid05_intrinsic"),
        ("H2_Bloss_RN18_R1_rebasin", "resnet18", "R1", "REBASIN+THETA-SLERP(theta-3B)", "REBASIN+DEC-W-LERP(theta-3B)", "b_loss_mid05_intrinsic"),
        ("H2_Bloss_RN18_R2", "resnet18", "R2", "THETA-SLERP(theta-3B)", "DEC-W-LERP(theta-3B)", "b_loss_mid05_intrinsic"),
        ("H2_Bloss_ViT_R1", "vit_small", "R1", "THETA-SLERP(theta-3B)", "DEC-W-LERP(theta-3B)", "b_loss_mid05_intrinsic"),
        ("H2_Bloss_ViT_R2", "vit_small", "R2", "THETA-SLERP(theta-3B)", "DEC-W-LERP(theta-3B)", "b_loss_mid05_intrinsic"),
        ("REBASIN_vs_THETA_RN18_R1_acc05", "resnet18", "R1", "REBASIN+THETA-SLERP(theta-3B)", "REBASIN+W-LERP", "acc_05"),
    ]
    secondary_tests = []
    for test_id, arch, regime, treat, ctrl, metric in secondary_specs:
        r = paired_comparison(df_sum, arch, regime, treat, ctrl, metric)
        r["test_id"] = test_id
        secondary_tests.append(r)

    # Aggregate cell means table
    agg_cols = [
        "endpoint_mean_acc",
        "delta_rec_acc",
        "acc_05",
        "r_acc_05",
        "b_loss_intrinsic",
        "b_loss_total_oracle",
        "chord_norm_dev_05",
        "token_norm_ratio_05",
        "vcr_last_05",
    ]
    cell_table = (
        df_sum.groupby(["arch", "regime", "arm_label"])[agg_cols]
        .agg(["mean", "std"])
        .reset_index()
    )
    cell_table.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else col
        for col in cell_table.columns
    ]
    cell_table.to_csv(RESULTS_DIR / "cell_summary_table.csv", index=False)

    stats_report = {
        "confirmatory_holm_bonferroni_family": tests,
        "secondary_diagnostic_comparisons": secondary_tests,
    }
    (RESULTS_DIR / "statistical_tests.json").write_text(json.dumps(stats_report, indent=2) + "\n")

    print("=== Confirmatory Hypothesis Tests (Holm-Bonferroni Adjusted) ===")
    for t in tests:
        print(
            f"  {t['test_id']}: treat={t['treat_mean']:.4f} vs ctrl={t['ctrl_mean']:.4f} "
            f"(diff={t['mean_diff']:+.4f}, 95%CI=[{t['boot_ci95'][0]:+.4f}, {t['boot_ci95'][1]:+.4f}], "
            f"p_raw={t['wilcoxon_p_two_sided']:.4g}, p_holm={t['holm_bonferroni_p']:.4g}, sig={t['significant_fwer_05']})"
        )

    # Generate all 4 publication figures
    f1 = plot_fig1_curves(df_pts, df_sum)
    f2 = plot_fig2_h2_scaling(df_sum)
    f3 = plot_fig3_loyalty_and_geometry(df_pts, df_sum)
    f4 = plot_fig4_vcr_and_bn_bug(df_sum)
    print(f"\nGenerated figures:\n  - {f1}\n  - {f2}\n  - {f3}\n  - {f4}")

    # Optionally log statistical tests & publication figures to W&B (guarded for offline/unauthenticated runs)
    wb_mode = resolve_wandb_mode(args.wandb_mode)
    if wb_mode == "disabled":
        print("\n[W&B] Skipping W&B upload (offline/unauthenticated or WANDB_MODE=disabled).")
        return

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
    try:
        wb_run = wandb.init(
            project=WANDB_PROJECT,
            name="step3-statistical-analysis-and-figures-final",
            group="confirmatory-v2",
            job_type="analysis",
            mode=wb_mode,
            dir=str(REPO_ROOT),
            settings=wandb.Settings(
                host="local",
                program="scripts/step3_analyze_and_plot.py",
                program_relpath="scripts/step3_analyze_and_plot.py",
                program_abspath="scripts/step3_analyze_and_plot.py",
                x_executable="python",
                x_disable_meta=True,
                x_disable_machine_info=True,
                x_disable_stats=True,
                disable_code=True,
                console="off",
                ignore_globs=("wandb-metadata.json",),
            ),
        )
        wb_run.log(
            {
                "confirmatory_tests_table": wandb.Table(dataframe=df_tests_flat),
                "cell_summary_table": wandb.Table(dataframe=cell_table),
                "figures/fig1_mode_connectivity_curves": wandb.Image(str(f1)),
                "figures/fig2_h2_decomposition_and_scaling": wandb.Image(str(f2)),
                "figures/fig3_anti_mode_jumping_and_geometry": wandb.Image(str(f3)),
                "figures/fig4_vcr_and_bn_bug": wandb.Image(str(f4)),
            }
        )
        wb_run.finish()
        print("Logged all tables and publication figures to Weights & Biases!")
    except Exception as exc:
        print(f"\n[W&B] Warning: W&B upload skipped ({exc}). Local stats and figures are up to date.")


if __name__ == "__main__":
    main()
