"""Build a uniform 4-slide 16:10 widescreen PDF carousel (`results/figures/linkedin_carousel.pdf`)
optimized for LinkedIn's native swipeable document viewer (zero aspect-ratio jumping)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "results" / "figures"

SLIDES = [
    {
        "num": "1 / 4",
        "title": "Does Theta-3B's Latent Space Linearize Neural Mode Connectivity?",
        "subtitle": (
            "780 trajectories on held-out ResNet-18 & ViT-Small: Git Re-Basin bridges disjoint seeds (81.5%), "
            "while Theta-3B latent chords carve steep barriers even inside a single convex basin."
        ),
        "img": "fig1_mode_connectivity_curves.png",
    },
    {
        "num": "2 / 4",
        "title": "The Reconstruction–Convexity Scaling Paradox (200M → 1B → 3B)",
        "subtitle": (
            "Scaling 15× boosts unseen ViT-Small zero-shot reconstruction by +41.1 pp (p_Holm = 0.029), "
            "but sharpens decoder curvature—dropping aligned midpoint retention from 78.2% (200M) to 19.9% (3B)."
        ),
        "img": "fig2_h2_decomposition_and_scaling.png",
    },
    {
        "num": "3 / 4",
        "title": "Why Midpoints Collapse: Smooth 3rd-Class Diversion & Decoder Bend",
        "subtitle": (
            "13-pt densified α-grid rules out step-function mode-jumping: ~64% of disagreement inputs divert smoothly "
            "into off-manifold 3rd classes at α = 0.50 as weight-chord bend κ(α) exceeds 1.0."
        ),
        "img": "fig3_anti_mode_jumping_and_geometry.png",
    },
    {
        "num": "4 / 4",
        "title": "5× ViT Variance Collapse & A 0.2s Fix for ConvNet NaN Inference",
        "subtitle": (
            "Same-basin ViT final-block variance drops 0.90 → 0.18 at α = 0.50. On ResNet-18, negative decoded "
            "BatchNorm running_var (−0.016) triggers NaN (10.1% acc); fp32 BN-Reset restores 87.3%."
        ),
        "img": "fig4_vcr_and_bn_bug.png",
    },
]


def render_slide(slide: dict[str, str], dpi: int = 300) -> plt.Figure:
    fig = plt.figure(figsize=(16, 10), dpi=dpi, facecolor="#ffffff")
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    bg_ax.axis("off")

    # Top dark navy header bar
    bg_ax.add_patch(
        patches.Rectangle((0.0, 0.855), 1.0, 0.145, facecolor="#0f172a", edgecolor="none")
    )
    # Accent gold rule under header
    bg_ax.add_patch(
        patches.Rectangle((0.0, 0.850), 1.0, 0.005, facecolor="#f59e0b", edgecolor="none")
    )
    # Slide counter badge
    bg_ax.add_patch(
        patches.FancyBboxPatch(
            (0.032, 0.942),
            0.082,
            0.036,
            boxstyle="round,pad=0.006,rounding_size=0.01",
            facecolor="#1e293b",
            edgecolor="#f59e0b",
            linewidth=1.2,
        )
    )
    bg_ax.text(
        0.073,
        0.960,
        f"SLIDE {slide['num']}",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#fbbf24",
    )
    bg_ax.text(
        0.968,
        0.960,
        "WEIGHT-SPACE FOUNDATION MODEL BENCHMARK",
        ha="right",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color="#94a3b8",
    )

    # Headline & 1-2 line subtitle
    bg_ax.text(
        0.032,
        0.912,
        slide["title"],
        ha="left",
        va="center",
        fontsize=19.5,
        fontweight="bold",
        color="#f8fafc",
    )
    bg_ax.text(
        0.032,
        0.873,
        slide["subtitle"],
        ha="left",
        va="center",
        fontsize=9.9,
        color="#cbd5e1",
    )

    # Subtle bottom footer bar
    bg_ax.add_patch(
        patches.Rectangle((0.0, 0.0), 1.0, 0.045, facecolor="#f8fafc", edgecolor="none")
    )
    bg_ax.plot([0.0, 1.0], [0.045, 0.045], color="#e2e8f0", linewidth=1.0)
    bg_ax.text(
        0.032,
        0.022,
        "Code & Raw Parquet Data: github.com/Lucabos-ai/theta-mode-connectivity",
        ha="left",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color="#334155",
    )
    bg_ax.text(
        0.968,
        0.022,
        "Pre-Registered N = 10 Pairs/Cell  •  5,608 CIFAR-10 Evaluations  •  Holm–Bonferroni FWER ≤ 0.05  •  Logged in W&B",
        ha="right",
        va="center",
        fontsize=10.0,
        color="#475569",
    )

    # Center figure image preserving exact aspect ratio inside [0.025, 0.060, 0.950, 0.772]
    img_arr = mpimg.imread(FIG_DIR / slide["img"])
    img_h, img_w = img_arr.shape[0], img_arr.shape[1]
    img_aspect = img_w / float(img_h)

    box_x, box_y, box_w, box_h = 0.025, 0.062, 0.950, 0.770
    # Convert normalized box aspect to physical inches (16 x 10)
    box_phys_aspect = (box_w * 16.0) / (box_h * 10.0)
    if img_aspect > box_phys_aspect:
        final_w = box_w
        final_h = (box_w * 16.0 / img_aspect) / 10.0
    else:
        final_h = box_h
        final_w = (box_h * 10.0 * img_aspect) / 16.0

    ax_x = box_x + 0.5 * (box_w - final_w)
    ax_y = box_y + 0.5 * (box_h - final_h)
    img_ax = fig.add_axes([ax_x, ax_y, final_w, final_h])
    img_ax.imshow(img_arr, interpolation="lanczos")
    img_ax.axis("off")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 4-slide LinkedIn PDF carousel.")
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="Optional directory to also export PNG previews of each slide.",
    )
    args = parser.parse_args()

    out_pdf = FIG_DIR / "linkedin_carousel.pdf"
    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)

    with PdfPages(out_pdf) as pdf:
        for idx, slide in enumerate(SLIDES, start=1):
            fig = render_slide(slide, dpi=240)
            pdf.savefig(fig, dpi=240)
            if args.preview_dir is not None:
                fig.savefig(args.preview_dir / f"slide_{idx}.png", dpi=150)
            plt.close(fig)

    print(f"Saved 4-slide LinkedIn PDF carousel to {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
