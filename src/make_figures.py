"""Generate 5 publication-quality figures (PNG 300 DPI + SVG) from real GPU experiment results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito / Tol colorblind-safe publication palette
COLORS = {
    "standard": "#64748B",    # Slate gray
    "qknorm": "#D97706",      # Amber
    "gated_head": "#0284C7",  # Sky blue
    "gated_elem": "#059669",  # Emerald
}
LABELS = {
    "standard": "Standard MHA",
    "qknorm": "Standard + QK-Norm",
    "gated_head": "Gated Attn (Head)",
    "gated_elem": "Gated Attn (Elem)",
}
SHORT_LABELS = {
    "standard": "Standard\nMHA",
    "qknorm": "Standard +\nQK-Norm",
    "gated_head": "Gated Attn\n(Head)",
    "gated_elem": "Gated Attn\n(Elem)",
}
VARIANTS = ["standard", "qknorm", "gated_head", "gated_elem"]


def setup_mpl_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
        }
    )


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    fig.savefig(out_dir / f"{stem}.svg")
    plt.close(fig)
    print(f"Saved {stem}.png and {stem}.svg")


def p_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def make_fig1_ood_generalization(data: Dict, out_dir: Path) -> None:
    by_v = data["summary"]["by_variant"]
    tests = data["summary"]["stat_tests"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    x = np.arange(len(VARIANTS))
    width = 0.35

    # Panel A: ID vs OOD Geodesic Rotation Error (deg)
    ax = axes[0]
    id_means = [by_v[v]["metrics"]["id_geodesic_deg"]["mean"] for v in VARIANTS]
    id_stds = [by_v[v]["metrics"]["id_geodesic_deg"]["std"] for v in VARIANTS]
    ood_means = [by_v[v]["metrics"]["ood_geodesic_deg"]["mean"] for v in VARIANTS]
    ood_stds = [by_v[v]["metrics"]["ood_geodesic_deg"]["std"] for v in VARIANTS]

    b1 = ax.bar(
        x - width / 2, id_means, width, yerr=id_stds, capsize=3,
        color=[COLORS[v] for v in VARIANTS], alpha=0.45, edgecolor="#1E293B", linewidth=0.7, label="ID (4-8 steps)"
    )
    b2 = ax.bar(
        x + width / 2, ood_means, width, yerr=ood_stds, capsize=3,
        color=[COLORS[v] for v in VARIANTS], alpha=0.95, edgecolor="#1E293B", linewidth=0.7, label="OOD (10-14 steps)"
    )
    for bar, val in zip(b2, ood_means):
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(ood_stds) * 0.3 + 0.6, f"{val:.1f}°",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[v] for v in VARIANTS], fontsize=8.5)
    ax.set_ylabel("SO(3) Geodesic Error (deg, ↓)")
    ax.set_title("(a) 3D Rotation Composition Error")
    ax.set_ylim(0, max(ood_means) * 1.32)
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: OOD Camera Position & Relative Unseen-Camera Error
    ax = axes[1]
    cam_means = [by_v[v]["metrics"]["ood_cam_pos_err"]["mean"] for v in VARIANTS]
    cam_stds = [by_v[v]["metrics"]["ood_cam_pos_err"]["std"] for v in VARIANTS]
    rel_means = [by_v[v]["metrics"]["ood_rel_pos_err"]["mean"] for v in VARIANTS]
    rel_stds = [by_v[v]["metrics"]["ood_rel_pos_err"]["std"] for v in VARIANTS]

    b1 = ax.bar(
        x - width / 2, cam_means, width, yerr=cam_stds, capsize=3,
        color=[COLORS[v] for v in VARIANTS], alpha=0.5, edgecolor="#1E293B", linewidth=0.7, label="World Cam Pos"
    )
    b2 = ax.bar(
        x + width / 2, rel_means, width, yerr=rel_stds, capsize=3,
        color=[COLORS[v] for v in VARIANTS], alpha=0.95, edgecolor="#1E293B", linewidth=0.7, label="Unseen-Cam Rel Pos"
    )
    for bar, val in zip(b1, cam_means):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val:.2f}",
                ha="center", va="bottom", fontsize=8, color="#334155")
    for bar, val in zip(b2, rel_means):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val:.2f}",
                ha="center", va="bottom", fontsize=8, fontweight="bold", color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[v] for v in VARIANTS], fontsize=8.5)
    ax.set_ylabel("OOD 3D Euclidean Error (↓)")
    ax.set_title("(b) OOD 3D Position & View-Frame Error")
    ax.set_ylim(0, max(rel_means) * 1.32)
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Attention Sink Ratio on Token 0 (INIT)
    ax = axes[2]
    sink_means = [by_v[v]["metrics"]["attn_sink_ratio"]["mean"] * 100.0 for v in VARIANTS]
    sink_stds = [by_v[v]["metrics"]["attn_sink_ratio"]["std"] * 100.0 for v in VARIANTS]
    bars = ax.bar(
        x, sink_means, 0.56, yerr=sink_stds, capsize=3.5,
        color=[COLORS[v] for v in VARIANTS], edgecolor="#1E293B", linewidth=0.8
    )
    for idx, (bar, val) in enumerate(zip(bars, sink_means)):
        v = VARIANTS[idx]
        sig = ""
        if v != "standard":
            p = tests[f"{v}_vs_standard"]["attn_sink_ratio"]["p_value"]
            sig = f" ({p_stars(p)})"
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(sink_stds) + 0.8, f"{val:.1f}%{sig}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[v] for v in VARIANTS], fontsize=8.5)
    ax.set_ylabel("Mean Attention to INIT Token 0 (%)")
    ax.set_title("(c) Attention Sink Mass on Token 0")
    ax.set_ylim(0, max(sink_means) * 1.25 + 3)
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "3D Spatial Reference-Frame Composition (3-Seed Mean ± SD, Parameter-Matched ~1.6M)",
        fontsize=12.5, fontweight="bold", y=1.03
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_ood_generalization")


def make_fig2_ov_spectral_superposition(data: Dict, out_dir: Path) -> None:
    by_v = data["summary"]["by_variant"]
    tests = data["summary"]["stat_tests"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel A: Normalized Singular Value Spectrum of W_OV
    ax = axes[0]
    ks = np.arange(1, len(by_v["standard"]["mean_ov_spectrum"]) + 1)
    for v in VARIANTS:
        mean_s = np.array(by_v[v]["mean_ov_spectrum"])
        std_s = np.array(by_v[v]["std_ov_spectrum"])
        ax.plot(ks, mean_s, marker="o", markersize=3.5, linewidth=2.1, color=COLORS[v], label=LABELS[v])
        ax.fill_between(ks, np.maximum(0, mean_s - std_s), mean_s + std_s, color=COLORS[v], alpha=0.14)

    ax.set_xlabel("Singular Value Index $k$ (out of $d_{\\mathrm{head}} = 24$)")
    ax.set_ylabel("Normalized Singular Value $\\sigma_k / \\sigma_1$")
    ax.set_title("(a) Mean $W_{OV}^{(l,h)}$ Singular Value Decay Spectrum")
    ax.set_xlim(1, len(ks))
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.65)
    ax.legend(fontsize=9, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Effective Rank & Participation Ratio
    ax = axes[1]
    x = np.arange(len(VARIANTS))
    width = 0.35
    er_m = [by_v[v]["metrics"]["ov_effective_rank"]["mean"] for v in VARIANTS]
    er_s = [by_v[v]["metrics"]["ov_effective_rank"]["std"] for v in VARIANTS]
    pr_m = [by_v[v]["metrics"]["ov_participation_ratio"]["mean"] for v in VARIANTS]
    pr_s = [by_v[v]["metrics"]["ov_participation_ratio"]["std"] for v in VARIANTS]

    b1 = ax.bar(
        x - width / 2, er_m, width, yerr=er_s, capsize=3,
        color=[COLORS[v] for v in VARIANTS], alpha=0.95, edgecolor="#1E293B", linewidth=0.8,
        label="Effective Rank $\\mathrm{erank}(W_{OV})$"
    )
    b2 = ax.bar(
        x + width / 2, pr_m, width, yerr=pr_s, capsize=3,
        color=[COLORS[v] for v in VARIANTS], alpha=0.45, edgecolor="#1E293B", linewidth=0.8, hatch="//",
        label="Participation Ratio $\\mathrm{PR}(W_{OV})$"
    )
    for bar, val in zip(b1, er_m):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.35, f"{val:.1f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")
    for bar, val in zip(b2, pr_m):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.35, f"{val:.1f}",
                ha="center", va="bottom", fontsize=8, color="#334155")

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[v] for v in VARIANTS], fontsize=8.5)
    ax.set_ylabel("Spectral Dimensionality (Lower = Cleaner)")
    ax.set_title("(b) OV Subspace Effective Rank & Participation Ratio")
    ax.set_ylim(0, max(er_m) * 1.25 + 1.5)
    ax.grid(axis="y", alpha=0.65)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "OV-Circuit Spectral Superposition Analysis ($W_{OV} = W_O^h W_V^h$ across 32 Heads × 3 Seeds)",
        fontsize=12, fontweight="bold", y=1.03
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_ov_spectral_superposition")


def make_fig3_causal_ablation_heatmaps(data: Dict, out_dir: Path) -> None:
    # Seed 0 runs for standard vs gated_elem heatmaps
    std_run = [r for r in data["runs"] if r["variant"] == "standard"][0]
    gate_run = [r for r in data["runs"] if r["variant"] == "gated_elem"][0]
    by_v = data["summary"]["by_variant"]

    def build_matrix(run: Dict) -> tuple[np.ndarray, List[str]]:
        # Top 16 most active heads sorted by dominant factor then importance
        heads = sorted(
            run["ablation"]["per_head"],
            key=lambda h: (
                ["Yaw", "SO(3) Rot", "Translation", "Object ID"].index(h["dominant_factor"]),
                -h["total_norm_importance"],
            ),
        )
        # Pick top 4 from each factor or top 16 overall
        top16 = sorted(run["ablation"]["per_head"], key=lambda h: h["total_norm_importance"], reverse=True)[:16]
        top16 = sorted(
            top16,
            key=lambda h: (
                ["Yaw", "SO(3) Rot", "Translation", "Object ID"].index(h["dominant_factor"]),
                -h["total_norm_importance"],
            ),
        )
        mat = np.array(
            [
                [
                    h["norm_impacts"]["yaw"],
                    h["norm_impacts"]["rot"],
                    h["norm_impacts"]["trans"],
                    h["norm_impacts"]["obj"],
                ]
                for h in top16
            ]
        )
        labels = [h["head_id"] for h in top16]
        return mat, labels

    M_std, lbl_std = build_matrix(std_run)
    M_gate, lbl_gate = build_matrix(gate_run)
    vmax = max(float(M_std.max()), float(M_gate.max()), 0.25)

    fig = plt.figure(figsize=(15.0, 5.0))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 1.0, 0.045, 0.24, 1.35], wspace=0.22)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])
    ax2 = fig.add_subplot(gs[0, 4])
    factors = ["Yaw", "SO(3) Rot", "Trans", "Obj ID"]

    for ax, mat, ylbls, title in [
        (ax0, M_std, lbl_std, "(a) Standard MHA (Top-16 Heads)"),
        (ax1, M_gate, lbl_gate, "(b) Gated Attn Elem (Top-16 Heads)"),
    ]:
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=vmax)
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels(factors, fontsize=9, fontweight="bold")
        ax.set_yticks(np.arange(len(ylbls)))
        ax.set_yticklabels(ylbls, fontsize=8, family="monospace")
        ax.set_title(title)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                if val >= 0.04:
                    txt_c = "#FFFFFF" if val > vmax * 0.58 else "#0F172A"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.2, color=txt_c)

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Normalized Causal Attribution Share", fontsize=9)

    # Panel C: Quantitative Sparsity & Purity metrics across all 4 architectures
    ax = ax2
    x = np.arange(len(VARIANTS))
    width = 0.26
    purity_m = [by_v[v]["metrics"]["head_purity"]["mean"] for v in VARIANTS]
    purity_s = [by_v[v]["metrics"]["head_purity"]["std"] for v in VARIANTS]
    gini_m = [by_v[v]["metrics"]["ablation_gini"]["mean"] for v in VARIANTS]
    gini_s = [by_v[v]["metrics"]["ablation_gini"]["std"] for v in VARIANTS]
    hoyer_m = [by_v[v]["metrics"]["ablation_hoyer"]["mean"] for v in VARIANTS]
    hoyer_s = [by_v[v]["metrics"]["ablation_hoyer"]["std"] for v in VARIANTS]

    ax.bar(x - width, purity_m, width, yerr=purity_s, capsize=2.5, color="#0EA5E9", edgecolor="#1E293B", linewidth=0.7, label="Head Purity (↑)")
    ax.bar(x, gini_m, width, yerr=gini_s, capsize=2.5, color="#10B981", edgecolor="#1E293B", linewidth=0.7, label="Ablation Gini (↑)")
    ax.bar(x + width, hoyer_m, width, yerr=hoyer_s, capsize=2.5, color="#8B5CF6", edgecolor="#1E293B", linewidth=0.7, label="Hoyer Sparsity (↑)")

    for i in range(len(VARIANTS)):
        ax.text(x[i] - width, purity_m[i] + purity_s[i] + 0.015, f"{purity_m[i]:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.text(x[i], gini_m[i] + gini_s[i] + 0.015, f"{gini_m[i]:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.text(x[i] + width, hoyer_m[i] + hoyer_s[i] + 0.015, f"{hoyer_m[i]:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[v] for v in VARIANTS], fontsize=8.5)
    ax.set_ylabel("Disentanglement / Sparsity Score [0, 1]")
    ax.set_ylim(0, 1.05)
    ax.set_title("(c) Causal Disentanglement Summary (3 Seeds)")
    ax.grid(axis="y", alpha=0.65)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Per-Head Causal Zero-Ablation Attribution & Monosemantic Disentanglement",
        fontsize=12.5, fontweight="bold", y=0.99
    )
    save_fig(fig, out_dir, "fig3_causal_ablation_heatmaps")


def make_fig4_surgical_yaw_patching(data: Dict, out_dir: Path) -> None:
    by_v = data["summary"]["by_variant"]
    ks = [1, 2, 3, 4, 6, 8]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2))

    # Panel A: Yaw-Flip Recovery vs k patched heads
    ax = axes[0]
    for v in VARIANTS:
        curve = by_v[v]["patching_curve"]
        y = np.array([curve[str(k)]["recovery_mean"] for k in ks])
        e = np.array([curve[str(k)]["recovery_std"] for k in ks])
        ax.plot(ks, y, marker="o", linewidth=2.2, color=COLORS[v], label=LABELS[v])
        ax.fill_between(ks, y - e, y + e, color=COLORS[v], alpha=0.14)
    ax.set_xlabel("Number of Patched Top-Yaw Heads ($k$)")
    ax.set_ylabel("Counterfactual Yaw-Flip Recovery (%, ↑)")
    ax.set_title("(a) Yaw-Inversion Editing Fidelity")
    ax.set_xticks(ks)
    ax.grid(True, alpha=0.65)
    ax.legend(fontsize=8.5, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Pareto Frontier (Recovery vs Allocentric Translation Collateral Drift)
    ax = axes[1]
    for v in VARIANTS:
        curve = by_v[v]["patching_curve"]
        rec = [curve[str(k)]["recovery_mean"] for k in ks]
        drift = [curve[str(k)]["allo_drift_mean"] for k in ks]
        ax.plot(drift, rec, marker="o", linewidth=2.0, color=COLORS[v], label=LABELS[v])
        for k_val, dx, dy in zip(ks, drift, rec):
            if k_val in (1, 2, 4, 8):
                ax.annotate(
                    f"k={k_val}", (dx, dy), textcoords="offset points", xytext=(4, 3),
                    fontsize=7.5, color=COLORS[v], fontweight="bold"
                )
    ax.set_xlabel("Allocentric Translation Collateral Drift (↓)")
    ax.set_ylabel("Yaw-Flip Recovery (%, ↑)")
    ax.set_title("(b) Surgical Pareto Frontier (Top-Left = Ideal)")
    ax.grid(True, alpha=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Surgical Selectivity Index across k
    ax = axes[2]
    for v in VARIANTS:
        curve = by_v[v]["patching_curve"]
        y = np.array([curve[str(k)]["selectivity_mean"] for k in ks])
        e = np.array([curve[str(k)]["selectivity_std"] for k in ks])
        ax.plot(ks, y, marker="s", linewidth=2.2, color=COLORS[v], label=LABELS[v])
        ax.fill_between(ks, np.maximum(0, y - e), y + e, color=COLORS[v], alpha=0.14)
    ax.set_xlabel("Number of Patched Top-Yaw Heads ($k$)")
    ax.set_ylabel("Surgical Selectivity Index (↑)")
    ax.set_title("(c) Surgical Selectivity (Target / Collateral)")
    ax.set_xticks(ks)
    ax.grid(True, alpha=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Causal Counterfactual Yaw-Inversion Path Patching vs. Collateral Spatial Damage (3 Seeds)",
        fontsize=12.5, fontweight="bold", y=1.03
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig4_surgical_yaw_patching")


def make_fig5_trajectory_surgery(telescope: Dict, out_dir: Path) -> None:
    """Plot real PyTorch top-down (X-Z) 3D camera trajectories under Top-2 Yaw Patching."""
    scenes = telescope["scenes"][:2]  # Ego Spiral & Ego-to-Allo Frame Switch
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    for ax, sc in zip(axes, scenes):
        gt = np.array(sc["gt"]["positions"])
        cf_gt = np.array(sc["cf_gt"]["positions"])
        std_base = np.array(sc["models"]["standard"]["baseline"]["positions"])
        std_patch = np.array(sc["models"]["standard"]["topk_yaw_patch"]["2"]["positions"])
        gate_base = np.array(sc["models"]["gated_elem"]["baseline"]["positions"])
        gate_patch = np.array(sc["models"]["gated_elem"]["topk_yaw_patch"]["2"]["positions"])
        obj_p = sc["obj_pos"]

        # Ground truth original & counterfactual yaw-inverted
        ax.plot(gt[:, 0], gt[:, 2], "--", color="#94A3B8", linewidth=1.8, label="Original GT")
        ax.plot(cf_gt[:, 0], cf_gt[:, 2], "-", color="#0F172A", linewidth=2.4, label="Yaw-Inverted Target GT")

        # Patched predictions
        ax.plot(std_patch[:, 0], std_patch[:, 2], "-o", markersize=4.0, color="#DC2626", linewidth=2.0, alpha=0.88,
                label="Standard MHA (Top-2 Patched)")
        ax.plot(gate_patch[:, 0], gate_patch[:, 2], "-s", markersize=4.2, color="#059669", linewidth=2.2, alpha=0.95,
                label="Gated Attn Elem (Top-2 Patched)")

        # Start and landmark
        ax.scatter([0], [0], s=70, marker="^", color="#0F172A", zorder=6, label="Start (t=0)")
        ax.scatter([obj_p[0]], [obj_p[2]], s=110, marker="*", color="#F59E0B", edgecolor="#1E293B", linewidth=0.7, zorder=7,
                   label=f"Landmark ({sc['obj_name']})")

        ax.set_xlabel("World X (m)")
        ax.set_ylabel("World Z (m)")
        ax.set_title(f"{sc['name']}\n({sc['frame_label']})")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle(
        "Real PyTorch Top-2 Yaw-Head Counterfactual Path Patching: Top-Down (X–Z) Camera Trajectories",
        fontsize=12, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig5_3d_trajectory_surgery")


def main() -> None:
    setup_mpl_style()
    results_dir = Path("results")
    figures_dir = Path("figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    with open(results_dir / "experiment_results.json") as f:
        data = json.load(f)
    with open(results_dir / "telescope_trajectories.json") as f:
        telescope = json.load(f)

    make_fig1_ood_generalization(data, figures_dir)
    make_fig2_ov_spectral_superposition(data, figures_dir)
    make_fig3_causal_ablation_heatmaps(data, figures_dir)
    make_fig4_surgical_yaw_patching(data, figures_dir)
    make_fig5_trajectory_surgery(telescope, figures_dir)
    print("All 5 publication-quality figures generated successfully.")


if __name__ == "__main__":
    main()
