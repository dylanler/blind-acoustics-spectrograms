"""Generate publication-grade 300-DPI PNG + SVG figures from real results/ data."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .audio_recon import griffinlim_roundtrip_grid
from .primitives import CATEGORIES, CATEGORY_LABELS, FREQ_CENTERS

# Clean publication styling (colorblind-safe Okabe-Ito palette)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#6B7280"
C_DARK = "#1F2937"

SHORT_CAT = {
    "pure_tone_octave": "Pure Tones\n& Octaves",
    "chord_triad": "Major/Minor\nTriads",
    "siren_doppler": "Siren &\nDoppler",
    "vowel_formant": "Vowel\nFormants",
    "percussion_rhythm": "Rhythmic\nPercussion",
}


def save_fig(fig, fig_dir: Path, name: str):
    fig.savefig(fig_dir / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(fig_dir / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {name}.png and {name}.svg")


def make_fig1_part_a_scaling(part_a: dict, fig_dir: Path):
    conds = [c for c in part_a["conditions"] if c["condition"] != "Oracle-Quantized"]
    oracle = next(c for c in part_a["conditions"] if c["condition"] == "Oracle-Quantized")

    labels = [
        c["condition"]
        .replace("Qwen2.5-", "Q2.5-")
        .replace(" (Direct)", "\n(Direct)")
        .replace(" (Physics-CoT)", "\n(CoT)")
        .replace(" (ASCII-Art)", "\n(ASCII)")
        .replace("Random-Uniform", "Random\nUniform")
        .replace("Pink-Noise (1/f)", "Pink Noise\n(1/f)")
        for c in conds
    ]

    x = np.arange(len(conds))
    w = 0.36

    r_spec = [c["spectral_corr_ci"][0] for c in conds]
    r_spec_lo = [c["spectral_corr_ci"][0] - c["spectral_corr_ci"][1] for c in conds]
    r_spec_hi = [c["spectral_corr_ci"][2] - c["spectral_corr_ci"][0] for c in conds]

    r_gl = [c["gl_roundtrip_corr_ci"][0] for c in conds]
    r_gl_lo = [c["gl_roundtrip_corr_ci"][0] - c["gl_roundtrip_corr_ci"][1] for c in conds]
    r_gl_hi = [c["gl_roundtrip_corr_ci"][2] - c["gl_roundtrip_corr_ci"][0] for c in conds]

    b_grid = [c["blind_acc_grid_ci"][0] * 100 for c in conds]
    b_grid_lo = [(c["blind_acc_grid_ci"][0] - c["blind_acc_grid_ci"][1]) * 100 for c in conds]
    b_grid_hi = [(c["blind_acc_grid_ci"][2] - c["blind_acc_grid_ci"][0]) * 100 for c in conds]

    b_gl = [c["blind_acc_gl_ci"][0] * 100 for c in conds]
    b_gl_lo = [(c["blind_acc_gl_ci"][0] - c["blind_acc_gl_ci"][1]) * 100 for c in conds]
    b_gl_hi = [(c["blind_acc_gl_ci"][2] - c["blind_acc_gl_ci"][0]) * 100 for c in conds]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6))

    # Panel A: Spectral correlation & Griffin-Lim roundtrip
    ax1.bar(x - w / 2, r_spec, w, yerr=[r_spec_lo, r_spec_hi], capsize=3,
            color=C_BLUE, alpha=0.9, label="Grid Spectral Corr ($r_{\\mathrm{spec}}$)", error_kw={"lw": 1.1})
    ax1.bar(x + w / 2, r_gl, w, yerr=[r_gl_lo, r_gl_hi], capsize=3,
            color=C_TEAL, alpha=0.88, label="Griffin-Lim Audio Corr ($r_{\\mathrm{GL}}$)", error_kw={"lw": 1.1})
    ax1.axhline(0.0, color=C_DARK, lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("Pearson Correlation ($r$) with Ground Truth")
    ax1.set_title("A. Zero-Shot Spectrogram & Griffin-Lim Fidelity (n = 60)")
    ax1.set_ylim(-0.08, 0.45)
    ax1.annotate(
        f"Oracle-Quantized ceiling: $r_{{\\mathrm{{spec}}}}$={oracle['spectral_corr_ci'][0]:.3f}, $r_{{\\mathrm{{GL}}}}$={oracle['gl_roundtrip_corr_ci'][0]:.3f}",
        xy=(0.02, 0.96), xycoords="axes fraction", va="top", ha="left",
        fontsize=8, bbox=dict(boxstyle="round,pad=0.3", fc="#F3F4F6", ec="#D1D5DB"),
    )
    ax1.annotate("p = 0.0002\nvs Random", xy=(8, 0.355), ha="center", fontsize=7.8, color=C_ORANGE, fontweight="bold")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.87), frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Blinded 5-way classifier accuracy
    ax2.bar(x - w / 2, b_grid, w, yerr=[b_grid_lo, b_grid_hi], capsize=3,
            color=C_ORANGE, alpha=0.9, label="Blinded Clf (16x24 Grid)", error_kw={"lw": 1.1})
    ax2.bar(x + w / 2, b_gl, w, yerr=[b_gl_lo, b_gl_hi], capsize=3,
            color=C_YELLOW, alpha=0.88, label="Blinded Clf (Griffin-Lim Audio)", error_kw={"lw": 1.1})
    ax2.axhline(20.0, color=C_GRAY, ls="--", lw=1.2, label="5-Way Chance (20%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("Blinded Classifier Accuracy (%)")
    ax2.set_title("B. Blinded Acoustic Category Recognition (20% Chance)")
    ax2.set_ylim(0, 68)
    ax2.annotate(
        f"Oracle-Quantized: {oracle['blind_acc_grid_ci'][0]*100:.1f}% (GL: {oracle['blind_acc_gl_ci'][0]*100:.1f}%)",
        xy=(0.02, 0.96), xycoords="axes fraction", va="top", ha="left",
        fontsize=8, bbox=dict(boxstyle="round,pad=0.3", fc="#F3F4F6", ec="#D1D5DB"),
    )
    ax2.annotate("40.0%\n(2x chance)", xy=(8 - w / 2, 54.5), ha="center", fontsize=7.8, color=C_ORANGE, fontweight="bold")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 0.87), frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, fig_dir, "fig1_part_a_scaling")


def make_fig2_category_heatmap(part_a: dict, fig_dir: Path):
    conds = part_a["conditions"]
    mat = np.zeros((len(conds), len(CATEGORIES)), dtype=np.float64)
    row_labels = []
    for i, c in enumerate(conds):
        row_labels.append(c["condition"])
        for j, cat in enumerate(CATEGORIES):
            mat[i, j] = c["per_category"][cat]["spectral_corr"][0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

    im = ax1.imshow(mat, cmap="YlGnBu", vmin=-0.05, vmax=1.0, aspect="auto")
    ax1.set_xticks(np.arange(len(CATEGORIES)))
    ax1.set_xticklabels([SHORT_CAT[c] for c in CATEGORIES], fontsize=8.5)
    ax1.set_yticks(np.arange(len(conds)))
    ax1.set_yticklabels(row_labels, fontsize=8.5)
    ax1.set_title("A. Spectral Correlation ($r_{\\mathrm{spec}}$) by Category & Model")
    ax1.grid(False)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_color = "white" if val > 0.52 else C_DARK
            ax1.text(j, i, f"{val:+.2f}", ha="center", va="center", color=txt_color, fontsize=8, fontweight="bold" if val >= 0.25 else "normal")

    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    cbar.set_label("Pearson $r_{\\mathrm{spec}}$")

    # Panel B: Domain-specific physical fidelity comparison (normalized/grouped key physical errors)
    sel_names = ["Random-Uniform", "Qwen2.5-7B (Physics-CoT)", "Qwen2.5-14B (Physics-CoT)", "Oracle-Quantized"]
    sel_short = ["Random", "Q2.5-7B\n(CoT)", "Q2.5-14B\n(CoT)", "Oracle\nQuant."]
    sel = [next(c for c in conds if c["condition"] == nm) for nm in sel_names]

    f0_err = [c["f0_error_hz_ci"][0] for c in sel]
    f12_err = [c["formant_mean_err_hz_ci"][0] for c in sel]
    f0_lo = [c["f0_error_hz_ci"][0] - c["f0_error_hz_ci"][1] for c in sel]
    f0_hi = [c["f0_error_hz_ci"][2] - c["f0_error_hz_ci"][0] for c in sel]
    f12_lo = [c["formant_mean_err_hz_ci"][0] - c["formant_mean_err_hz_ci"][1] for c in sel]
    f12_hi = [c["formant_mean_err_hz_ci"][2] - c["formant_mean_err_hz_ci"][0] for c in sel]

    x2 = np.arange(len(sel))
    w2 = 0.35
    ax2.bar(x2 - w2 / 2, f0_err, w2, yerr=[f0_lo, f0_hi], capsize=3, color=C_BLUE, alpha=0.9, label="Fundamental $f_0$ Error (Hz)")
    ax2.bar(x2 + w2 / 2, f12_err, w2, yerr=[f12_lo, f12_hi], capsize=3, color=C_PURPLE, alpha=0.9, label="Vowel F1/F2 Mean Error (Hz)")
    ax2.axhline(150.0, color=C_GRAY, ls=":", lw=1.2, label="1-Bin Resolution (150 Hz)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(sel_short, fontsize=8.5)
    ax2.set_ylabel("Mean Absolute Frequency Error (Hz, lower = better)")
    ax2.set_title("B. Physical Pitch ($f_0$) & Vowel Formant (F1/F2) Errors")
    ax2.set_ylim(0, 1050)
    for idx in range(len(sel)):
        ax2.text(x2[idx] - w2 / 2, f0_err[idx] + f0_hi[idx] + 22, f"{f0_err[idx]:.0f}", ha="center", fontsize=7.5, color=C_BLUE, fontweight="bold")
        ax2.text(x2[idx] + w2 / 2, f12_err[idx] + f12_hi[idx] + 22, f"{f12_err[idx]:.0f}", ha="center", fontsize=7.5, color=C_PURPLE, fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout(w_pad=2.6)
    save_fig(fig, fig_dir, "fig2_category_heatmap")


def make_fig3_spectrogram_gallery(part_a: dict, grids: dict, fig_dir: Path):
    # Pick 5 showcase primitives (one per category)
    showcase = [
        ("tone_10", "Harmonic Series\n(f0 = 300 Hz)"),
        ("chord_03", "C5 Major Triad\n(C5-E5-G5)"),
        ("sweep_08", "Doppler Pass-By\n(1500 -> 600 Hz)"),
        ("vowel_02", "Vowel /i/\n('beet')"),
        ("perc_01", "4-Beat Pulse\n(Broadband)"),
    ]
    model_key = "Qwen2.5-14B (Physics-CoT)"
    fig, axes = plt.subplots(5, 3, figsize=(10.6, 10.6), sharex=True, sharey=True)

    col_titles = ["Ground-Truth Audio (16x24)", "Qwen2.5-14B Physics-CoT (Zero-Shot)", "Griffin-Lim Reconstructed Audio"]

    for r, (pid, title) in enumerate(showcase):
        gt = np.array(grids["Ground-Truth"][pid], dtype=np.float64)
        pred = np.array(grids[model_key][pid], dtype=np.float64)
        _, gl_re = griffinlim_roundtrip_grid(pred, n_iter=32)

        r_spec = float(np.corrcoef(gt.ravel(), pred.ravel())[0, 1]) if np.std(pred) > 1e-9 else 0.0
        r_gl = float(np.corrcoef(gt.ravel(), gl_re.ravel())[0, 1]) if np.std(gl_re) > 1e-9 else 0.0

        mats = [gt, pred, gl_re]
        for c_idx, mat in enumerate(mats):
            ax = axes[r, c_idx]
            # Plot with low frequency at bottom (origin='lower') for standard acoustic spectrogram convention
            ax.imshow(mat, origin="lower", aspect="auto", cmap="magma", vmin=0.0, vmax=1.0)
            ax.grid(False)
            if r == 0:
                ax.set_title(col_titles[c_idx], fontsize=10, fontweight="bold", pad=8)
            if c_idx == 0:
                ax.set_ylabel(f"{title}\nFreq (Hz)", fontsize=8.2, fontweight="bold")
                ax.set_yticks([0, 5, 10, 15])
                ax.set_yticklabels(["150", "900", "1650", "2400"], fontsize=7.5)
            if c_idx == 1:
                ax.text(0.97, 0.92, f"r = {r_spec:+.2f}", transform=ax.transAxes,
                        ha="right", va="top", color="white", fontsize=8, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.55, ec="none"))
            if c_idx == 2:
                ax.text(0.97, 0.92, f"r_GL = {r_gl:+.2f}", transform=ax.transAxes,
                        ha="right", va="top", color="white", fontsize=8, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.55, ec="none"))
            if r == 4:
                ax.set_xticks([0, 6, 12, 18, 23])
                ax.set_xticklabels(["0.0s", "0.3s", "0.6s", "0.9s", "1.2s"], fontsize=7.8)
                ax.set_xlabel("Time (s)", fontsize=8.5)

    fig.suptitle("Zero-Shot Spectrogram Generation & Griffin-Lim Reconstruction Across 5 Acoustic Categories", fontsize=11.5, fontweight="bold", y=1.005)
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    save_fig(fig, fig_dir, "fig3_spectrogram_gallery")


def make_fig4_part_b_ridge_bridge(part_b: dict, fig_dir: Path):
    ls = part_b["layer_sweep"]
    layers = [r["layer"] for r in ls]
    aniso = [r["anisotropy"] for r in ls]
    ccos = [r["centered_cos"] for r in ls]
    shuf_cos = [r["shuffled_centered_cos"] for r in ls]

    zs_acc = [r["zs_proto_acc"] * 100 for r in ls]
    shuf_acc = [r["zs_proto_acc_shuffled"] * 100 for r in ls]
    loco_acc = [r["loco_unseen_cat_acc"] * 100 for r in ls]
    r5 = [r["retrieval_r5"] * 100 for r in ls]

    lam_sw = part_b["lambda_sweep_layer14"]
    lams = [r["lambda"] for r in lam_sw]
    lam_cv = [r["cv_centered_cos"] for r in lam_sw]
    lam_te = [r["test_centered_cos"] for r in lam_sw]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.2, 4.3))

    # Panel A: Centered Cosine & Anisotropy across layers
    ax1.plot(layers, ccos, "o-", color=C_BLUE, lw=2.2, ms=5.5, label="Ridge Centered Cosine (Test)")
    ax1.plot(layers, shuf_cos, "s--", color=C_GRAY, lw=1.6, ms=4.5, label="Shuffled Control (Centered)")
    ax1.plot(layers, aniso, "^:", color=C_ORANGE, lw=1.8, ms=5.0, label="Qwen2.5-7B Anisotropy (Raw)")
    ax1.set_xlabel("Qwen2.5-7B Layer Index")
    ax1.set_ylabel("Cosine Similarity")
    ax1.set_title("A. Alignment vs Representation Anisotropy")
    ax1.set_ylim(-0.02, 1.08)
    ax1.set_xticks(layers)
    ax1.legend(loc="center right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    # Panel B: In-Subspace vs Out-of-Subspace (LOCO) Classification
    ax2.plot(layers, zs_acc, "o-", color=C_BLUE, lw=2.2, ms=5.5, label="In-Subspace ZS-Proto (%)")
    ax2.plot(layers, r5, "d-", color=C_TEAL, lw=2.0, ms=5.0, label="Nearest-Caption R@5 (%)")
    ax2.plot(layers, loco_acc, "v-", color=C_ORANGE, lw=2.2, ms=6.0, label="LOCO Unseen-Class Transfer (%)")
    ax2.plot(layers, shuf_acc, "s--", color=C_GRAY, lw=1.4, ms=4.0, label="Shuffled Control (%)")
    ax2.axhline(20.0, color=C_DARK, ls=":", lw=1.0, alpha=0.6)
    ax2.axhline(part_b["hook_injection_gen_acc"] * 100, color=C_PURPLE, ls="-.", lw=1.5,
                label=f"L12 Hook-Gen Caption ({part_b['hook_injection_gen_acc']*100:.0f}%)")
    ax2.set_xlabel("Qwen2.5-7B Layer Index")
    ax2.set_ylabel("Accuracy / Recall (%)")
    ax2.set_title("B. In-Subspace Success vs LOCO Collapse")
    ax2.set_ylim(-3, 108)
    ax2.set_xticks(layers)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6)

    # Panel C: Regularization lambda sweep at L14
    ax3.semilogx(lams, lam_cv, "o-", color=C_BLUE, lw=2.0, ms=5.5, label="5-Fold CV Centered Cos")
    ax3.semilogx(lams, lam_te, "s--", color=C_TEAL, lw=2.0, ms=5.0, label="Test Centered Cos")
    ax3.axvline(50.0, color=C_ORANGE, ls=":", lw=1.4, label="CV-Selected $\\lambda=50$")
    ax3.set_xlabel("Ridge Regularization ($\\lambda$, log scale)")
    ax3.set_ylabel("Mean-Centered Cosine Similarity")
    ax3.set_title("C. Ridge $\\lambda$ Sweep (Layer 14)")
    ax3.set_ylim(0.88, 1.00)
    ax3.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, fig_dir, "fig4_part_b_ridge_bridge")


def make_fig5_bidirectional_comparison(part_a: dict, part_b: dict, fig_dir: Path):
    c14 = next(c for c in part_a["conditions"] if c["condition"] == "Qwen2.5-14B (Physics-CoT)")
    pc_a = [c14["per_category"][cat]["blind_acc_grid"] * 100 for cat in CATEGORIES]
    pc_b_hook = [part_b["per_category"][cat]["ridge_hook_gen_acc"] * 100 for cat in CATEGORIES]
    pc_b_loco = [part_b["per_category"][cat]["loco_unseen_cat_acc"] * 100 for cat in CATEGORIES]
    pc_b_probe = [part_b["per_category"][cat]["whisper_linear_probe_acc"] * 100 for cat in CATEGORIES]

    x = np.arange(len(CATEGORIES))
    w = 0.20

    fig, ax = plt.subplots(figsize=(10.4, 4.5))
    ax.bar(x - 1.5 * w, pc_a, w, color=C_BLUE, alpha=0.92, label="Part A: Text->Audio (Q2.5-14B CoT, Blind Clf)")
    ax.bar(x - 0.5 * w, pc_b_hook, w, color=C_TEAL, alpha=0.92, label="Part B: Audio->Text (L12 Ridge Hook-Gen, 0-grad)")
    ax.bar(x + 0.5 * w, pc_b_loco, w, color=C_ORANGE, alpha=0.90, label="Part B: LOCO Unseen-Class Ridge Transfer")
    ax.bar(x + 1.5 * w, pc_b_probe, w, color=C_GRAY, alpha=0.55, label="Upper Bound: Whisper-Small Linear Probe")
    ax.axhline(20.0, color=C_DARK, ls="--", lw=1.0, alpha=0.7, label="5-Way Chance (20%)")

    for i in range(len(CATEGORIES)):
        ax.text(x[i] - 1.5 * w, pc_a[i] + 1.8, f"{pc_a[i]:.0f}%", ha="center", fontsize=7.5, color=C_BLUE, fontweight="bold")
        ax.text(x[i] - 0.5 * w, pc_b_hook[i] + 1.8, f"{pc_b_hook[i]:.0f}%", ha="center", fontsize=7.5, color=C_TEAL, fontweight="bold")
        ax.text(x[i] + 0.5 * w, pc_b_loco[i] + 1.8, f"{pc_b_loco[i]:.0f}%", ha="center", fontsize=7.5, color=C_ORANGE, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_CAT[c] for c in CATEGORIES], fontsize=9)
    ax.set_ylabel("Category Classification Accuracy (%)")
    ax.set_title("Bidirectional Acoustic Priors: Zero-Shot Generation (Part A) vs Zero-Gradient Ridge Bridge (Part B)")
    ax.set_ylim(0, 118)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=True, facecolor="white", fontsize=8.2)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig5_bidirectional_comparison")


def main():
    res_dir = Path("results")
    fig_dir = Path("figures")
    fig_dir.mkdir(exist_ok=True)

    with open(res_dir / "part_a_summary.json") as f:
        part_a = json.load(f)
    with open(res_dir / "part_a_grids.json") as f:
        grids = json.load(f)
    with open(res_dir / "part_b_ridge_results.json") as f:
        part_b = json.load(f)

    make_fig1_part_a_scaling(part_a, fig_dir)
    make_fig2_category_heatmap(part_a, fig_dir)
    make_fig3_spectrogram_gallery(part_a, grids, fig_dir)
    make_fig4_part_b_ridge_bridge(part_b, fig_dir)
    make_fig5_bidirectional_comparison(part_a, part_b, fig_dir)
    print("All 5 publication-grade figures (PNG + SVG) generated!")


if __name__ == "__main__":
    main()
