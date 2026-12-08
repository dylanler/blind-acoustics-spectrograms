"""Comprehensive offline evaluation of Part A (Blind Acoustics) generations.

Computes:
  - Parse success & exact-grid rates
  - 2D Spectral Correlation (r_spec), Cosine Sim, Spectral Convergence (SC), Log-Spectral Distance (LSD)
  - Griffin-Lim reconstructed audio round-trip correlation (r_GL)
  - Category-specific physical fidelity: f0 error (Hz/semitones), harmonic accuracy,
    vowel F1/F2 error (Hz), sweep trajectory r & direction accuracy, percussion onset F1
  - Blinded 5-way classifier accuracy (trained strictly on Part B ground-truth synthetic audio)
  - 95% nonparametric bootstrap CIs and paired permutation p-values
  - Saves summary JSON, per-primitive CSV, and compact 16x24 grids JSON for figures & interactive blog.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .audio_recon import griffinlim_roundtrip_grid
from .metrics import (
    bootstrap_ci,
    extract_blind_classifier_features,
    paired_permutation_pvalue,
    score_primitive,
    train_blinded_classifier,
)
from .primitives import (
    CATEGORIES,
    FREQ_CENTERS,
    N_FREQ_BINS,
    N_TIME_FRAMES,
    build_part_a_primitives,
    generate_part_b_dataset,
    synthesize_primitive,
    wav_to_grid_16x24,
)
from .prompting import parse_grid


def spectral_convergence(pred: np.ndarray, gt: np.ndarray) -> float:
    denom = float(np.linalg.norm(gt))
    if denom < 1e-9:
        return 1.0
    return float(np.linalg.norm(gt - pred) / denom)


def log_spectral_distance(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-3) -> float:
    return float(np.mean(np.abs(np.log10(gt + eps) - np.log10(pred + eps))))


def evaluate_condition(
    cond_name: str,
    prims,
    gt_grids: Dict[str, np.ndarray],
    pred_grids: Dict[str, Optional[np.ndarray]],
    exact_flags: Dict[str, bool],
    blind_clf,
) -> Dict[str, Any]:
    rows = []
    y_true = []
    y_pred_grid = []
    y_pred_gl = []

    for p in prims:
        gt = gt_grids[p.id]
        pred = pred_grids[p.id]
        m = score_primitive(p, pred, gt, run_griffinlim=True)
        m["condition"] = cond_name
        m["name"] = p.name
        m["exact_16x24"] = bool(exact_flags[p.id])

        if pred is not None:
            m["spectral_convergence"] = spectral_convergence(pred, gt)
            m["log_spectral_dist"] = log_spectral_distance(pred, gt)
            feat_g = extract_blind_classifier_features(pred)
            p_cat_g = int(blind_clf.predict([feat_g])[0])
            _, gl_grid = griffinlim_roundtrip_grid(pred, n_iter=32)
            feat_gl = extract_blind_classifier_features(gl_grid)
            p_cat_gl = int(blind_clf.predict([feat_gl])[0])
        else:
            m["spectral_convergence"] = 1.0
            m["log_spectral_dist"] = 2.0
            p_cat_g = -1
            p_cat_gl = -1

        true_idx = CATEGORIES.index(p.category)
        m["blind_pred_grid"] = CATEGORIES[p_cat_g] if p_cat_g >= 0 else "unparsed"
        m["blind_correct_grid"] = (p_cat_g == true_idx)
        m["blind_correct_gl"] = (p_cat_gl == true_idx)
        rows.append(m)
        y_true.append(true_idx)
        y_pred_grid.append(p_cat_g)
        y_pred_gl.append(p_cat_gl)

    # Aggregate statistics with 95% bootstrap CIs
    parse_rate = float(np.mean([r["parsed"] for r in rows]))
    exact_rate = float(np.mean([r["exact_16x24"] for r in rows]))
    r_spec_ci = bootstrap_ci([r["spectral_corr"] for r in rows])
    r_gl_ci = bootstrap_ci([r["gl_roundtrip_corr"] for r in rows])
    sc_ci = bootstrap_ci([r["spectral_convergence"] for r in rows])
    lsd_ci = bootstrap_ci([r["log_spectral_dist"] for r in rows])
    blind_grid_ci = bootstrap_ci([1.0 if r["blind_correct_grid"] else 0.0 for r in rows])
    blind_gl_ci = bootstrap_ci([1.0 if r["blind_correct_gl"] else 0.0 for r in rows])

    # Category-specific physical metrics
    f0_hz_ci = bootstrap_ci([r["f0_error_hz"] for r in rows if r["f0_error_hz"] is not None])
    f0_st_ci = bootstrap_ci([r["f0_error_semitones"] for r in rows if r["f0_error_semitones"] is not None])
    harm_ci = bootstrap_ci([r["harmonic_accuracy"] for r in rows if r["harmonic_accuracy"] is not None])
    f1_ci = bootstrap_ci([r["formant_f1_err_hz"] for r in rows if r["formant_f1_err_hz"] is not None])
    f2_ci = bootstrap_ci([r["formant_f2_err_hz"] for r in rows if r["formant_f2_err_hz"] is not None])
    fmean_ci = bootstrap_ci([r["formant_mean_err_hz"] for r in rows if r["formant_mean_err_hz"] is not None])
    sweep_r_ci = bootstrap_ci([r["sweep_traj_corr"] for r in rows if r["sweep_traj_corr"] is not None])
    sweep_dir_ci = bootstrap_ci([r["sweep_dir_correct"] for r in rows if r["sweep_dir_correct"] is not None])
    rhythm_f1_ci = bootstrap_ci([r["rhythm_onset_f1"] for r in rows if r["rhythm_onset_f1"] is not None])

    # Per-category breakdown
    per_cat = {}
    for cat in CATEGORIES:
        crows = [r for r in rows if r["category"] == cat]
        per_cat[cat] = {
            "parse_rate": float(np.mean([r["parsed"] for r in crows])),
            "spectral_corr": bootstrap_ci([r["spectral_corr"] for r in crows]),
            "gl_roundtrip_corr": bootstrap_ci([r["gl_roundtrip_corr"] for r in crows]),
            "spectral_convergence": bootstrap_ci([r["spectral_convergence"] for r in crows]),
            "blind_acc_grid": float(np.mean([r["blind_correct_grid"] for r in crows])),
            "blind_acc_gl": float(np.mean([r["blind_correct_gl"] for r in crows])),
        }

    return {
        "condition": cond_name,
        "parse_rate": parse_rate,
        "exact_16x24_rate": exact_rate,
        "spectral_corr_ci": r_spec_ci,
        "gl_roundtrip_corr_ci": r_gl_ci,
        "spectral_convergence_ci": sc_ci,
        "log_spectral_dist_ci": lsd_ci,
        "blind_acc_grid_ci": blind_grid_ci,
        "blind_acc_gl_ci": blind_gl_ci,
        "f0_error_hz_ci": f0_hz_ci,
        "f0_error_semitones_ci": f0_st_ci,
        "harmonic_accuracy_ci": harm_ci,
        "formant_f1_err_hz_ci": f1_ci,
        "formant_f2_err_hz_ci": f2_ci,
        "formant_mean_err_hz_ci": fmean_ci,
        "sweep_traj_corr_ci": sweep_r_ci,
        "sweep_dir_acc_ci": sweep_dir_ci,
        "rhythm_onset_f1_ci": rhythm_f1_ci,
        "per_category": per_cat,
        "per_primitive": rows,
    }


def main():
    res_dir = Path("results")
    with open(res_dir / "part_a_raw_generations.json") as f:
        raw_gen = json.load(f)

    prims = build_part_a_primitives()
    part_b = generate_part_b_dataset(n_per_cat=100, seed=42)
    blind_clf = train_blinded_classifier(part_b, seed=42)

    gt_grids: Dict[str, np.ndarray] = {}
    for p in prims:
        wav = synthesize_primitive(p)
        gt_grids[p.id] = wav_to_grid_16x24(wav, quantize=False)

    rng = np.random.default_rng(42)

    # Analytical baselines
    oracle_preds = {p.id: np.round(gt_grids[p.id] * 9.0) / 9.0 for p in prims}
    rand_preds = {p.id: rng.integers(0, 10, size=(N_FREQ_BINS, N_TIME_FRAMES)) / 9.0 for p in prims}
    pink_profile = (150.0 / FREQ_CENTERS)[:, None]
    pink_profile = pink_profile / np.max(pink_profile)
    pink_preds = {p.id: np.repeat(pink_profile, N_TIME_FRAMES, axis=1) for p in prims}

    all_true = {p.id: True for p in prims}

    conditions_order = [
        ("Random-Uniform", rand_preds, all_true),
        ("Pink-Noise (1/f)", pink_preds, all_true),
    ]

    # Parse all LLM conditions
    llm_specs = [
        ("Qwen2.5-1.5B", "direct", "Qwen2.5-1.5B (Direct)"),
        ("Qwen2.5-3B", "direct", "Qwen2.5-3B (Direct)"),
        ("Qwen2.5-7B", "direct", "Qwen2.5-7B (Direct)"),
        ("Qwen2.5-7B", "ascii_art", "Qwen2.5-7B (ASCII-Art)"),
        ("Qwen2.5-7B", "physics_cot", "Qwen2.5-7B (Physics-CoT)"),
        ("Qwen2.5-14B", "direct", "Qwen2.5-14B (Direct)"),
        ("Qwen2.5-14B", "physics_cot", "Qwen2.5-14B (Physics-CoT)"),
    ]

    saved_grids: Dict[str, Dict[str, List[List[float]]]] = {
        "Ground-Truth": {p.id: np.round(gt_grids[p.id], 3).tolist() for p in prims}
    }

    for model_key, mode, label in llm_specs:
        entries = raw_gen[model_key]["modes"][mode]
        preds: Dict[str, Optional[np.ndarray]] = {}
        exacts: Dict[str, bool] = {}
        grid_export: Dict[str, List[List[float]]] = {}
        for item in entries:
            g, ex = parse_grid(item["raw_response"], mode=mode)
            preds[item["id"]] = g
            exacts[item["id"]] = ex
            if g is not None:
                grid_export[item["id"]] = np.round(g, 3).tolist()
        conditions_order.append((label, preds, exacts))
        saved_grids[label] = grid_export

    conditions_order.append(("Oracle-Quantized", oracle_preds, all_true))

    summaries = []
    all_csv_rows = []
    by_label = {}

    for label, preds, exacts in conditions_order:
        res = evaluate_condition(label, prims, gt_grids, preds, exacts, blind_clf)
        by_label[label] = res
        all_csv_rows.extend(res["per_primitive"])
        # Strip per_primitive from compact summary
        compact = {k: v for k, v in res.items() if k != "per_primitive"}
        summaries.append(compact)
        print(
            f"{label:26s} | Parse={res['parse_rate']*100:5.1f}% | r_spec={res['spectral_corr_ci'][0]:+.3f} "
            f"| r_GL={res['gl_roundtrip_corr_ci'][0]:+.3f} | SC={res['spectral_convergence_ci'][0]:.3f} "
            f"| BlindClf={res['blind_acc_grid_ci'][0]*100:5.1f}% (GL:{res['blind_acc_gl_ci'][0]*100:5.1f}%) "
            f"| f0_err={res['f0_error_hz_ci'][0]:5.0f}Hz | F1/F2_err={res['formant_mean_err_hz_ci'][0]:5.0f}Hz "
            f"| Sweep_r={res['sweep_traj_corr_ci'][0]:+.2f} | RhyF1={res['rhythm_onset_f1_ci'][0]:.2f}"
        )

    # Paired permutation tests
    def get_r(lbl):
        return [r["spectral_corr"] for r in by_label[lbl]["per_primitive"]]

    def get_blind(lbl):
        return [1.0 if r["blind_correct_grid"] else 0.0 for r in by_label[lbl]["per_primitive"]]

    stat_tests = {
        "14B_cot_vs_random_r_p": paired_permutation_pvalue(get_r("Qwen2.5-14B (Physics-CoT)"), get_r("Random-Uniform")),
        "14B_cot_vs_1_5B_r_p": paired_permutation_pvalue(get_r("Qwen2.5-14B (Physics-CoT)"), get_r("Qwen2.5-1.5B (Direct)")),
        "14B_direct_vs_1_5B_r_p": paired_permutation_pvalue(get_r("Qwen2.5-14B (Direct)"), get_r("Qwen2.5-1.5B (Direct)")),
        "7B_cot_vs_direct_r_p": paired_permutation_pvalue(get_r("Qwen2.5-7B (Physics-CoT)"), get_r("Qwen2.5-7B (Direct)")),
        "7B_ascii_vs_direct_r_p": paired_permutation_pvalue(get_r("Qwen2.5-7B (ASCII-Art)"), get_r("Qwen2.5-7B (Direct)")),
        "14B_cot_vs_direct_r_p": paired_permutation_pvalue(get_r("Qwen2.5-14B (Physics-CoT)"), get_r("Qwen2.5-14B (Direct)")),
        "14B_cot_vs_random_blind_p": paired_permutation_pvalue(get_blind("Qwen2.5-14B (Physics-CoT)"), get_blind("Random-Uniform")),
    }
    print("\nPaired Permutation p-values:", json.dumps(stat_tests, indent=2))

    # Save outputs
    with open(res_dir / "part_a_summary.json", "w") as f:
        json.dump({
            "conditions": summaries,
            "statistical_tests": stat_tests,
            "primitives_meta": [p.to_dict() for p in prims],
        }, f, indent=2)

    csv_fields = list(all_csv_rows[0].keys())
    with open(res_dir / "part_a_per_primitive.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(all_csv_rows)

    with open(res_dir / "part_a_grids.json", "w") as f:
        json.dump(saved_grids, f)

    print("Saved results/part_a_summary.json, part_a_per_primitive.csv, part_a_grids.json!")


if __name__ == "__main__":
    main()
