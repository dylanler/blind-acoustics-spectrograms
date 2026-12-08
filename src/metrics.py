"""Physical acoustic fidelity metrics, blinded classifier, and statistical tests."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import find_peaks
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .audio_recon import griffinlim_roundtrip_grid
from .primitives import (
    AcousticPrimitive,
    CATEGORIES,
    FREQ_CENTERS,
    N_FREQ_BINS,
    N_TIME_FRAMES,
    synthesize_primitive,
    wav_to_grid_16x24,
)


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    af = a.ravel().astype(np.float64)
    bf = b.ravel().astype(np.float64)
    if np.std(af) < 1e-9 or np.std(bf) < 1e-9:
        return 0.0
    r = float(np.corrcoef(af, bf)[0, 1])
    return 0.0 if math.isnan(r) else r


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.ravel().astype(np.float64)
    bf = b.ravel().astype(np.float64)
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _freq_to_bin(f_hz: float) -> int:
    return int(np.argmin(np.abs(FREQ_CENTERS - f_hz)))


def score_primitive(
    prim: AcousticPrimitive,
    pred_grid: Optional[np.ndarray],
    gt_grid: np.ndarray,
    run_griffinlim: bool = True,
) -> Dict[str, Any]:
    """Compute all physical fidelity metrics for a single primitive."""
    if pred_grid is None:
        return {
            "id": prim.id,
            "category": prim.category,
            "parsed": False,
            "spectral_corr": 0.0,
            "cosine_sim": 0.0,
            "gl_roundtrip_corr": 0.0,
            "f0_error_hz": None,
            "f0_error_semitones": None,
            "harmonic_accuracy": None,
            "formant_f1_err_hz": None,
            "formant_f2_err_hz": None,
            "formant_mean_err_hz": None,
            "sweep_traj_corr": None,
            "sweep_dir_correct": None,
            "rhythm_onset_f1": None,
        }

    pred = np.clip(np.asarray(pred_grid, dtype=np.float64), 0.0, 1.0)
    r_spec = pearson_corr(pred, gt_grid)
    c_sim = cosine_sim(pred, gt_grid)

    gl_corr = 0.0
    if run_griffinlim:
        _, gl_grid = griffinlim_roundtrip_grid(pred, n_iter=32)
        gl_corr = pearson_corr(gl_grid, gt_grid)

    out: Dict[str, Any] = {
        "id": prim.id,
        "category": prim.category,
        "parsed": True,
        "spectral_corr": r_spec,
        "cosine_sim": c_sim,
        "gl_roundtrip_corr": gl_corr,
        "f0_error_hz": None,
        "f0_error_semitones": None,
        "harmonic_accuracy": None,
        "formant_f1_err_hz": None,
        "formant_f2_err_hz": None,
        "formant_mean_err_hz": None,
        "sweep_traj_corr": None,
        "sweep_dir_correct": None,
        "rhythm_onset_f1": None,
    }

    mean_spec = np.mean(pred, axis=1)  # shape (16,)
    p = prim.params

    if prim.category in ("pure_tone_octave", "chord_triad"):
        # Fundamental frequency error: lowest strong peak or global peak for single tone
        freqs = p["freqs"]
        target_f0 = float(p["f0"])
        if np.max(mean_spec) > 1e-9:
            if len(freqs) == 1:
                est_f0 = float(FREQ_CENTERS[int(np.argmax(mean_spec))])
            else:
                # Lowest bin with >= 40% of max energy
                strong = np.where(mean_spec >= 0.4 * np.max(mean_spec))[0]
                est_f0 = float(FREQ_CENTERS[int(strong[0])]) if len(strong) > 0 else float(FREQ_CENTERS[int(np.argmax(mean_spec))])
            out["f0_error_hz"] = abs(est_f0 - target_f0)
            out["f0_error_semitones"] = abs(12.0 * math.log2(max(est_f0, 1.0) / max(target_f0, 1.0)))

            # Harmonic / chord ratio accuracy: fraction of total spectral energy within +/-1 bin of target freqs
            target_bins = set()
            for f in freqs:
                b = _freq_to_bin(f)
                target_bins.add(b)
            # Strict exact-bin energy ratio
            total_e = float(np.sum(mean_spec))
            hit_e = float(sum(mean_spec[b] for b in target_bins))
            out["harmonic_accuracy"] = hit_e / total_e if total_e > 1e-9 else 0.0
        else:
            out["f0_error_hz"] = 1200.0
            out["f0_error_semitones"] = 24.0
            out["harmonic_accuracy"] = 0.0

    elif prim.category == "vowel_formant":
        # Extract F1 peak in [150, 1050] Hz (bins 0..6) and F2 peak in [750, 2400] Hz (bins 4..15)
        target_f1 = float(p["target_f1"])
        target_f2 = float(p["target_f2"])
        if np.max(mean_spec) > 1e-9:
            f1_idx = int(np.argmax(mean_spec[:7]))
            est_f1 = float(FREQ_CENTERS[f1_idx])
            # For F2, search bins >= max(f1_idx + 1, 4)
            f2_start = max(f1_idx + 1, 4)
            f2_idx = f2_start + int(np.argmax(mean_spec[f2_start:]))
            est_f2 = float(FREQ_CENTERS[f2_idx])
            e1 = abs(est_f1 - target_f1)
            e2 = abs(est_f2 - target_f2)
            out["formant_f1_err_hz"] = e1
            out["formant_f2_err_hz"] = e2
            out["formant_mean_err_hz"] = 0.5 * (e1 + e2)
        else:
            out["formant_f1_err_hz"] = 600.0
            out["formant_f2_err_hz"] = 1000.0
            out["formant_mean_err_hz"] = 800.0

    elif prim.category == "siren_doppler":
        # Track spectral centroid trajectory over 24 frames
        def centroid_traj(g: np.ndarray) -> np.ndarray:
            col_sum = np.sum(g, axis=0)
            c = np.zeros(N_TIME_FRAMES, dtype=np.float64)
            for j in range(N_TIME_FRAMES):
                if col_sum[j] > 1e-9:
                    c[j] = float(np.sum(FREQ_CENTERS * g[:, j]) / col_sum[j])
                else:
                    c[j] = 1275.0
            return c

        c_pred = centroid_traj(pred)
        c_gt = centroid_traj(gt_grid)
        out["sweep_traj_corr"] = pearson_corr(c_pred, c_gt)
        # Check direction sign for monotonic sweeps/Doppler
        if p.get("direction", 0) != 0:
            slope_pred = float(np.polyfit(np.arange(N_TIME_FRAMES), c_pred, 1)[0])
            out["sweep_dir_correct"] = float((slope_pred > 0 and p["direction"] > 0) or (slope_pred < 0 and p["direction"] < 0))
        else:
            out["sweep_dir_correct"] = float(out["sweep_traj_corr"] > 0.3)

    elif prim.category == "percussion_rhythm":
        # Detect onset peaks in frame energy E(t)
        energy = np.mean(pred, axis=0)
        gt_onsets = p["onset_frames"]
        if np.max(energy) > 1e-9:
            norm_e = energy / np.max(energy)
            # Peak detection with gentle threshold; also include boundary frames if high
            peaks, _ = find_peaks(norm_e, height=0.35, distance=2)
            pred_onsets = list(peaks)
            if norm_e[0] >= 0.45 and (len(pred_onsets) == 0 or pred_onsets[0] > 1):
                pred_onsets.insert(0, 0)
            if norm_e[-1] >= 0.45 and (len(pred_onsets) == 0 or pred_onsets[-1] < N_TIME_FRAMES - 2):
                pred_onsets.append(N_TIME_FRAMES - 1)

            # Match predicted onsets to GT onsets within +/- 1 frame tolerance
            matched_gt = set()
            tp = 0
            for po in pred_onsets:
                for gi, go in enumerate(gt_onsets):
                    if gi not in matched_gt and abs(po - go) <= 1:
                        matched_gt.add(gi)
                        tp += 1
                        break
            prec = tp / len(pred_onsets) if len(pred_onsets) > 0 else 0.0
            rec = tp / len(gt_onsets) if len(gt_onsets) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            out["rhythm_onset_f1"] = f1
        else:
            out["rhythm_onset_f1"] = 0.0

    return out


def extract_blind_classifier_features(grid: np.ndarray) -> np.ndarray:
    """Compact physics-invariant feature vector from a 16x24 spectrogram for blinded classification."""
    g = np.clip(np.asarray(grid, dtype=np.float64), 0.0, 1.0)
    if np.max(g) > 1e-9:
        g = g / np.max(g)

    mean_f = np.mean(g, axis=1)  # 16
    std_f = np.std(g, axis=1)    # 16
    mean_t = np.mean(g, axis=0)  # 24
    std_t = np.std(g, axis=0)    # 24

    # Temporal flux (high for percussion & sweeps, near 0 for steady tones/chords/vowels)
    flux = np.mean(np.abs(np.diff(g, axis=1)))
    # Frame energy sparsity / peakiness
    t_peakiness = float(np.max(mean_t) / (np.mean(mean_t) + 1e-6))
    t_std = float(np.std(mean_t))
    # Spectral sparsity / entropy
    f_prob = mean_f / (np.sum(mean_f) + 1e-9)
    f_entropy = float(-np.sum(f_prob * np.log(f_prob + 1e-9)))
    f_active_bins = float(np.sum(mean_f > 0.25))

    # Spectral centroid over time -> variance & slope
    col_sum = np.sum(g, axis=0) + 1e-9
    centroids = np.sum(FREQ_CENTERS[:, None] * g, axis=0) / col_sum
    c_std = float(np.std(centroids) / 1000.0)
    c_range = float((np.max(centroids) - np.min(centroids)) / 1000.0)
    c_abs_diff = float(np.mean(np.abs(np.diff(centroids))) / 1000.0)

    # Bandwidth per frame
    bw = np.sqrt(np.sum(((FREQ_CENTERS[:, None] - centroids[None, :]) ** 2) * g, axis=0) / col_sum)
    bw_mean = float(np.mean(bw) / 1000.0)

    # Number of distinct spectral peaks
    peaks, _ = find_peaks(mean_f / (np.max(mean_f) + 1e-9), height=0.25, distance=1)
    n_peaks = float(len(peaks))

    return np.concatenate([
        mean_f,
        std_f,
        [flux, t_peakiness, t_std, f_entropy, f_active_bins, c_std, c_range, c_abs_diff, bw_mean, n_peaks],
    ])


def train_blinded_classifier(part_b_items: List[Dict[str, Any]], seed: int = 42):
    """Train a blinded 5-way category classifier ONLY on ground-truth synthetic spectrograms (Part B train set).

    Completely blind to any LLM output!
    """
    X_train, y_train = [], []
    rng = np.random.default_rng(seed)
    for item in part_b_items:
        if item["split"] != "train":
            continue
        g = wav_to_grid_16x24(item["wav"], quantize=False)
        X_train.append(extract_blind_classifier_features(g))
        y_train.append(item["cat_idx"])
        # Also add a lightly quantized + jittered copy so classifier is robust to 0-9 grid quantization
        gq = np.round(g * 9.0) / 9.0
        gq = np.clip(gq + rng.normal(0.0, 0.03, size=gq.shape), 0.0, 1.0)
        X_train.append(extract_blind_classifier_features(gq))
        y_train.append(item["cat_idx"])

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000, random_state=seed),
    )
    clf.fit(np.array(X_train), np.array(y_train))
    return clf


def bootstrap_ci(values: List[float], n_boot: int = 1000, ci: float = 0.95, seed: int = 42) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via nonparametric bootstrap."""
    arr = np.asarray([v for v in values if v is not None and not math.isnan(v)], dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    n = len(arr)
    for i in range(n_boot):
        means[i] = np.mean(arr[rng.integers(0, n, size=n)])
    alpha = (1.0 - ci) / 2.0
    return float(np.mean(arr)), float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def paired_permutation_pvalue(a: List[float], b: List[float], n_perm: int = 5000, seed: int = 42) -> float:
    """Two-sided paired permutation test p-value for mean(a - b) != 0."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    obs = abs(float(np.mean(diff)))
    if obs < 1e-12:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    null_means = np.abs(np.mean(signs * diff[None, :], axis=1))
    return float((np.sum(null_means >= obs) + 1) / (n_perm + 1))
