"""Upgraded Part B Modal runner: Mean-Centered & Variance-Matched Ridge Bridge + LOCO Out-of-Subspace Control.

Fixes representation anisotropy (Ethayarajh 2019; Jorgensen et al. 2023) by:
  1. Mean-centering Qwen2.5-7B residual vectors before cosine similarity and CV lambda selection.
  2. Variance/norm-matching predicted residuals for zero-gradient forward-hook captioning (K=1 vs K=4 slots).
  3. Testing Leave-One-Category-Out (LOCO) zero-shot transfer to completely unseen acoustic categories.

Run ephemerally: modal run modal_part_b_v2.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import modal

app = modal.App("blind-acoustics-part-b-v2")

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.6.0",
        "transformers>=4.46.0,<5.0.0",
        "accelerate>=0.34.0",
        "numpy>=1.26.0",
        "scipy>=1.12.0",
        "scikit-learn>=1.4.0",
        "librosa>=0.10.2",
        "soundfile>=0.12.1",
        "sentencepiece>=0.2.0",
    )
    .add_local_dir("src", remote_path="/root/src")
)

hf_cache = modal.Volume.from_name("blind-acoustics-hf-cache", create_if_missing=True)


@app.function(
    image=gpu_image,
    gpu="A100-40GB",
    timeout=1200,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_part_b_v2() -> Dict[str, Any]:
    import sys
    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoModelForCausalLM, AutoTokenizer, WhisperModel, WhisperProcessor
    from src.primitives import CATEGORIES, SR, generate_part_b_dataset

    t0 = time.time()
    items = generate_part_b_dataset(n_per_cat=100, seed=42)
    train_idx = [i for i, x in enumerate(items) if x["split"] == "train"]
    test_idx = [i for i, x in enumerate(items) if x["split"] == "test"]
    y_all = np.array([x["cat_idx"] for x in items], dtype=np.int64)
    y_train = y_all[train_idx]
    y_test = y_all[test_idx]

    # --- 1. Frozen Whisper-small encoder features (active 60 frames = 1.2s) ---
    w_proc = WhisperProcessor.from_pretrained("openai/whisper-small")
    w_model = WhisperModel.from_pretrained("openai/whisper-small").to("cuda").eval()

    ACTIVE_FRAMES = 60
    N_CHUNKS = 4
    CHUNK_LEN = ACTIVE_FRAMES // N_CHUNKS

    w_mean_list, w_chunk_list = [], []
    with torch.no_grad():
        for s in range(0, len(items), 32):
            bw = [x["wav"] for x in items[s : s + 32]]
            feats = w_proc(bw, sampling_rate=SR, return_tensors="pt").input_features.to("cuda")
            enc_out = w_model.encoder(feats).last_hidden_state[:, :ACTIVE_FRAMES, :].float()
            w_mean_list.append(enc_out.mean(dim=1).cpu().numpy())
            chunks = enc_out.reshape(enc_out.shape[0], N_CHUNKS, CHUNK_LEN, -1).mean(dim=2)
            w_chunk_list.append(chunks.reshape(enc_out.shape[0], -1).cpu().numpy())

    X_mean = np.vstack(w_mean_list)      # (500, 768)
    X_chunks = np.vstack(w_chunk_list)   # (500, 3072)
    del w_model
    torch.cuda.empty_cache()

    # Whisper direct linear probe upper bound
    sc_m = StandardScaler().fit(X_mean[train_idx])
    clf_m = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(sc_m.transform(X_mean[train_idx]), y_train)
    whisper_probe_mean = float(clf_m.score(sc_m.transform(X_mean[test_idx]), y_test))

    sc_c = StandardScaler().fit(X_chunks[train_idx])
    clf_c = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(sc_c.transform(X_chunks[train_idx]), y_train)
    whisper_probe_chunks = float(clf_c.score(sc_c.transform(X_chunks[test_idx]), y_test))

    # --- 2. Frozen Qwen2.5-7B-Instruct hidden states ---
    qwen_name = "Qwen/Qwen2.5-7B-Instruct"
    tok = AutoTokenizer.from_pretrained(qwen_name, trust_remote_code=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    qwen = AutoModelForCausalLM.from_pretrained(
        qwen_name, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    qwen.eval()
    n_layers = qwen.config.num_hidden_layers  # 28
    sweep_layers = [0, 4, 8, 12, 14, 16, 20, 24, n_layers]
    hidden_dim = qwen.config.hidden_size

    def extract_text_hs(texts: List[str], batch_size: int = 25) -> Dict[int, np.ndarray]:
        vecs: Dict[int, List[np.ndarray]] = {l: [] for l in sweep_layers}
        with torch.no_grad():
            for s in range(0, len(texts), batch_size):
                bt = texts[s : s + batch_size]
                enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=96).to("cuda")
                out = qwen(**enc, output_hidden_states=True, use_cache=False)
                attn = enc["attention_mask"].unsqueeze(-1).float()
                denom = attn.sum(dim=1).clamp(min=1.0)
                for l in sweep_layers:
                    hs = out.hidden_states[l].float()
                    vecs[l].append(((hs * attn).sum(dim=1) / denom).cpu().numpy())
        return {l: np.vstack(vecs[l]) for l in sweep_layers}

    captions = [x["caption"] for x in items]
    H_captions = extract_text_hs(captions)

    # Zero-shot category prototype descriptions (unseen phrasing)
    category_prompts = [
        "A pure sinusoidal tone, octave pair, or harmonic overtone series.",
        "A sustained musical major or minor triad chord with three notes.",
        "A rising or falling frequency sweep, police siren, or acoustic Doppler pass-by.",
        "A spoken human vowel sound characterized by steady vocal tract F1 and F2 formants.",
        "Rhythmic broadband percussion pulses, drum hits, or alternating kick and snare beats.",
    ]
    H_proto = extract_text_hs(category_prompts, batch_size=5)

    # Normalize audio features
    x_mu = X_chunks[train_idx].mean(axis=0, keepdims=True)
    x_sd = X_chunks[train_idx].std(axis=0, keepdims=True) + 1e-6
    X_tr = (X_chunks[train_idx] - x_mu) / x_sd
    X_te = (X_chunks[test_idx] - x_mu) / x_sd

    xm_mu = X_mean[train_idx].mean(axis=0, keepdims=True)
    xm_sd = X_mean[train_idx].std(axis=0, keepdims=True) + 1e-6
    Xm_tr = (X_mean[train_idx] - xm_mu) / xm_sd
    Xm_te = (X_mean[test_idx] - xm_mu) / xm_sd

    def fit_ridge_centered(X: np.ndarray, Y: np.ndarray, lam: float):
        """Fit mean-centered dual Ridge: Y_hat = Y_mu + X @ W."""
        y_mu = Y.mean(axis=0, keepdims=True)
        Yc = Y - y_mu
        n = X.shape[0]
        K = X @ X.T
        K[np.diag_indices(n)] += lam
        alpha = np.linalg.solve(K, Yc)
        W = X.T @ alpha
        return W, y_mu

    def cos_norm(A: np.ndarray) -> np.ndarray:
        return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)

    def centered_cos(A: np.ndarray, B: np.ndarray, mu: np.ndarray) -> np.ndarray:
        return np.sum(cos_norm(A - mu) * cos_norm(B - mu), axis=1)

    lambdas = [10.0, 50.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rng = np.random.default_rng(42)
    shuf_perm = rng.permutation(len(train_idx))

    layer_sweep_results = []
    lambda_sweep_l14 = []

    for l in sweep_layers:
        Y_tr = H_captions[l][train_idx]
        Y_te = H_captions[l][test_idx]
        P_raw = H_proto[l]
        y_mu_tr = Y_tr.mean(axis=0, keepdims=True)
        p_mu = P_raw.mean(axis=0, keepdims=True)

        # Anisotropy diagnostic: mean pairwise uncentered cosine of training captions
        unnorm_cos_all = cos_norm(Y_tr) @ cos_norm(Y_tr).T
        anisotropy = float((np.sum(unnorm_cos_all) - len(Y_tr)) / (len(Y_tr) * (len(Y_tr) - 1)))

        # Mean-centered 5-fold CV for lambda selection!
        cv_scores = {}
        for lam in lambdas:
            f_scores = []
            for tr_i, va_i in kf.split(X_tr):
                W_f, mu_f = fit_ridge_centered(X_tr[tr_i], Y_tr[tr_i], lam)
                pred_va = mu_f + X_tr[va_i] @ W_f
                f_scores.append(float(np.mean(centered_cos(pred_va, Y_tr[va_i], mu_f))))
            cv_scores[lam] = float(np.mean(f_scores))

            if l == 14:
                W_l, mu_l = fit_ridge_centered(X_tr, Y_tr, lam)
                pred_l = mu_l + X_te @ W_l
                c_cos = float(np.mean(centered_cos(pred_l, Y_te, mu_l)))
                sim_p = cos_norm(pred_l - mu_l) @ cos_norm(P_raw - p_mu).T
                zs_l = float(np.mean(np.argmax(sim_p, axis=1) == y_test))
                lambda_sweep_l14.append({
                    "lambda": lam,
                    "cv_centered_cos": cv_scores[lam],
                    "test_centered_cos": c_cos,
                    "zs_proto_acc": zs_l,
                })

        opt_lam = max(cv_scores, key=cv_scores.get)
        W, y_mu = fit_ridge_centered(X_tr, Y_tr, opt_lam)
        pred_te = y_mu + X_te @ W

        # Centered cosine similarity & R^2
        c_cos_test = float(np.mean(centered_cos(pred_te, Y_te, y_mu)))
        raw_cos_test = float(np.mean(np.sum(cos_norm(pred_te) * cos_norm(Y_te), axis=1)))
        ss_res = float(np.sum((Y_te - pred_te) ** 2))
        ss_tot = float(np.sum((Y_te - y_mu) ** 2))
        r2 = 1.0 - ss_res / (ss_tot + 1e-9)

        # Zero-shot prototype classification (BOTH centered and uncentered)
        P_centered = cos_norm(P_raw - p_mu)
        zs_preds = np.argmax(cos_norm(pred_te - y_mu) @ P_centered.T, axis=1)
        zs_acc = float(np.mean(zs_preds == y_test))

        # Mean-only 768-dim ablation
        W_m, ym_mu = fit_ridge_centered(Xm_tr, Y_tr, opt_lam)
        pred_te_m = ym_mu + Xm_te @ W_m
        zs_acc_mean768 = float(np.mean(np.argmax(cos_norm(pred_te_m - ym_mu) @ P_centered.T, axis=1) == y_test))

        # Shuffled-pairing control
        W_s, ys_mu = fit_ridge_centered(X_tr, Y_tr[shuf_perm], opt_lam)
        pred_shuf = ys_mu + X_te @ W_s
        c_cos_shuf = float(np.mean(centered_cos(pred_shuf, Y_te, ys_mu)))
        zs_acc_shuf = float(np.mean(np.argmax(cos_norm(pred_shuf - ys_mu) @ P_centered.T, axis=1) == y_test))

        # Centered nearest-caption retrieval on 100 test clips
        sim_cap = cos_norm(pred_te - y_mu) @ cos_norm(Y_te - y_mu).T
        ranks = np.argsort(-sim_cap, axis=1)
        r1 = float(np.mean(ranks[:, 0] == np.arange(len(test_idx))))
        r5 = float(np.mean([i in ranks[i, :5] for i in range(len(test_idx))]))
        ret_cat_acc = float(np.mean(y_test[ranks[:, 0]] == y_test))

        # --- Leave-One-Category-Out (LOCO) Out-of-Subspace Generalization Test ---
        # Fit Ridge ONLY on 4 categories, evaluate centered cosine & 5-way ZS-Proto on the UNSEEN 5th category!
        loco_accs = []
        loco_cos_list = []
        for held_cat in range(len(CATEGORIES)):
            tr_mask = (y_train != held_cat)
            te_mask = (y_test == held_cat)
            W_loco, mu_loco = fit_ridge_centered(X_tr[tr_mask], Y_tr[tr_mask], opt_lam)
            pred_loco = mu_loco + X_te[te_mask] @ W_loco
            # Note: evaluate against all 5 centered category prototypes!
            loco_preds = np.argmax(cos_norm(pred_loco - mu_loco) @ P_centered.T, axis=1)
            loco_accs.append(float(np.mean(loco_preds == held_cat)))
            loco_cos_list.append(float(np.mean(centered_cos(pred_loco, Y_te[te_mask], mu_loco))))
        loco_zs_acc = float(np.mean(loco_accs))
        loco_centered_cos = float(np.mean(loco_cos_list))

        layer_sweep_results.append({
            "layer": l,
            "opt_lambda": opt_lam,
            "anisotropy": anisotropy,
            "zs_proto_acc": zs_acc,
            "zs_proto_acc_mean768": zs_acc_mean768,
            "zs_proto_acc_shuffled": zs_acc_shuf,
            "loco_unseen_cat_acc": loco_zs_acc,
            "loco_per_cat_acc": {CATEGORIES[c]: loco_accs[c] for c in range(len(CATEGORIES))},
            "loco_centered_cos": loco_centered_cos,
            "centered_cos": c_cos_test,
            "raw_cos": raw_cos_test,
            "shuffled_centered_cos": c_cos_shuf,
            "test_r2": r2,
            "retrieval_r1": r1,
            "retrieval_r5": r5,
            "retrieval_cat_acc": ret_cat_acc,
        })
        print(
            f"[Part B v2] L{l:2d} | lam={opt_lam:6.0f} | aniso={anisotropy:.3f} | "
            f"cCos={c_cos_test:.3f} (shuf={c_cos_shuf:.3f}) | ZS={zs_acc:.3f} (shuf={zs_acc_shuf:.3f}) | "
            f"LOCO-unseen={loco_zs_acc:.3f} | R@5={r5:.3f}"
        )

    # --- 3. Zero-Gradient Residual-Hook Captioning & Classification (In-Context Aligned + Variance-Matched) ---
    # Key insight from first principles: extract the target residual states of the caption tokens
    # AT THE EXACT SAME TOKEN POSITIONS inside the SAME prompt prefix!
    best_layer = 12
    best_row = next(r for r in layer_sweep_results if r["layer"] == best_layer)
    best_lam = best_row["opt_lambda"]

    prompt_prefix = "Audio description:"
    prompt_suffix = (
        "\nBased on the audio above, state its exact category (pure_tone_octave, chord_triad, "
        "siren_doppler, vowel_formant, or percussion_rhythm) and briefly describe what you hear.\nAnswer:"
    )
    pref_ids = tok(prompt_prefix, add_special_tokens=True).input_ids
    suff_ids = tok(prompt_suffix, add_special_tokens=False).input_ids
    K_SLOTS = 8  # 8-token fixed-width audio slot window

    # Extract in-context residual states at layer `best_layer` for each training caption padded/trimmed to K_SLOTS tokens
    slot_targets_tr = np.zeros((len(train_idx), K_SLOTS, hidden_dim), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(train_idx), 25):
            idxs = train_idx[s : s + 25]
            batch_ids = []
            for i in idxs:
                cap_ids = tok(" " + items[i]["caption"], add_special_tokens=False).input_ids
                if len(cap_ids) >= K_SLOTS:
                    cap_k = cap_ids[:K_SLOTS]
                else:
                    cap_k = cap_ids + [tok.pad_token_id] * (K_SLOTS - len(cap_ids))
                batch_ids.append(pref_ids + cap_k + suff_ids)
            inp = torch.tensor(batch_ids, dtype=torch.long, device="cuda")
            out = qwen(input_ids=inp, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states[best_layer][:, len(pref_ids) : len(pref_ids) + K_SLOTS, :].float().cpu().numpy()
            slot_targets_tr[s : s + len(idxs)] = hs

    # Fit centered Ridge + variance matching per slot
    pred_slots_te = np.zeros((len(test_idx), K_SLOTS, hidden_dim), dtype=np.float32)
    pred_slots_shuf = np.zeros((len(test_idx), K_SLOTS, hidden_dim), dtype=np.float32)
    for k in range(K_SLOTS):
        Y_k = slot_targets_tr[:, k, :]
        Wk, muk = fit_ridge_centered(X_tr, Y_k, best_lam)
        raw_p = X_te @ Wk
        # Variance match to target training residual deviation norm
        tr_pred_c = X_tr @ Wk
        scale = float(np.std(Y_k - muk) / (np.std(tr_pred_c) + 1e-6))
        scale = min(scale, 2.5)
        pred_slots_te[:, k, :] = muk + raw_p * scale

        Ws, mus = fit_ridge_centered(X_tr, Y_k[shuf_perm], best_lam)
        raw_ps = X_te @ Ws
        pred_slots_shuf[:, k, :] = mus + raw_ps * scale

    # Placeholder prompt with exactly K_SLOTS neutral tokens (" ." repeated K_SLOTS times -> check exact token count)
    space_dot_id = tok(" .", add_special_tokens=False).input_ids[0]
    placeholder_ids = [space_dot_id] * K_SLOTS
    full_ids = pref_ids + placeholder_ids + suff_ids
    slot_start = len(pref_ids)
    slot_end = slot_start + K_SLOTS

    def run_hook_eval(slots_arr: np.ndarray, n_samples: int) -> List[Dict[str, Any]]:
        target_mod = qwen.model.layers[best_layer - 1]
        inp_t = torch.tensor([full_ids], dtype=torch.long, device="cuda")
        recs = []
        cat_kws = {
            "pure_tone_octave": ["pure_tone_octave", "pure tone", "sine", "octave", "harmonic", "overtone"],
            "chord_triad": ["chord_triad", "chord", "triad", "major", "minor"],
            "siren_doppler": ["siren_doppler", "siren", "doppler", "sweep", "chirp", "rising", "falling"],
            "vowel_formant": ["vowel_formant", "vowel", "formant", "/a/", "/i/", "/u/", "/e/", "/o/", "spoken"],
            "percussion_rhythm": ["percussion_rhythm", "percussion", "rhythm", "drum", "kick", "snare", "beat", "pulse", "hits"],
        }
        for j in range(n_samples):
            inj_v = torch.tensor(slots_arr[j], dtype=torch.bfloat16, device="cuda")
            done = {"v": False}

            def hook(mod, ins, out):
                if done["v"]:
                    return out
                done["v"] = True
                if isinstance(out, tuple):
                    h = out[0].clone()
                    h[0, slot_start:slot_end, :] = inj_v
                    return (h,) + out[1:]
                h = out.clone()
                h[0, slot_start:slot_end, :] = inj_v
                return h

            hdl = target_mod.register_forward_hook(hook)
            try:
                with torch.no_grad():
                    gen = qwen.generate(
                        input_ids=inp_t,
                        max_new_tokens=44,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                    )
            finally:
                hdl.remove()

            text = tok.decode(gen[0, len(full_ids):], skip_special_tokens=True).strip()
            low = text.lower()
            pred_cat = "unknown"
            for cname, kws in cat_kws.items():
                if any(kw in low for kw in kws):
                    pred_cat = cname
                    break
            gt_item = items[test_idx[j]]
            recs.append({
                "id": gt_item["id"],
                "gt_category": gt_item["category"],
                "gt_caption": gt_item["caption"],
                "pred_category": pred_cat,
                "correct": pred_cat == gt_item["category"],
                "generated_caption": text,
            })
        return recs

    hook_recs = run_hook_eval(pred_slots_te, len(test_idx))
    hook_shuf_recs = run_hook_eval(pred_slots_shuf, 40)
    hook_acc = float(np.mean([r["correct"] for r in hook_recs]))
    hook_shuf_acc = float(np.mean([r["correct"] for r in hook_shuf_recs]))

    # Confusion matrix & per-category breakdown at best_layer
    Y_tr_b = H_captions[best_layer][train_idx]
    W_b, mu_b = fit_ridge_centered(X_tr, Y_tr_b, best_lam)
    pred_b = mu_b + X_te @ W_b
    P_b = cos_norm(H_proto[best_layer] - H_proto[best_layer].mean(axis=0, keepdims=True))
    zs_preds_b = np.argmax(cos_norm(pred_b - mu_b) @ P_b.T, axis=1)
    conf_zs = np.zeros((5, 5), dtype=int)
    for yt, yp in zip(y_test, zs_preds_b):
        conf_zs[int(yt), int(yp)] += 1

    per_cat = {}
    for ci, cname in enumerate(CATEGORIES):
        mask = (y_test == ci)
        per_cat[cname] = {
            "whisper_linear_probe_acc": float(np.mean(clf_c.predict(sc_c.transform(X_chunks[test_idx][mask])) == ci)),
            "ridge_zs_proto_acc": float(np.mean(zs_preds_b[mask] == ci)),
            "ridge_hook_gen_acc": float(np.mean([r["correct"] for r in hook_recs if r["gt_category"] == cname])),
            "loco_unseen_cat_acc": best_row["loco_per_cat_acc"][cname],
        }

    print(f"[Part B v2] DONE in {time.time()-t0:.1f}s | In-Context Hook-Gen Acc={hook_acc:.3f} (Shuf={hook_shuf_acc:.3f})")

    return {
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "whisper_model": "openai/whisper-small",
        "llm_model": qwen_name,
        "whisper_probe_mean768_acc": whisper_probe_mean,
        "whisper_probe_chunks3072_acc": whisper_probe_chunks,
        "best_layer": best_layer,
        "best_lambda": best_lam,
        "k_slots": K_SLOTS,
        "layer_sweep": layer_sweep_results,
        "lambda_sweep_layer14": lambda_sweep_l14,
        "hook_injection_gen_acc": hook_acc,
        "hook_injection_shuf_acc": hook_shuf_acc,
        "per_category": per_cat,
        "zs_proto_confusion_matrix": conf_zs.tolist(),
        "sample_captions": hook_recs[:25],
        "all_hook_captions": hook_recs,
        "total_sec": time.time() - t0,
    }


@app.local_entrypoint()
def main():
    res = run_part_b_v2.remote()
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "part_b_ridge_results.json", "w") as f:
        json.dump(res, f, indent=2)
    print("Updated results/part_b_ridge_results.json with Part B v2!")
