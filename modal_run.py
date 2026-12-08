"""Ephemeral Modal GPU runner for Blind Acoustics (Part A + Part B).

Run with:
    modal run modal_run.py

Containers are strictly ephemeral (never deployed) and scale to zero automatically on exit.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import modal

app = modal.App("blind-acoustics-experiment")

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


# ---------------------------------------------------------------------------
# PART A: Zero-Shot Spectrogram Generation on Modal GPU
# ---------------------------------------------------------------------------
def _run_part_a_impl(model_name: str, modes: List[str], batch_size: int = 10) -> Dict[str, Any]:
    import sys
    sys.path.insert(0, "/root")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.primitives import build_part_a_primitives
    from src.prompting import build_prompt

    t0 = time.time()
    print(f"[Part A] Loading {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    load_sec = time.time() - t0
    print(f"[Part A] Loaded {model_name} in {load_sec:.1f}s")

    prims = build_part_a_primitives()
    results_by_mode: Dict[str, List[Dict[str, Any]]] = {}

    for mode in modes:
        m_t0 = time.time()
        max_new = 900 if mode == "physics_cot" else 620
        formatted_prompts = []
        for p in prims:
            sys_p, usr_p = build_prompt(p, mode=mode)
            messages = [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr_p},
            ]
            txt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            formatted_prompts.append(txt)

        outputs: List[Dict[str, Any]] = []
        for start in range(0, len(prims), batch_size):
            end = min(start + batch_size, len(prims))
            batch_txt = formatted_prompts[start:end]
            enc = tokenizer(batch_txt, return_tensors="pt", padding=True).to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            for b_idx in range(end - start):
                prim = prims[start + b_idx]
                gen_tokens = gen[b_idx, in_len:]
                resp = tokenizer.decode(gen_tokens, skip_special_tokens=True)
                outputs.append({
                    "id": prim.id,
                    "category": prim.category,
                    "name": prim.name,
                    "raw_response": resp,
                    "n_tokens": int(len(gen_tokens)),
                })
            print(f"[Part A] {model_name} | {mode}: {end}/{len(prims)} done ({time.time()-m_t0:.1f}s)")

        results_by_mode[mode] = outputs

    return {
        "model_name": model_name,
        "load_sec": load_sec,
        "total_sec": time.time() - t0,
        "modes": results_by_mode,
    }


@app.function(
    image=gpu_image,
    gpu="A10G",
    timeout=1200,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_part_a_a10g(model_name: str, modes: List[str], batch_size: int = 12) -> Dict[str, Any]:
    return _run_part_a_impl(model_name, modes, batch_size=batch_size)


@app.function(
    image=gpu_image,
    gpu="A100-40GB",
    timeout=1200,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_part_a_a100(model_name: str, modes: List[str], batch_size: int = 10) -> Dict[str, Any]:
    return _run_part_a_impl(model_name, modes, batch_size=batch_size)


# ---------------------------------------------------------------------------
# PART B: Zero-Gradient Audio-to-Text Ridge Bridge (Whisper-small -> Qwen2.5-7B)
# ---------------------------------------------------------------------------
@app.function(
    image=gpu_image,
    gpu="A100-40GB",
    timeout=1200,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_part_b_ridge_bridge() -> Dict[str, Any]:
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
    print("[Part B] Generating 500 synthetic acoustic clips ...")
    items = generate_part_b_dataset(n_per_cat=100, seed=42)
    train_idx = [i for i, x in enumerate(items) if x["split"] == "train"]
    test_idx = [i for i, x in enumerate(items) if x["split"] == "test"]
    y_all = np.array([x["cat_idx"] for x in items], dtype=np.int64)
    y_train = y_all[train_idx]
    y_test = y_all[test_idx]

    # --- Step 1: Extract frozen Whisper-small encoder embeddings ---
    print("[Part B] Loading openai/whisper-small ...")
    w_proc = WhisperProcessor.from_pretrained("openai/whisper-small")
    w_model = WhisperModel.from_pretrained("openai/whisper-small").to("cuda").eval()

    # 1.2s audio at 50 Hz Whisper encoder frame rate = 60 active frames
    ACTIVE_FRAMES = 60
    N_CHUNKS = 4
    CHUNK_LEN = ACTIVE_FRAMES // N_CHUNKS  # 15 frames = 0.3s each

    whisper_mean_list = []
    whisper_chunk_list = []
    bs_w = 32
    with torch.no_grad():
        for s in range(0, len(items), bs_w):
            batch_wavs = [x["wav"] for x in items[s : s + bs_w]]
            feats = w_proc(batch_wavs, sampling_rate=SR, return_tensors="pt").input_features.to("cuda")
            enc_out = w_model.encoder(feats).last_hidden_state  # (B, 1500, 768)
            active = enc_out[:, :ACTIVE_FRAMES, :].float()      # (B, 60, 768)
            g_mean = active.mean(dim=1)                         # (B, 768)
            # 4 temporal chunks -> (B, 4, 768) -> flatten to (B, 3072)
            chunks = active.reshape(active.shape[0], N_CHUNKS, CHUNK_LEN, -1).mean(dim=2)
            whisper_mean_list.append(g_mean.cpu().numpy())
            whisper_chunk_list.append(chunks.reshape(active.shape[0], -1).cpu().numpy())

    X_mean = np.vstack(whisper_mean_list)    # (500, 768)
    X_chunks = np.vstack(whisper_chunk_list) # (500, 3072)
    del w_model
    torch.cuda.empty_cache()
    print(f"[Part B] Whisper features extracted: mean={X_mean.shape}, chunks={X_chunks.shape} ({time.time()-t0:.1f}s)")

    # Supervised Linear Probe Upper Bound directly on Whisper features
    scaler_m = StandardScaler().fit(X_mean[train_idx])
    clf_m = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(scaler_m.transform(X_mean[train_idx]), y_train)
    whisper_probe_mean_acc = float(clf_m.score(scaler_m.transform(X_mean[test_idx]), y_test))

    scaler_c = StandardScaler().fit(X_chunks[train_idx])
    clf_c = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(scaler_c.transform(X_chunks[train_idx]), y_train)
    whisper_probe_chunks_acc = float(clf_c.score(scaler_c.transform(X_chunks[test_idx]), y_test))
    print(f"[Part B] Whisper direct linear probe: mean={whisper_probe_mean_acc:.3f}, chunks={whisper_probe_chunks_acc:.3f}")

    # --- Step 2: Extract frozen Qwen2.5-7B-Instruct residual stream across layers ---
    qwen_name = "Qwen/Qwen2.5-7B-Instruct"
    print(f"[Part B] Loading {qwen_name} ...")
    tok = AutoTokenizer.from_pretrained(qwen_name, trust_remote_code=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    qwen = AutoModelForCausalLM.from_pretrained(
        qwen_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    qwen.eval()
    n_layers = qwen.config.num_hidden_layers  # 28
    sweep_layers = [0, 4, 8, 12, 14, 16, 20, 24, n_layers]
    hidden_dim = qwen.config.hidden_size      # 3584

    def extract_text_hidden_states(texts: List[str], batch_size: int = 25) -> Dict[int, np.ndarray]:
        layer_vecs: Dict[int, List[np.ndarray]] = {l: [] for l in sweep_layers}
        with torch.no_grad():
            for s in range(0, len(texts), batch_size):
                bt = texts[s : s + batch_size]
                enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=96).to("cuda")
                out = qwen(**enc, output_hidden_states=True, use_cache=False)
                attn = enc["attention_mask"].unsqueeze(-1).float()  # (B, T, 1)
                denom = attn.sum(dim=1).clamp(min=1.0)
                for l in sweep_layers:
                    hs = out.hidden_states[l].float()
                    # Mean-pool over non-padding tokens
                    pooled = (hs * attn).sum(dim=1) / denom
                    layer_vecs[l].append(pooled.cpu().numpy())
        return {l: np.vstack(layer_vecs[l]) for l in sweep_layers}

    captions = [x["caption"] for x in items]
    H_captions = extract_text_hidden_states(captions)

    # Zero-shot category prototype descriptions (never seen verbatim during Ridge training)
    category_prompts = [
        "A pure sinusoidal tone, octave pair, or harmonic overtone series.",
        "A sustained musical major or minor triad chord with three notes.",
        "A rising or falling frequency sweep, police siren, or acoustic Doppler pass-by.",
        "A spoken human vowel sound characterized by steady vocal tract F1 and F2 formants.",
        "Rhythmic broadband percussion pulses, drum hits, or alternating kick and snare beats.",
    ]
    H_proto = extract_text_hidden_states(category_prompts, batch_size=5)
    print(f"[Part B] Extracted Qwen2.5-7B hidden states across {len(sweep_layers)} layers ({time.time()-t0:.1f}s)")

    # --- Step 3: Closed-form Ridge Bridge across layers & lambdas ---
    # Normalize audio features with train mean/std + bias term
    X_feat = X_chunks  # (500, 3072) preserves spectral + temporal info
    x_mu = X_feat[train_idx].mean(axis=0, keepdims=True)
    x_sd = X_feat[train_idx].std(axis=0, keepdims=True) + 1e-6
    X_tr = np.hstack([(X_feat[train_idx] - x_mu) / x_sd, np.ones((len(train_idx), 1))])
    X_te = np.hstack([(X_feat[test_idx] - x_mu) / x_sd, np.ones((len(test_idx), 1))])

    # Also evaluate 768-dim mean-only Whisper features for ablation
    xm_mu = X_mean[train_idx].mean(axis=0, keepdims=True)
    xm_sd = X_mean[train_idx].std(axis=0, keepdims=True) + 1e-6
    Xm_tr = np.hstack([(X_mean[train_idx] - xm_mu) / xm_sd, np.ones((len(train_idx), 1))])
    Xm_te = np.hstack([(X_mean[test_idx] - xm_mu) / xm_sd, np.ones((len(test_idx), 1))])

    def fit_ridge_dual(X: np.ndarray, Y: np.ndarray, lam: float) -> np.ndarray:
        """Dual closed-form Ridge: W = X^T (X X^T + lam I)^(-1) Y  (exact, fast when N < D)."""
        n = X.shape[0]
        K = X @ X.T
        K[np.diag_indices(n)] += lam
        alpha = np.linalg.solve(K, Y)
        return X.T @ alpha

    def cos_norm(A: np.ndarray) -> np.ndarray:
        return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)

    lambdas = [1.0, 10.0, 100.0, 500.0, 1000.0, 5000.0]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rng = np.random.default_rng(42)
    shuffled_perm = rng.permutation(len(train_idx))

    layer_sweep_results = []
    lambda_sweep_mid = []
    best_layer = 14
    best_zs_acc = -1.0
    best_W = None
    best_lam = 100.0

    for l in sweep_layers:
        Y_tr = H_captions[l][train_idx]
        Y_te = H_captions[l][test_idx]
        P_cat = cos_norm(H_proto[l])  # (5, 3584)

        # Select lambda via 5-fold CV maximizing cosine similarity to held-out caption vector
        cv_scores = {}
        for lam in lambdas:
            fold_cos = []
            for tr_i, va_i in kf.split(X_tr):
                W_f = fit_ridge_dual(X_tr[tr_i], Y_tr[tr_i], lam)
                pred_va = X_tr[va_i] @ W_f
                c = np.sum(cos_norm(pred_va) * cos_norm(Y_tr[va_i]), axis=1)
                fold_cos.append(float(np.mean(c)))
            cv_scores[lam] = float(np.mean(fold_cos))
            if l == 14:
                # Also record test metrics for each lambda at mid-layer 14
                W_l = fit_ridge_dual(X_tr, Y_tr, lam)
                pred_te_l = X_te @ W_l
                proto_preds = np.argmax(cos_norm(pred_te_l) @ P_cat.T, axis=1)
                zs_acc_l = float(np.mean(proto_preds == y_test))
                cos_l = float(np.mean(np.sum(cos_norm(pred_te_l) * cos_norm(Y_te), axis=1)))
                lambda_sweep_mid.append({
                    "lambda": lam,
                    "cv_cosine": cv_scores[lam],
                    "test_cosine": cos_l,
                    "zs_proto_acc": zs_acc_l,
                })

        opt_lam = max(cv_scores, key=cv_scores.get)
        W = fit_ridge_dual(X_tr, Y_tr, opt_lam)
        pred_te = X_te @ W

        # 1. Zero-shot category prototype cosine classification
        sim_proto = cos_norm(pred_te) @ P_cat.T
        zs_preds = np.argmax(sim_proto, axis=1)
        zs_acc = float(np.mean(zs_preds == y_test))

        # 2. Mean cosine similarity & R^2 to ground-truth test caption residual
        test_cos = float(np.mean(np.sum(cos_norm(pred_te) * cos_norm(Y_te), axis=1)))
        ss_res = float(np.sum((Y_te - pred_te) ** 2))
        ss_tot = float(np.sum((Y_te - Y_te.mean(axis=0, keepdims=True)) ** 2))
        r2 = 1.0 - ss_res / (ss_tot + 1e-9)

        # 3. Nearest-caption retrieval on test set (100 candidates) -> R@1, R@5, and retrieved category acc
        sim_cap = cos_norm(pred_te) @ cos_norm(Y_te).T  # (100, 100)
        ranks = np.argsort(-sim_cap, axis=1)
        r_at_1 = float(np.mean(ranks[:, 0] == np.arange(len(test_idx))))
        r_at_5 = float(np.mean([i in ranks[i, :5] for i in range(len(test_idx))]))
        ret_cat_acc = float(np.mean(y_test[ranks[:, 0]] == y_test))

        # 4. Mean-only 768-dim ablation
        W_m = fit_ridge_dual(Xm_tr, Y_tr, opt_lam)
        pred_te_m = Xm_te @ W_m
        zs_acc_mean_only = float(np.mean(np.argmax(cos_norm(pred_te_m) @ P_cat.T, axis=1) == y_test))

        # 5. Shuffled-pairing control (random permutation of audio-text training pairs)
        W_shuf = fit_ridge_dual(X_tr, Y_tr[shuffled_perm], opt_lam)
        pred_shuf = X_te @ W_shuf
        zs_acc_shuf = float(np.mean(np.argmax(cos_norm(pred_shuf) @ P_cat.T, axis=1) == y_test))
        cos_shuf = float(np.mean(np.sum(cos_norm(pred_shuf) * cos_norm(Y_te), axis=1)))

        row = {
            "layer": l,
            "opt_lambda": opt_lam,
            "zs_proto_acc": zs_acc,
            "zs_proto_acc_mean_only": zs_acc_mean_only,
            "zs_proto_acc_shuffled": zs_acc_shuf,
            "test_cosine": test_cos,
            "shuffled_cosine": cos_shuf,
            "test_r2": r2,
            "retrieval_r1": r_at_1,
            "retrieval_r5": r_at_5,
            "retrieval_cat_acc": ret_cat_acc,
        }
        layer_sweep_results.append(row)
        print(
            f"[Part B] Layer {l:2d} | lam={opt_lam:6.1f} | ZS-Proto={zs_acc:.3f} (mean768={zs_acc_mean_only:.3f}, shuf={zs_acc_shuf:.3f}) "
            f"| RetCat={ret_cat_acc:.3f} | R@5={r_at_5:.3f} | cos={test_cos:.3f}"
        )

        # Pick best mid/late layer (>= 4, <= 24) for residual-hook captioning
        if 4 <= l <= 24 and zs_acc > best_zs_acc:
            best_zs_acc = zs_acc
            best_layer = l
            best_W = W
            best_lam = opt_lam

    # --- Step 4: Zero-Gradient Residual Injection into Frozen Qwen2.5-7B for Classification & Captioning ---
    # Fit K=4 token-position Ridge maps from X_tr -> layer `best_layer` residual states of the 4-token caption summary
    # AND test zero-gradient forward-hook injection into frozen Qwen2.5-7B!
    print(f"[Part B] Running zero-gradient residual-hook captioning at layer {best_layer} (lam={best_lam}) ...")

    # Build K=4 target residual vectors per training clip at `best_layer` by extracting the first 4 caption tokens
    K_SLOTS = 4
    slot_targets_tr = np.zeros((len(train_idx), K_SLOTS, hidden_dim), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(train_idx), 25):
            idxs = train_idx[s : s + 25]
            bt = [items[i]["caption"] for i in idxs]
            enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=64).to("cuda")
            out = qwen(**enc, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states[best_layer].float().cpu().numpy()  # (B, T, D)
            for b_i in range(len(idxs)):
                t_len = int(enc["attention_mask"][b_i].sum().item())
                # Sample K_SLOTS evenly across caption tokens
                pos = np.linspace(0, max(t_len - 1, 0), K_SLOTS).round().astype(int)
                slot_targets_tr[s + b_i] = hs[b_i, pos, :]

    # Fit closed-form Ridge for each of the K_SLOTS residual positions
    W_slots = [fit_ridge_dual(X_tr, slot_targets_tr[:, k, :], best_lam) for k in range(K_SLOTS)]
    pred_slots_te = np.stack([X_te @ W_slots[k] for k in range(K_SLOTS)], axis=1)  # (100, 4, 3584)

    # Also compute shuffled control slots
    W_slots_shuf = [fit_ridge_dual(X_tr, slot_targets_tr[shuffled_perm, k, :], best_lam) for k in range(K_SLOTS)]
    pred_slots_shuf = np.stack([X_te @ W_slots_shuf[k] for k in range(K_SLOTS)], axis=1)

    # Prompt template with 4 placeholder tokens whose residual stream at `best_layer` is replaced by audio-mapped vectors
    # Use a clean single-token placeholder repeated 4 times
    placeholder_str = " <audio> <audio> <audio> <audio>"
    prompt_prefix = "Listen to the audio representation:"
    prompt_suffix = (
        "\nClassify this audio into exactly one category (pure_tone_octave, chord_triad, "
        "siren_doppler, vowel_formant, percussion_rhythm) and write a one-sentence acoustic description.\n"
        "Category and description:"
    )

    # Identify exact token span of placeholder in tokenized prompt
    tok.padding_side = "left"
    pref_ids = tok(prompt_prefix, add_special_tokens=True).input_ids
    mid_ids = tok(placeholder_str, add_special_tokens=False).input_ids
    suff_ids = tok(prompt_suffix, add_special_tokens=False).input_ids
    full_ids = pref_ids + mid_ids + suff_ids
    slot_start = len(pref_ids)
    slot_end = slot_start + len(mid_ids)
    n_mid = len(mid_ids)
    print(f"[Part B] Injection prompt tokens={len(full_ids)}, placeholder span=[{slot_start}:{slot_end}] (len={n_mid})")

    # Map K_SLOTS=4 vectors to n_mid token positions via nearest/linear assignment
    def run_hooked_generation(slots_arr: np.ndarray, n_samples: int = 100) -> List[Dict[str, Any]]:
        target_module = qwen.model.layers[best_layer - 1]  # output of layer (best_layer-1) == hidden_states[best_layer]
        gen_records = []
        input_tensor = torch.tensor([full_ids], dtype=torch.long, device="cuda")

        for j in range(n_samples):
            # Interpolate 4 slots to n_mid positions
            vec_np = slots_arr[j]  # (4, 3584)
            idx_map = np.linspace(0, K_SLOTS - 1, n_mid).round().astype(int)
            inject_vec = torch.tensor(vec_np[idx_map], dtype=torch.bfloat16, device="cuda")  # (n_mid, 3584)

            injected_once = {"done": False}

            def hook_fn(module, inputs, output):
                if injected_once["done"]:
                    return output
                injected_once["done"] = True
                if isinstance(output, tuple):
                    hs = output[0].clone()
                    hs[0, slot_start:slot_end, :] = inject_vec
                    return (hs,) + output[1:]
                hs = output.clone()
                hs[0, slot_start:slot_end, :] = inject_vec
                return hs

            handle = target_module.register_forward_hook(hook_fn)
            try:
                with torch.no_grad():
                    out_ids = qwen.generate(
                        input_ids=input_tensor,
                        max_new_tokens=48,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                    )
            finally:
                handle.remove()

            gen_text = tok.decode(out_ids[0, len(full_ids):], skip_special_tokens=True).strip()
            gt_item = items[test_idx[j]]
            # Check if generated text identifies the right category
            low = gen_text.lower()
            pred_cat = "unknown"
            cat_keywords = {
                "pure_tone_octave": ["pure_tone_octave", "pure tone", "sine", "octave", "harmonic", "overtone"],
                "chord_triad": ["chord_triad", "chord", "triad", "major", "minor"],
                "siren_doppler": ["siren_doppler", "siren", "doppler", "sweep", "chirp", "rising", "falling"],
                "vowel_formant": ["vowel_formant", "vowel", "formant", "/a/", "/i/", "/u/", "/e/", "/o/", "spoken"],
                "percussion_rhythm": ["percussion_rhythm", "percussion", "rhythm", "drum", "kick", "snare", "beat", "pulse", "hits"],
            }
            for cname, kws in cat_keywords.items():
                if any(kw in low for kw in kws):
                    pred_cat = cname
                    break

            gen_records.append({
                "id": gt_item["id"],
                "gt_category": gt_item["category"],
                "gt_caption": gt_item["caption"],
                "pred_category": pred_cat,
                "correct": pred_cat == gt_item["category"],
                "generated_caption": gen_text,
            })
        return gen_records

    injected_captions = run_hooked_generation(pred_slots_te, n_samples=len(test_idx))
    injected_shuf_captions = run_hooked_generation(pred_slots_shuf, n_samples=25)

    inj_acc = float(np.mean([r["correct"] for r in injected_captions]))
    inj_shuf_acc = float(np.mean([r["correct"] for r in injected_shuf_captions]))

    # Compute per-category accuracy for both ZS-Proto (at best_layer) and Residual-Hook Generation
    W_best = fit_ridge_dual(X_tr, H_captions[best_layer][train_idx], best_lam)
    pred_best = X_te @ W_best
    P_best = cos_norm(H_proto[best_layer])
    zs_preds_best = np.argmax(cos_norm(pred_best) @ P_best.T, axis=1)

    per_cat_part_b = {}
    for ci, cname in enumerate(CATEGORIES):
        mask = (y_test == ci)
        zs_c = float(np.mean(zs_preds_best[mask] == ci))
        inj_c = float(np.mean([r["correct"] for r in injected_captions if r["gt_category"] == cname]))
        probe_c = float(np.mean(clf_c.predict(scaler_c.transform(X_chunks[test_idx][mask])) == ci))
        per_cat_part_b[cname] = {
            "whisper_linear_probe_acc": probe_c,
            "ridge_zs_proto_acc": zs_c,
            "ridge_hook_gen_acc": inj_c,
        }

    # Compute confusion matrix for ZS-Proto at best_layer
    conf_mat = np.zeros((len(CATEGORIES), len(CATEGORIES)), dtype=int)
    for yt, yp in zip(y_test, zs_preds_best):
        conf_mat[int(yt), int(yp)] += 1

    print(f"[Part B] Done in {time.time()-t0:.1f}s | Hook-Gen Acc={inj_acc:.3f} (Shuf={inj_shuf_acc:.3f})")

    return {
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "whisper_model": "openai/whisper-small",
        "llm_model": qwen_name,
        "whisper_probe_mean768_acc": whisper_probe_mean_acc,
        "whisper_probe_chunks3072_acc": whisper_probe_chunks_acc,
        "best_layer": best_layer,
        "best_lambda": best_lam,
        "layer_sweep": layer_sweep_results,
        "lambda_sweep_layer14": lambda_sweep_mid,
        "hook_injection_gen_acc": inj_acc,
        "hook_injection_shuf_acc": inj_shuf_acc,
        "per_category": per_cat_part_b,
        "zs_proto_confusion_matrix": conf_mat.tolist(),
        "sample_captions": injected_captions[:25],
        "all_hook_captions": injected_captions,
        "total_sec": time.time() - t0,
    }


@app.local_entrypoint()
def main():
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    print("=== Launching Part A (4 Qwen2.5 scales) + Part B (Whisper->Qwen2.5-7B Ridge Bridge) in parallel on Modal ===")
    # Spawn all 5 GPU jobs in parallel so total wall-clock is ~4-6 minutes
    h_1_5b = run_part_a_a10g.spawn("Qwen/Qwen2.5-1.5B-Instruct", ["direct"], batch_size=15)
    h_3b = run_part_a_a10g.spawn("Qwen/Qwen2.5-3B-Instruct", ["direct"], batch_size=15)
    h_7b = run_part_a_a10g.spawn("Qwen/Qwen2.5-7B-Instruct", ["direct", "physics_cot", "ascii_art"], batch_size=12)
    h_14b = run_part_a_a100.spawn("Qwen/Qwen2.5-14B-Instruct", ["direct", "physics_cot"], batch_size=10)
    h_part_b = run_part_b_ridge_bridge.spawn()

    part_a_raw = {
        "Qwen2.5-1.5B": h_1_5b.get(),
        "Qwen2.5-3B": h_3b.get(),
        "Qwen2.5-7B": h_7b.get(),
        "Qwen2.5-14B": h_14b.get(),
    }
    part_b_res = h_part_b.get()

    with open(out_dir / "part_a_raw_generations.json", "w") as f:
        json.dump(part_a_raw, f, indent=2)
    with open(out_dir / "part_b_ridge_results.json", "w") as f:
        json.dump(part_b_res, f, indent=2)

    print("Saved results/part_a_raw_generations.json and results/part_b_ridge_results.json!")
