# Blind Acoustics: Probing Zero-Shot Acoustic Physics Priors in Text-Only LLMs

> Extending *Blind Earth* from geography to acoustics: how much time-frequency acoustic physics is encoded in purely text-trained LLM weights when asked to emit numeric/ASCII spectrograms—reconstructed into real 16 kHz audio via Griffin-Lim—and how does that compare to a zero-gradient Ridge bridge from a frozen Whisper encoder?

- **Paper:** [`paper/main.pdf`](paper/main.pdf) ([LaTeX source](paper/main.tex))
- **Interactive Research Blog (with real-time Web Audio spectrogram playback):** [`blog/`](blog/) (Vercel root directory: `blog/`)
- **Raw Experiment Data:** [`results/`](results/)

---

## Headline Findings

1. **Text-Only LLMs Encode Recoverable Tonal & Harmonic Physics (Part A):** With zero tools, `Qwen2.5-14B-Instruct (Physics-CoT)` zero-shot draws 16×24 magnitude spectrograms (150–2400 Hz × 1.2 s) across 60 acoustic primitives that reconstruct via Griffin-Lim to **$r_{\text{GL}} = +0.248$** ($r_{\text{spec}} = +0.232$, $p = 0.0002$ vs. random) and **40.0% blinded 5-way classifier accuracy** (2× chance, $p = 0.044$; **36.7%** post-Griffin-Lim).
2. **Steep Acoustic Physics Hierarchy:** `Qwen2.5-14B (Physics-CoT)` strongly recovers **Pure Tones & Octaves** ($r_{\text{spec}} = +0.692$, **83.3%** blinded accuracy) and **Major/Minor Triads** ($r_{\text{spec}} = +0.295$, **58.3%** blinded accuracy—up from 0.0% without CoT), partially recovers **Rhythmic Percussion** (Onset F1 = 0.37, vertical broadband stripes), but fails on **2D diagonal Doppler/siren trajectories** ($r_{\text{spec}} = +0.049$) and **broadband vowel envelopes** ($r_{\text{spec}} = +0.001$ despite **304 Hz** F1/F2 peak error).
3. **Zero-Gradient Audio-to-Text Ridge Bridge Works *Within*—Not *Outside*—Its Calibration Subspace (Part B):** Mapping frozen `openai/whisper-small` encoder embeddings on 500 synthetic clips into frozen `Qwen2.5-7B-Instruct` via a single closed-form mean-centered Ridge map (0 gradient steps) achieves **82.0%** generative captioning accuracy via Layer-12 residual-hook injection (vs. **35.0%** shuffled control), **100.0%** in-subspace prototype classification at L0/L28, and **99.0% R@5** at L24—once severe mid-layer representation anisotropy (**0.999** raw pairwise cosine) is mean-centered. However, under **Leave-One-Category-Out (LOCO)** testing on unseen categories, accuracy collapses to **≤ 21.0%** (at or below 20% chance).

---

## Summary Results

### Part A — Zero-Shot Spectrogram Generation & Griffin-Lim Reconstruction ($n = 60$)

| Condition | Parse | $r_{\text{spec}}$ | $r_{\text{GL}}$ | SC | Blind Clf (GL) | $f_0$ Err | F1/F2 Err | Onset F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random-Uniform | 100% | -0.008 | -0.005 | 2.05 | 20.0% (20.0%) | 549 Hz | 436 Hz | 0.59 |
| Pink-Noise ($1/f$) | 100% | +0.160 | +0.184 | 1.20 | 20.0% (20.0%) | 487 Hz | 523 Hz | 0.24 |
| Qwen2.5-1.5B (Direct) | 23.3% | +0.000 | +0.000 | 1.00 | 3.3% (3.3%) | 1200 Hz | — | 0.00 |
| Qwen2.5-3B (Direct) | 96.7% | +0.132 | +0.130 | 2.05 | 3.3% (3.3%) | 852 Hz | 523 Hz | 0.18 |
| Qwen2.5-7B (Direct) | 100% | +0.004 | +0.009 | 1.02 | 23.3% (23.3%) | 1156 Hz | 800 Hz | 0.08 |
| Qwen2.5-7B (ASCII-Art) | 60.0% | +0.009 | +0.012 | 1.67 | 13.3% (18.3%) | 510 Hz | 390 Hz | 0.35 |
| Qwen2.5-7B (Physics-CoT) | 100% | +0.057 | +0.064 | 1.14 | 18.3% (21.7%) | 722 Hz | 581 Hz | 0.11 |
| Qwen2.5-14B (Direct) | 100% | +0.121 | +0.114 | 1.04 | 28.3% (26.7%) | 788 Hz | 800 Hz | 0.26 |
| **Qwen2.5-14B (Physics-CoT)** | **100%** | **+0.232** | **+0.248** | **1.23** | **40.0% (36.7%)** | **219 Hz** | **304 Hz** | **0.37** |
| Oracle-Quantized (Ceiling) | 100% | +0.998 | +0.960 | 0.06 | 93.3% (90.0%) | 18 Hz | 190 Hz | 0.96 |

### Part B — Zero-Gradient Ridge Bridge (`whisper-small` → `Qwen2.5-7B-Instruct`, 400 train / 100 test)

| Method | Overall Test Acc | Shuffled Control | Notes |
| :--- | ---: | ---: | :--- |
| Whisper-Small Direct Linear Probe | 100.0% | — | Supervised upper bound |
| Ridge In-Subspace ZS-Proto (L0 / L28) | **100.0%** | 23.0% / 25.0% | Mean-centered cosine = 0.938 / 0.987 |
| Ridge Nearest-Caption R@5 (L24) | **99.0%** | — | 100 held-out test candidates |
| **Ridge L12 Residual-Hook Captioning (0-grad)** | **82.0%** | 35.0% | 100% Tones/Sirens/Vowels, 95% Perc, 15% Chords |
| **LOCO Out-of-Subspace Unseen-Class Transfer** | **≤ 21.0%** | 20.0% chance | Collapses across all layers (1%–21%) |

---

## Key Figures

![Part A Scaling and Blinded Classifier](figures/fig1_part_a_scaling.png)
![Category Heatmap and Physical Errors](figures/fig2_category_heatmap.png)
![Spectrogram Gallery](figures/fig3_spectrogram_gallery.png)
![Part B Ridge Bridge Layer Sweep and LOCO Collapse](figures/fig4_part_b_ridge_bridge.png)
![Bidirectional Comparison](figures/fig5_bidirectional_comparison.png)

---

## Reproduction

```bash
pip install -r requirements.txt

# 1. Run Part A (4 Qwen2.5 scales) + Part B on ephemeral Modal GPUs (auto-scales to 0)
modal run modal_run.py
modal run modal_part_b_v2.py

# 2. Run offline Griffin-Lim & physical fidelity evaluation + generate 300-DPI figures
python3 -m src.evaluate_part_a
python3 -m src.make_figures

# 3. Build interactive blog (Vercel root directory: blog/)
cd blog && npm install && npm run build

# 4. Compile LaTeX paper
cd ../paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
