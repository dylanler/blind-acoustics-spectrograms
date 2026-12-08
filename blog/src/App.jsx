import React, { useMemo, useState } from "react";
import {
  BarChart,
  Bar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ReferenceLine,
} from "recharts";
import partA from "./data/part_a_summary.json";
import partB from "./data/part_b_ridge_results.json";
import grids from "./data/part_a_grids.json";
import SpectrogramExplorer from "./components/SpectrogramExplorer";

const CAT_NAMES = {
  pure_tone_octave: "Pure Tones & Octaves",
  chord_triad: "Major/Minor Triads",
  siren_doppler: "Siren & Doppler",
  vowel_formant: "Vowel Formants",
  percussion_rhythm: "Rhythmic Percussion",
};

export default function App() {
  const [captionFilter, setCaptionFilter] = useState("all");

  const scalingData = useMemo(
    () =>
      partA.conditions
        .filter((c) => c.condition !== "Oracle-Quantized")
        .map((c) => ({
          name: c.condition
            .replace("Qwen2.5-", "Q2.5-")
            .replace(" (Physics-CoT)", " CoT")
            .replace(" (Direct)", " Dir")
            .replace(" (ASCII-Art)", " ASCII")
            .replace("Pink-Noise (1/f)", "Pink 1/f")
            .replace("Random-Uniform", "Random"),
          rSpec: Number(c.spectral_corr_ci[0].toFixed(3)),
          rGL: Number(c.gl_roundtrip_corr_ci[0].toFixed(3)),
          blindGrid: Number((c.blind_acc_grid_ci[0] * 100).toFixed(1)),
          blindGL: Number((c.blind_acc_gl_ci[0] * 100).toFixed(1)),
        })),
    []
  );

  const layerData = useMemo(
    () =>
      partB.layer_sweep.map((r) => ({
        layer: `L${r.layer}`,
        anisotropy: Number(r.anisotropy.toFixed(3)),
        centeredCos: Number(r.centered_cos.toFixed(3)),
        shufCos: Number(r.shuffled_centered_cos.toFixed(3)),
        zsProto: Number((r.zs_proto_acc * 100).toFixed(1)),
        r5: Number((r.retrieval_r5 * 100).toFixed(1)),
        loco: Number((r.loco_unseen_cat_acc * 100).toFixed(1)),
        shufAcc: Number((r.zs_proto_acc_shuffled * 100).toFixed(1)),
      })),
    []
  );

  const bidirectionalData = useMemo(() => {
    const c14 = partA.conditions.find((c) => c.condition === "Qwen2.5-14B (Physics-CoT)");
    return Object.keys(CAT_NAMES).map((k) => ({
      category: CAT_NAMES[k],
      partA_14B: Number((c14.per_category[k].blind_acc_grid * 100).toFixed(1)),
      partB_Hook: Number((partB.per_category[k].ridge_hook_gen_acc * 100).toFixed(1)),
      partB_LOCO: Number((partB.per_category[k].loco_unseen_cat_acc * 100).toFixed(1)),
      whisperProbe: Number((partB.per_category[k].whisper_linear_probe_acc * 100).toFixed(1)),
    }));
  }, []);

  const filteredCaptions = useMemo(() => {
    const all = partB.all_hook_captions || partB.sample_captions || [];
    if (captionFilter === "all") return all.slice(0, 15);
    return all.filter((r) => r.gt_category === captionFilter).slice(0, 12);
  }, [captionFilter]);

  const c14 = partA.conditions.find((c) => c.condition === "Qwen2.5-14B (Physics-CoT)");
  const oracle = partA.conditions.find((c) => c.condition === "Oracle-Quantized");

  return (
    <div className="min-h-screen bg-[#FAF9F6] text-zinc-900">
      {/* Header / Distill-style Hero */}
      <header className="border-b border-zinc-200 bg-white">
        <div className="max-w-4xl mx-auto px-5 py-12 sm:py-16">
          <div className="flex flex-wrap items-center gap-2 text-xs font-mono uppercase tracking-wider text-sky-700 mb-3">
            <span>Empirical AI Research</span>
            <span>·</span>
            <span>Multimodal Physics Priors</span>
            <span>·</span>
            <span>December 2026</span>
          </div>
          <h1 className="prose-serif text-3xl sm:text-5xl font-bold tracking-tight text-zinc-950 leading-tight mb-4">
            Blind Acoustics: Probing Zero-Shot Acoustic Physics Priors in Text-Only LLMs
          </h1>
          <p className="prose-serif text-lg sm:text-xl text-zinc-600 leading-relaxed max-w-3xl">
            Extending <em>Blind Earth</em> from geography to acoustics: how much time-frequency physics
            lives inside pure text-only LLM weights when asked to draw numeric spectrograms from
            scratch—reconstructed into real audio via Griffin-Lim—and how does that compare to a
            zero-gradient Ridge bridge from a frozen Whisper encoder?
          </p>

          {/* Headline Metric Cards */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mt-8">
            <div className="rounded-xl border border-zinc-200 bg-[#FAF9F6] p-4">
              <div className="text-xs font-mono text-zinc-500">Part A · 14B CoT</div>
              <div className="text-2xl font-bold text-sky-700 mt-1">
                r = +{c14.gl_roundtrip_corr_ci[0].toFixed(3)}
              </div>
              <div className="text-xs text-zinc-600 mt-0.5">
                Griffin-Lim audio corr (p=0.0002)
              </div>
            </div>
            <div className="rounded-xl border border-zinc-200 bg-[#FAF9F6] p-4">
              <div className="text-xs font-mono text-zinc-500">Part A · Blind Clf</div>
              <div className="text-2xl font-bold text-amber-700 mt-1">
                {(c14.blind_acc_grid_ci[0] * 100).toFixed(1)}%
              </div>
              <div className="text-xs text-zinc-600 mt-0.5">
                2x chance (83% on pure tones)
              </div>
            </div>
            <div className="rounded-xl border border-zinc-200 bg-[#FAF9F6] p-4">
              <div className="text-xs font-mono text-zinc-500">Part B · 0-Grad Ridge</div>
              <div className="text-2xl font-bold text-emerald-700 mt-1">
                {(partB.hook_injection_gen_acc * 100).toFixed(1)}%
              </div>
              <div className="text-xs text-zinc-600 mt-0.5">
                L12 Hook-Gen (vs {(partB.hook_injection_shuf_acc * 100).toFixed(0)}% shuf)
              </div>
            </div>
            <div className="rounded-xl border border-zinc-200 bg-[#FAF9F6] p-4">
              <div className="text-xs font-mono text-zinc-500">Part B · LOCO Control</div>
              <div className="text-2xl font-bold text-rose-700 mt-1">&le; 21.0%</div>
              <div className="text-xs text-zinc-600 mt-0.5">
                Unseen-class transfer collapses
              </div>
            </div>
          </div>
        </div>
      </header>

      {/* Main Article */}
      <main className="max-w-4xl mx-auto px-5 py-10 space-y-12">
        {/* Section 1: Introduction & Research Question */}
        <section className="space-y-4">
          <h2 className="prose-serif text-2xl font-bold text-zinc-950">
            1. Can a Model That Has Never Heard Sound Draw a Spectrogram?
          </h2>
          <p className="prose-serif text-base sm:text-lg leading-relaxed text-zinc-700">
            A text-only large language model has never processed a waveform, a microphone sample, or
            an STFT frame. Yet its pretraining corpus is saturated with acoustics textbooks, music theory,
            phonetics tables (Peterson &amp; Barney vowel formants), and signal-processing equations.
            Inspired by Dylan Ler&rsquo;s <em>Blind Earth</em> and <em>The Return of ASCII Art</em>,
            as well as recent 2026 explorations in spectrogram-drawing TTS and zero-gradient sensory
            bridges, we conduct a bidirectional probe of acoustic physics in open-weight LLMs:
          </p>
          <ul className="list-disc pl-6 space-y-2 prose-serif text-zinc-700">
            <li>
              <strong>Part A (Text &rarr; Acoustics):</strong> Prompt frozen text-only{" "}
              <code className="text-sm font-mono bg-zinc-100 px-1 rounded">Qwen2.5-Instruct</code>{" "}
              models (1.5B, 3B, 7B, 14B) with zero tools to emit 16&times;24 magnitude spectrograms
              (150&ndash;2400 Hz &times; 1.2 s) across <strong>60 acoustic primitives</strong> in 5
              categories, synthesize real 16 kHz WAV audio via Griffin-Lim, and score physical fidelity
              plus blinded classifier recognition.
            </li>
            <li>
              <strong>Part B (Acoustics &rarr; Text):</strong> Fit a single closed-form Ridge regression
              (0 gradient steps) from frozen{" "}
              <code className="text-sm font-mono bg-zinc-100 px-1 rounded">openai/whisper-small</code>{" "}
              encoder states on 500 synthetic acoustic clips into frozen{" "}
              <code className="text-sm font-mono bg-zinc-100 px-1 rounded">Qwen2.5-7B-Instruct</code>{" "}
              residual layers, testing in-subspace captioning, representation anisotropy, and{" "}
              <strong>Leave-One-Category-Out (LOCO)</strong> out-of-subspace transfer.
            </li>
          </ul>
        </section>

        {/* Section 2: Interactive Spectrogram Explorer */}
        <section>
          <h2 className="prose-serif text-2xl font-bold text-zinc-950 mb-2">
            2. Interactive Spectrogram &amp; Audio Explorer
          </h2>
          <p className="prose-serif text-zinc-700">
            Select any of the 60 acoustic primitives below to compare the ground-truth 16&times;24
            magnitude spectrogram against what each text-only LLM drew zero-shot, and click{" "}
            <strong>Listen</strong> to synthesize either grid in real time via the Web Audio API.
          </p>
          <SpectrogramExplorer primitivesMeta={partA.primitives_meta} grids={grids} />
        </section>

        {/* Section 3: Part A Scaling Results */}
        <section className="space-y-5">
          <h2 className="prose-serif text-2xl font-bold text-zinc-950">
            3. Part A Results: Scale &amp; Physics-CoT Unlock Tonal Priors
          </h2>
          <p className="prose-serif text-zinc-700 leading-relaxed">
            Small models (1.5B) fail to format valid 16&times;24 grids (23.3% parse rate), while
            mid-sized direct-prompted models (7B Direct) suffer from <em>zero-grid collapse</em>{" "}
            (emitting mostly zeros, <em>r</em> = +0.004). Adding <strong>Physics-CoT</strong>—asking
            the model to derive frequencies and frame indices before writing the grid—significantly
            lifts both 7B (<em>p</em> = 0.037) and 14B (<em>p</em> = 0.0042). At 14B, Physics-CoT
            achieves <strong>r<sub>spec</sub> = +0.232</strong> (<em>p</em> = 0.0002 vs Random-Uniform),
            Griffin-Lim audio correlation <strong>r<sub>GL</sub> = +0.248</strong>, and{" "}
            <strong>40.0% blinded classifier accuracy</strong> (2&times; chance, <em>p</em> = 0.044;
            36.7% post-Griffin-Lim).
          </p>

          <div className="math-box text-sm text-zinc-800 space-y-1">
            <div>
              <strong>Griffin-Lim Phase Reconstruction:</strong>{" "}
              S<sup>(k+1)</sup> = |S<sub>0</sub>| &odot; exp(i &ang; STFT(ISTFT(S<sup>(k)</sup>))),{" "}
              <em>k</em> = 1&hellip;48
            </div>
            <div>
              <strong>Spectral Convergence:</strong>{" "}
              SC(S, S&#770;) = &Vert;S &minus; S&#770;&Vert;<sub>F</sub> / &Vert;S&Vert;<sub>F</sub>
              &nbsp;&nbsp;|&nbsp;&nbsp;
              <strong>Oracle-Quantized Ceiling:</strong> r<sub>spec</sub> = {oracle.spectral_corr_ci[0].toFixed(3)}, r<sub>GL</sub> = {oracle.gl_roundtrip_corr_ci[0].toFixed(3)}
            </div>
          </div>

          <div className="rounded-xl border border-zinc-200 bg-white p-4 shadow-sm">
            <h3 className="text-sm font-semibold text-zinc-800 mb-3">
              Interactive Scaling Curve: Spectral Correlation (r) &amp; Blinded Classifier (%)
            </h3>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={scalingData} margin={{ top: 10, right: 20, left: 0, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} angle={-15} textAnchor="end" height={45} />
                  <YAxis yAxisId="left" domain={[-0.05, 0.35]} tick={{ fontSize: 11 }} />
                  <YAxis yAxisId="right" orientation="right" domain={[0, 50]} tick={{ fontSize: 11 }} unit="%" />
                  <Tooltip />
                  <Legend />
                  <ReferenceLine yAxisId="right" y={20} stroke="#6b7280" strokeDasharray="4 4" />
                  <Bar yAxisId="left" dataKey="rSpec" name="Grid Corr (r_spec)" fill="#0072B2" radius={[4, 4, 0, 0]} />
                  <Bar yAxisId="left" dataKey="rGL" name="Griffin-Lim Corr (r_GL)" fill="#009E73" radius={[4, 4, 0, 0]} />
                  <Bar yAxisId="right" dataKey="blindGrid" name="Blinded Clf (%)" fill="#D55E00" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Summary Table */}
          <div className="overflow-x-auto rounded-xl border border-zinc-200 bg-white shadow-sm">
            <table className="min-w-full text-xs sm:text-sm text-left">
              <thead className="bg-zinc-50 border-b border-zinc-200 text-zinc-600 font-mono text-xs">
                <tr>
                  <th className="py-2.5 px-3">Condition</th>
                  <th className="py-2.5 px-2 text-right">Parse</th>
                  <th className="py-2.5 px-2 text-right">r_spec</th>
                  <th className="py-2.5 px-2 text-right">r_GL</th>
                  <th className="py-2.5 px-2 text-right">Blind Clf</th>
                  <th className="py-2.5 px-2 text-right">f0 Err</th>
                  <th className="py-2.5 px-2 text-right">F1/F2 Err</th>
                  <th className="py-2.5 px-2 text-right">Onset F1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100 font-mono text-xs">
                {partA.conditions.map((c) => {
                  const highlight = c.condition === "Qwen2.5-14B (Physics-CoT)";
                  return (
                    <tr key={c.condition} className={highlight ? "bg-sky-50/70 font-semibold" : ""}>
                      <td className="py-2 px-3 font-sans text-zinc-900">{c.condition}</td>
                      <td className="py-2 px-2 text-right">{(c.parse_rate * 100).toFixed(0)}%</td>
                      <td className="py-2 px-2 text-right">{c.spectral_corr_ci[0].toFixed(3)}</td>
                      <td className="py-2 px-2 text-right">{c.gl_roundtrip_corr_ci[0].toFixed(3)}</td>
                      <td className="py-2 px-2 text-right">{(c.blind_acc_grid_ci[0] * 100).toFixed(1)}%</td>
                      <td className="py-2 px-2 text-right">{Math.round(c.f0_error_hz_ci[0])} Hz</td>
                      <td className="py-2 px-2 text-right">{Math.round(c.formant_mean_err_hz_ci[0])} Hz</td>
                      <td className="py-2 px-2 text-right">{c.rhythm_onset_f1_ci[0].toFixed(2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <figure className="space-y-2">
            <img
              src="/figures/fig2_category_heatmap.png"
              alt="Category heatmap and physical pitch/formant errors"
              className="w-full rounded-xl border border-zinc-200 bg-white p-2 shadow-sm"
            />
            <figcaption className="text-xs text-zinc-500">
              <strong>Figure 2:</strong> Steep acoustic physics hierarchy in Qwen2.5-14B Physics-CoT:
              strongest on pure tones/octaves (r=+0.69) and triads (r=+0.29), weaker on 2D diagonal
              sweeps (r=+0.05) and broadband vowel formants (r=+0.00 despite 304 Hz F1/F2 peak accuracy).
            </figcaption>
          </figure>

          <figure className="space-y-2">
            <img
              src="/figures/fig3_spectrogram_gallery.png"
              alt="Spectrogram gallery across 5 categories"
              className="w-full rounded-xl border border-zinc-200 bg-white p-2 shadow-sm"
            />
            <figcaption className="text-xs text-zinc-500">
              <strong>Figure 3:</strong> Side-by-side 16&times;24 spectrograms (Ground Truth,
              Qwen2.5-14B Physics-CoT, and Griffin-Lim round-trip audio) illustrating harmonic mastery,
              vertical percussion stripes, vowel F2 localization, and diagonal Doppler failure.
            </figcaption>
          </figure>
        </section>

        {/* Section 4: Part B Zero-Gradient Ridge Bridge */}
        <section className="space-y-5">
          <h2 className="prose-serif text-2xl font-bold text-zinc-950">
            4. Part B Results: Zero-Gradient Ridge Bridge, Anisotropy &amp; LOCO Collapse
          </h2>
          <p className="prose-serif text-zinc-700 leading-relaxed">
            In the reverse direction (Acoustics &rarr; Text), we extract active 60-frame (1.2 s)
            representations from frozen <code className="text-sm font-mono bg-zinc-100 px-1 rounded">openai/whisper-small</code>{" "}
            on 500 synthetic clips (400 train / 100 test) and fit a single closed-form mean-centered
            Ridge map into frozen <code className="text-sm font-mono bg-zinc-100 px-1 rounded">Qwen2.5-7B-Instruct</code>{" "}
            residual space:
          </p>

          <div className="math-box text-sm text-zinc-800">
            W<sub>&ell;</sub> = X<sup>&top;</sup>(XX<sup>&top;</sup> + &lambda;I)<sup>&minus;1</sup>(H<sup>(&ell;)</sup> &minus; &mu;<sub>&ell;</sub>),
            &nbsp;&nbsp;
            h&#770;<sub>test</sub><sup>(&ell;)</sup> = &mu;<sub>&ell;</sub> + x<sub>test</sub> W<sub>&ell;</sub>
          </div>

          <p className="prose-serif text-zinc-700 leading-relaxed">
            Three findings stand out from our skeptical, first-principles controls:
          </p>
          <ol className="list-decimal pl-6 space-y-2 prose-serif text-zinc-700">
            <li>
              <strong>Anisotropy Trap:</strong> Raw pairwise cosine similarity across Qwen2.5-7B
              mid-layers (L4&ndash;L20) is <strong>0.998&ndash;0.999</strong>. Without mean-centering,
              uncentered cosine is trivially ~1.00 even for random mappings and tricks CV into
              under-regularization. After mean-centering, aligned test cosine reaches{" "}
              <strong>0.987 (L28)</strong> vs <strong>0.102</strong> shuffled.
            </li>
            <li>
              <strong>Strong In-Subspace Zero-Gradient Hearing:</strong> Injecting 8 variance-matched
              Ridge-mapped residual slots at Layer 12 via a forward hook lets frozen Qwen2.5-7B
              generate accurate category classifications and captions at <strong>82.0%</strong>{" "}
              accuracy (vs <strong>35.0%</strong> shuffled control, 20% chance), with 100% on tones,
              sirens, and vowels, and 95% on percussion. Prototype classification hits{" "}
              <strong>100.0% at L0 and L28</strong>, and nearest-caption <strong>R@5 = 99.0% at L24</strong>.
            </li>
            <li>
              <strong>Out-of-Subspace (LOCO) Collapse:</strong> When we fit Ridge on 4 acoustic
              categories and evaluate on the <strong>completely unseen 5th category</strong>, accuracy
              collapses to <strong>1.0%&ndash;21.0%</strong> across all layers—at or below 20% chance!
              Linear bridges connect frozen modalities <em>within</em> their calibration subspace, not
              outside it.
            </li>
          </ol>

          <div className="rounded-xl border border-zinc-200 bg-white p-4 shadow-sm">
            <h3 className="text-sm font-semibold text-zinc-800 mb-3">
              Interactive Layer Sweep: In-Subspace Accuracy vs LOCO Unseen-Class Collapse
            </h3>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={layerData} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                  <XAxis dataKey="layer" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 105]} unit="%" tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <ReferenceLine y={20} stroke="#6b7280" strokeDasharray="4 4" />
                  <Line type="monotone" dataKey="zsProto" name="In-Subspace ZS-Proto (%)" stroke="#0072B2" strokeWidth={2.5} dot={{ r: 4 }} />
                  <Line type="monotone" dataKey="r5" name="Nearest-Caption R@5 (%)" stroke="#009E73" strokeWidth={2.5} dot={{ r: 4 }} />
                  <Line type="monotone" dataKey="loco" name="LOCO Unseen-Class (%)" stroke="#D55E00" strokeWidth={2.5} dot={{ r: 4 }} />
                  <Line type="monotone" dataKey="shufAcc" name="Shuffled Control (%)" stroke="#9CA3AF" strokeDasharray="4 4" strokeWidth={1.8} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Bidirectional Per-Category Chart */}
          <div className="rounded-xl border border-zinc-200 bg-white p-4 shadow-sm">
            <h3 className="text-sm font-semibold text-zinc-800 mb-3">
              Bidirectional Asymmetry: Part A (Text&rarr;Audio) vs Part B (Audio&rarr;Text) by Category
            </h3>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={bidirectionalData} margin={{ top: 10, right: 20, left: 0, bottom: 15 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                  <XAxis dataKey="category" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 105]} unit="%" tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <ReferenceLine y={20} stroke="#6b7280" strokeDasharray="4 4" />
                  <Bar dataKey="partA_14B" name="Part A: 14B CoT (Blind Clf)" fill="#0072B2" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="partB_Hook" name="Part B: L12 Ridge Hook-Gen" fill="#009E73" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="partB_LOCO" name="Part B: LOCO Unseen-Class" fill="#D55E00" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Interactive Sample Zero-Gradient Captions */}
          <div className="rounded-xl border border-zinc-200 bg-white p-4 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <h3 className="text-sm font-semibold text-zinc-800">
                Zero-Gradient Generated Captions (Frozen Qwen2.5-7B + Layer 12 Ridge Hook)
              </h3>
              <select
                value={captionFilter}
                onChange={(e) => setCaptionFilter(e.target.value)}
                className="rounded-lg border border-zinc-300 bg-zinc-50 px-2.5 py-1 text-xs"
              >
                <option value="all">All Categories (sample)</option>
                {Object.entries(CAT_NAMES).map(([k, v]) => (
                  <option key={k} value={k}>{v}</option>
                ))}
              </select>
            </div>
            <div className="overflow-x-auto">
              <table className="min-w-full text-xs text-left">
                <thead className="bg-zinc-50 border-b border-zinc-200 font-mono text-zinc-500">
                  <tr>
                    <th className="py-2 px-2">Ground Truth</th>
                    <th className="py-2 px-2">Pred</th>
                    <th className="py-2 px-2">Frozen Qwen2.5-7B Generated Output</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-100">
                  {filteredCaptions.map((r) => (
                    <tr key={r.id}>
                      <td className="py-2 px-2 font-mono text-zinc-700 whitespace-nowrap">{r.gt_category}</td>
                      <td className="py-2 px-2 font-mono whitespace-nowrap">
                        <span
                          className={`px-1.5 py-0.5 rounded ${
                            r.correct ? "bg-emerald-100 text-emerald-800" : "bg-rose-100 text-rose-800"
                          }`}
                        >
                          {r.correct ? "OK" : r.pred_category}
                        </span>
                      </td>
                      <td className="py-2 px-2 text-zinc-700">{r.generated_caption}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* Section 5: References */}
        <section className="border-t border-zinc-200 pt-8 space-y-3 text-sm text-zinc-600">
          <h2 className="prose-serif text-xl font-bold text-zinc-900">References &amp; Context</h2>
          <ul className="space-y-1.5 list-disc pl-5">
            <li>Ler, D. (2026). <em>Blind Earth with Clef and Jev</em> &amp; <em>The Return of ASCII Art</em>.</li>
            <li>Native TTS via Spectrogram Drawing &amp; <em>sonic-plantain</em> (2026).</li>
            <li>Zero-Gradient Frozen Audio Encoder Ridge Bridges: Constellation (2026) &amp; arXiv:2611.36942 (<em>Are All Models Multimodal? Linear Bridges Connect Frozen Models Within, Not Outside, Their Training Subspaces</em>).</li>
            <li>Griffin, D., &amp; Lim, J. (1984). Signal estimation from modified short-time Fourier transform. <em>IEEE TASSP</em>.</li>
            <li>Peterson, G. E., &amp; Barney, H. L. (1952). Control methods used in a study of the vowels. <em>JASA</em>.</li>
            <li>Ethayarajh, K. (2019). How Contextual are Contextualized Word Representations? <em>EMNLP</em>; Jorgensen et al. (2023), Mean-Centred Activation Steering.</li>
          </ul>
        </section>
      </main>
    </div>
  );
}
