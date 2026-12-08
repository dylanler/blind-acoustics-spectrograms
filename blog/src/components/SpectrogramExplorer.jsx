import React, { useMemo, useState } from "react";
import { Volume2, Radio } from "lucide-react";
import { playSpectrogramGrid } from "../audioSynth";

const CAT_LABELS = {
  pure_tone_octave: "Pure Tones & Octaves",
  chord_triad: "Major/Minor Triads",
  siren_doppler: "Siren & Doppler Sweeps",
  vowel_formant: "Vowel Formants",
  percussion_rhythm: "Rhythmic Percussion",
};

// Magma-inspired perceptually uniform colormap
function magmaColor(v) {
  const x = Math.max(0, Math.min(1, v));
  const stops = [
    [0.0, [8, 6, 20]],
    [0.25, [81, 18, 124]],
    [0.5, [183, 55, 121]],
    [0.75, [252, 137, 97]],
    [1.0, [252, 253, 191]],
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (x >= t0 && x <= t1) {
      const u = (x - t0) / (t1 - t0);
      const r = Math.round(c0[0] + u * (c1[0] - c0[0]));
      const g = Math.round(c0[1] + u * (c1[1] - c0[1]));
      const b = Math.round(c0[2] + u * (c1[2] - c0[2]));
      return `rgb(${r},${g},${b})`;
    }
  }
  return "rgb(252,253,191)";
}

function pearsonR(a, b) {
  if (!a || !b) return 0;
  const fa = a.flat();
  const fb = b.flat();
  const n = fa.length;
  const ma = fa.reduce((s, x) => s + x, 0) / n;
  const mb = fb.reduce((s, x) => s + x, 0) / n;
  let num = 0, da = 0, db = 0;
  for (let i = 0; i < n; i++) {
    const xa = fa[i] - ma;
    const xb = fb[i] - mb;
    num += xa * xb;
    da += xa * xa;
    db += xb * xb;
  }
  if (da < 1e-12 || db < 1e-12) return 0;
  return num / Math.sqrt(da * db);
}

function SpectrogramGrid({ grid, title, badge, onPlay, playing }) {
  const [hoverCell, setHoverCell] = useState(null);
  if (!grid) {
    return (
      <div className="rounded-lg border border-zinc-200 bg-white p-4 flex flex-col items-center justify-center h-64 text-zinc-400 text-sm">
        Failed to parse valid 16x24 spectrogram
      </div>
    );
  }

  // Render rows reversed so Row 15 (2400 Hz) is at the top and Row 0 (150 Hz) is at the bottom
  const rowsReversed = [...grid].reverse();

  return (
    <div className="rounded-xl border border-zinc-200 bg-white p-4 shadow-sm">
      <div className="flex items-center justify-between mb-3 gap-2">
        <div>
          <h4 className="text-sm font-semibold text-zinc-900">{title}</h4>
          {badge && <span className="text-xs font-mono text-sky-700">{badge}</span>}
        </div>
        <button
          onClick={onPlay}
          className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition ${
            playing
              ? "bg-amber-600 text-white"
              : "bg-zinc-900 text-white hover:bg-sky-700"
          }`}
        >
          {playing ? <Radio className="w-3.5 h-3.5 animate-pulse" /> : <Volume2 className="w-3.5 h-3.5" />}
          {playing ? "Playing..." : "Listen (1.2s)"}
        </button>
      </div>

      <div className="flex gap-2 items-stretch">
        <div className="flex flex-col justify-between text-[10px] font-mono text-zinc-500 py-0.5 text-right w-11 shrink-0">
          <span>2400Hz</span>
          <span>1650Hz</span>
          <span>900Hz</span>
          <span>150Hz</span>
        </div>
        <div className="flex-1">
          <div
            className="grid gap-[1px] bg-zinc-900 p-[2px] rounded-md overflow-hidden"
            style={{ gridTemplateColumns: "repeat(24, minmax(0, 1fr))" }}
            onMouseLeave={() => setHoverCell(null)}
          >
            {rowsReversed.map((row, rRev) => {
              const origRow = 15 - rRev;
              return row.map((val, cIdx) => (
                <div
                  key={`${origRow}-${cIdx}`}
                  onMouseEnter={() =>
                    setHoverCell({
                      freq: (origRow + 1) * 150,
                      time: ((cIdx + 0.5) * 0.05).toFixed(2),
                      val: val.toFixed(2),
                    })
                  }
                  className="aspect-square transition-transform hover:scale-125"
                  style={{ backgroundColor: magmaColor(val) }}
                />
              ));
            })}
          </div>
          <div className="flex justify-between text-[10px] font-mono text-zinc-500 mt-1 px-0.5">
            <span>0.0s</span>
            <span>0.3s</span>
            <span>0.6s</span>
            <span>0.9s</span>
            <span>1.2s</span>
          </div>
        </div>
      </div>

      <div className="mt-2 h-4 text-[11px] font-mono text-zinc-500">
        {hoverCell
          ? `f = ${hoverCell.freq} Hz | t = ${hoverCell.time} s | amp = ${hoverCell.val}`
          : "Hover any time-frequency bin to inspect amplitude"}
      </div>
    </div>
  );
}

export default function SpectrogramExplorer({ primitivesMeta, grids }) {
  const [selectedCat, setSelectedCat] = useState("pure_tone_octave");
  const [selectedModel, setSelectedModel] = useState("Qwen2.5-14B (Physics-CoT)");
  const [playingSide, setPlayingSide] = useState(null);

  const modelKeys = useMemo(
    () => Object.keys(grids).filter((k) => k !== "Ground-Truth"),
    [grids]
  );

  const filteredPrims = useMemo(
    () => primitivesMeta.filter((p) => p.category === selectedCat),
    [primitivesMeta, selectedCat]
  );

  const [selectedId, setSelectedId] = useState("tone_10");

  const activePrim = useMemo(() => {
    const found = filteredPrims.find((p) => p.id === selectedId);
    return found || filteredPrims[0];
  }, [filteredPrims, selectedId]);

  const gtGrid = grids["Ground-Truth"]?.[activePrim.id];
  const predGrid = grids[selectedModel]?.[activePrim.id];
  const rVal = useMemo(() => pearsonR(gtGrid, predGrid), [gtGrid, predGrid]);

  const handlePlay = (side, grid) => {
    setPlayingSide(side);
    playSpectrogramGrid(grid, () => setPlayingSide(null));
  };

  return (
    <div className="my-8 rounded-2xl border border-zinc-200 bg-[#F4F3EE] p-5 sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div>
          <span className="text-xs font-mono uppercase tracking-wider text-sky-700 font-semibold">
            Interactive Audio-Spectrogram Lab
          </span>
          <h3 className="text-lg font-bold text-zinc-900">
            Listen to Zero-Shot LLM Spectrograms (Web Audio Synthesis)
          </h3>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 mb-4">
        <div>
          <label className="block text-xs font-medium text-zinc-600 mb-1">Acoustic Category</label>
          <select
            value={selectedCat}
            onChange={(e) => {
              setSelectedCat(e.target.value);
              const first = primitivesMeta.find((p) => p.category === e.target.value);
              if (first) setSelectedId(first.id);
            }}
            className="w-full rounded-lg border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-800"
          >
            {Object.entries(CAT_LABELS).map(([k, lbl]) => (
              <option key={k} value={k}>{lbl}</option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-xs font-medium text-zinc-600 mb-1">Acoustic Primitive (n=60)</label>
          <select
            value={activePrim.id}
            onChange={(e) => setSelectedId(e.target.value)}
            className="w-full rounded-lg border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-800"
          >
            {filteredPrims.map((p) => (
              <option key={p.id} value={p.id}>{p.name}</option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-xs font-medium text-zinc-600 mb-1">Text-Only LLM Condition</label>
          <select
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
            className="w-full rounded-lg border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-800"
          >
            {modelKeys.map((k) => (
              <option key={k} value={k}>{k}</option>
            ))}
          </select>
        </div>
      </div>

      <p className="text-xs text-zinc-600 bg-white/80 rounded-lg px-3 py-2 border border-zinc-200 mb-4">
        <span className="font-semibold text-zinc-800">Prompt given to LLM:</span> {activePrim.description}
      </p>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <SpectrogramGrid
          grid={gtGrid}
          title="Ground-Truth Acoustic Physics"
          badge="16 kHz STFT -> 16x24 grid"
          onPlay={() => handlePlay("gt", gtGrid)}
          playing={playingSide === "gt"}
        />
        <SpectrogramGrid
          grid={predGrid}
          title={selectedModel}
          badge={predGrid ? `2D Pearson r = ${rVal >= 0 ? "+" : ""}${rVal.toFixed(3)}` : "Parse failed"}
          onPlay={() => handlePlay("pred", predGrid)}
          playing={playingSide === "pred"}
        />
      </div>
    </div>
  );
}
