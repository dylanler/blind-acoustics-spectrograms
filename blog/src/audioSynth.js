// Real-time Web Audio API additive synthesizer for 16x24 spectrograms (150-2400 Hz, 1.2s)

const FREQ_CENTERS = Array.from({ length: 16 }, (_, k) => (k + 1) * 150);
const DURATION = 1.2;

let sharedCtx = null;

export function playSpectrogramGrid(grid16x24, onEnd) {
  if (!grid16x24 || grid16x24.length !== 16) return;
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return;

  if (!sharedCtx) {
    sharedCtx = new AudioCtx();
  }
  if (sharedCtx.state === "suspended") {
    sharedCtx.resume();
  }

  const ctx = sharedCtx;
  const sr = ctx.sampleRate;
  const nSamples = Math.floor(sr * DURATION);
  const buffer = ctx.createBuffer(1, nSamples, sr);
  const data = buffer.getChannelData(0);

  const nFrames = grid16x24[0].length;
  const frameSamples = nSamples / nFrames;

  // Synthesize via additive sinusoids with smooth frame-to-frame amplitude envelopes
  for (let b = 0; b < 16; b++) {
    const freq = FREQ_CENTERS[b];
    const row = grid16x24[b];
    const omega = (2 * Math.PI * freq) / sr;
    const phaseOffset = b * 0.73; // deterministic decorrelated phase per bin
    let rowSum = 0;
    for (let j = 0; j < nFrames; j++) rowSum += row[j];
    if (rowSum < 1e-4) continue;

    for (let i = 0; i < nSamples; i++) {
      const fPos = i / frameSamples;
      const f0 = Math.min(Math.floor(fPos), nFrames - 1);
      const f1 = Math.min(f0 + 1, nFrames - 1);
      const frac = fPos - f0;
      const amp = row[f0] * (1 - frac) + row[f1] * frac;
      if (amp > 1e-4) {
        data[i] += amp * Math.sin(omega * i + phaseOffset);
      }
    }
  }

  // Normalize & apply 15ms cosine fade in/out
  let peak = 0;
  for (let i = 0; i < nSamples; i++) {
    const a = Math.abs(data[i]);
    if (a > peak) peak = a;
  }
  const fade = Math.floor(sr * 0.015);
  if (peak > 1e-6) {
    for (let i = 0; i < nSamples; i++) {
      let s = (data[i] / peak) * 0.55;
      if (i < fade) s *= 0.5 * (1 - Math.cos((Math.PI * i) / fade));
      else if (i > nSamples - fade) s *= 0.5 * (1 - Math.cos((Math.PI * (nSamples - i)) / fade));
      data[i] = s;
    }
  }

  const src = ctx.createBufferSource();
  src.buffer = buffer;
  src.connect(ctx.destination);
  if (onEnd) src.onended = onEnd;
  src.start();
}
