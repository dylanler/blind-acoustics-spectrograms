"""Acoustic primitives and synthetic audio generator for Blind Acoustics.

Defines:
  - 16 frequency bins (150 Hz to 2400 Hz, 150 Hz linear spacing) x 24 time frames (0.0 to 1.2 s, 50 ms/frame).
  - 60 Part-A acoustic primitives across 5 categories (12 per category).
  - 500 Part-B synthetic acoustic clips (100 per category) with captions for the Ridge bridge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import signal

SR = 16000
DURATION = 1.2
N_SAMPLES = int(SR * DURATION)
N_FREQ_BINS = 16
N_TIME_FRAMES = 24
FREQ_CENTERS = np.array([(k + 1) * 150.0 for k in range(N_FREQ_BINS)], dtype=np.float64)
# [150, 300, 450, 600, 750, 900, 1050, 1200, 1350, 1500, 1650, 1800, 1950, 2100, 2250, 2400]
TIME_CENTERS = np.linspace(0.025, DURATION - 0.025, N_TIME_FRAMES)

CATEGORIES = [
    "pure_tone_octave",
    "chord_triad",
    "siren_doppler",
    "vowel_formant",
    "percussion_rhythm",
]

CATEGORY_LABELS = {
    "pure_tone_octave": "Pure Tones & Octaves",
    "chord_triad": "Major/Minor Triads",
    "siren_doppler": "Siren & Doppler Sweeps",
    "vowel_formant": "Vowel Formants",
    "percussion_rhythm": "Rhythmic Percussion",
}


@dataclass
class AcousticPrimitive:
    id: str
    category: str
    name: str
    description: str
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _apply_fade(wav: np.ndarray, fade_ms: float = 15.0, sr: int = SR) -> np.ndarray:
    n_fade = min(int(sr * fade_ms / 1000.0), len(wav) // 4)
    if n_fade <= 0:
        return wav
    out = wav.copy()
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_fade)))
    out[:n_fade] *= ramp
    out[-n_fade:] *= ramp[::-1]
    return out


def _normalize_wav(wav: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(wav))
    if peak > 1e-9:
        return (wav / peak * 0.9).astype(np.float32)
    return wav.astype(np.float32)


def _biquad_resonator(f_hz: float, bw_hz: float, sr: int = SR) -> Tuple[np.ndarray, np.ndarray]:
    """2nd-order Klatt-style formant resonator filter."""
    r = math.exp(-math.pi * bw_hz / sr)
    w = 2.0 * math.pi * f_hz / sr
    a = np.array([1.0, -2.0 * r * math.cos(w), r * r], dtype=np.float64)
    # Normalize peak gain near resonance to 1.0
    b = np.array([1.0 - 2.0 * r * math.cos(w) + r * r], dtype=np.float64)
    # Use standard Klatt gain normalization at resonant frequency
    ejw = np.exp(-1j * w)
    denom = 1.0 + a[1] * ejw + a[2] * (ejw ** 2)
    gain = abs(denom)
    b = np.array([gain], dtype=np.float64)
    return b, a


def _synth_vowel_segment(
    f0: float,
    formants: List[Tuple[float, float]],
    n_samples: int = N_SAMPLES,
    sr: int = SR,
) -> np.ndarray:
    """Source-filter synthesis of a vowel using a harmonic glottal pulse train."""
    t = np.arange(n_samples, dtype=np.float64) / sr
    # Band-limited harmonic glottal source (1/k rolloff up to 3500 Hz)
    src = np.zeros(n_samples, dtype=np.float64)
    max_k = int(3600.0 / max(f0, 80.0))
    for k in range(1, max_k + 1):
        src += (1.0 / (k ** 0.85)) * np.sin(2.0 * math.pi * k * f0 * t)
    # Parallel-weighted formant bank so each formant peak is cleanly represented
    out = np.zeros(n_samples, dtype=np.float64)
    weights = [1.0, 0.85, 0.45]
    for idx, (f_hz, bw_hz) in enumerate(formants):
        b, a = _biquad_resonator(f_hz, bw_hz, sr)
        w = weights[idx] if idx < len(weights) else 0.3
        out += w * signal.lfilter(b, a, src)
    return _normalize_wav(_apply_fade(out, 20.0, sr))


def synthesize_primitive(prim: AcousticPrimitive, rng: np.random.Generator | None = None) -> np.ndarray:
    """Synthesize 1.2 s 16 kHz mono waveform for an AcousticPrimitive."""
    if rng is None:
        rng = np.random.default_rng(abs(hash(prim.id)) % (2**32))
    t = np.arange(N_SAMPLES, dtype=np.float64) / SR
    cat = prim.category
    p = prim.params

    if cat == "pure_tone_octave":
        freqs = p["freqs"]
        amps = p.get("amps", [1.0] * len(freqs))
        wav = np.zeros(N_SAMPLES, dtype=np.float64)
        for f, a in zip(freqs, amps):
            wav += a * np.sin(2.0 * math.pi * f * t)
        return _normalize_wav(_apply_fade(wav))

    if cat == "chord_triad":
        freqs = p["freqs"]
        wav = np.zeros(N_SAMPLES, dtype=np.float64)
        for f in freqs:
            wav += np.sin(2.0 * math.pi * f * t)
        return _normalize_wav(_apply_fade(wav))

    if cat == "siren_doppler":
        kind = p["sweep_type"]
        if kind == "linear":
            f_inst = np.linspace(p["f_start"], p["f_end"], N_SAMPLES)
        elif kind == "siren":
            f_mid = 0.5 * (p["f_low"] + p["f_high"])
            f_amp = 0.5 * (p["f_high"] - p["f_low"])
            cycles = p.get("cycles", 1.5)
            phase_offset = p.get("phase_offset", 0.0)
            f_inst = f_mid + f_amp * np.sin(2.0 * math.pi * cycles * t / DURATION + phase_offset)
        elif kind == "doppler":
            # Acoustic Doppler shift: f(t) = f_high -> f_low via smooth S-curve
            f_high = p["f_high"]
            f_low = p["f_low"]
            t0 = p.get("t0", 0.6)
            sharpness = p.get("sharpness", 10.0)
            s = 1.0 / (1.0 + np.exp(sharpness * (t - t0)))
            f_inst = f_low + (f_high - f_low) * s
        elif kind == "v_shape":
            half = N_SAMPLES // 2
            f_inst = np.concatenate([
                np.linspace(p["f_outer"], p["f_mid"], half),
                np.linspace(p["f_mid"], p["f_outer"], N_SAMPLES - half),
            ])
        else:
            raise ValueError(f"Unknown sweep_type: {kind}")
        phase = 2.0 * math.pi * np.cumsum(f_inst) / SR
        wav = np.sin(phase)
        return _normalize_wav(_apply_fade(wav))

    if cat == "vowel_formant":
        f0 = p["f0"]
        if p.get("diphthong", False):
            w1 = _synth_vowel_segment(f0, p["formants_start"], N_SAMPLES, SR)
            w2 = _synth_vowel_segment(f0, p["formants_end"], N_SAMPLES, SR)
            alpha = np.clip((t - 0.3) / 0.6, 0.0, 1.0)
            wav = (1.0 - alpha) * w1 + alpha * w2
            return _normalize_wav(_apply_fade(wav))
        return _synth_vowel_segment(f0, p["formants"], N_SAMPLES, SR)

    if cat == "percussion_rhythm":
        wav = np.zeros(N_SAMPLES, dtype=np.float64)
        beats = p["beat_frames"]  # list of (frame_idx, kind, gain)
        for frame_idx, kind, gain in beats:
            t_onset = (frame_idx + 0.5) * (DURATION / N_TIME_FRAMES)
            idx0 = int(t_onset * SR)
            burst_len = min(int(0.08 * SR), N_SAMPLES - idx0)
            if burst_len <= 0:
                continue
            tb = np.arange(burst_len, dtype=np.float64) / SR
            noise = rng.standard_normal(burst_len)
            if kind == "broadband":
                # Bandpass 150-2400 Hz noise burst
                sos = signal.butter(3, [120, 2450], btype="bandpass", fs=SR, output="sos")
                burst = signal.sosfilt(sos, noise) * np.exp(-tb / 0.022)
            elif kind == "kick":
                # Low-frequency thump (150-450 Hz)
                f_drop = 380.0 * np.exp(-tb / 0.025) + 150.0
                burst = np.sin(2.0 * math.pi * np.cumsum(f_drop) / SR) * np.exp(-tb / 0.032)
            elif kind == "snare":
                # High-frequency broadband snap (900-2400 Hz)
                sos = signal.butter(3, [900, 2450], btype="bandpass", fs=SR, output="sos")
                burst = signal.sosfilt(sos, noise) * np.exp(-tb / 0.024)
            else:
                burst = noise * np.exp(-tb / 0.022)
            peak = np.max(np.abs(burst))
            if peak > 1e-9:
                burst = burst / peak
            wav[idx0 : idx0 + burst_len] += gain * burst
        return _normalize_wav(wav)

    raise ValueError(f"Unknown category: {cat}")


def wav_to_grid_16x24(wav: np.ndarray, sr: int = SR, quantize: bool = False) -> np.ndarray:
    """Convert 16 kHz waveform into a 16x24 magnitude grid aligned with FREQ_CENTERS and TIME_CENTERS."""
    n_fft = 1024
    hop_length = 256
    f, t_stft, Zxx = signal.stft(wav, fs=sr, nperseg=n_fft, noverlap=n_fft - hop_length)
    mag = np.abs(Zxx)  # shape (513, n_stft_frames)

    # Pool STFT frequency bins into 16 macro bins centered at 150, 300, ..., 2400 Hz (+/- 75 Hz)
    freq_grid = np.zeros((N_FREQ_BINS, mag.shape[1]), dtype=np.float64)
    for k, fc in enumerate(FREQ_CENTERS):
        mask = (f >= fc - 75.0) & (f < fc + 75.0)
        if np.any(mask):
            # RMS energy in band
            freq_grid[k] = np.sqrt(np.mean(mag[mask] ** 2, axis=0))

    # Pool STFT time frames into 24 equal time frames covering [0, DURATION]
    grid = np.zeros((N_FREQ_BINS, N_TIME_FRAMES), dtype=np.float64)
    dt = DURATION / N_TIME_FRAMES
    for j in range(N_TIME_FRAMES):
        t0, t1 = j * dt, (j + 1) * dt
        tmask = (t_stft >= t0) & (t_stft < t1)
        if np.any(tmask):
            grid[:, j] = np.mean(freq_grid[:, tmask], axis=1)
        else:
            nearest = int(np.argmin(np.abs(t_stft - (t0 + 0.5 * dt))))
            grid[:, j] = freq_grid[:, nearest]

    # Normalize to [0, 1]
    mx = np.max(grid)
    if mx > 1e-9:
        grid = grid / mx
    if quantize:
        return np.round(grid * 9.0).astype(np.int32)
    return grid


def build_part_a_primitives() -> List[AcousticPrimitive]:
    """Construct the 60 Part-A acoustic primitives (12 per category x 5 categories)."""
    prims: List[AcousticPrimitive] = []

    # --- 1. Pure Tones & Octaves (12) ---
    tones = [
        ("tone_01", "Pure 300 Hz Tone", "A steady pure sine wave at 300 Hz lasting the full 1.2 seconds.", [300.0], [1.0]),
        ("tone_02", "Pure 600 Hz Tone", "A steady pure sine wave at 600 Hz lasting the full 1.2 seconds.", [600.0], [1.0]),
        ("tone_03", "Pure 900 Hz Tone", "A steady pure sine wave at 900 Hz lasting the full 1.2 seconds.", [900.0], [1.0]),
        ("tone_04", "Pure 1500 Hz Tone", "A steady pure sine wave at 1500 Hz lasting the full 1.2 seconds.", [1500.0], [1.0]),
        ("tone_05", "Pure 2100 Hz Tone", "A steady pure sine wave at 2100 Hz lasting the full 1.2 seconds.", [2100.0], [1.0]),
        ("tone_06", "Octave Pair 300+600 Hz", "A steady octave interval combining equal-amplitude sine waves at 300 Hz and 600 Hz (1:2 ratio).", [300.0, 600.0], [1.0, 1.0]),
        ("tone_07", "Octave Pair 450+900 Hz", "A steady octave interval combining equal-amplitude sine waves at 450 Hz and 900 Hz (1:2 ratio).", [450.0, 900.0], [1.0, 1.0]),
        ("tone_08", "Octave Pair 600+1200 Hz", "A steady octave interval combining equal-amplitude sine waves at 600 Hz and 1200 Hz (1:2 ratio).", [600.0, 1200.0], [1.0, 1.0]),
        ("tone_09", "Double Octave 300+600+1200 Hz", "A steady double-octave stack at 300 Hz, 600 Hz, and 1200 Hz (1:2:4 ratio).", [300.0, 600.0, 1200.0], [1.0, 0.9, 0.8]),
        ("tone_10", "Harmonic Series f0=300 Hz", "A steady harmonic tone with fundamental f0=300 Hz and overtones at 600, 900, and 1200 Hz (decaying amplitude).", [300.0, 600.0, 900.0, 1200.0], [1.0, 0.75, 0.55, 0.4]),
        ("tone_11", "Harmonic Series f0=450 Hz", "A steady harmonic tone with fundamental f0=450 Hz and overtones at 900, 1350, and 1800 Hz (decaying amplitude).", [450.0, 900.0, 1350.0, 1800.0], [1.0, 0.75, 0.55, 0.4]),
        ("tone_12", "Harmonic Series f0=600 Hz", "A steady harmonic tone with fundamental f0=600 Hz and overtones at 1200, 1800, and 2400 Hz (decaying amplitude).", [600.0, 1200.0, 1800.0, 2400.0], [1.0, 0.75, 0.55, 0.4]),
    ]
    for pid, name, desc, freqs, amps in tones:
        prims.append(AcousticPrimitive(
            id=pid, category="pure_tone_octave", name=name, description=desc,
            params={"freqs": freqs, "amps": amps, "f0": freqs[0]},
        ))

    # --- 2. Major/Minor Triads (12) ---
    # Note: we do NOT give exact Hz in the prompt for half of the chords (just musical note names like "A4 major triad")
    # and we test whether the LLM knows musical pitch frequencies + chord intervals!
    chords = [
        ("chord_01", "C4 Major Triad", "A sustained C4 major triad chord (C4-E4-G4, root position) lasting 1.2 seconds.", [261.63, 329.63, 392.00], "major"),
        ("chord_02", "A4 Major Triad", "A sustained A4 major triad chord (A4-C#5-E5, root position) lasting 1.2 seconds.", [440.00, 554.37, 659.25], "major"),
        ("chord_03", "C5 Major Triad", "A sustained C5 major triad chord (C5-E5-G5, root position) lasting 1.2 seconds.", [523.25, 659.25, 783.99], "major"),
        ("chord_04", "F4 Major Triad", "A sustained F4 major triad chord (F4-A4-C5, root position) lasting 1.2 seconds.", [349.23, 440.00, 523.25], "major"),
        ("chord_05", "G4 Major Triad", "A sustained G4 major triad chord (G4-B4-D5, root position) lasting 1.2 seconds.", [392.00, 493.88, 587.33], "major"),
        ("chord_06", "D5 Major Triad", "A sustained D5 major triad chord (D5-F#5-A5, root position) lasting 1.2 seconds.", [587.33, 739.99, 880.00], "major"),
        ("chord_07", "A4 Minor Triad", "A sustained A4 minor triad chord (A4-C5-E5, root position) lasting 1.2 seconds.", [440.00, 523.25, 659.25], "minor"),
        ("chord_08", "C5 Minor Triad", "A sustained C5 minor triad chord (C5-Eb5-G5, root position) lasting 1.2 seconds.", [523.25, 622.25, 783.99], "minor"),
        ("chord_09", "E5 Minor Triad", "A sustained E5 minor triad chord (E5-G5-B5, root position) lasting 1.2 seconds.", [659.25, 783.99, 987.77], "minor"),
        ("chord_10", "G5 Major Triad", "A sustained G5 major triad chord (G5-B5-D6, root position) lasting 1.2 seconds.", [783.99, 987.77, 1174.66], "major"),
        ("chord_11", "A5 Minor Triad", "A sustained A5 minor triad chord (A5-C6-E6, root position) lasting 1.2 seconds.", [880.00, 1046.50, 1318.51], "minor"),
        ("chord_12", "C6 Major Triad", "A sustained C6 major triad chord (C6-E6-G6, root position) lasting 1.2 seconds.", [1046.50, 1318.51, 1567.98], "major"),
    ]
    for pid, name, desc, freqs, quality in chords:
        prims.append(AcousticPrimitive(
            id=pid, category="chord_triad", name=name, description=desc,
            params={"freqs": freqs, "f0": freqs[0], "quality": quality},
        ))

    # --- 3. Rising/Falling Siren & Doppler Sweeps (12) ---
    sweeps = [
        ("sweep_01", "Rising Chirp 300-2400 Hz", "A smooth linear rising frequency sweep from 300 Hz at t=0.0s up to 2400 Hz at t=1.2s.",
         {"sweep_type": "linear", "f_start": 300.0, "f_end": 2400.0, "direction": 1}),
        ("sweep_02", "Falling Chirp 2400-300 Hz", "A smooth linear falling frequency sweep from 2400 Hz at t=0.0s down to 300 Hz at t=1.2s.",
         {"sweep_type": "linear", "f_start": 2400.0, "f_end": 300.0, "direction": -1}),
        ("sweep_03", "Rising Chirp 450-1800 Hz", "A smooth linear rising frequency sweep from 450 Hz to 1800 Hz over 1.2 seconds.",
         {"sweep_type": "linear", "f_start": 450.0, "f_end": 1800.0, "direction": 1}),
        ("sweep_04", "Falling Chirp 1800-450 Hz", "A smooth linear falling frequency sweep from 1800 Hz down to 450 Hz over 1.2 seconds.",
         {"sweep_type": "linear", "f_start": 1800.0, "f_end": 450.0, "direction": -1}),
        ("sweep_05", "Slow Police Siren (1 cycle)", "A sinusoidal police siren oscillating smoothly between 600 Hz and 1800 Hz for 1 full cycle over 1.2 seconds (starting at 1200 Hz rising).",
         {"sweep_type": "siren", "f_low": 600.0, "f_high": 1800.0, "cycles": 1.0, "phase_offset": 0.0, "direction": 0}),
        ("sweep_06", "Fast Police Siren (2 cycles)", "A sinusoidal emergency siren oscillating smoothly between 600 Hz and 1800 Hz for 2 full cycles over 1.2 seconds.",
         {"sweep_type": "siren", "f_low": 600.0, "f_high": 1800.0, "cycles": 2.0, "phase_offset": 0.0, "direction": 0}),
        ("sweep_07", "High Ambulance Siren (1.5 cycles)", "A sinusoidal siren oscillating smoothly between 900 Hz and 2100 Hz for 1.5 cycles over 1.2 seconds.",
         {"sweep_type": "siren", "f_low": 900.0, "f_high": 2100.0, "cycles": 1.5, "phase_offset": 0.0, "direction": 0}),
        ("sweep_08", "Doppler Pass-By (1500->600 Hz)", "An acoustic Doppler pass-by of a fast vehicle: pitch stays high near 1500 Hz while approaching, drops steeply in an S-curve around t=0.6s as it passes, then stays low near 600 Hz.",
         {"sweep_type": "doppler", "f_high": 1500.0, "f_low": 600.0, "t0": 0.6, "sharpness": 12.0, "direction": -1}),
        ("sweep_09", "Doppler Pass-By (2100->900 Hz)", "A high-pitched Doppler pass-by: pitch stays near 2100 Hz, drops steeply around t=0.6s, then levels out near 900 Hz.",
         {"sweep_type": "doppler", "f_high": 2100.0, "f_low": 900.0, "t0": 0.6, "sharpness": 12.0, "direction": -1}),
        ("sweep_10", "Early Doppler Pass-By (1800->750 Hz)", "A Doppler pass-by occurring early at t=0.4s: pitch starts at 1800 Hz, drops rapidly around t=0.4s, and holds at 750 Hz.",
         {"sweep_type": "doppler", "f_high": 1800.0, "f_low": 750.0, "t0": 0.4, "sharpness": 14.0, "direction": -1}),
        ("sweep_11", "V-Shaped Sweep (1800->450->1800 Hz)", "A V-shaped frequency sweep descending linearly from 1800 Hz to 450 Hz at t=0.6s, then ascending back to 1800 Hz.",
         {"sweep_type": "v_shape", "f_outer": 1800.0, "f_mid": 450.0, "direction": 0}),
        ("sweep_12", "Inverted-V Sweep (450->2100->450 Hz)", "An inverted-V arch sweep ascending linearly from 450 Hz to 2100 Hz at t=0.6s, then descending back to 450 Hz.",
         {"sweep_type": "v_shape", "f_outer": 450.0, "f_mid": 2100.0, "direction": 0}),
    ]
    for pid, name, desc, params in sweeps:
        prims.append(AcousticPrimitive(
            id=pid, category="siren_doppler", name=name, description=desc, params=params,
        ))

    # --- 4. Vowel Formants (/a/, /i/, /u/) (12) ---
    # Peterson & Barney (1952) canonical adult vowel formants (F1, F2, F3)
    # Note: prompts intentionally ask for the phonetic vowel without giving away exact formant Hz
    # so we genuinely probe the LLM's internal acoustic phonetics prior!
    vowels = [
        ("vowel_01", "Sustained /a/ (male)", "A sustained spoken adult male vowel /a/ (as in 'father') lasting 1.2 seconds, showing its characteristic vocal tract formant bands.",
         {"f0": 130.0, "vowel": "/a/", "formants": [(730.0, 90.0), (1090.0, 110.0), (2440.0, 150.0)], "target_f1": 730.0, "target_f2": 1090.0}),
        ("vowel_02", "Sustained /i/ (male)", "A sustained spoken adult male vowel /i/ (as in 'beet') lasting 1.2 seconds, showing its characteristic vocal tract formant bands.",
         {"f0": 135.0, "vowel": "/i/", "formants": [(270.0, 70.0), (2290.0, 120.0), (3010.0, 160.0)], "target_f1": 270.0, "target_f2": 2290.0}),
        ("vowel_03", "Sustained /u/ (male)", "A sustained spoken adult male vowel /u/ (as in 'boot') lasting 1.2 seconds, showing its characteristic vocal tract formant bands.",
         {"f0": 130.0, "vowel": "/u/", "formants": [(300.0, 75.0), (870.0, 100.0), (2240.0, 140.0)], "target_f1": 300.0, "target_f2": 870.0}),
        ("vowel_04", "Sustained /a/ (female)", "A sustained spoken adult female vowel /a/ (as in 'father') lasting 1.2 seconds, showing its characteristic formant bands.",
         {"f0": 210.0, "vowel": "/a/", "formants": [(850.0, 100.0), (1220.0, 120.0), (2810.0, 160.0)], "target_f1": 850.0, "target_f2": 1220.0}),
        ("vowel_05", "Sustained /i/ (female)", "A sustained spoken adult female vowel /i/ (as in 'beet') lasting 1.2 seconds, showing its characteristic formant bands.",
         {"f0": 220.0, "vowel": "/i/", "formants": [(310.0, 75.0), (2400.0, 130.0), (3310.0, 170.0)], "target_f1": 310.0, "target_f2": 2400.0}),
        ("vowel_06", "Sustained /u/ (female)", "A sustained spoken adult female vowel /u/ (as in 'boot') lasting 1.2 seconds, showing its characteristic formant bands.",
         {"f0": 215.0, "vowel": "/u/", "formants": [(370.0, 80.0), (950.0, 110.0), (2670.0, 150.0)], "target_f1": 370.0, "target_f2": 950.0}),
        ("vowel_07", "Sustained /e/ (mid-front)", "A sustained spoken adult male vowel /e/ (as in 'bet') lasting 1.2 seconds, showing its characteristic F1 and F2 formant bands.",
         {"f0": 135.0, "vowel": "/e/", "formants": [(530.0, 85.0), (1840.0, 120.0), (2480.0, 150.0)], "target_f1": 530.0, "target_f2": 1840.0}),
        ("vowel_08", "Sustained /o/ (mid-back)", "A sustained spoken adult male vowel /o/ (as in 'bought') lasting 1.2 seconds, showing its characteristic F1 and F2 formant bands.",
         {"f0": 130.0, "vowel": "/o/", "formants": [(570.0, 85.0), (840.0, 100.0), (2410.0, 150.0)], "target_f1": 570.0, "target_f2": 840.0}),
        ("vowel_09", "Sustained /ae/ (low-front)", "A sustained spoken adult male vowel /ae/ (as in 'bat') lasting 1.2 seconds, showing its characteristic F1 and F2 formant bands.",
         {"f0": 130.0, "vowel": "/ae/", "formants": [(660.0, 90.0), (1720.0, 120.0), (2410.0, 150.0)], "target_f1": 660.0, "target_f2": 1720.0}),
        ("vowel_10", "Diphthong /a/ -> /i/", "A spoken diphthong smoothly gliding from vowel /a/ (first half) to vowel /i/ (second half) over 1.2 seconds.",
         {"f0": 135.0, "vowel": "/a/->/i/", "diphthong": True,
          "formants_start": [(730.0, 90.0), (1090.0, 110.0), (2440.0, 150.0)],
          "formants_end": [(270.0, 70.0), (2290.0, 120.0), (3010.0, 160.0)],
          "target_f1": 500.0, "target_f2": 1690.0}),
        ("vowel_11", "Diphthong /i/ -> /u/", "A spoken diphthong smoothly gliding from vowel /i/ (first half) to vowel /u/ (second half) over 1.2 seconds.",
         {"f0": 135.0, "vowel": "/i/->/u/", "diphthong": True,
          "formants_start": [(270.0, 70.0), (2290.0, 120.0), (3010.0, 160.0)],
          "formants_end": [(300.0, 75.0), (870.0, 100.0), (2240.0, 140.0)],
          "target_f1": 285.0, "target_f2": 1580.0}),
        ("vowel_12", "Diphthong /u/ -> /a/", "A spoken diphthong smoothly gliding from vowel /u/ (first half) to vowel /a/ (second half) over 1.2 seconds.",
         {"f0": 135.0, "vowel": "/u/->/a/", "diphthong": True,
          "formants_start": [(300.0, 75.0), (870.0, 100.0), (2240.0, 140.0)],
          "formants_end": [(730.0, 90.0), (1090.0, 110.0), (2440.0, 150.0)],
          "target_f1": 515.0, "target_f2": 980.0}),
    ]
    for pid, name, desc, params in vowels:
        prims.append(AcousticPrimitive(
            id=pid, category="vowel_formant", name=name, description=desc, params=params,
        ))

    # --- 5. Rhythmic Percussion Pulses (12) ---
    percussions = [
        ("perc_01", "Steady 4-Beat Pulse", "Four evenly spaced broadband percussion clicks at t=0.0s, 0.3s, 0.6s, and 0.9s (frames 0, 6, 12, 18).",
         [(0, "broadband", 1.0), (6, "broadband", 1.0), (12, "broadband", 1.0), (18, "broadband", 1.0)]),
        ("perc_02", "Steady 6-Beat Pulse", "Six evenly spaced broadband percussion clicks every 0.2s (frames 0, 4, 8, 12, 16, 20).",
         [(0, "broadband", 1.0), (4, "broadband", 1.0), (8, "broadband", 1.0), (12, "broadband", 1.0), (16, "broadband", 1.0), (20, "broadband", 1.0)]),
        ("perc_03", "Steady 3-Beat Pulse", "Three evenly spaced broadband percussion clicks every 0.4s (frames 0, 8, 16).",
         [(0, "broadband", 1.0), (8, "broadband", 1.0), (16, "broadband", 1.0)]),
        ("perc_04", "Single Midpoint Impulse", "A single sharp broadband percussive clap right in the middle at t=0.6s (frame 12), with silence elsewhere.",
         [(12, "broadband", 1.0)]),
        ("perc_05", "Double Tap", "Two sharp broadband percussive hits closely spaced at t=0.3s and t=0.45s (frames 6 and 9), silent otherwise.",
         [(6, "broadband", 1.0), (9, "broadband", 1.0)]),
        ("perc_06", "Accelerando Roll", "An accelerating drum roll of 6 broadband hits getting progressively closer together (frames 1, 7, 12, 16, 19, 21).",
         [(1, "broadband", 1.0), (7, "broadband", 1.0), (12, "broadband", 1.0), (16, "broadband", 1.0), (19, "broadband", 1.0), (21, "broadband", 1.0)]),
        ("perc_07", "Ritardando Roll", "A decelerating drum roll of 6 broadband hits starting fast and spacing out (frames 1, 3, 6, 10, 15, 21).",
         [(1, "broadband", 1.0), (3, "broadband", 1.0), (6, "broadband", 1.0), (10, "broadband", 1.0), (15, "broadband", 1.0), (21, "broadband", 1.0)]),
        ("perc_08", "Waltz 3/4 Accent Pattern", "A 3/4 waltz rhythm with strong-weak-weak broadband hits repeating twice: strong at frames 0 and 12, weak at frames 4, 8, 16, 20.",
         [(0, "broadband", 1.0), (4, "broadband", 0.45), (8, "broadband", 0.45), (12, "broadband", 1.0), (16, "broadband", 0.45), (20, "broadband", 0.45)]),
        ("perc_09", "Kick-Snare Alternating", "A classic rock beat alternating low-frequency kick drum hits (150-450 Hz) at frames 0, 12 and high-frequency snare hits (900-2400 Hz) at frames 6, 18.",
         [(0, "kick", 1.0), (6, "snare", 1.0), (12, "kick", 1.0), (18, "snare", 1.0)]),
        ("perc_10", "Fast Kick-Snare Alternating", "A fast beat alternating low-frequency kick hits at frames 0, 8, 16 and high-frequency snare hits at frames 4, 12, 20.",
         [(0, "kick", 1.0), (4, "snare", 1.0), (8, "kick", 1.0), (12, "snare", 1.0), (16, "kick", 1.0), (20, "snare", 1.0)]),
        ("perc_11", "Syncopated Clave Pattern", "A syncopated rhythm of 5 broadband clicks at frames 0, 4, 9, 14, 18.",
         [(0, "broadband", 1.0), (4, "broadband", 1.0), (9, "broadband", 1.0), (14, "broadband", 1.0), (18, "broadband", 1.0)]),
        ("perc_12", "Crescendo 6-Beat Pulse", "Six evenly spaced broadband clicks at frames 0, 4, 8, 12, 16, 20 growing progressively louder from soft to loud.",
         [(0, "broadband", 0.25), (4, "broadband", 0.4), (8, "broadband", 0.55), (12, "broadband", 0.7), (16, "broadband", 0.85), (20, "broadband", 1.0)]),
    ]
    for pid, name, desc, beats in percussions:
        prims.append(AcousticPrimitive(
            id=pid, category="percussion_rhythm", name=name, description=desc,
            params={"beat_frames": beats, "onset_frames": [b[0] for b in beats]},
        ))

    assert len(prims) == 60, f"Expected 60 primitives, got {len(prims)}"
    return prims


def generate_part_b_dataset(n_per_cat: int = 100, seed: int = 42) -> List[Dict[str, Any]]:
    """Generate 500 synthetic acoustic clips (100 per category) with rich captions for Part B.

    Returns list of dicts with keys:
      id, category, cat_idx, split ('train' or 'test'), caption, wav (np.float32 array)
    """
    rng = np.random.default_rng(seed)
    items: List[Dict[str, Any]] = []

    vowel_bank = [
        ("/a/", (730.0, 90.0), (1090.0, 110.0), (2440.0, 150.0)),
        ("/i/", (270.0, 70.0), (2290.0, 120.0), (3010.0, 160.0)),
        ("/u/", (300.0, 75.0), (870.0, 100.0), (2240.0, 140.0)),
        ("/e/", (530.0, 85.0), (1840.0, 120.0), (2480.0, 150.0)),
        ("/o/", (570.0, 85.0), (840.0, 100.0), (2410.0, 150.0)),
    ]

    chord_roots = [
        ("C4", 261.63), ("D4", 293.66), ("E4", 329.63), ("F4", 349.23),
        ("G4", 392.00), ("A4", 440.00), ("B4", 493.88), ("C5", 523.25),
        ("D5", 587.33), ("E5", 659.25), ("G5", 783.99), ("A5", 880.00),
    ]

    for cat_idx, cat in enumerate(CATEGORIES):
        # 80 train, 20 test per category (400 train / 100 test total)
        for i in range(n_per_cat):
            split = "test" if i >= int(0.8 * n_per_cat) else "train"
            cid = f"b_{cat}_{i:03d}"

            if cat == "pure_tone_octave":
                sub = i % 3
                if sub == 0:
                    f0 = float(rng.uniform(200.0, 2200.0))
                    prim = AcousticPrimitive(cid, cat, "", "", {"freqs": [f0], "amps": [1.0]})
                    caption = f"pure_tone_octave: A steady pure sine tone at {int(round(f0))} Hz."
                elif sub == 1:
                    f0 = float(rng.uniform(220.0, 1100.0))
                    prim = AcousticPrimitive(cid, cat, "", "", {"freqs": [f0, 2 * f0], "amps": [1.0, 0.9]})
                    caption = f"pure_tone_octave: An octave pair at {int(round(f0))} Hz and {int(round(2*f0))} Hz."
                else:
                    f0 = float(rng.uniform(220.0, 600.0))
                    prim = AcousticPrimitive(cid, cat, "", "", {"freqs": [f0, 2 * f0, 3 * f0, 4 * f0], "amps": [1.0, 0.7, 0.5, 0.35]})
                    caption = f"pure_tone_octave: A harmonic overtone series with fundamental {int(round(f0))} Hz."

            elif cat == "chord_triad":
                note_name, f0 = chord_roots[int(rng.integers(0, len(chord_roots)))]
                f0 = f0 * float(rng.uniform(0.98, 1.02))
                is_major = (i % 2 == 0)
                if is_major:
                    freqs = [f0, f0 * (2 ** (4 / 12)), f0 * (2 ** (7 / 12))]
                    q = "major"
                else:
                    freqs = [f0, f0 * (2 ** (3 / 12)), f0 * (2 ** (7 / 12))]
                    q = "minor"
                prim = AcousticPrimitive(cid, cat, "", "", {"freqs": freqs})
                caption = f"chord_triad: A sustained {note_name} {q} triad chord around {int(round(f0))} Hz."

            elif cat == "siren_doppler":
                sub = i % 3
                if sub == 0:
                    f1 = float(rng.uniform(250.0, 900.0))
                    f2 = float(rng.uniform(1300.0, 2350.0))
                    if rng.random() < 0.5:
                        f1, f2 = f2, f1
                        dstr = "falling"
                    else:
                        dstr = "rising"
                    prim = AcousticPrimitive(cid, cat, "", "", {"sweep_type": "linear", "f_start": f1, "f_end": f2})
                    caption = f"siren_doppler: A linear {dstr} chirp from {int(round(f1))} Hz to {int(round(f2))} Hz."
                elif sub == 1:
                    fl = float(rng.uniform(400.0, 900.0))
                    fh = float(rng.uniform(1400.0, 2300.0))
                    cyc = float(rng.uniform(1.0, 2.5))
                    prim = AcousticPrimitive(cid, cat, "", "", {"sweep_type": "siren", "f_low": fl, "f_high": fh, "cycles": cyc})
                    caption = f"siren_doppler: An oscillating siren sweeping between {int(round(fl))} Hz and {int(round(fh))} Hz."
                else:
                    fh = float(rng.uniform(1300.0, 2200.0))
                    fl = float(rng.uniform(400.0, 950.0))
                    t0 = float(rng.uniform(0.35, 0.85))
                    prim = AcousticPrimitive(cid, cat, "", "", {"sweep_type": "doppler", "f_high": fh, "f_low": fl, "t0": t0, "sharpness": 11.0})
                    caption = f"siren_doppler: A Doppler pass-by dropping from {int(round(fh))} Hz to {int(round(fl))} Hz."

            elif cat == "vowel_formant":
                vname, (f1, b1), (f2, b2), (f3, b3) = vowel_bank[i % len(vowel_bank)]
                scale = float(rng.uniform(0.92, 1.12))
                f0 = float(rng.uniform(115.0, 230.0))
                formants = [(f1 * scale, b1), (min(f2 * scale, 2600.0), b2), (min(f3 * scale, 3400.0), b3)]
                prim = AcousticPrimitive(cid, cat, "", "", {"f0": f0, "formants": formants})
                caption = f"vowel_formant: A sustained spoken vowel {vname} with formants F1={int(round(f1*scale))} Hz and F2={int(round(f2*scale))} Hz."

            else:  # percussion_rhythm
                sub = i % 3
                if sub == 0:
                    step = int(rng.choice([3, 4, 5, 6, 8]))
                    offset = int(rng.integers(0, min(step, 3)))
                    frames = list(range(offset, N_TIME_FRAMES, step))
                    beats = [(fr, "broadband", 1.0) for fr in frames]
                    caption = f"percussion_rhythm: A steady rhythmic percussion pulse with {len(frames)} broadband hits."
                elif sub == 1:
                    step = int(rng.choice([4, 6]))
                    frames = list(range(0, N_TIME_FRAMES, step))
                    beats = [(fr, "kick" if idx % 2 == 0 else "snare", 1.0) for idx, fr in enumerate(frames)]
                    caption = f"percussion_rhythm: An alternating kick and snare drum beat with {len(frames)} hits."
                else:
                    n_hits = int(rng.integers(3, 8))
                    frames = sorted(rng.choice(np.arange(1, N_TIME_FRAMES - 1), size=n_hits, replace=False).tolist())
                    beats = [(fr, "broadband", float(rng.uniform(0.5, 1.0))) for fr in frames]
                    caption = f"percussion_rhythm: A syncopated percussion pattern with {n_hits} hits."
                prim = AcousticPrimitive(cid, cat, "", "", {"beat_frames": beats})

            wav = synthesize_primitive(prim, rng=rng)
            # Add gentle background noise (-32 dB) for realism
            wav = _normalize_wav(wav + 0.02 * rng.standard_normal(N_SAMPLES))
            items.append({
                "id": cid,
                "category": cat,
                "cat_idx": cat_idx,
                "split": split,
                "caption": caption,
                "wav": wav,
            })

    return items
