"""Griffin-Lim spectrogram-to-audio reconstruction for Blind Acoustics."""

from __future__ import annotations

import librosa
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .primitives import (
    DURATION,
    FREQ_CENTERS,
    N_FREQ_BINS,
    N_SAMPLES,
    N_TIME_FRAMES,
    SR,
    TIME_CENTERS,
    wav_to_grid_16x24,
)


def grid_to_stft_mag(
    grid_16x24: np.ndarray,
    sr: int = SR,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> np.ndarray:
    """Upsample a 16x24 magnitude grid (rows=150..2400 Hz, cols=0..1.2s) to a full STFT magnitude matrix."""
    g = np.asarray(grid_16x24, dtype=np.float64)
    assert g.shape == (N_FREQ_BINS, N_TIME_FRAMES), f"Expected (16, 24), got {g.shape}"
    g = np.clip(g, 0.0, None)
    if np.max(g) > 1.0:
        g = g / 9.0

    # Target STFT axes
    stft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    n_stft_frames = int(np.ceil(N_SAMPLES / hop_length)) + 1
    stft_times = np.linspace(0.0, DURATION, n_stft_frames)

    # Pad frequency grid with 0 at 0 Hz and 2550 Hz so energy stays bounded cleanly in [75, 2550] Hz
    f_pad = np.concatenate([[0.0], FREQ_CENTERS, [2550.0, sr / 2.0]])
    g_pad = np.vstack([
        np.zeros((1, N_TIME_FRAMES)),
        g,
        np.zeros((2, N_TIME_FRAMES)),
    ])
    t_pad = np.concatenate([[0.0], TIME_CENTERS, [DURATION]])
    g_pad = np.hstack([g_pad[:, :1], g_pad, g_pad[:, -1:]])

    interp = RegularGridInterpolator(
        (f_pad, t_pad),
        g_pad,
        method="linear",
        bounds_error=False,
        fill_value=0.0,
    )
    ff, tt = np.meshgrid(stft_freqs, stft_times, indexing="ij")
    S = interp(np.stack([ff, tt], axis=-1))
    return np.clip(S, 0.0, None)


def grid_to_wav_griffinlim(
    grid_16x24: np.ndarray,
    n_iter: int = 48,
    sr: int = SR,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> np.ndarray:
    """Reconstruct a 1.2 s 16 kHz waveform from a 16x24 magnitude spectrogram via Griffin-Lim."""
    S = grid_to_stft_mag(grid_16x24, sr=sr, n_fft=n_fft, hop_length=hop_length)
    if np.max(S) < 1e-9:
        return np.zeros(N_SAMPLES, dtype=np.float32)
    wav = librosa.griffinlim(
        S,
        n_iter=n_iter,
        hop_length=hop_length,
        win_length=n_fft,
        n_fft=n_fft,
        length=N_SAMPLES,
        init="random",
        random_state=42,
    )
    peak = np.max(np.abs(wav))
    if peak > 1e-9:
        wav = wav / peak * 0.9
    return wav.astype(np.float32)


def griffinlim_roundtrip_grid(grid_16x24: np.ndarray, n_iter: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct WAV via Griffin-Lim and re-analyze back to a 16x24 spectrogram."""
    wav = grid_to_wav_griffinlim(grid_16x24, n_iter=n_iter)
    re_grid = wav_to_grid_16x24(wav, quantize=False)
    return wav, re_grid
