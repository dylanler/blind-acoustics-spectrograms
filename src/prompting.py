"""Prompt construction and spectrogram grid parsers for Part A (Blind Acoustics)."""

from __future__ import annotations

import re
from typing import Optional, Tuple

import numpy as np

from .primitives import AcousticPrimitive, FREQ_CENTERS, N_FREQ_BINS, N_TIME_FRAMES

ASCII_PALETTE = " .:-=+*#%@"  # 10 levels mapped to 0..9
ASCII_MAP = {ch: idx for idx, ch in enumerate(ASCII_PALETTE)}

FREQ_AXIS_SPEC = ", ".join(f"Row {k}={int(f)}Hz" for k, f in enumerate(FREQ_CENTERS))

SYSTEM_DIRECT = (
    "You are an acoustic physics simulator. You output ONLY a 16x24 magnitude spectrogram matrix "
    "with integer amplitudes from 0 (silence) to 9 (maximum energy), with NO prose, NO headers, and NO markdown fences."
)

SYSTEM_COT = (
    "You are an acoustic physics simulator. First briefly derive the exact physical frequencies, "
    "harmonics, formants, or beat timestamps in 2-4 concise sentences, then output the 16x24 magnitude "
    "spectrogram matrix inside <GRID>...</GRID> tags using integers 0 (silence) to 9 (maximum energy)."
)

SYSTEM_ASCII = (
    "You are an acoustic physics simulator that draws ASCII spectrograms. You output ONLY a 16x24 "
    "ASCII spectrogram using the 10-character intensity ramp ' .:-=+*#%@' (space=silence, @=max energy), "
    "enclosed inside <GRID>...</GRID> tags, with NO other text."
)


def build_prompt(prim: AcousticPrimitive, mode: str = "direct") -> Tuple[str, str]:
    """Return (system_prompt, user_prompt) for a primitive and prompting mode."""
    axis_block = (
        f"Spectrogram grid specification (16 rows x 24 columns):\n"
        f"- Rows (frequency axis, top=Row 0 to bottom=Row 15, linear 150 Hz bins):\n"
        f"  {FREQ_AXIS_SPEC}\n"
        f"- Columns (time axis, left=Col 0 to right=Col 23, 50 ms per frame, total duration 1.20 s):\n"
        f"  Col 0=0.00s, Col 6=0.30s, Col 12=0.60s, Col 18=0.90s, Col 23=1.15s.\n"
    )

    if mode == "direct":
        user = (
            f"{axis_block}\n"
            f"Sound to synthesize:\n{prim.description}\n\n"
            f"Output exactly 16 lines, each containing 24 space-separated integers from 0 to 9 "
            f"(Row 0 first, Row 15 last). Output ONLY the 16x24 numbers."
        )
        return SYSTEM_DIRECT, user

    if mode == "physics_cot":
        user = (
            f"{axis_block}\n"
            f"Sound to synthesize:\n{prim.description}\n\n"
            f"Step 1: Briefly identify the exact physical frequencies (Hz), target row indices (0-15), "
            f"and time frames (0-23) for this sound.\n"
            f"Step 2: Output exactly 16 lines of 24 space-separated integers (0-9), Row 0 first to Row 15 last, "
            f"wrapped in <GRID> and </GRID> tags."
        )
        return SYSTEM_COT, user

    if mode == "ascii_art":
        user = (
            f"{axis_block}\n"
            f"Intensity ramp (0 to 9): ' ' (0), '.' (1), ':' (2), '-' (3), '=' (4), "
            f"'+' (5), '*' (6), '#' (7), '%' (8), '@' (9).\n\n"
            f"Sound to synthesize:\n{prim.description}\n\n"
            f"Output exactly 16 lines of exactly 24 characters each from ' .:-=+*#%@' "
            f"(Row 0 first, Row 15 last), wrapped in <GRID> and </GRID> tags."
        )
        return SYSTEM_ASCII, user

    raise ValueError(f"Unknown prompt mode: {mode}")


def _extract_grid_block(text: str) -> str:
    m = re.search(r"<GRID>(.*?)</GRID>", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip("\n\r")
    # Strip markdown code fences if present
    fence = re.search(r"```(?:[a-zA-Z0-9_-]*)\n(.*?)```", text, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip("\n\r")
    return text.strip()


def parse_numeric_grid(text: str) -> Tuple[Optional[np.ndarray], bool]:
    """Parse a 16x24 numeric grid (0..9) from LLM output.

    Returns (grid_float_0_to_1, exact_shape_ok).
    If parsing fails completely, returns (None, False).
    """
    block = _extract_grid_block(text)
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]

    rows = []
    for ln in lines:
        # Remove optional row labels like "Row 0:" or "0:" or "150Hz:"
        cleaned = re.sub(r"^(?:row\s*\d+|\d+\s*hz|\d+)\s*[:|\-]\s*", "", ln, flags=re.IGNORECASE)
        # Try space/comma-separated integers first
        tokens = re.findall(r"\b\d+(?:\.\d+)?\b", cleaned)
        if len(tokens) >= 12:
            vals = [float(t) for t in tokens[:N_TIME_FRAMES]]
            rows.append(vals)
        else:
            # Try compact 24-digit string like "000123456..."
            digits = re.findall(r"[0-9]", cleaned)
            if len(digits) >= 16:
                vals = [float(d) for d in digits[:N_TIME_FRAMES]]
                rows.append(vals)

    if len(rows) < 8:
        return None, False

    exact_ok = (len(rows) == N_FREQ_BINS) and all(len(r) == N_TIME_FRAMES for r in rows)

    # Pad or trim to 16x24 for graceful scoring when slightly off-shape
    mat = np.zeros((N_FREQ_BINS, N_TIME_FRAMES), dtype=np.float64)
    for r_idx in range(min(len(rows), N_FREQ_BINS)):
        row = rows[r_idx]
        c_len = min(len(row), N_TIME_FRAMES)
        mat[r_idx, :c_len] = row[:c_len]

    mat = np.clip(mat, 0.0, 9.0) / 9.0
    return mat, exact_ok


def parse_ascii_grid(text: str) -> Tuple[Optional[np.ndarray], bool]:
    """Parse a 16x24 ASCII spectrogram using ASCII_PALETTE."""
    block = _extract_grid_block(text)
    # Keep leading spaces! Only strip newlines.
    raw_lines = [ln.rstrip("\r") for ln in block.splitlines() if ln.strip("\r") != ""]
    # Filter lines that look like ASCII spectrogram rows (mostly palette chars)
    rows = []
    palette_set = set(ASCII_PALETTE)
    for ln in raw_lines:
        # Strip optional leading "Row 0: " if model added it
        ln_clean = re.sub(r"^(?:row\s*\d+|\d+\s*hz)\s*:\s*", "", ln, flags=re.IGNORECASE)
        if len(ln_clean) >= 12:
            ratio = sum(1 for ch in ln_clean if ch in palette_set) / len(ln_clean)
            if ratio >= 0.75:
                vals = [float(ASCII_MAP.get(ch, 0)) for ch in ln_clean[:N_TIME_FRAMES]]
                rows.append(vals)

    if len(rows) < 8:
        return None, False

    exact_ok = (len(rows) == N_FREQ_BINS) and all(len(r) == N_TIME_FRAMES for r in rows)
    mat = np.zeros((N_FREQ_BINS, N_TIME_FRAMES), dtype=np.float64)
    for r_idx in range(min(len(rows), N_FREQ_BINS)):
        row = rows[r_idx]
        c_len = min(len(row), N_TIME_FRAMES)
        mat[r_idx, :c_len] = row[:c_len]

    return mat / 9.0, exact_ok


def parse_grid(text: str, mode: str = "direct") -> Tuple[Optional[np.ndarray], bool]:
    if mode == "ascii_art":
        return parse_ascii_grid(text)
    return parse_numeric_grid(text)
