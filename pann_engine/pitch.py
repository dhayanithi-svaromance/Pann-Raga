"""
Block 3 — Pitch extraction, tonic detection, tonic-relative normalization.

extract_pitch() picks the configured backend (CREPE on GPU by default,
parselmouth as a lighter fallback). detect_tonic() folds voiced pitch into one
octave and takes the dominant salience peak as Sa. normalize_to_tonic() then
expresses every voiced frame in cents relative to that tonic, which makes the
downstream features pitch-invariant (two renditions of the same Pann sung at
different absolute pitches line up).
"""
import os
import sys
import subprocess
import tempfile

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import config as C

_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "_crepe_worker.py")


def _gpu_env():
    """Env with the pip CUDA-12 lib dirs on LD_LIBRARY_PATH.

    TF 2.21 wants CUDA 12 (.so.12) but those libs share the nvidia/*/lib dirs
    with CUDA-13 copies and aren't on the default loader path. Adding the dirs
    explicitly lets TF find the GPU; harmless if the libs aren't installed.
    """
    import glob
    import site
    env = os.environ.copy()
    roots = []
    try:
        roots.append(site.getusersitepackages())
    except Exception:
        pass
    roots += site.getsitepackages() if hasattr(site, "getsitepackages") else []
    lib_dirs = []
    for r in roots:
        lib_dirs += sorted(glob.glob(os.path.join(r, "nvidia", "*", "lib")))
    if lib_dirs:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(lib_dirs + ([existing] if existing else []))
    return env


# ── Pitch extraction backends ────────────────────────────────────
def _extract_pitch_crepe(filepath):
    """Run CREPE in an isolated subprocess (see _crepe_worker for why).

    Raises on any failure so the caller can fall back to parselmouth.
    """
    out_fd, out_path = tempfile.mkstemp(suffix=".npz")
    os.close(out_fd)
    try:
        proc = subprocess.run(
            [sys.executable, _WORKER, filepath, out_path,
             str(C.CREPE_SR), str(C.CREPE_STEP_MS)],
            capture_output=True, text=True, timeout=C.CREPE_TIMEOUT_S,
            env=_gpu_env(),
        )
        if proc.returncode != 0 or not os.path.exists(out_path) \
                or os.path.getsize(out_path) == 0:
            raise RuntimeError(
                f"CREPE worker failed (exit {proc.returncode}): "
                f"{proc.stderr.strip()[-200:]}")
        data = np.load(out_path)
        times, freqs, confidence = data["times"], data["freqs"], data["confidence"]
    finally:
        if os.path.exists(out_path):
            os.remove(out_path)

    valid = (
        (confidence >= C.PITCH_CONF_THR)
        & (freqs >= C.VOICED_THR_HZ[0])
        & (freqs <= C.VOICED_THR_HZ[1])
    )
    freqs_clean = np.where(valid, freqs, 0.0)
    return times, freqs_clean, confidence


def _extract_pitch_parselmouth(filepath):
    """Lighter fallback (no TensorFlow). Resampled to a 10 ms grid."""
    import parselmouth
    snd = parselmouth.Sound(filepath)
    pitch = snd.to_pitch(time_step=C.CREPE_STEP_MS / 1000.0,
                         pitch_floor=C.VOICED_THR_HZ[0],
                         pitch_ceiling=C.VOICED_THR_HZ[1])
    freqs = pitch.selected_array["frequency"]          # 0 where unvoiced
    times = pitch.xs()
    confidence = (freqs > 0).astype(float)
    valid = (freqs >= C.VOICED_THR_HZ[0]) & (freqs <= C.VOICED_THR_HZ[1])
    freqs_clean = np.where(valid, freqs, 0.0)
    return np.asarray(times), np.asarray(freqs_clean), confidence


def extract_pitch(filepath, backend=None):
    backend = backend or C.PITCH_BACKEND
    if backend == "crepe":
        return _extract_pitch_crepe(filepath)
    return _extract_pitch_parselmouth(filepath)


# ── Tonic detection ──────────────────────────────────────────────
def detect_tonic(freqs_hz, n_bins=1200):
    """Dominant peak of the octave-folded salience histogram -> Sa (Hz)."""
    voiced = freqs_hz[freqs_hz > 0]
    if len(voiced) < 50:
        return None

    cents_abs = 1200.0 * np.log2(voiced / 55.0)        # A1 = 55 Hz base
    cents_folded = cents_abs % 1200.0

    hist, bin_edges = np.histogram(cents_folded, bins=n_bins, range=(0, 1200))
    hist_smooth = gaussian_filter1d(hist.astype(float), sigma=15)

    peak_bin = int(np.argmax(hist_smooth))
    peak_cents_folded = bin_edges[peak_bin]

    tonic_hz = 55.0 * (2 ** (peak_cents_folded / 1200.0))
    while tonic_hz < C.VOICED_THR_HZ[0]:
        tonic_hz *= 2.0
    while tonic_hz > C.VOICED_THR_HZ[1]:
        tonic_hz /= 2.0
    return round(float(tonic_hz), 3)


def normalize_to_tonic(freqs_hz, tonic_hz):
    """Voiced frames -> cents relative to tonic; unvoiced stay 0."""
    cents = np.zeros_like(freqs_hz, dtype=float)
    voiced = freqs_hz > 0
    cents[voiced] = 1200.0 * np.log2(freqs_hz[voiced] / tonic_hz)
    return cents


# ── One file, end to end ─────────────────────────────────────────
def process_file(filepath, backend=None):
    """Returns the per-file pitch dict consumed by the feature layers."""
    times, freqs_hz, confidence = extract_pitch(filepath, backend=backend)

    tonic_hz = detect_tonic(freqs_hz)
    if tonic_hz is None or tonic_hz <= 0:
        tonic_hz = C.TONIC_FALLBACK_HZ

    cents_norm = normalize_to_tonic(freqs_hz, tonic_hz)
    voiced_mask = freqs_hz > 0

    return {
        "times":        times,
        "freqs_hz":     freqs_hz,
        "confidence":   confidence,
        "tonic_hz":     tonic_hz,
        "cents_norm":   cents_norm,
        "voiced_ratio": float(np.mean(voiced_mask)),
        "n_voiced":     int(np.sum(voiced_mask)),
    }
