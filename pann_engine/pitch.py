"""
Block 3 — Pitch extraction, tonic detection, tonic-relative normalization.

v3.0 improvements:
  - Unvoiced frames are stored as NaN in cents_norm (fixing the v2.0 collision
    where exact Sa = 0.0 cents was treated as unvoiced).
  - detect_tonic() uses circular Gaussian smoothing, pitch-stability weighting
    (steady held notes carry more weight than rapid gamakas), and Pa (+702c) /
    Ma1 (+498c) consonant support scoring to avoid 5th/4th tonic octave shifts.
"""
import os
import sys
import subprocess
import tempfile

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from . import config as C

_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "_crepe_worker.py")


def _gpu_env():
    """Env with the pip CUDA-12 lib dirs on LD_LIBRARY_PATH."""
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


def _extract_pitch_crepe(filepath):
    """Run CREPE in an isolated subprocess."""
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
    freqs = pitch.selected_array["frequency"]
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


def _circular_gaussian(hist, sigma_bins):
    pad = min(len(hist) // 2, int(np.ceil(4 * sigma_bins)))
    ext = np.concatenate([hist[-pad:], hist, hist[:pad]])
    return gaussian_filter1d(ext, sigma=sigma_bins)[pad:-pad]


def detect_tonic(freqs_hz, confidence=None, n_bins=1200):
    """Circular, steadiness-weighted, Pa/Ma-validated Sa estimation (Hz)."""
    voiced_mask = freqs_hz > 0
    voiced = freqs_hz[voiced_mask]
    if len(voiced) < 50:
        return None

    cents_abs = np.full(len(freqs_hz), np.nan, dtype=float)
    cents_abs[voiced_mask] = 1200.0 * np.log2(voiced / 55.0)
    cents_folded = cents_abs[voiced_mask] % 1200.0

    # Steadiness weights: held notes (low frame-to-frame |Δc|) are stronger tonic cues
    weights = np.ones(len(freqs_hz), dtype=float)
    if confidence is not None and len(confidence) == len(freqs_hz):
        weights *= np.clip(confidence, 0.0, 1.0)
    diffs = np.abs(np.diff(cents_abs, prepend=cents_abs[0]))
    diffs = np.where(np.isfinite(diffs), diffs, 100.0)
    steadiness = np.exp(-(diffs / 25.0) ** 2)
    weights *= (0.3 + 0.7 * steadiness)
    w_voiced = weights[voiced_mask]

    hist, bin_edges = np.histogram(
        cents_folded, bins=n_bins, range=(0.0, 1200.0), weights=w_voiced
    )
    hist_smooth = _circular_gaussian(hist.astype(float), sigma_bins=18.0)

    # Circular peak finding (pad so peaks near 0/1200 are caught)
    pad = 60
    ext = np.concatenate([hist_smooth[-pad:], hist_smooth, hist_smooth[:pad]])
    peaks_ext, _ = find_peaks(ext, height=np.max(hist_smooth) * 0.12, distance=50)
    peaks = np.unique((peaks_ext - pad) % n_bins)

    if len(peaks) == 0:
        best_bin = int(np.argmax(hist_smooth))
    else:
        pa_shift = int(round(701.96 * n_bins / 1200.0))
        ma_shift = int(round(498.04 * n_bins / 1200.0))
        oct_centers = cents_abs[voiced_mask]
        best_bin = peaks[0]
        best_score = -1.0
        for p in peaks:
            own = hist_smooth[p]
            pa = np.max(hist_smooth[(p + pa_shift + np.arange(-15, 16)) % n_bins])
            ma = np.max(hist_smooth[(p + ma_shift + np.arange(-15, 16)) % n_bins])
            # Encourage candidates whose own octave holds substantial vocal mass
            cand_c = bin_edges[p]
            cand_hz = 55.0 * (2.0 ** (cand_c / 1200.0))
            while cand_hz < C.VOICED_THR_HZ[0]:
                cand_hz *= 2.0
            while cand_hz > C.VOICED_THR_HZ[1]:
                cand_hz /= 2.0
            score = own + 0.55 * pa + 0.20 * ma
            if score > best_score:
                best_score = score
                best_bin = p

    peak_cents_folded = bin_edges[best_bin]
    # Place tonic in the most populated vocal octave around the median voiced pitch
    med_hz = float(np.median(voiced))
    tonic_hz = 55.0 * (2.0 ** (peak_cents_folded / 1200.0))
    while tonic_hz < C.VOICED_THR_HZ[0]:
        tonic_hz *= 2.0
    while tonic_hz > C.VOICED_THR_HZ[1]:
        tonic_hz /= 2.0
    # Choose octave closest to median / 1.15 (typical Sa sits slightly below vocal median)
    candidates = [tonic_hz * (2.0 ** k) for k in (-2, -1, 0, 1, 2)]
    valid_cands = [h for h in candidates if C.VOICED_THR_HZ[0] <= h <= C.VOICED_THR_HZ[1]]
    if valid_cands:
        tonic_hz = min(valid_cands, key=lambda h: abs(np.log2(h / (med_hz / 1.15))))
    return round(float(tonic_hz), 3)


def normalize_to_tonic(freqs_hz, tonic_hz):
    """Voiced frames -> cents relative to tonic; unvoiced frames are NaN."""
    cents = np.full_like(freqs_hz, np.nan, dtype=float)
    voiced = freqs_hz > 0
    cents[voiced] = 1200.0 * np.log2(freqs_hz[voiced] / tonic_hz)
    return cents


def process_file(filepath, backend=None):
    """Returns the per-file pitch dict consumed by the feature layers."""
    times, freqs_hz, confidence = extract_pitch(filepath, backend=backend)

    tonic_hz = detect_tonic(freqs_hz, confidence=confidence)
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
