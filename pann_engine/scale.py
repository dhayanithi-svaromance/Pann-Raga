"""
Block 4 — Scale layer features (v3.0).

Fixes v2.0 boundary/overlap bugs:
  - Uses np.isfinite(cents_norm) instead of cents_norm != 0.
  - Uses circular distance modulo 1200 cents and exclusive nearest-swara
    assignment within C.SWARA_TOL so Sa (0c) captures [-tol, +tol] cleanly
    and adjacent swaras never double-count frames.
  - Uses circular Gaussian smoothing in detect_vadi_samvadi().
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from . import config as C

_SWARA_CVALS = np.array(C.SWARA_CVALS, dtype=float)


def _circular_dist(a, b):
    d = np.abs(a - b)
    return np.minimum(d, 1200.0 - d)


def fold_to_octave(cents_norm):
    voiced = cents_norm[np.isfinite(cents_norm)]
    return voiced % 1200.0


def compute_pitch_histogram(cents_norm, n_bins=C.CENTS_BINS):
    folded = fold_to_octave(cents_norm)
    if len(folded) == 0:
        return np.zeros(n_bins)
    hist, _ = np.histogram(folded, bins=n_bins, range=C.CENTS_RANGE)
    hist = hist.astype(float)
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


def detect_vadi_samvadi(pitch_hist, n_bins=C.CENTS_BINS):
    pad = min(12, n_bins // 4)
    ext = np.concatenate([pitch_hist[-pad:], pitch_hist, pitch_hist[:pad]])
    hist_smooth = gaussian_filter1d(ext, sigma=2)[pad:-pad]
    bin_width = C.CENTS_RANGE[1] / n_bins
    ext_s = np.concatenate([hist_smooth[-pad:], hist_smooth, hist_smooth[:pad]])
    peaks_ext, props = find_peaks(ext_s, height=0.005, distance=5, prominence=0.003)
    if len(peaks_ext) == 0:
        return 0.0, 701.96, [], []

    # Map extended peak indices back onto [0, n_bins) deduplicating wrap-around
    seen = {}
    for idx_e, prom in zip(peaks_ext, props["prominences"]):
        b = int((idx_e - pad) % n_bins)
        if b not in seen or prom > seen[b]:
            seen[b] = float(prom)

    bins_arr = np.array(list(seen.keys()))
    prom_arr = np.array(list(seen.values()))
    order = np.argsort(prom_arr)[::-1]
    peak_cents = bins_arr[order] * bin_width
    prominences = prom_arr[order]

    vadi = float(peak_cents[0]) if len(peak_cents) > 0 else 0.0
    samvadi = float(peak_cents[1]) if len(peak_cents) > 1 else (vadi + 701.96) % 1200.0
    return vadi, samvadi, peak_cents.tolist(), prominences.tolist()


def _hist_to_swara_profile(hist, n_bins):
    bin_width = 1200.0 / n_bins
    bin_cents = (np.arange(n_bins) + 0.5) * bin_width
    # Distance matrix shape: (n_bins, N_SWARAS)
    dists = _circular_dist(bin_cents[:, None], _SWARA_CVALS[None, :])
    nearest = np.argmin(dists, axis=1)
    min_dist = dists[np.arange(n_bins), nearest]

    swara_vec = np.zeros(C.N_SWARAS, dtype=float)
    for b in range(n_bins):
        if min_dist[b] <= C.SWARA_TOL:
            swara_vec[nearest[b]] += hist[b]
    total = swara_vec.sum()
    if total > 0:
        swara_vec /= total
    return swara_vec


def compute_swara_profile(pitch_hist, n_bins=C.CENTS_BINS):
    return _hist_to_swara_profile(pitch_hist, n_bins)


def compute_active_swaras(swara_profile, threshold=C.ACTIVE_SWARA_THR):
    return set(np.where(swara_profile > threshold)[0].tolist())


def compute_interval_histogram(cents_norm, n_bins=C.INTERVAL_BINS):
    voiced_idx = np.where(np.isfinite(cents_norm))[0]
    if len(voiced_idx) < 2:
        return np.zeros(n_bins)
    intervals = []
    for i in range(1, len(voiced_idx)):
        if voiced_idx[i] - voiced_idx[i - 1] <= 5:
            diff = cents_norm[voiced_idx[i]] - cents_norm[voiced_idx[i - 1]]
            if abs(diff) <= 960:
                intervals.append(diff)
    if len(intervals) == 0:
        return np.zeros(n_bins)
    hist, _ = np.histogram(intervals, bins=n_bins, range=C.INTERVAL_RANGE)
    hist = hist.astype(float)
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


def compute_arohana_avarohana(cents_norm):
    voiced_idx = np.where(np.isfinite(cents_norm))[0]
    if len(voiced_idx) < 2:
        return np.zeros(C.N_SWARAS), np.zeros(C.N_SWARAS)

    aro_cents, ava_cents = [], []
    for i in range(1, len(voiced_idx)):
        if voiced_idx[i] - voiced_idx[i - 1] <= 5:
            c_curr = cents_norm[voiced_idx[i]] % 1200.0
            diff = cents_norm[voiced_idx[i]] - cents_norm[voiced_idx[i - 1]]
            if diff > 10:
                aro_cents.append(c_curr)
            elif diff < -10:
                ava_cents.append(c_curr)

    def _to_swara_profile(clist):
        if len(clist) == 0:
            return np.zeros(C.N_SWARAS)
        hist, _ = np.histogram(np.array(clist) % 1200.0, bins=120, range=(0, 1200))
        return _hist_to_swara_profile(hist.astype(float), 120)

    return _to_swara_profile(aro_cents), _to_swara_profile(ava_cents)


def extract_scale_features(pitch_dict):
    cn = pitch_dict["cents_norm"]
    phist = compute_pitch_histogram(cn)
    vadi, samvadi, all_peaks, peak_str = detect_vadi_samvadi(phist)
    swara = compute_swara_profile(phist)
    active = compute_active_swaras(swara)
    ival = compute_interval_histogram(cn)
    aro, ava = compute_arohana_avarohana(cn)

    return {
        "pitch_hist":     phist,
        "swara_profile":  swara,
        "active_swaras":  active,
        "vadi_cents":     vadi,
        "samvadi_cents":  samvadi,
        "all_peaks":      all_peaks,
        "peak_strengths": peak_str,
        "interval_hist":  ival,
        "arohana":        aro,
        "avarohana":      ava,
        "tonic_hz":       pitch_dict["tonic_hz"],
        "voiced_ratio":   pitch_dict["voiced_ratio"],
    }
