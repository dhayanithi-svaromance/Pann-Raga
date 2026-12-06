"""
Block 4 — Scale layer features.

Captures *which* notes a Pann uses and how strongly: octave-folded pitch
histogram, a 12-swara energy profile, the dominant/second notes (vadi/samvadi),
the set of active swaras, an interval histogram (melodic step sizes), and
separate ascending/descending (arohana/avarohana) swara profiles.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from . import config as C

_SWARA_CVALS = np.array(C.SWARA_CVALS)


def fold_to_octave(cents_norm):
    voiced = cents_norm[cents_norm != 0]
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
    hist_smooth = gaussian_filter1d(pitch_hist, sigma=2)
    bin_width = C.CENTS_RANGE[1] / n_bins
    peaks, props = find_peaks(hist_smooth, height=0.005, distance=5,
                              prominence=0.003)
    if len(peaks) == 0:
        return 0.0, 600.0, [], []

    peak_cents = peaks * bin_width
    prominences = props["prominences"]
    order = np.argsort(prominences)[::-1]
    peak_cents = peak_cents[order]
    prominences = prominences[order]

    vadi = float(peak_cents[0]) if len(peak_cents) > 0 else 0.0
    samvadi = float(peak_cents[1]) if len(peak_cents) > 1 else vadi + 600.0
    return vadi, samvadi, peak_cents.tolist(), prominences.tolist()


def compute_swara_profile(pitch_hist, n_bins=C.CENTS_BINS):
    bin_width = C.CENTS_RANGE[1] / n_bins
    bin_cents = np.arange(n_bins) * bin_width
    swara_vec = np.zeros(C.N_SWARAS)
    for i, sc in enumerate(_SWARA_CVALS):
        mask = np.abs(bin_cents - sc) <= C.SWARA_TOL
        swara_vec[i] = pitch_hist[mask].sum()
    total = swara_vec.sum()
    if total > 0:
        swara_vec /= total
    return swara_vec


def compute_active_swaras(swara_profile, threshold=C.ACTIVE_SWARA_THR):
    return set(np.where(swara_profile > threshold)[0].tolist())


def compute_interval_histogram(cents_norm, n_bins=C.INTERVAL_BINS):
    voiced_idx = np.where(cents_norm != 0)[0]
    if len(voiced_idx) < 2:
        return np.zeros(n_bins)
    intervals = []
    for i in range(1, len(voiced_idx)):
        if voiced_idx[i] - voiced_idx[i - 1] <= 5:     # max 50 ms gap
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
    voiced_idx = np.where(cents_norm != 0)[0]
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
        hist, _ = np.histogram(np.array(clist) % 1200.0, bins=120,
                               range=(0, 1200))
        hist = hist.astype(float)
        bin_cents = np.arange(120) * 10.0
        sv = np.zeros(C.N_SWARAS)
        for i, sc in enumerate(_SWARA_CVALS):
            mask = np.abs(bin_cents - sc) <= C.SWARA_TOL
            sv[i] = hist[mask].sum()
        total = sv.sum()
        if total > 0:
            sv /= total
        return sv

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
        "pitch_hist":     phist,        # 120-dim
        "swara_profile":  swara,        # 12-dim
        "active_swaras":  active,       # set of indices
        "vadi_cents":     vadi,
        "samvadi_cents":  samvadi,
        "all_peaks":      all_peaks,
        "peak_strengths": peak_str,
        "interval_hist":  ival,         # 96-dim
        "arohana":        aro,          # 12-dim
        "avarohana":      ava,          # 12-dim
        "tonic_hz":       pitch_dict["tonic_hz"],
        "voiced_ratio":   pitch_dict["voiced_ratio"],
    }
