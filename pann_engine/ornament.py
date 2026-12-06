"""
Block 6 — Ornament layer features (gamaka / meend).

Carnatic/Pann identity lives heavily in ornamentation. This layer measures
oscillation (gamaka) rate and depth via a 2-12 Hz bandpass on the pitch track,
per-swara gamaka intensity, and smooth pitch glides (meend) with their
ascending/descending size histogram.
"""
import numpy as np
from scipy.signal import butter, filtfilt

from . import config as C
from .grammar import cents_to_swara_sequence


def bandpass_cents(signal, fs, lo=C.GAMAKA_MIN_HZ, hi=C.GAMAKA_MAX_HZ, order=3):
    nyq = fs / 2.0
    lo_n = lo / nyq
    hi_n = min(hi / nyq, 0.99)
    if lo_n >= hi_n or lo_n <= 0:
        return np.zeros_like(signal)
    try:
        b, a = butter(order, [lo_n, hi_n], btype="band")
        return filtfilt(b, a, signal)
    except Exception:
        return np.zeros_like(signal)


def compute_oscillation_profile(cents_norm):
    voiced_idx = np.where(cents_norm != 0)[0]
    if len(voiced_idx) < C.GAMAKA_WIN_FR * 2:
        return 0.0, 0.0, np.zeros(10)

    signal = cents_norm.copy().astype(float)
    # Linearly interpolate short (<=5 frame) voiced gaps.
    i = 0
    while i < len(signal):
        if signal[i] == 0:
            j = i + 1
            while j < len(signal) and signal[j] == 0:
                j += 1
            if j < len(signal) and (j - i) <= 5:
                signal[i:j] = np.linspace(signal[i - 1] if i > 0 else signal[j],
                                          signal[j], j - i)
            i = j
        else:
            i += 1

    fs_frames = 1000.0 / C.FRAME_MS
    osc_depths, osc_rates = [], []
    for start in range(0, len(signal) - C.GAMAKA_WIN_FR, C.GAMAKA_WIN_FR // 2):
        win = signal[start:start + C.GAMAKA_WIN_FR]
        if np.sum(win != 0) < C.GAMAKA_WIN_FR * 0.6:
            continue
        win_ac = win - np.mean(win)
        bp = bandpass_cents(win_ac, fs_frames)
        osc_depths.append(float(np.sqrt(np.mean(bp ** 2))))
        zc = np.sum(np.diff(np.sign(bp)) != 0)
        osc_rates.append(float(zc / (C.GAMAKA_WIN_MS / 1000.0)))

    if len(osc_depths) == 0:
        return 0.0, 0.0, np.zeros(10)
    return float(np.mean(osc_rates)), float(np.mean(osc_depths)), np.array(osc_depths)


def compute_per_swara_gamaka(cents_norm, swara_events):
    swara_osc = np.zeros(C.N_SWARAS)
    swara_cnt = np.zeros(C.N_SWARAS)
    fs_frames = 1000.0 / C.FRAME_MS

    for (start, end, s_idx) in swara_events:
        if s_idx < 0 or s_idx >= C.N_SWARAS:
            continue
        segment = cents_norm[start:end].astype(float)
        if len(segment) < 4:
            continue
        seg_ac = segment - np.mean(segment)
        if len(seg_ac) >= 6:
            bp = bandpass_cents(seg_ac, fs_frames)
            depth = float(np.sqrt(np.mean(bp ** 2)))
        else:
            depth = float(np.std(seg_ac))
        swara_osc[s_idx] += depth
        swara_cnt[s_idx] += 1

    mask = swara_cnt > 0
    swara_osc[mask] /= swara_cnt[mask]
    return swara_osc


def compute_glide_profile(cents_norm):
    voiced = cents_norm.copy()
    glides_up, glides_dn = [], []

    i = 0
    while i < len(voiced) - C.GLIDE_MIN_FR:
        if voiced[i] == 0:
            i += 1
            continue
        j = i + 1
        while (j < len(voiced) and voiced[j] != 0
               and abs(voiced[j] - voiced[j - 1]) < 150):
            j += 1
        segment = voiced[i:j]
        if len(segment) < C.GLIDE_MIN_FR:
            i = j
            continue
        total_mv = float(segment[-1] - segment[0])
        if abs(total_mv) >= C.GLIDE_MIN_CENTS:
            (glides_up if total_mv > 0 else glides_dn).append(abs(total_mv))
        i = j

    total_dur_s = len(voiced) * C.FRAME_MS / 1000.0
    n_glides = len(glides_up) + len(glides_dn)
    glide_rate = n_glides / (total_dur_s + 1e-6)
    all_glides = glides_up + glides_dn
    mean_size = float(np.mean(all_glides)) if all_glides else 0.0

    bins = np.linspace(0, 1200, 9)
    hist_up, _ = np.histogram(glides_up, bins=bins)
    hist_dn, _ = np.histogram(glides_dn, bins=bins)
    glide_hist = np.concatenate([
        hist_up / (hist_up.sum() + 1e-10),
        hist_dn / (hist_dn.sum() + 1e-10),
    ])
    return float(glide_rate), float(mean_size), glide_hist


def extract_ornament_features(pitch_dict):
    cn = pitch_dict["cents_norm"]
    _, swara_events = cents_to_swara_sequence(cn)

    osc_rate, osc_depth, osc_vec = compute_oscillation_profile(cn)
    per_swara_gamaka = compute_per_swara_gamaka(cn, swara_events)
    glide_rate, mean_glide, glide_hist = compute_glide_profile(cn)

    gamaka_threshold = (np.percentile(per_swara_gamaka[per_swara_gamaka > 0], 60)
                        if np.any(per_swara_gamaka > 0) else 1.0)
    gamaka_active = set(np.where(per_swara_gamaka > gamaka_threshold)[0].tolist())

    return {
        "osc_rate":         osc_rate,
        "osc_depth":        osc_depth,
        "osc_vec":          osc_vec,
        "per_swara_gamaka": per_swara_gamaka,   # 12-dim
        "gamaka_active":    gamaka_active,
        "glide_rate":       glide_rate,
        "mean_glide_size":  mean_glide,
        "glide_hist":       glide_hist,         # 16-dim
    }
