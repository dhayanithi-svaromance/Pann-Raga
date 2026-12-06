"""
Block 7 — Pann-native similarity between two fingerprints (v3.0).

Fixes v2.0 score compression:
  - Uses Jensen-Shannon similarity (1 - sqrt(JSD)) and cosine similarity instead
    of 1/(1+KL) and Bhattacharyya square-root compression.
  - transition_sim() only evaluates swara rows active in at least one Pann,
    removing the +0.4–0.6 inflation from mutually absent swaras.
  - ngram_sim() uses frequency-weighted cosine similarity over n-gram counters
    rather than unweighted binary set Jaccard.
  - vadi / samvadi comparison uses circular distance modulo 1200 cents.
"""
import numpy as np
from scipy.spatial.distance import cosine

from . import config as C


def _circular_dist(a, b):
    d = abs(a - b)
    return min(d, 1200.0 - d)


def js_sim(p, q, eps=1e-12):
    """Bounded Jensen-Shannon similarity in [0, 1]."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    sp, sq = p.sum(), q.sum()
    if sp <= 0 and sq <= 0:
        return 1.0
    if sp <= 0 or sq <= 0:
        return 0.0
    p = np.clip(p / sp, 0.0, None) + eps
    q = np.clip(q / sq, 0.0, None) + eps
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    jsd = 0.5 * (np.sum(p * np.log2(p / m)) + np.sum(q * np.log2(q / m)))
    return float(np.clip(1.0 - np.sqrt(max(0.0, jsd)), 0.0, 1.0))


def bhattacharyya_sim(p, q):
    p = np.array(p, dtype=float) + 1e-10
    q = np.array(q, dtype=float) + 1e-10
    p /= p.sum()
    q /= q.sum()
    return float(np.clip(np.sum(np.sqrt(p * q)), 0, 1))


def cosine_sim(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    if np.linalg.norm(a) < 1e-10 or np.linalg.norm(b) < 1e-10:
        return 0.0
    return float(np.clip(1.0 - cosine(a, b), 0.0, 1.0))


def jaccard_sim(set_a, set_b):
    if len(set_a) == 0 and len(set_b) == 0:
        return 1.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / (union + 1e-10)


def transition_sim(t1, t2):
    """Row-wise Jensen-Shannon similarity over swaras present in at least one Pann,
    combined with global flattened transition-matrix cosine similarity."""
    row_sims = []
    for i in range(C.N_SWARAS):
        r1, r2 = t1[i], t2[i]
        s1, s2 = r1.sum(), r2.sum()
        if s1 < 1e-8 and s2 < 1e-8:
            continue
        if s1 < 1e-8 or s2 < 1e-8:
            row_sims.append(0.0)
        else:
            row_sims.append(js_sim(r1, r2))
    row_mean = float(np.mean(row_sims)) if row_sims else 0.0
    mat_cos = cosine_sim(t1.ravel(), t2.ravel())
    return 0.5 * row_mean + 0.5 * mat_cos


def ngram_sim(counts_a, counts_b):
    """Frequency-weighted cosine similarity across n-gram sizes."""
    scores = []
    for n in C.NGRAM_SIZES:
        ca, cb = counts_a[n], counts_b[n]
        if not ca and not cb:
            continue
        if not ca or not cb:
            scores.append(0.0)
            continue
        ta = sum(ca.values())
        tb = sum(cb.values())
        dot = sum((ca[g] / ta) * (cb[g] / tb) for g in (set(ca) & set(cb)))
        na = np.sqrt(sum((v / ta) ** 2 for v in ca.values()))
        nb = np.sqrt(sum((v / tb) ** 2 for v in cb.values()))
        scores.append(float(dot / (na * nb + 1e-12)))
    return float(np.mean(scores)) if scores else 0.0


def pann_similarity(fp_a, fp_b):
    """Returns {'final', 'scale': {...}, 'grammar': {...}, 'ornament': {...}}."""
    scores = {}

    # SCALE
    s_pitch    = cosine_sim(fp_a["pitch_hist"], fp_b["pitch_hist"])
    s_swara    = cosine_sim(fp_a["swara_profile"], fp_b["swara_profile"])
    s_aro      = cosine_sim(fp_a["arohana"], fp_b["arohana"])
    s_ava      = cosine_sim(fp_a["avarohana"], fp_b["avarohana"])
    s_interval = js_sim(fp_a["interval_hist"], fp_b["interval_hist"])
    s_active   = jaccard_sim(fp_a["active_swaras"], fp_b["active_swaras"])
    vadi_dist    = _circular_dist(fp_a["vadi_cents"], fp_b["vadi_cents"])
    samvadi_dist = _circular_dist(fp_a["samvadi_cents"], fp_b["samvadi_cents"])
    s_vadi    = float(1.0 / (1.0 + vadi_dist / 100.0))
    s_samvadi = float(1.0 / (1.0 + samvadi_dist / 100.0))
    scale_score = float(np.mean([
        s_pitch, s_swara, s_aro, s_ava, s_interval, s_active, s_vadi, s_samvadi
    ]))
    scores["scale"] = {
        "total": scale_score, "pitch": s_pitch, "swara": s_swara,
        "arohana": s_aro, "avarohana": s_ava, "interval": s_interval,
        "active": s_active, "vadi": s_vadi, "samvadi": s_samvadi,
    }

    # GRAMMAR
    s_trans   = transition_sim(fp_a["trans_matrix"], fp_b["trans_matrix"])
    s_ngram   = ngram_sim(fp_a["ngram_counts"], fp_b["ngram_counts"])
    s_contour = float(max(0.0, 1.0 - 2.0 * abs(fp_a["asc_ratio"] - fp_b["asc_ratio"])))
    grammar_score = float(0.45 * s_trans + 0.45 * s_ngram + 0.10 * s_contour)
    scores["grammar"] = {
        "total": grammar_score, "transition": s_trans,
        "ngram": s_ngram, "contour": s_contour,
    }

    # ORNAMENT
    s_gamaka   = cosine_sim(fp_a["per_swara_gamaka"], fp_b["per_swara_gamaka"])
    s_glide    = float(1.0 / (1.0 + abs(fp_a["glide_rate"] - fp_b["glide_rate"])))
    s_glide_sz = float(1.0 / (1.0 + abs(fp_a["mean_glide_size"]
                                        - fp_b["mean_glide_size"]) / 100.0))
    s_glide_h  = js_sim(fp_a["glide_hist"], fp_b["glide_hist"])
    s_gactive  = jaccard_sim(fp_a["gamaka_active"], fp_b["gamaka_active"])
    ornament_score = float(np.mean([
        s_gamaka, s_glide, s_glide_sz, s_glide_h, s_gactive
    ]))
    scores["ornament"] = {
        "total": ornament_score, "gamaka": s_gamaka, "glide_rate": s_glide,
        "glide_size": s_glide_sz, "glide_hist": s_glide_h,
        "gamaka_active": s_gactive,
    }

    scores["final"] = float(
        C.LAYER_WEIGHTS["scale"] * scale_score
        + C.LAYER_WEIGHTS["grammar"] * grammar_score
        + C.LAYER_WEIGHTS["ornament"] * ornament_score
    )
    return scores
