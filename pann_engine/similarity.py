"""
Block 7 — Pann-native similarity between two fingerprints.

Three weighted layers (scale 0.35 / grammar 0.40 / ornament 0.25), each a mean
of several distribution/set/scalar comparisons. pann_similarity() returns the
final score plus the full per-metric breakdown so the UI can explain *why* two
Panns are judged similar.
"""
import numpy as np
from scipy.spatial.distance import cosine

from . import config as C


# ── Primitive metrics ────────────────────────────────────────────
def bhattacharyya_sim(p, q):
    p = np.array(p, dtype=float) + 1e-10
    q = np.array(q, dtype=float) + 1e-10
    p /= p.sum(); q /= q.sum()
    return float(np.clip(np.sum(np.sqrt(p * q)), 0, 1))


def kl_sym_sim(p, q, epsilon=1e-8):
    p = np.array(p, dtype=float) + epsilon
    q = np.array(q, dtype=float) + epsilon
    p /= p.sum(); q /= q.sum()
    kl = 0.5 * (np.sum(p * np.log(p / q)) + np.sum(q * np.log(q / p)))
    return float(1.0 / (1.0 + kl))


def cosine_sim(a, b):
    a = np.array(a, dtype=float); b = np.array(b, dtype=float)
    if np.linalg.norm(a) < 1e-10 or np.linalg.norm(b) < 1e-10:
        return 0.0
    return float(1.0 - cosine(a, b))


def jaccard_sim(set_a, set_b):
    if len(set_a) == 0 and len(set_b) == 0:
        return 1.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / (union + 1e-10)


def emd_sim(p, q):
    p = np.array(p, dtype=float) + 1e-10
    q = np.array(q, dtype=float) + 1e-10
    p /= p.sum(); q /= q.sum()
    emd = float(np.sum(np.abs(np.cumsum(p) - np.cumsum(q))))
    return float(1.0 / (1.0 + emd))


def transition_sim(t1, t2):
    sims = []
    for i in range(C.N_SWARAS):
        r1, r2 = t1[i], t2[i]
        if r1.sum() < 1e-8 and r2.sum() < 1e-8:
            sims.append(1.0)
        elif r1.sum() < 1e-8 or r2.sum() < 1e-8:
            sims.append(0.0)
        else:
            sims.append(kl_sym_sim(r1, r2))
    return float(np.mean(sims))


def ngram_sim(counts_a, counts_b):
    scores = []
    for n in C.NGRAM_SIZES:
        sa = set(counts_a[n].keys())
        sb = set(counts_b[n].keys())
        scores.append(jaccard_sim(sa, sb))
    return float(np.mean(scores))


# ── Layered fingerprint similarity ───────────────────────────────
def pann_similarity(fp_a, fp_b):
    """Returns {'final', 'scale': {...}, 'grammar': {...}, 'ornament': {...}}."""
    scores = {}

    # SCALE
    s_pitch    = bhattacharyya_sim(fp_a["pitch_hist"], fp_b["pitch_hist"])
    s_swara    = bhattacharyya_sim(fp_a["swara_profile"], fp_b["swara_profile"])
    s_aro      = cosine_sim(fp_a["arohana"], fp_b["arohana"])
    s_ava      = cosine_sim(fp_a["avarohana"], fp_b["avarohana"])
    s_interval = emd_sim(fp_a["interval_hist"], fp_b["interval_hist"])
    s_active   = jaccard_sim(fp_a["active_swaras"], fp_b["active_swaras"])
    vadi_dist    = abs(fp_a["vadi_cents"] - fp_b["vadi_cents"])
    samvadi_dist = abs(fp_a["samvadi_cents"] - fp_b["samvadi_cents"])
    s_vadi    = float(1.0 / (1.0 + vadi_dist / 100.0))
    s_samvadi = float(1.0 / (1.0 + samvadi_dist / 100.0))
    scale_score = float(np.mean([s_pitch, s_swara, s_aro, s_ava,
                                 s_interval, s_active, s_vadi, s_samvadi]))
    scores["scale"] = {
        "total": scale_score, "pitch": s_pitch, "swara": s_swara,
        "arohana": s_aro, "avarohana": s_ava, "interval": s_interval,
        "active": s_active, "vadi": s_vadi, "samvadi": s_samvadi,
    }

    # GRAMMAR
    s_trans   = transition_sim(fp_a["trans_matrix"], fp_b["trans_matrix"])
    s_ngram   = ngram_sim(fp_a["ngram_counts"], fp_b["ngram_counts"])
    s_contour = 1.0 - abs(fp_a["asc_ratio"] - fp_b["asc_ratio"])
    grammar_score = float(np.mean([s_trans, s_ngram, s_contour]))
    scores["grammar"] = {
        "total": grammar_score, "transition": s_trans,
        "ngram": s_ngram, "contour": float(s_contour),
    }

    # ORNAMENT
    s_gamaka   = cosine_sim(fp_a["per_swara_gamaka"], fp_b["per_swara_gamaka"])
    s_glide    = float(1.0 / (1.0 + abs(fp_a["glide_rate"] - fp_b["glide_rate"])))
    s_glide_sz = float(1.0 / (1.0 + abs(fp_a["mean_glide_size"]
                                        - fp_b["mean_glide_size"]) / 100.0))
    s_glide_h  = bhattacharyya_sim(fp_a["glide_hist"], fp_b["glide_hist"])
    s_gactive  = jaccard_sim(fp_a["gamaka_active"], fp_b["gamaka_active"])
    ornament_score = float(np.mean([s_gamaka, s_glide, s_glide_sz,
                                    s_glide_h, s_gactive]))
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
