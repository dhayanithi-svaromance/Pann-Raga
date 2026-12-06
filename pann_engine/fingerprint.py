"""
Per-song and per-cluster fingerprints.

A *song fingerprint* is the flat union of one file's scale + grammar + ornament
features — the unit consumed by pann_similarity(). A *cluster fingerprint*
aggregates many song fingerprints (mean of vectors/scalars, union of sets,
merged n-gram counts) into a single descriptor for a Pann.
"""
import numpy as np
from collections import Counter

from . import config as C
from .scale import extract_scale_features, compute_active_swaras
from .grammar import extract_grammar_features
from .ornament import extract_ornament_features


# Keys grouped by how they aggregate across a cluster.
_VECTOR_KEYS = ["pitch_hist", "swara_profile", "arohana", "avarohana",
                "interval_hist", "trans_matrix", "per_swara_gamaka",
                "glide_hist"]
_SCALAR_KEYS = ["vadi_cents", "samvadi_cents", "asc_ratio", "desc_ratio",
                "glide_rate", "mean_glide_size"]
_SET_KEYS    = ["active_swaras", "gamaka_active"]


def build_song_fingerprint(pitch_dict):
    """Extract all three layers for one song -> one flat fingerprint dict.

    Returns None if the grammar layer can't be built (too few notes).
    """
    sf = extract_scale_features(pitch_dict)
    gf = extract_grammar_features(pitch_dict)
    of = extract_ornament_features(pitch_dict)
    if gf is None:
        return None

    return {
        # scale
        "pitch_hist":       sf["pitch_hist"],
        "swara_profile":    sf["swara_profile"],
        "arohana":          sf["arohana"],
        "avarohana":        sf["avarohana"],
        "interval_hist":    sf["interval_hist"],
        "active_swaras":    sf["active_swaras"],
        "vadi_cents":       sf["vadi_cents"],
        "samvadi_cents":    sf["samvadi_cents"],
        # grammar
        "trans_matrix":     gf["trans_matrix"],
        "ngram_counts":     gf["ngram_counts"],
        "asc_ratio":        gf["asc_ratio"],
        "desc_ratio":       gf["desc_ratio"],
        "n_notes":          gf["n_notes"],
        "top_bigrams":      gf["top_bigrams"],
        # ornament
        "per_swara_gamaka": of["per_swara_gamaka"],
        "glide_rate":       of["glide_rate"],
        "mean_glide_size":  of["mean_glide_size"],
        "glide_hist":       of["glide_hist"],
        "gamaka_active":    of["gamaka_active"],
        # meta
        "tonic_hz":         pitch_dict["tonic_hz"],
        "voiced_ratio":     pitch_dict["voiced_ratio"],
    }


def aggregate_fingerprints(song_fps):
    """Combine a list of song fingerprints into one cluster fingerprint."""
    song_fps = [f for f in song_fps if f is not None]
    if not song_fps:
        return None

    fp = {}
    for k in _VECTOR_KEYS:
        fp[k] = np.mean([f[k] for f in song_fps], axis=0)
    for k in _SCALAR_KEYS:
        fp[k] = float(np.mean([f[k] for f in song_fps]))

    # Majority / averaged-profile active sets instead of noisy set union
    fp["active_swaras"] = compute_active_swaras(fp["swara_profile"])
    gam_thr = (
        np.percentile(fp["per_swara_gamaka"][fp["per_swara_gamaka"] > 0], 60)
        if np.any(fp["per_swara_gamaka"] > 0)
        else 1.0
    )
    fp["gamaka_active"] = set(np.where(fp["per_swara_gamaka"] > gam_thr)[0].tolist())

    merged = {n: Counter() for n in C.NGRAM_SIZES}
    for f in song_fps:
        for n in C.NGRAM_SIZES:
            merged[n].update(f["ngram_counts"][n])
    fp["ngram_counts"] = merged
    fp["n_songs"] = len(song_fps)
    return fp
