"""
Block 5 — Grammar layer features.

Captures *how* a Pann moves between notes. The cents track is quantized to a
sustained-swara sequence (run-length encoded, short touches dropped), then
summarized as a note-transition matrix, melodic n-gram fingerprints (sizes
2-5), and an up/down/same contour.
"""
import numpy as np
from collections import Counter

from . import config as C

_SWARA_CVALS = np.array(C.SWARA_CVALS)


def cents_to_swara_sequence(cents_norm):
    """Returns (swara_seq, swara_events).

    swara_seq    : list of swara indices, consecutive duplicates removed.
    swara_events : list of (start_frame, end_frame, swara_idx) sustained notes.
    """
    n = len(cents_norm)
    raw_swaras = np.full(n, -1, dtype=int)

    for i in range(n):
        c = cents_norm[i]
        if c == 0:
            continue
        c_fold = c % 1200.0
        dists = np.abs(_SWARA_CVALS - c_fold)
        nearest = int(np.argmin(dists))
        if dists[nearest] <= C.SWARA_TOL:
            raw_swaras[i] = nearest

    swara_events = []
    i = 0
    while i < n:
        s = raw_swaras[i]
        j = i + 1
        while j < n and raw_swaras[j] == s:
            j += 1
        if s >= 0 and (j - i) >= C.MIN_STAY_FRAMES:
            swara_events.append((i, j, s))
        i = j

    swara_seq = []
    prev = -1
    for (_, _, s) in swara_events:
        if s != prev:
            swara_seq.append(s)
            prev = s
    return swara_seq, swara_events


def compute_transition_matrix(swara_seq):
    trans = np.zeros((C.N_SWARAS, C.N_SWARAS), dtype=float)
    for i in range(len(swara_seq) - 1):
        s1, s2 = swara_seq[i], swara_seq[i + 1]
        if 0 <= s1 < C.N_SWARAS and 0 <= s2 < C.N_SWARAS:
            trans[s1, s2] += 1.0
    for i in range(C.N_SWARAS):
        row_sum = trans[i].sum()
        if row_sum > 0:
            trans[i] /= row_sum
    return trans


def compute_ngram_fingerprint(swara_seq, sizes=C.NGRAM_SIZES):
    ngram_counts, ngram_vectors = {}, {}
    for n in sizes:
        grams = [tuple(swara_seq[i:i + n])
                 for i in range(len(swara_seq) - n + 1)]
        counts = Counter(grams)
        counts = Counter({k: v for k, v in counts.items()
                          if v >= C.MIN_NGRAM_COUNT})
        ngram_counts[n] = counts
        total = sum(counts.values()) + 1e-10
        vec = np.zeros(50)
        for rank, (_, cnt) in enumerate(counts.most_common(50)):
            vec[rank] = cnt / total
        ngram_vectors[n] = vec
    return ngram_counts, ngram_vectors


def compute_contour_sequence(swara_seq):
    if len(swara_seq) < 2:
        return np.array([])
    contour = []
    for i in range(1, len(swara_seq)):
        diff = swara_seq[i] - swara_seq[i - 1]
        contour.append(1 if diff > 0 else (-1 if diff < 0 else 0))
    return np.array(contour, dtype=float)


def extract_grammar_features(pitch_dict):
    cn = pitch_dict["cents_norm"]
    swara_seq, swara_events = cents_to_swara_sequence(cn)
    if len(swara_seq) < 4:
        return None

    trans = compute_transition_matrix(swara_seq)
    ngram_counts, ngram_vecs = compute_ngram_fingerprint(swara_seq)
    contour = compute_contour_sequence(swara_seq)

    asc = float(np.mean(contour == 1)) if len(contour) > 0 else 0.5
    desc = float(np.mean(contour == -1)) if len(contour) > 0 else 0.5

    top_bigrams = [
        (f"{C.SWARA_NAMES[g[0]]}→{C.SWARA_NAMES[g[1]]}", c)
        for g, c in ngram_counts[2].most_common(5) if len(g) == 2
    ]
    top_trigrams = [
        (f"{C.SWARA_NAMES[g[0]]}→{C.SWARA_NAMES[g[1]]}→{C.SWARA_NAMES[g[2]]}", c)
        for g, c in ngram_counts[3].most_common(5) if len(g) == 3
    ]

    return {
        "swara_seq":     swara_seq,
        "n_notes":       len(swara_seq),
        "trans_matrix":  trans,
        "ngram_counts":  ngram_counts,
        "ngram_vectors": ngram_vecs,
        "contour":       contour,
        "asc_ratio":     asc,
        "desc_ratio":    desc,
        "top_bigrams":   top_bigrams,
        "top_trigrams":  top_trigrams,
    }
