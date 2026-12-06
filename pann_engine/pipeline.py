"""
High-level orchestration — the only module the web app needs to import.

Wraps Block 2 (scan/validate) and Blocks 3-7 behind a few task-level calls:
extract a song to a fingerprint (cached), aggregate a cluster, rank an unknown
against known Panns, and measure intra/inter cluster cohesion.
"""
import os
import numpy as np

from . import config as C
from . import cache
from .pitch import process_file
from .fingerprint import build_song_fingerprint, aggregate_fingerprints
from .similarity import pann_similarity


# ── Discovery / validation (Block 2) ─────────────────────────────
def scan_audio_files(folder_path):
    found = []
    if not os.path.exists(folder_path):
        return found
    for root, _, files in os.walk(folder_path):
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() in C.SUPPORTED_EXT:
                found.append(os.path.join(root, f))
    return found


def validate_audio(filepath):
    import soundfile as sf
    import librosa
    info = {"duration_s": 0.0, "sample_rate": 0, "n_channels": 0,
            "rms_db": -999, "is_silent": True, "is_clipped": False,
            "loadable": False, "error": None}
    try:
        meta = sf.info(filepath)
        info["duration_s"] = round(meta.duration, 2)
        info["sample_rate"] = meta.samplerate
        info["n_channels"] = meta.channels
        y, _ = librosa.load(filepath, sr=C.TARGET_SR, mono=True)
        rms = np.sqrt(np.mean(y ** 2))
        info["rms_db"] = round(20 * np.log10(rms + 1e-10), 2)
        info["is_silent"] = bool(rms < 1e-4)
        info["is_clipped"] = bool(np.mean(np.abs(y) > 0.98) > 0.001)
        info["loadable"] = True
    except Exception as e:
        info["error"] = str(e)[:120]
    return info


# ── Feature extraction (Blocks 3-7), cached ──────────────────────
def extract_song(filepath, backend=None, use_cache=True):
    """Return a song fingerprint for one file, using the cache when possible.

    If the requested backend is 'crepe' and it fails (e.g. no usable TF/CUDA
    env), transparently falls back to parselmouth so a run never hard-fails.
    """
    backend = backend or C.PITCH_BACKEND
    if use_cache:
        cached = cache.load(filepath, backend)
        if cached is not None:
            return cached

    try:
        pitch = process_file(filepath, backend=backend)
    except Exception:
        if backend == "crepe":
            backend = "parselmouth"          # cache under the backend used
            pitch = process_file(filepath, backend=backend)
        else:
            raise

    fp = build_song_fingerprint(pitch)
    if fp is not None:
        fp["backend"] = backend
        if use_cache:
            cache.save(filepath, fp, backend)
    return fp


def extract_files(filepaths, backend=None, use_cache=True, progress_cb=None):
    """Extract many files. progress_cb(i, total, path, fp) is called per file.

    Returns {filepath: fingerprint_or_None}.
    """
    out = {}
    total = len(filepaths)
    for i, fp_path in enumerate(filepaths):
        try:
            fp = extract_song(fp_path, backend=backend, use_cache=use_cache)
        except Exception:
            fp = None
        out[fp_path] = fp
        if progress_cb is not None:
            progress_cb(i + 1, total, fp_path, fp)
    return out


def extract_folder(folder_path, **kwargs):
    return extract_files(scan_audio_files(folder_path), **kwargs)


# ── Cluster-level helpers ────────────────────────────────────────
def build_cluster(song_fps):
    """Aggregate a list of song fingerprints into one cluster fingerprint."""
    return aggregate_fingerprints(song_fps)


def rank_unknown(unknown_cluster_fp, known_cluster_fps):
    """Rank known clusters by similarity to the unknown cluster fingerprint.

    known_cluster_fps : {name: cluster_fingerprint}
    Returns list of (name, scores_dict) sorted by final score, descending.
    """
    results = {name: pann_similarity(unknown_cluster_fp, fp)
               for name, fp in known_cluster_fps.items()}
    return sorted(results.items(), key=lambda kv: kv[1]["final"], reverse=True)


def intra_cohesion(song_fps):
    """Mean pairwise similarity within a set of song fingerprints."""
    fps = [f for f in song_fps if f is not None]
    if len(fps) < 2:
        return 0.0, []
    pair_scores = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            pair_scores.append(pann_similarity(fps[i], fps[j])["final"])
    return float(np.mean(pair_scores)), pair_scores


def inter_separation(cluster_fps):
    """Full similarity matrix between cluster fingerprints.

    cluster_fps : {name: cluster_fingerprint}
    Returns (names, matrix) where matrix[i][j] is the final similarity.
    """
    names = list(cluster_fps.keys())
    n = len(names)
    matrix = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            s = pann_similarity(cluster_fps[names[i]], cluster_fps[names[j]])["final"]
            matrix[i][j] = matrix[j][i] = s
    return names, matrix
