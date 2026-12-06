"""
Pann similarity engine.

Refactored from F-Pann_Code.ipynb (v2.0) into a cached, importable package.
Pipeline: pitch -> {scale, grammar, ornament} features -> fingerprint ->
similarity / ranking / clustering.
"""
from . import config
from . import pipeline
from . import cluster
from .similarity import pann_similarity
from .fingerprint import build_song_fingerprint, aggregate_fingerprints
from .pipeline import (
    scan_audio_files, validate_audio, extract_song, extract_files,
    extract_folder, build_cluster, rank_unknown, intra_cohesion,
    inter_separation,
)

__all__ = [
    "config", "pipeline", "cluster", "pann_similarity",
    "build_song_fingerprint", "aggregate_fingerprints",
    "scan_audio_files", "validate_audio", "extract_song", "extract_files",
    "extract_folder", "build_cluster", "rank_unknown", "intra_cohesion",
    "inter_separation",
]
