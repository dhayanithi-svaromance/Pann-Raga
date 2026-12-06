"""
Central configuration for the Pann similarity engine.

All tunable constants live here so the rest of the package stays pure and the
accuracy-improvement work (milestone 2) only has to touch this file plus the
specific feature module. Logic is faithful to F-Pann_Code.ipynb (v2.0).
"""

# ── Audio / pitch ────────────────────────────────────────────────
TARGET_SR        = 22050      # general resample target (validation)
CREPE_SR         = 16000      # CREPE expects 16 kHz
PITCH_CONF_THR   = 0.60       # min CREPE confidence to keep a frame
VOICED_THR_HZ    = (80, 800)  # valid vocal pitch range (Hz)
CREPE_STEP_MS    = 10         # CREPE hop size (ms) -> frame = 10 ms
CREPE_TIMEOUT_S  = 600        # per-file subprocess timeout for the CREPE worker
FRAME_MS         = 10
CENTS_PER_OCTAVE = 1200.0
TONIC_FALLBACK_HZ = 220.0     # A3, used when tonic detection fails

SUPPORTED_EXT = {".wav", ".mp3", ".flac", ".ogg", ".aac", ".m4a"}

# Pitch backend:
#   "parselmouth" — fast (~0.3 s/file), light, no TensorFlow, cloud-friendly.
#   "crepe"       — higher accuracy, ~35 s/file on CPU, needs a clean TF/CUDA
#                   env; run isolated in a subprocess and falls back to
#                   parselmouth on failure (see pitch.py / _crepe_worker.py).
# Default to parselmouth: the GPU isn't usable here and CREPE+TF is too heavy
# for the planned cloud deploy. CREPE stays opt-in for accuracy runs.
PITCH_BACKEND = "parselmouth"

# ── Swara grid (12-TET approximation) ────────────────────────────
SWARA_NAMES = ["Sa", "Ri1", "Ri2", "Ga1", "Ga2", "Ma1", "Ma2", "Pa",
               "Da1", "Da2", "Ni1", "Ni2"]
SWARA_CVALS = [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100]
SWARA_TOL   = 60              # +/- cents tolerance for swara assignment
N_SWARAS    = 12

# ── Scale layer ──────────────────────────────────────────────────
CENTS_BINS     = 120          # 10 cents per bin over one octave
CENTS_RANGE    = (0, 1200)
INTERVAL_BINS  = 96
INTERVAL_RANGE = (-960, 960)
ACTIVE_SWARA_THR = 0.02       # swara usage above this = "active"

# ── Grammar layer ────────────────────────────────────────────────
MIN_STAY_MS     = 30
MIN_STAY_FRAMES = max(1, MIN_STAY_MS // FRAME_MS)
NGRAM_SIZES     = [2, 3, 4, 5]
MIN_NGRAM_COUNT = 2

# ── Ornament layer ───────────────────────────────────────────────
GAMAKA_MIN_HZ   = 2.0
GAMAKA_MAX_HZ   = 12.0
GAMAKA_WIN_MS   = 200
GAMAKA_WIN_FR   = GAMAKA_WIN_MS // FRAME_MS    # 20 frames
GLIDE_MIN_CENTS = 50
GLIDE_MIN_MS    = 30
GLIDE_MIN_FR    = GLIDE_MIN_MS // FRAME_MS

# ── Similarity ───────────────────────────────────────────────────
LAYER_WEIGHTS = {
    "scale":    0.35,
    "grammar":  0.40,
    "ornament": 0.25,
}

# ── Cache ────────────────────────────────────────────────────────
# Bump this whenever feature logic changes so stale caches are ignored.
FEATURE_VERSION = "v2.0"
CACHE_DIRNAME   = ".pann_cache"
