"""
Central configuration for the Pann similarity engine (v3.0).

All tunable constants live here so feature modules stay pure and experiments
are reproducible. v3.0 replaces 12-TET bins with 5-limit just-intonation
Carnatic intervals, circular wrap-around distance, NaN unvoiced masking,
steadiness-weighted Pa/Ma tonic estimation, and de-compressed similarity.
"""

# ── Audio / pitch ────────────────────────────────────────────────
TARGET_SR         = 22050
CREPE_SR          = 16000
PITCH_CONF_THR    = 0.60
VOICED_THR_HZ     = (80, 800)
CREPE_STEP_MS     = 10
CREPE_TIMEOUT_S   = 600
FRAME_MS          = 10
CENTS_PER_OCTAVE  = 1200.0
TONIC_FALLBACK_HZ = 220.0

SUPPORTED_EXT = {".wav", ".mp3", ".flac", ".ogg", ".aac", ".m4a"}
PITCH_BACKEND = "parselmouth"

# ── Swara grid (5-limit Just Intonation Carnatic swarasthanams) ───
SWARA_NAMES = [
    "Sa", "Ri1", "Ri2", "Ga1", "Ga2", "Ma1", "Ma2", "Pa",
    "Da1", "Da2", "Ni1", "Ni2",
]
# Exact 5-limit ratios in cents: 1, 16/15, 9/8, 6/5, 5/4, 4/3, 45/32, 3/2, 8/5, 5/3, 16/9, 15/8
SWARA_CVALS = [
    0.0, 111.73, 203.91, 315.64, 386.31, 498.04,
    590.22, 701.96, 813.69, 884.36, 996.09, 1088.27,
]
SWARA_TOL   = 45.0            # +/- cents max tolerance for nearest-swara assignment
N_SWARAS    = 12

# ── Scale layer ──────────────────────────────────────────────────
CENTS_BINS       = 120        # 10 cents per bin over one octave
CENTS_RANGE      = (0, 1200)
INTERVAL_BINS    = 96
INTERVAL_RANGE   = (-960, 960)
ACTIVE_SWARA_THR = 0.02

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
    "scale":    0.40,
    "grammar":  0.40,
    "ornament": 0.20,
}

# ── Cache ────────────────────────────────────────────────────────
FEATURE_VERSION = "v3.0"
CACHE_DIRNAME   = ".pann_cache"
