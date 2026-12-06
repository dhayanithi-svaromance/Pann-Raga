# Pann Identifier 🎼

A bilingual (English / தமிழ்) web app + Python engine that matches a song to its
ancient Tamil **Pann** (the modal system that fathered the Carnatic raga) and its
**present-day Carnatic raga**. Refactored from `F-Pann_Code.ipynb` into a cached,
importable engine with a Streamlit dashboard styled as a katcheri stage.

## What it does — the 5 tabs

- **🎯 Identify** — pick or **upload** an audio clip → ranks it against the
  reference Panns → shows the closest Pann + its present-day raga + score.
- **⚖️ Compare** — rank one Pann (folder) against several reference Panns.
- **🔮 Discover Groups** — unsupervised clustering of songs + silhouette / label-
  agreement (ARI) scores.
- **📁 Dataset** — browse Panns and pre-extract/cache fingerprints.
- **📜 Reference** — the official Tamil Isai Sangam Pann → Raga table.

Plus: **English/தமிழ் toggle** and a **light/dark** theme switch.

The similarity model is **Pann-native**, in three weighted layers:

| Layer | Weight | Captures |
|---|---|---|
| Scale | 0.35 | pitch histogram, 12-swara profile, vadi/samvadi, arohana/avarohana, intervals |
| Grammar | 0.40 | note-transition matrix, melodic n-grams (2–5), contour |
| Ornament | 0.25 | gamaka oscillation, per-swara gamaka, glides (meend) |

Pipeline: **pitch** (tonic-relative cents) → **features** → **fingerprint** →
**similarity**. Each song's fingerprint is cached on disk, so the expensive
pitch step runs only once per song.

## Layout

```
pann_engine/          importable engine (refactored notebook)
  config.py           all tunable constants
  pitch.py            pitch, tonic, cents normalization
  _crepe_worker.py    isolated CREPE subprocess
  scale.py            scale-layer features
  grammar.py          grammar-layer features
  ornament.py         ornament-layer features
  fingerprint.py      song + cluster fingerprints
  similarity.py       metrics + 3-layer pann_similarity
  cluster.py          auto-clustering + silhouette
  cache.py            on-disk fingerprint cache
  pipeline.py         high-level API used by the app
  raga_map.py         Pann → present-day raga mapping (Tamil Isai Sangam)
app/
  streamlit_app.py    the web UI (5 tabs, bilingual, light/dark)
  i18n.py             English / Tamil strings
  theme.py            katcheri-stage CSS + SVG, light/dark palettes
.streamlit/config.toml
requirements.txt
F-Pann_Code.ipynb     the original Colab notebook (reference)
```

## Setup (for teammates)

```bash
# 1. (optional) a virtual env
python3 -m venv .venv && source .venv/bin/activate

# 2. install deps  (Python 3.10+)
pip install -r requirements.txt

# 3. run
streamlit run app/streamlit_app.py
```

Then open http://localhost:8501.

### The audio dataset is NOT in this code zip (it's ~1.1 GB)
- To use the built-in Panns, place the **`Pann_Pilot_dataset/`** folder at the
  project root (shared separately — Drive/USB). Structure:
  `Pann_Pilot_dataset/FINAL_10/<Pann>/*.wav` etc. Point the sidebar
  **Dataset folder** at it if it lives elsewhere.
- **No dataset?** You can still use **🎯 Identify → Upload a clip** with any
  WAV/MP3 to test the engine.
- First analysis of each song is cached under `.pann_cache/`, so later runs are
  instant.

## Pitch backends

- **`parselmouth`** (default) — fast (~0.3 s/song), light, no TensorFlow. Use this.
- **`crepe`** — more accurate but heavy (TensorFlow) and ~30–60 s/song because each
  file spawns an isolated subprocess that reloads TF + the model. Optional:
  `pip install crepe tensorflow`. Falls back to parselmouth automatically if absent.

## Status

- **Milestone 1 (done):** end-to-end working bilingual app on the original feature logic.
- **Milestone 2 (planned — accuracy):** robust tonic detection, just-intonation
  swara grid (vs the current 12-TET ±60¢), and fixing score compression so Panns
  separate better. (Right now cross-cluster similarity can exceed within-cluster
  cohesion, so the top match can be wrong on hard clips.)
