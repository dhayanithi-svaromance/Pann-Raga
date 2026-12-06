# Pann Identifier — How to Run

A bilingual (English / தமிழ்) app that matches a song to its ancient Tamil
**Pann** and its present-day **Carnatic raga**.

## Requirements
- **Python 3.10+**
- ~1 GB disk for dependencies. No GPU needed (uses the fast `parselmouth` engine).

## Quick start (3 steps)
```bash
# 1. unzip, then go into the folder
cd Pann-Raga

# 2. install dependencies
pip install -r requirements.txt
#    (optional: use a clean env first)
#    python3 -m venv .venv && source .venv/bin/activate

# 3. launch
streamlit run app/streamlit_app.py
```
A browser opens at **http://localhost:8501** (if not, open it manually).

## The audio dataset (optional)
The 1.1 GB song dataset is **not** in the code zip.
- **Have it?** Put the `Pann_Pilot_dataset/` folder in the project root
  (or point the sidebar **Dataset folder** at its location).
- **Don't have it?** You can still use **🎯 Identify → Upload a clip** with any
  WAV/MP3 file.

## Using it (5 tabs)
- **🎯 Identify** — pick/upload a clip → get the closest Pann + present-day raga.
- **⚖️ Compare** — rank one Pann against several reference Panns.
- **🔮 Discover Groups** — auto-cluster songs and score the grouping.
- **📁 Dataset** — browse Panns; "Extract features" caches them (do this once).
- **📜 Reference** — official Tamil Isai Sangam Pann → Raga table.

Sidebar: switch **English / தமிழ்** and **light / dark**. Keep **Pitch engine =
parselmouth** (fast). `crepe` is optional, far slower, and needs TensorFlow.

## Common issues
| Problem | Fix |
|---|---|
| `streamlit: command not found` | `python3 -m streamlit run app/streamlit_app.py` |
| Port 8501 busy | `streamlit run app/streamlit_app.py --server.port 8502` |
| "No audio found" | Add the `Pann_Pilot_dataset/` folder, or use **Upload a clip**. |
| First analysis feels slow | Only the first time per song; results are cached after. |

*Note: ranking is functional but accuracy is still being tuned — the top match
can occasionally be wrong on difficult clips.*
