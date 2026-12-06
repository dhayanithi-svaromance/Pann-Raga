# Pann-Raga (Pann Identifier)

Computational analysis and similarity modeling for ancient Tamil **Pann** (the modal system documented in *Silappatikaram* and *Tevaram* hymns) and its correspondence to present-day **Carnatic ragas**, packaged as an importable Python engine (`pann_engine`), a reproducible evaluation benchmark (`eval_benchmark.py`), and a bilingual (English / தமிழ்) Streamlit explorer.

> **Research Status:** Active research prototype (v3.0). Evaluates interpretable, musicology-grounded features rather than claiming a solved production classifier.

---

## 1. Research Motivation & Background

Earlier baseline experiments in our co-authored work (*Computational Analysis and Classification of The Pann Isai System of Indian Art Music*, Balamurugan Varadarajan, Dhayanithi Arumugam, Meenakshi V — Centre for Computational Epigraphy and Music Technology; 735 Othuvar segments / 12.5 hours across 3 Panns) showed that standard MFCC + CNN/RNN/LSTM pipelines struggle on Pann Isai due to microtonal inflection, tonic transposition across singers, and phrase-level *prayoga* differences between structurally close Panns and ragas.

`Pann-Raga` moves away from black-box spectral classification toward an **explicit, interpretable three-layer representation** aligned with Indian music theory.

---

## 2. Problem Formulation & Mathematical Model

Given a monophonic/vocal audio excerpt $x(t)$, the pipeline extracts fundamental frequency $f_0(t)$ on a $10\text{ ms}$ frame grid (Praat/Parselmouth default; optional isolated CREPE backend), estimates tonic $f_{\text{Sa}}$, and normalizes voiced frames into tonic-relative cents:

$$c(t) = 1200 \log_2 \!\left(\frac{f_0(t)}{f_{\text{Sa}}}\right), \qquad \tilde{c}(t) = c(t) \bmod 1200$$

Unvoiced frames are masked as `NaN` (preventing collision with exact tonic $c = 0.0\text{ cents}$).

### Tonic Estimation (`pann_engine/pitch.py`)

Folded pitch $\tilde{c}(t) \in [0, 1200)$ is accumulated into a $1200$-bin histogram weighted by voicing confidence and local pitch steadiness $w(t) = \exp(-(\Delta c(t) / 25)^2)$, smoothed with a circular Gaussian kernel ($\sigma = 18\text{ cents}$). Candidate peaks $p$ are scored with consonant fifth (*Pa*, $+701.96\text{ cents}$) and fourth (*Ma1*, $+498.04\text{ cents}$) support:

$$S(p) = H(p) + 0.55 \max_{|\delta| \le 15} H(p + \delta_{Pa}) + 0.20 \max_{|\delta| \le 15} H(p + \delta_{Ma_1})$$

### Three-Layer Fingerprint (`pann_engine/`)

Each track is quantized against a **5-limit Just Intonation** 12-swara grid ($0, 111.73, 203.91, \dots, 1088.27\text{ cents}$) using circular distance $d_{\circ}(a, b) = \min(|a - b|, 1200 - |a - b|)$ within $\pm 45\text{ cents}$:

1. **Scale Layer ($w_s = 0.40$, `scale.py`)** — 120-bin octave-folded pitch histogram, 12-dim JI swara profile, active swara set, circular *vadi*/*samvadi* prominence peaks, 96-bin melodic interval histogram, and directional *arohana*/*avarohana* profiles ($\Delta c > +10$ vs. $\Delta c < -10\text{ cents}$).
2. **Grammar Layer ($w_g = 0.40$, `grammar.py`)** — Run-length encoded sustained swara sequence ($\ge 30\text{ ms}$), $12 \times 12$ row-normalized first-order transition matrix $T$, melodic $n$-grams ($n \in \{2,3,4,5\}$), and ascending/descending contour ratio.
3. **Ornament Layer ($w_o = 0.20$, `ornament.py`)** — 2–12 Hz Butterworth bandpass oscillation depth (evaluated strictly on finite voiced segments after interpolating gaps $\le 50\text{ ms}$), per-swara *gamaka* RMS energy, and *meend*/glide rate and magnitude distribution.

### Similarity (`pann_engine/similarity.py`)

Layer similarities combine cosine similarity, bounded Jensen–Shannon similarity $1 - \sqrt{\text{JSD}(p, q)}$, circular inverse-distance for *vadi*/*samvadi*, active-row transition comparison (ignoring mutually absent swaras to avoid empty-row inflation), and frequency-weighted $n$-gram cosine similarity:

$$\text{Sim}(A, B) = 0.40\, S_{\text{scale}}(A, B) + 0.40\, S_{\text{grammar}}(A, B) + 0.20\, S_{\text{ornament}}(A, B)$$

---

## 3. Experimental Benchmark (`eval_benchmark.py`)

Evaluated on `Pann_Pilot_dataset/FINAL_10` (**98 tracks across 10 Panns**: *Indalam, Kousigam, Nattapadai, Nattaragam, Panchamam, Puraneermai, Sevvali, Thakkaragam, Thakkesi, Viyalakurinji*; random 10-class baseline = 10.0%) using **Leave-One-Song-Out (LOSO)** nearest-prototype classification and agglomerative clustering (`parselmouth` backend):

| Engine Version | LOSO Top-1 Acc | LOSO Top-3 Acc | Macro-F1 | Same-Pann $\mu$ | Cross-Pann $\mu$ | Margin $\Delta$ | Cluster ARI | Silhouette |
|---|---|---|---|---|---|---|---|---|
| `v2.0` (12-TET, unweighted tonic, KL/Bhattacharyya) | 31.63% | 58.16% | 0.2766 | 0.6945 | 0.6798 | +0.0146 | 0.1554 | 0.0828 |
| **`v3.0` (JI grid, circular wrap, steadiness tonic, JSD/cosine)** | **45.92%** | **68.37%** | **0.4160** | **0.7110** | **0.6637** | **+0.0473** | **0.1800** | **0.1399** |

<details>
<summary>Diagnostic plots: v2.0 vs v3.0 confusion matrices & similarity separation</summary>

![v2.0 baseline benchmark](results/benchmark_v2_0.png)
![v3.0 updated benchmark](results/benchmark_v3_0.png)

</details>

### Error Analysis & Limitations

- **Modal overlap among related Janya ragas:** In `v3.0`, *Thakkesi* (*Kambhoji*, Janya of #28 Harikambhoji) and *Thakkaragam* (*Arabhi*) still confuse frequently with *Sevvali* (*Yadukula Kambhoji*, also a Janya of #28 Harikambhoji) because they share the majority of scale swaras and single-centroid prototypes average away fine phraseology.
- **Unsupervised tonic assumption:** Heuristic tonic estimation still shifts by a fourth/fifth on unaccompanied recordings lacking a strong *tanpura*/drone *Sa* peak.
- **Audio dataset distribution:** The 1.1 GB `Pann_Pilot_dataset/` audio corpus is not bundled in git due to size and third-party recording rights; `eval_benchmark.py` reproduces all metrics given the folder path.

---

## 4. Setup & Reproduction

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run the reproducible LOSO + clustering benchmark (requires dataset folder)
python eval_benchmark.py --dataset Pann_Pilot_dataset/FINAL_10

# Launch the interactive bilingual Streamlit explorer
streamlit run app/streamlit_app.py
```

## 5. Future Work

- Benchmark CREPE / RMVPE pitch extractors against Parselmouth with ground-truth tonic annotations.
- Replace centroid-averaging with $k$-NN / metric learning over *prayoga* sub-phrase embeddings.
- Expand 22-shruti microtonal deviation features per swara rather than fixed 12-slot centers.
