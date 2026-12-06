"""
Pann Identifier — katcheri-stage bilingual (English / தமிழ்) dashboard.

Headline: pick or upload an audio clip → the stage "plays" (notes rise from the
instruments) while it analyzes → it reveals the closest ancient Tamil Pann and
its present-day Carnatic raga. Plus Compare, Discover, Dataset, Reference.

Run:  streamlit run app/streamlit_app.py
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (_ROOT, os.path.join(_ROOT, "app")):
    if p not in sys.path:
        sys.path.insert(0, p)

import pann_engine as pe                       # noqa: E402
from pann_engine import cluster as pe_cluster  # noqa: E402
from pann_engine import config as C            # noqa: E402
from pann_engine import raga_map as RM         # noqa: E402
import i18n                                     # noqa: E402
import theme                                    # noqa: E402

DEFAULT_DATASET = os.path.join(_ROOT, "Pann_Pilot_dataset")
GOLD_SCALE = [[0.0, "#211440"], [0.5, "#5a1226"], [1.0, "#e8b94a"]]
INK = "#f4eddf"

st.set_page_config(page_title="Pann Identifier", page_icon="🎼", layout="wide")
st.session_state.setdefault("dark", True)
st.markdown(f"<style>{theme.css('dark' if st.session_state['dark'] else 'light')}</style>",
            unsafe_allow_html=True)

EXTRA = {
    "advanced":   {"en": "Advanced", "ta": "மேம்பட்ட அமைப்புகள்"},
    "settings":   {"en": "Settings", "ta": "அமைப்புகள்"},
    "from_dataset": {"en": "Pick from dataset", "ta": "தரவுத்தொகுப்பிலிருந்து"},
    "upload":     {"en": "Upload a clip", "ta": "கோப்பைப் பதிவேற்று"},
    "pann":       {"en": "Pann", "ta": "பண்"},
    "raga":       {"en": "Raga", "ta": "ராகம்"},
    "melakarta":  {"en": "Melakarta / Janya", "ta": "மேளம் / ஜன்யம்"},
    "reference":  {"en": "Reference", "ta": "அட்டவணை"},
    "official_table": {"en": "Tamil Isai Sangam · Pann → Raga table",
                       "ta": "தமிழ் இசைச் சங்கம் · பண் → ராக அட்டவணை"},
    "no_match":   {"en": "Could not analyze that clip.", "ta": "கோப்பைப் பகுப்பாய்வு செய்ய முடியவில்லை."},
    "true_label": {"en": "Actual", "ta": "உண்மையான"},
    "listening":  {"en": "Listening to the raga…", "ta": "ராகத்தைக் கேட்கிறது…"},
    "dark_mode":  {"en": "Dark mode", "ta": "இருண்ட தோற்றம்"},
}


# ── state + helpers ──────────────────────────────────────────────
LANG = st.session_state.setdefault("lang", "en")


def T(key):
    if key in i18n.STRINGS:
        return i18n.t(key, LANG)
    e = EXTRA.get(key, {})
    return e.get(LANG) or e.get("en") or key


def leaf(label):
    return label.split("/")[-1]


def pann_names(label):
    info = RM.lookup_raga(label)
    en = leaf(label)
    return en, ((info or {}).get("ta") or i18n.PANN_TA.get(en) or en)


def discover_groups(root):
    g = {}
    if not os.path.isdir(root):
        return g
    for r, _, files in os.walk(root):
        audio = [os.path.join(r, f) for f in sorted(files)
                 if os.path.splitext(f)[1].lower() in C.SUPPORTED_EXT]
        if audio:
            g[os.path.relpath(r, root)] = {"path": r, "files": audio}
    return dict(sorted(g.items()))


def _store():
    return st.session_state.setdefault("fps", {})


def ensure_fps(filepaths, backend, label=""):
    store = _store()
    todo = [f for f in filepaths if (f, backend) not in store]
    if todo:
        bar = st.progress(0.0, text=f"{T('analyzing')} · {label}")
        bar_cb = lambda i, n, p, fp: bar.progress(i / n, text=f"{T('analyzing')} · {label} ({i}/{n})")
        for f, fp in pe.extract_files(todo, backend=backend, progress_cb=bar_cb).items():
            store[(f, backend)] = fp
        bar.empty()
    return {f: store[(f, backend)] for f in filepaths}


def ref_clusters(labels, backend, groups, exclude=None):
    out = {}
    for lbl in labels:
        files = [f for f in groups[lbl]["files"] if f != exclude]
        if files:
            cl = pe.build_cluster(list(ensure_fps(files, backend, leaf(lbl)).values()))
            if cl is not None:
                out[lbl] = cl
    return out


def style_fig(fig, h=420):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font_color=INK, font_family="Catamaran", height=h,
                      margin=dict(l=10, r=10, t=30, b=10))
    return fig


def result_card(label, score, lead_html=None):
    en, ta = pann_names(label)
    info = RM.lookup_raga(label) or {}
    raga, raga_ta = info.get("raga", "—"), info.get("ta_raga", "")
    lead = lead_html or (f"{T('present_day_raga')}: <b>{raga}</b> "
                         f"<span class='ta'>{raga_ta}</span> · "
                         f"{T('melakarta')}: {info.get('mela','—')}")
    st.markdown(f"""
    <div class="result">
      <div class="lbl">★ {T('best_match')}</div>
      <div class="name">{en}</div>
      <div class="name-ta ta">{ta}</div>
      <div class="raga">{lead}</div>
      <span class="score">{T('similarity')} {score:.3f}</span>
    </div>""", unsafe_allow_html=True)


# ── sidebar ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎼 " + T("app_title"))
    tcol1, tcol2 = st.columns([1, 1])
    with tcol1:
        LANG = st.radio(T("language"), ["en", "ta"], format_func=lambda x: i18n.LANGS[x],
                        horizontal=True, key="lang")
    with tcol2:
        st.toggle(("🌙 " if st.session_state["dark"] else "☀️ ") + T("dark_mode"),
                  key="dark")
    backend = st.radio(T("pitch_backend"), ["parselmouth", "crepe"],
                       captions=[f"{T('fast')} · ~0.3s", f"{T('accurate')} · GPU, slow"])
    with st.expander("⚙️ " + T("settings")):
        dataset_root = st.text_input(T("dataset_folder"), value=DEFAULT_DATASET)
        if st.button("🔄 " + T("rescan")):
            st.session_state.pop("groups", None)
        if st.button("🗑️ " + T("clear_cache")):
            pe.cache.clear(); st.session_state.pop("fps", None); st.toast(T("done"))

    if ("groups" not in st.session_state
            or st.session_state.get("_root") != dataset_root):
        st.session_state["groups"] = discover_groups(dataset_root)
        st.session_state["_root"] = dataset_root
    groups = st.session_state["groups"]
    c1, c2 = st.columns(2)
    c1.metric(T("pann_groups"), len(groups))
    c2.metric(T("total_songs"), sum(len(g["files"]) for g in groups.values()))

if not groups:
    st.error(f"No audio under `{dataset_root}`.")
    st.stop()
ALL = list(groups.keys())
FINAL10 = [g for g in ALL if g.startswith("FINAL_10/")] or ALL


# ── stage banner (placeholder so we can animate it during analysis) ──
stage_ph = st.empty()
stage_ph.markdown(theme.stage(subtitle=T("app_subtitle")), unsafe_allow_html=True)

tab_id, tab_cmp, tab_clu, tab_data, tab_ref = st.tabs([
    "🎯 " + T("nav_identify"), "⚖️ " + T("nav_classify"), "🔮 " + T("nav_cluster"),
    "📁 " + T("nav_dataset"), "📜 " + T("reference")])


# ── IDENTIFY ─────────────────────────────────────────────────────
with tab_id:
    src = st.radio("source", ["from_dataset", "upload"], format_func=T,
                   horizontal=True, label_visibility="collapsed")
    clip_path = clip_true = None
    if src == "upload":
        up = st.file_uploader(T("upload_clip"), type=["wav", "mp3", "flac", "ogg", "m4a"])
        if up:
            d = st.session_state.setdefault("_uptmp", tempfile.mkdtemp())
            clip_path = os.path.join(d, up.name)
            with open(clip_path, "wb") as fh:
                fh.write(up.getbuffer())
    else:
        opts = [(f"{lbl} · {os.path.basename(f)}", f, lbl)
                for lbl in ALL for f in groups[lbl]["files"]]
        pick = st.selectbox(T("from_dataset"), opts, format_func=lambda o: o[0])
        if pick:
            clip_path, clip_true = pick[1], pick[2]

    with st.expander(T("reference_panns")):
        refs = st.multiselect(T("reference_panns"), ALL, default=FINAL10,
                              label_visibility="collapsed")
    if clip_path:
        st.audio(clip_path)
    go_id = st.button("🎯 " + T("run_identify"), type="primary", disabled=not clip_path)

    if go_id and clip_path:
        import time
        stage_ph.markdown(theme.stage(subtitle=T("app_subtitle"), playing=True,
                                      caption=T("listening")), unsafe_allow_html=True)
        time.sleep(1.3)   # let the rising-notes animation be seen even when fast
        clip_fp = pe.extract_song(clip_path, backend=backend)
        rfps = ref_clusters(refs or FINAL10, backend, groups, exclude=clip_path)
        stage_ph.markdown(theme.stage(subtitle=T("app_subtitle")), unsafe_allow_html=True)

        if clip_fp is None or not rfps:
            st.error(T("no_match"))
        else:
            ranked = pe.rank_unknown(clip_fp, rfps)
            best, bscore = ranked[0]
            result_card(best, bscore["final"])
            if clip_true:
                ten, tta = pann_names(clip_true)
                st.caption(("✅ " if clip_true == best else "• ")
                           + f"{T('true_label')}: {ten} · {tta}")

            st.markdown("#### " + T("top_matches"))
            rows = [{T("rank"): i + 1, T("pann"): pann_names(l)[0], "தமிழ்": pann_names(l)[1],
                     T("raga"): (RM.lookup_raga(l) or {}).get("raga", "—"),
                     T("similarity"): s["final"]} for i, (l, s) in enumerate(ranked)]
            rdf = pd.DataFrame(rows)
            fig = px.bar(rdf.head(8), x=T("similarity"), y=T("pann"), orientation="h",
                         color=T("similarity"), color_continuous_scale=GOLD_SCALE,
                         hover_data=[T("raga")])
            fig.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(style_fig(fig), width="stretch")
            st.dataframe(rdf.style.format({T("similarity"): "{:.3f}"}),
                         width="stretch", hide_index=True)


# ── COMPARE ──────────────────────────────────────────────────────
with tab_cmp:
    c1, c2 = st.columns(2)
    refs2 = c1.multiselect(T("reference_panns"), ALL, default=FINAL10[:5], key="cmp_r")
    unk = c2.selectbox(T("unknown_pann"),
                       [g for g in ALL if g not in refs2] or ALL, key="cmp_u")
    if st.button("⚖️ " + T("run_ranking"), type="primary", key="cmp_b"):
        rfps = ref_clusters(refs2, backend, groups)
        ucl = pe.build_cluster(list(ensure_fps(groups[unk]["files"], backend, leaf(unk)).values()))
        if rfps and ucl is not None:
            ranked = pe.rank_unknown(ucl, rfps)
            uen, _ = pann_names(unk)
            result_card(ranked[0][0], ranked[0][1]["final"],
                        lead_html=f"<b>{uen}</b> {T('most_similar_to')} "
                                  f"<b>{pann_names(ranked[0][0])[0]}</b>")
            rows = [{T("rank"): i + 1, T("pann"): pann_names(l)[0],
                     T("raga"): (RM.lookup_raga(l) or {}).get("raga", "—"),
                     T("similarity"): s["final"]} for i, (l, s) in enumerate(ranked)]
            rdf = pd.DataFrame(rows)
            fig = px.bar(rdf, x=T("similarity"), y=T("pann"), orientation="h",
                         color=T("similarity"), color_continuous_scale=GOLD_SCALE)
            fig.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(style_fig(fig), width="stretch")


# ── DISCOVER ─────────────────────────────────────────────────────
with tab_clu:
    incl = st.multiselect(T("reference_panns"), ALL, default=FINAL10[:4], key="clu_i")
    cap = st.slider("Max / group", 2, 15, 8)
    if st.button("🔮 " + T("run_ranking"), type="primary", key="clu_b"):
        files, true = [], []
        for lbl in incl:
            for f in groups[lbl]["files"][:cap]:
                files.append(f); true.append(pann_names(lbl)[0])
        fm = ensure_fps(files, backend, "cluster")
        sfps, kt = [], []
        for f, tl in zip(files, true):
            if fm[f] is not None:
                sfps.append(fm[f]); kt.append(tl)
        if len(sfps) >= 2:
            out = pe_cluster.cluster_songs(sfps)
            from sklearn.metrics import adjusted_rand_score
            m1, m2, m3 = st.columns(3)
            m1.metric(T("clusters"), out["k"])
            m2.metric(T("silhouette"), f"{out['silhouette']:.3f}")
            m3.metric(T("agreement"), f"{adjusted_rand_score(kt, out['labels']):.3f}")
            order = np.argsort(out["labels"])
            sim = out["sim_matrix"][np.ix_(order, order)]
            labs = [kt[i][:12] for i in order]
            hfig = go.Figure(go.Heatmap(z=sim, x=labs, y=labs, colorscale=GOLD_SCALE,
                                        zmin=float(sim.min()), zmax=1.0))
            st.plotly_chart(style_fig(hfig, 560), width="stretch")


# ── DATASET ──────────────────────────────────────────────────────
with tab_data:
    rows = [{T("pann"): pann_names(l)[0], "தமிழ்": pann_names(l)[1],
             T("raga"): (RM.lookup_raga(l) or {}).get("raga", "—"),
             "Songs": len(g["files"]),
             T("done"): sum(1 for f in g["files"] if pe.cache.is_cached(f, backend))}
            for l, g in groups.items()]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    pick = st.multiselect(T("extract_features"), ALL, default=FINAL10)
    if st.button("⚙️ " + T("extract_features"), type="primary"):
        files = [f for l in pick for f in groups[l]["files"]]
        res = ensure_fps(files, backend, T("nav_dataset"))
        st.success(f"{T('done')} — {sum(1 for v in res.values() if v is not None)}/{len(files)}")


# ── REFERENCE (official table) ───────────────────────────────────
with tab_ref:
    st.markdown("#### " + T("official_table"))
    st.caption("tamilisaisangam.in/en/tamil-pann-research.php")
    ot = pd.DataFrame(RM.OFFICIAL_TABLE).rename(columns={"pann": T("pann"), "raga": T("raga")})
    st.dataframe(ot, width="stretch", hide_index=True, height=460)
