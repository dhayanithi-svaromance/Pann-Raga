"""
Theme: a katcheri (Carnatic concert) stage with gold line-art instruments,
flickering temple lamps, and musical notes that rise while analysis runs.

Light / dark switchable: the page chrome swaps palette via CSS variables, but
the stage banner and result card stay dark (a spotlit stage reads the same in
both modes). Injected as ONE <style> block via st.markdown(unsafe_allow_html);
fonts load with @import as the first line (no <link> tags — those break
Streamlit's HTML sanitizer), and the stage HTML is emitted on one line (blank
lines terminate an <svg> HTML block and dump the rest as text).
"""

_FONTS = ("@import url('https://fonts.googleapis.com/css2?"
          "family=Catamaran:wght@400;600;800;900&"
          "family=Noto+Sans+Tamil:wght@400;600;800&display=swap');")

_ACCENT = "--gold:#e8b94a;--gold-soft:#f6d785;--maroon:#5a1226;--indigo:#211440;"

DARK = (
    "--page:radial-gradient(1100px 520px at 50% -6%,rgba(232,185,74,.16),transparent 60%),"
    "linear-gradient(180deg,#120a1f 0%,#0b0713 55%,#07040d 100%);"
    "--ink:#f4eddf;--soft:#c7b9a8;--heading:#f6d785;"
    "--surface:rgba(20,13,36,.60);--surface-2:rgba(232,185,74,.10);"
    "--border:rgba(232,185,74,.22);"
    "--sidebar:linear-gradient(180deg,rgba(25,15,45,.96),rgba(15,9,28,.96));"
)
LIGHT = (
    "--page:radial-gradient(1100px 520px at 50% -6%,rgba(232,185,74,.22),transparent 60%),"
    "linear-gradient(180deg,#fdf6e9 0%,#f4e7cf 60%,#eaddbf 100%);"
    "--ink:#3a1020;--soft:#7a5230;--heading:#8a4a12;"
    "--surface:rgba(255,255,255,.72);--surface-2:rgba(90,18,38,.06);"
    "--border:rgba(138,74,18,.30);"
    "--sidebar:linear-gradient(180deg,#fbf2df,#f1e3c8);"
)

_BASE = """
.stApp{ background:var(--page); color:var(--ink); }
html,body,[class*="css"],.stApp,[data-testid="stAppViewContainer"]{
  font-family:'Catamaran','Noto Sans Tamil',sans-serif; color:var(--ink); }
.ta,[lang="ta"]{ font-family:'Noto Sans Tamil','Catamaran',sans-serif; }
h1,h2,h3,[data-testid="stHeading"]{ font-family:'Catamaran',sans-serif!important;
  color:var(--heading)!important; letter-spacing:.3px; }
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"]{ display:none!important; }
.block-container{ padding-top:1.4rem; max-width:1180px; }

/* ── katcheri stage banner (always dark) ── */
.stage-wrap{ position:relative; width:100%; margin:0 auto 1.2rem;
  border-radius:20px; overflow:hidden; border:1px solid rgba(232,185,74,.28);
  background:linear-gradient(180deg, rgba(33,20,64,.65), rgba(90,18,38,.45) 70%, rgba(11,7,19,.95));
  box-shadow:0 18px 50px rgba(0,0,0,.55), inset 0 1px 0 rgba(255,255,255,.04); }
.stage-wrap svg{ display:block; width:100%; height:auto; }
.stage-title{ position:absolute; top:16px; left:0; right:0; text-align:center; pointer-events:none; }
.stage-title .t-en{ font-family:'Catamaran'; font-weight:900; font-size:2.4rem; letter-spacing:1px;
  background:linear-gradient(92deg,#fff,#f6d785 55%,#e8b94a);
  -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent; }
.stage-title .t-ta{ font-family:'Noto Sans Tamil'; font-weight:800; font-size:1.4rem; color:#f6d785; margin-top:-2px; }
.stage-title .t-sub{ color:#cdbfb0; font-size:.98rem; margin-top:.3rem; }
.note{ position:absolute; bottom:32%; font-size:1.7rem; color:#f6d785;
  text-shadow:0 0 14px rgba(232,185,74,.9); opacity:0; pointer-events:none; animation:rise 2.8s ease-in infinite; }
@keyframes rise{ 0%{opacity:0;transform:translateY(10px) scale(.5) rotate(-8deg);}
  18%{opacity:1;} 100%{opacity:0;transform:translateY(-150px) scale(1.25) rotate(16deg);} }
.flame{ transform-origin:50% 100%; animation:flick 1.5s ease-in-out infinite alternate; }
@keyframes flick{ from{opacity:.7;transform:scaleY(.9);} to{opacity:1;transform:scaleY(1.12);} }
.proc-cap{ position:absolute; bottom:10px; left:0; right:0; text-align:center;
  color:#f6d785; font-weight:700; letter-spacing:.5px; animation:pulse 1.6s ease-in-out infinite; }
@keyframes pulse{ 0%,100%{opacity:.55;} 50%{opacity:1;} }

/* ── result card (always dark) ── */
.result{ position:relative; margin:.4rem 0 1rem; padding:1.6rem 1.8rem; border-radius:18px; overflow:hidden;
  background:linear-gradient(135deg, rgba(90,18,38,.85), rgba(33,20,64,.82));
  border:1px solid rgba(232,185,74,.4); box-shadow:0 14px 40px rgba(0,0,0,.5); animation:fade .6s ease both; }
@keyframes fade{ from{opacity:0;transform:translateY(12px);} to{opacity:1;transform:none;} }
.result .lbl{ text-transform:uppercase; letter-spacing:3px; font-size:.72rem; color:#e8b94a; font-weight:700; }
.result .name{ font-family:'Catamaran'; font-weight:900; font-size:2.3rem; color:#fff; line-height:1.1; }
.result .name-ta{ font-family:'Noto Sans Tamil'; font-weight:700; font-size:1.5rem; color:#f6d785; }
.result .raga{ margin-top:.5rem; color:#e8dcc8; font-size:1.05rem; }
.result .raga b{ color:#f6d785; }
.result .score{ display:inline-block; margin-top:.9rem; padding:.4rem 1.05rem; border-radius:999px;
  font-weight:800; color:#2a0f16; background:linear-gradient(135deg,#f6d785,#e8b94a); }

/* ── chrome (palette via vars) ── */
[data-testid="stSidebar"]{ background:var(--sidebar); border-right:1px solid var(--border); }
[data-testid="stWidgetLabel"] *,.stMultiSelect label,.stSelectbox label,
[data-testid="stMetricLabel"] *{ color:var(--soft)!important; }
/* widget option text must follow the palette (config.toml forces ivory otherwise) */
[data-testid="stRadio"] label,[data-testid="stRadio"] label *,
[data-baseweb="radio"] *,[data-baseweb="checkbox"] *,
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary *{
  color:var(--ink)!important; }
[data-testid="stCaptionContainer"] *{ color:var(--soft)!important; }
.stButton>button,[data-testid="stBaseButton-secondary"]{
  border-radius:999px!important; font-weight:800!important; letter-spacing:.4px;
  border:1px solid var(--border)!important; color:var(--ink)!important; background:var(--surface)!important; }
.stButton>button[kind="primary"],[data-testid="stBaseButton-primary"]{
  background:linear-gradient(135deg,var(--gold-soft),var(--gold))!important; color:#2a0f16!important; border:none!important; }
[data-baseweb="tab"]{ font-weight:700!important; color:var(--soft)!important; }
[data-baseweb="tab"][aria-selected="true"]{ color:var(--heading)!important; }
[data-testid="stMetricValue"]{ color:var(--heading)!important; font-family:'Catamaran'!important; }
[data-baseweb="tag"]{ background:linear-gradient(135deg,var(--maroon),var(--indigo))!important;
  color:#fff!important; border-radius:999px!important; }
input,textarea,[data-baseweb="select"]>div,[data-baseweb="input"]>div{
  background:var(--surface)!important; color:var(--ink)!important; border:1px solid var(--border)!important; }
[data-testid="stProgress"]>div>div>div>div{ background:linear-gradient(90deg,var(--maroon),var(--gold))!important; }
[data-testid="stDataFrame"] [role="columnheader"]{
  background:linear-gradient(135deg,var(--maroon),var(--indigo))!important; color:#f6d785!important; }
[data-testid="stExpander"]{ border:1px solid var(--border)!important; border-radius:14px!important; background:var(--surface); }
::-webkit-scrollbar{ width:10px; height:10px; }
::-webkit-scrollbar-thumb{ background:linear-gradient(var(--maroon),var(--indigo)); border-radius:999px; }
"""


def css(mode="dark"):
    """Full <style> body for the given mode ('dark' | 'light')."""
    return _FONTS + ":root{" + _ACCENT + (LIGHT if mode == "light" else DARK) + "}" + _BASE


def _instruments():
    """Gold line-art Carnatic instruments on the stage floor (SVG fragment).

    NOTE: no HTML comments here — `<!-- -->` breaks Streamlit's markdown HTML
    parser and dumps the rest of the SVG as raw text.
    """
    return """
    <g stroke="#e8b94a" stroke-width="2" fill="none">
      <line x1="90" y1="150" x2="90" y2="250"/>
      <ellipse cx="90" cy="252" rx="26" ry="7" fill="rgba(232,185,74,.12)"/>
      <path d="M74 150 q16 -10 32 0 q-4 8 -16 8 q-12 0 -16 -8z" fill="rgba(232,185,74,.18)"/>
    </g>
    <path class="flame" d="M90 118 q9 14 0 30 q-9 -16 0 -30z" fill="#f6d785" stroke="none"/>

    <g transform="translate(225,0)" stroke="#e8b94a" stroke-width="2.4" fill="none">
      <circle cx="0" cy="232" r="34" fill="rgba(90,18,38,.5)"/>
      <line x1="0" y1="200" x2="0" y2="92"/>
      <rect x="-9" y="76" width="18" height="20" rx="4" fill="rgba(232,185,74,.15)"/>
      <line x1="-9" y1="120" x2="9" y2="120"/><line x1="-9" y1="150" x2="9" y2="150"/>
    </g>

    <g transform="translate(430,0)" stroke="#e8b94a" stroke-width="2.6" fill="none">
      <circle cx="0" cy="236" r="46" fill="rgba(33,20,64,.55)"/>
      <circle cx="0" cy="236" r="24" fill="rgba(232,185,74,.10)"/>
      <line x1="30" y1="214" x2="210" y2="120"/>
      <line x1="36" y1="226" x2="216" y2="132"/>
      <circle cx="222" cy="120" r="16" fill="rgba(90,18,38,.5)"/>
      <path d="M232 112 q18 -6 14 -22 q-2 14 -14 12z"/>
      <line x1="70" y1="206" x2="78" y2="218"/><line x1="110" y1="186" x2="118" y2="198"/>
      <line x1="150" y1="166" x2="158" y2="178"/>
    </g>

    <g transform="translate(630,0)" stroke="#e8b94a" stroke-width="2.4" fill="none">
      <path d="M-78 250 q-14 -34 0 -64 q40 -14 156 0 q14 30 0 64 q-78 18 -156 0z"
            fill="rgba(90,18,38,.5)"/>
      <ellipse cx="78" cy="218" rx="14" ry="32" fill="rgba(33,20,64,.6)"/>
      <ellipse cx="78" cy="218" rx="7" ry="18" fill="#1a0d12"/>
      <ellipse cx="-78" cy="218" rx="11" ry="28" fill="rgba(33,20,64,.6)"/>
    </g>

    <g transform="translate(870,0)" stroke="#e8b94a" stroke-width="2.4" fill="none">
      <path d="M0 256 q-26 -2 -26 -30 q0 -22 18 -26 q-16 -10 0 -30 q14 -16 16 0
               q2 14 -8 18 q22 6 22 30 q0 26 -22 30 q-2 8 0 8z"
            fill="rgba(90,18,38,.5)"/>
      <line x1="6" y1="170" x2="14" y2="120"/>
      <rect x="9" y="110" width="12" height="14" rx="3" fill="rgba(232,185,74,.15)"/>
    </g>

    <g transform="translate(980,0)" stroke="#e8b94a" stroke-width="2.4" fill="none">
      <path d="M-10 244 h150 a8 8 0 0 1 0 16 h-150 a8 8 0 0 1 0 -16z"
            fill="rgba(33,20,64,.55)"/>
      <circle cx="30" cy="252" r="3"/><circle cx="55" cy="252" r="3"/>
      <circle cx="80" cy="252" r="3"/><circle cx="105" cy="252" r="3"/>
    </g>

    <g transform="translate(1110,0)" stroke="#e8b94a" stroke-width="2" fill="none">
      <line x1="0" y1="150" x2="0" y2="250"/>
      <ellipse cx="0" cy="252" rx="26" ry="7" fill="rgba(232,185,74,.12)"/>
      <path d="M-16 150 q16 -10 32 0 q-4 8 -16 8 q-12 0 -16 -8z" fill="rgba(232,185,74,.18)"/>
    </g>
    <path class="flame" d="M1110 118 q9 14 0 30 q-9 -16 0 -30z" fill="#f6d785" stroke="none"/>
    """


def _stage_svg():
    return f"""
    <svg viewBox="0 0 1200 300" preserveAspectRatio="xMidYMid meet" role="img" aria-label="Katcheri stage">
      <defs>
        <radialGradient id="spot" cx="50%" cy="8%" r="62%">
          <stop offset="0%" stop-color="rgba(246,215,133,.30)"/>
          <stop offset="55%" stop-color="rgba(232,185,74,.06)"/>
          <stop offset="100%" stop-color="transparent"/>
        </radialGradient>
        <linearGradient id="floor" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="rgba(232,185,74,.10)"/>
          <stop offset="100%" stop-color="transparent"/>
        </linearGradient>
      </defs>
      <rect x="0" y="0" width="1200" height="300" fill="url(#spot)"/>
      <path d="M40 70 Q600 -28 1160 70" fill="none" stroke="rgba(232,185,74,.5)" stroke-width="2.5"/>
      <path d="M40 70 Q600 -10 1160 70" fill="none" stroke="rgba(232,185,74,.18)" stroke-width="7"/>
      <g fill="#e8b94a">
        <circle cx="120" cy="58" r="3"/><circle cx="320" cy="36" r="3"/>
        <circle cx="600" cy="26" r="3.5"/><circle cx="880" cy="36" r="3"/><circle cx="1080" cy="58" r="3"/>
      </g>
      <ellipse cx="600" cy="276" rx="560" ry="30" fill="url(#floor)"/>
      <line x1="60" y1="270" x2="1140" y2="270" stroke="rgba(232,185,74,.22)" stroke-width="1.5"/>
      {_instruments()}
    </svg>
    """


_NOTE_GLYPHS = ["♪", "♫", "♬", "♩", "♫"]
_ANCHORS = [19, 36, 52, 72, 82]   # instrument x-anchors (% of stage width)


def stage(title_en="Pann Identifier", title_ta="பண் கண்டறிவி",
          subtitle="", playing=False, caption=""):
    """Stage banner HTML. playing=True makes notes rise and shows a caption."""
    notes = ""
    if playing:
        for i, x in enumerate(_ANCHORS * 3):
            g = _NOTE_GLYPHS[i % len(_NOTE_GLYPHS)]
            delay = (i * 0.28) % 2.8
            left = x + (i % 3 - 1) * 2
            notes += (f'<span class="note" style="left:{left}%;'
                      f'animation-delay:{delay:.2f}s;">{g}</span>')
    cap = f'<div class="proc-cap ta">{caption}</div>' if (playing and caption) else ""
    titles = (f'<div class="t-en">{title_en}</div>'
              f'<div class="t-ta ta">{title_ta}</div>'
              + (f'<div class="t-sub">{subtitle}</div>' if subtitle else ""))
    html = (f'<div class="stage-wrap">{_stage_svg()}'
            f'<div class="stage-title">{titles}</div>{notes}{cap}</div>')
    # Collapse to one line: blank lines terminate an <svg> HTML block in
    # Streamlit's markdown parser and dump the rest as text.
    return " ".join(ln.strip() for ln in html.splitlines() if ln.strip())
