"""Quran Reciter AI - bilingual Streamlit app."""
import base64
import html
import logging

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

from reciter import audio, config as C
from reciter.i18n import tr
from reciter.model import CheckpointError, find_checkpoints, load_checkpoint
from reciter.names import arabic, english
from reciter.predict import predict, thresholds

log = logging.getLogger("tilawah")
ss = st.session_state
ss.setdefault("lang", "ar")
ss.setdefault("page", "home")
ss.setdefault("theme", "dark")
ss.setdefault("upload", None)      # (name, bytes, samples)
ss.setdefault("upload_error", None)
ss.setdefault("result", None)
ss.setdefault("uploader_key", 0)
LANG = ss.lang
AR = LANG == "ar"

st.set_page_config(page_title=tr("page_title", LANG), page_icon="۞",
                   layout="wide", initial_sidebar_state="collapsed")

THEMES = {
    "dark": dict(bg="#0f1614", surface="#16221e", raised="#1d2d27", text="#f2eee3", muted="#a9b4ac",
                 accent="#c9a961", primary="#1f6f55", on_primary="#f7f3e8", line="#2c4138",
                 spec=["#0f1614", "#123c30", "#1f6f55", "#c9a961", "#f6ecd0"]),
    "light": dict(bg="#f8f4ea", surface="#fffdf7", raised="#e8ede2", text="#1e2d25", muted="#586a5e",
                  accent="#8c6d22", primary="#2e5e45", on_primary="#fffdf7", line="#d9d8c6",
                  spec=["#fffdf7", "#dbe4d3", "#8aa88f", "#2e5e45", "#14281e"]),
}
PAGES = ["home", "results", "about"]


def t(key, **kw):
    return tr(key, LANG, **kw)


def name_of(label):
    return arabic(label) if AR else english(label)


def num(s):
    """Keep numbers, percentages and file names left-to-right inside Arabic text."""
    return f'<bdi dir="ltr">{html.escape(str(s))}</bdi>'


def go(page):
    ss.page = page


def set_lang(lang):
    ss.lang = lang


def toggle_theme():
    ss.theme = "light" if ss.theme == "dark" else "dark"


T = THEMES[ss.theme]


@st.cache_data(show_spinner=False)
def font_faces(lang):
    """Bundled fonts as data URIs, so the interface also renders offline."""
    faces = [("UI", "ibm-plex-sans-arabic-arabic-{w}" if lang == "ar" else "inter-latin-{w}", (400, 600)),
             ("Head", "amiri-arabic-{w}" if lang == "ar" else "cormorant-garamond-latin-{w}",
              (400, 700) if lang == "ar" else (700,))]
    if lang == "ar":   # Latin characters (file names, WAV, MP3) inside Arabic text
        faces += [("UI", "ibm-plex-sans-arabic-latin-{w}", (400, 600)), ("Head", "amiri-latin-{w}", (700,))]
    css = ""
    for family, pattern, weights in faces:
        for w in weights:
            data = base64.b64encode((C.ROOT / "reciter" / "fonts" / f"{pattern.format(w=w)}-normal.woff2").read_bytes()).decode()
            rng = "U+0000-024F,U+2000-206F" if "latin" in pattern else "U+0600-06FF,U+0750-077F,U+08A0-08FF,U+FB50-FDFF,U+FE70-FEFF"
            css += (f"@font-face{{font-family:'{family}-{lang}';font-weight:{w};font-display:swap;"
                    f"src:url(data:font/woff2;base64,{data}) format('woff2');unicode-range:{rng};}}")
    return css


def pattern_uri():
    """Eight-pointed star tile (two overlaid squares)."""
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' width='72' height='72' fill='none' "
           f"stroke='{T['accent']}' stroke-width='0.8'><rect x='20' y='20' width='32' height='32'/>"
           f"<rect x='20' y='20' width='32' height='32' transform='rotate(45 36 36)'/>"
           f"<path d='M0 36h13M59 36h13M36 0v13M36 59v13'/></svg>")
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


st.markdown(f"""<style>
{font_faces(LANG)}
.stApp {{ background:{T['bg']}; color:{T['text']}; font-family:'UI-{LANG}',sans-serif; direction:{'rtl' if AR else 'ltr'}; }}
header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"] {{ display:none; }}
.block-container {{ max-width:1040px; padding:1.6rem 1.2rem 3rem; }}
h1,h2,h3 {{ font-family:'Head-{LANG}',serif !important; color:{T['text']} !important; text-align:start; }}
p, li, label, .stMarkdown, [data-testid="stWidgetLabel"] p {{ color:{T['text']}; }}
.muted {{ color:{T['muted']} !important; font-size:.92rem; }}
.brand {{ font-family:'Head-{LANG}',serif; font-size:1.55rem; font-weight:700; }}
.hero {{ position:relative; overflow:hidden; border:1px solid {T['line']}; border-radius:22px;
         background:{T['surface']}; padding:2.6rem 2.2rem; margin:1rem 0 1.4rem; }}
.hero::after {{ content:""; position:absolute; top:0; bottom:0; inset-inline-end:0; width:42%;
         background:url("{pattern_uri()}"); opacity:.22;
         -webkit-mask-image:linear-gradient(to {'right' if AR else 'left'},#000,transparent); mask-image:linear-gradient(to {'right' if AR else 'left'},#000,transparent); }}
.verse {{ font-family:'Head-{LANG}',serif; color:{T['accent']}; font-size:1.6rem; }}
.hero h1 {{ font-size:clamp(2rem,4.5vw,3.1rem); line-height:1.12; margin:.2rem 0 .6rem; padding:0; }}
.hero p {{ max-width:34rem; color:{T['muted']}; position:relative; z-index:1; }}
.card {{ background:{T['surface']}; border:1px solid {T['line']}; border-radius:18px; padding:1.3rem 1.5rem;
         box-shadow:0 8px 24px rgba(0,0,0,.10); margin-bottom:1rem; }}
.card.result {{ text-align:center; border-top:3px solid {T['accent']}; }}
.card.result .name {{ font-family:'Head-{LANG}',serif; font-size:2.2rem; font-weight:700; }}
.row {{ margin:.85rem 0; }}
.row .head {{ display:flex; justify-content:space-between; gap:1rem; }}
.bar {{ height:8px; background:{T['raised']}; border-radius:9px; overflow:hidden; margin-top:.35rem; }}
.bar i {{ display:block; height:100%; background:{T['accent']}; border-radius:9px; animation:grow .8s ease; }}
@keyframes grow {{ from {{ width:0; }} }}
.note {{ border-inline-start:3px solid {T['accent']}; background:{T['raised']}; border-radius:10px; padding:.8rem 1rem; margin:.6rem 0 1rem; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(225px,1fr)); gap:.6rem; }}
.grid div {{ background:{T['surface']}; border:1px solid {T['line']}; border-radius:12px; padding:.6rem .8rem; font-size:.85rem; }}
.stButton button {{ border-radius:999px; border:1px solid {T['line']}; background:{T['surface']}; color:{T['text']};
                    width:100%; transition:all .2s ease; }}
.stButton button p {{ color:inherit; }}
.stButton button:hover {{ border-color:{T['accent']}; color:{T['accent']}; transform:translateY(-1px); }}
.stButton button[kind="primary"] {{ background:{T['primary']}; border-color:{T['primary']}; color:{T['on_primary']}; }}
.stButton button:disabled {{ opacity:.45; }}
[data-testid="stFileUploaderDropzone"] {{ background:{T['surface']}; border:1.5px dashed {T['accent']}; border-radius:18px; color:{T['text']}; }}
[data-testid="stFileUploaderDropzone"] * {{ color:{T['text']}; }}
[data-testid="stFileUploaderDropzone"] button {{ background:{T['raised']}; border:1px solid {T['line']}; }}
[data-testid="stFileUploaderFile"] * {{ color:{T['text']}; }}
hr {{ border-color:{T['line']}; }}
audio {{ width:100%; }}
[data-testid="stAlertContainer"] {{ background:{T['raised']}; border:1px solid #b5564a; }}
[data-testid="stAlertContainer"] * {{ color:{T['text']} !important; }}
[data-testid="stFileUploaderDropzone"] [data-testid^="stFileUploaderFile"],
[data-testid="stFileUploaderDropzone"] [data-testid^="stFileUploaderFile"] div,
[data-testid="stFileUploaderDropzone"] [data-testid="stFileChip"], [data-testid="stFileUploaderDropzone"] [data-testid="stFileChip"] div {{ background-color:{T['raised']}; color:{T['text']}; }}
@media (max-width:640px) {{
  .st-key-nav [data-testid="stHorizontalBlock"], .st-key-brandbar [data-testid="stHorizontalBlock"] {{ flex-direction:row; flex-wrap:wrap; gap:.4rem; }}
  .st-key-nav [data-testid="stColumn"], .st-key-brandbar [data-testid="stColumn"] {{ flex:0 0 auto !important; width:auto !important; min-width:0 !important; }}
  .st-key-brandbar [data-testid="stColumn"]:first-child {{ flex-basis:100% !important; }}
  .st-key-nav button, .st-key-brandbar button {{ padding:.25rem .7rem; }}
}}
.stButton button, .stButton button p, audio, [data-testid="stAudio"], [data-testid="stImage"] {{ direction:ltr; }}
.card h3, .card p {{ margin-top:0; }}
.st-key-brandbar {{ border-bottom:1px solid {T['line']}; padding-bottom:.6rem; }}
.brand {{ color:{T['accent']}; }}
@media (max-width:640px) {{ .brand {{ line-height:2; }} }}
.steps {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:.8rem; margin-bottom:1rem; }}
.steps .card {{ margin:0; }}
.steps i {{ display:inline-grid; place-items:center; width:2rem; height:2rem; border-radius:50%; border:1px solid {T['accent']};
            color:{T['accent']}; font-style:normal; margin-bottom:.6rem; }}
[data-testid="stFileUploaderDropzone"] > span button, [data-testid="stFileUploaderDropzone"] > button {{ font-size:0; }}
[data-testid="stFileUploaderDropzone"] > span button *, [data-testid="stFileUploaderDropzone"] > button * {{ display:none; }}
[data-testid="stFileUploaderDropzone"] > span button::after, [data-testid="stFileUploaderDropzone"] > button::after {{ content:"{t('upload_button')}"; font-size:.95rem; }}
[data-testid="stFileUploaderDropzoneInstructions"] {{ font-size:0; }}
[data-testid="stFileUploaderDropzoneInstructions"] * {{ display:none; }}
[data-testid="stFileUploaderDropzoneInstructions"]::after {{ content:"{t('upload_hint')}"; font-size:.85rem; color:{T['muted']}; }}
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] :is(p, div, h1, h3) {{ text-align:start; }}
[data-testid="stMarkdownContainer"] {{ width:100%; direction:{'rtl' if AR else 'ltr'}; }}
.card.result, .card.result [data-testid="stMarkdownContainer"] div, .card.result div {{ text-align:center !important; }}
[data-testid="stElementContainer"]:has(.brand) {{ width:100% !important; }}
.ring {{ width:132px; height:132px; margin:1rem auto .5rem; border-radius:50%; display:grid; place-items:center;
         background:conic-gradient({T['accent']} calc(var(--p) * 1%), {T['raised']} 0); }}
.ring > div {{ width:108px; height:108px; border-radius:50%; background:{T['surface']}; display:flex !important;
               align-items:center; justify-content:center; font-size:1.55rem; font-weight:600; }}
.lead {{ font-size:1.12rem; line-height:1.9; margin:0; }}
.foot {{ text-align:center !important; color:{T['muted']}; font-size:.9rem; border-top:1px solid {T['line']}; padding-top:1rem; margin-top:2rem; }}
.st-key-nav [data-testid="stHorizontalBlock"] {{ max-width:30rem; }}
</style>""", unsafe_allow_html=True)


def md(s):
    st.markdown(s, unsafe_allow_html=True)


# ---------- model ----------
@st.cache_resource(show_spinner=False)
def cached_model(path, mtime):
    return load_checkpoint(path)


def get_model():
    """Return (bundle, checkpoint name). Never falls back to random weights."""
    for path in find_checkpoints()[:1]:
        try:
            with st.spinner(t("loading")):
                return cached_model(str(path), path.stat().st_mtime), path.name
        except (CheckpointError, OSError):
            log.exception("Could not load the model")
    else:
        log.error("No model file in %s", C.MODELS_DIR)
    return None, None


bundle, ckpt_name = get_model()

# ---------- header ----------
brand, ar_col, en_col, theme_col = st.container(key="brandbar").columns([5, 1, 1, 1], vertical_alignment="center")
brand.markdown('<div class="brand">۞ <bdi dir="ltr">Quran Reciter AI</bdi></div>', unsafe_allow_html=True)
for col, code, label in ((ar_col, "ar", "العربية"), (en_col, "en", "English")):
    col.button(label, key=f"lang_{code}", on_click=set_lang, args=(code,),
               type="primary" if LANG == code else "secondary")
theme_col.button(t("to_light") if ss.theme == "dark" else t("to_dark"), key="theme_btn", on_click=toggle_theme)
for col, page in zip(st.container(key="nav").columns(3), PAGES):
    col.button(t(f"nav_{page}"), key=f"nav_{page}", on_click=go, args=(page,),
               type="primary" if ss.page == page else "secondary")


# ---------- pages ----------
def new_upload(file):
    data = file.getvalue()
    try:
        ss.upload = (file.name, data, audio.load_audio(data, file.name))
        ss.result, ss.upload_error = None, None
    except audio.AudioError as e:
        ss.upload, ss.result, ss.upload_error = None, None, e.key


def remove_upload():
    ss.upload, ss.result, ss.upload_error = None, None, None
    ss.uploader_key += 1


def note(text):
    md(f'<div class="note">{text}</div>')


def home():
    verse = '<div class="verse">وَرَتِّلِ ٱلْقُرْآنَ تَرْتِيلًا</div>' if AR else ""
    md(f'<div class="hero">{verse}<h1>{t("hero_title")}</h1><p>{t("hero_text")}</p></div>')
    if bundle is None:
        st.error(t("unavailable"))
    # The type is checked by load_audio, so that the error is shown in the chosen language.
    file = st.file_uploader(t("upload_label"), key=f"up{ss.uploader_key}")
    if file is not None and (ss.upload is None or ss.upload[1] != file.getvalue()):
        new_upload(file)
    if ss.upload_error:
        st.error(t(ss.upload_error))

    use_dn = False
    if ss.upload:
        name, data, y = ss.upload
        md(f'<div class="card"><b>{num(name)}</b><br><span class="muted">{num(f"{len(y) / C.SR:.1f}")} {t("seconds")}</span></div>')
        st.audio(data, format="audio/mpeg" if name.lower().endswith(".mp3") else "audio/wav")
        use_dn = st.toggle(t("denoise"), help=t("denoise_help"), key="use_denoise")

    a, b = st.columns(2)
    analyze = a.button(t("analyze"), type="primary", disabled=ss.upload is None or bundle is None)
    if ss.upload:
        b.button(t("remove"), on_click=remove_upload)
    if analyze:
        try:
            with st.spinner(t("analyzing")):
                model, mean, std = bundle
                name, _, y = ss.upload
                res = predict(y, model, mean, std, thresholds(ckpt_name), use_denoise=use_dn)
            ss.result = dict(res=res, name=name, y=audio.denoise(y) if use_dn else y)
            ss.page = "results"
            st.rerun()
        except audio.AudioError as e:
            st.error(t(e.key))


def style_axes(fig, ax):
    fig.patch.set_facecolor(T["surface"])
    ax.set_facecolor(T["surface"])
    ax.tick_params(colors=T["muted"], labelsize=8)
    ax.set_xlabel("")        # captions are HTML, so Arabic is shaped correctly
    ax.set_ylabel("")
    for s in ax.spines.values():
        s.set_color(T["line"])


def figures(y):
    if len(y) > C.SR * 60:
        md(f'<p class="muted">{t("first_minute")}</p>')
        y = y[: C.SR * 60]
    md(f'<p class="muted">{t("wave_cap")}</p>')
    fig, ax = plt.subplots(figsize=(10, 1.8))
    librosa.display.waveshow(y, sr=C.SR, ax=ax, color=T["accent"])
    style_axes(fig, ax)
    st.pyplot(fig)
    plt.close(fig)
    md(f'<p class="muted">{t("mel_cap")}</p>')
    fig, ax = plt.subplots(figsize=(10, 3.2))
    librosa.display.specshow(audio.to_mel(y).astype(np.float32), sr=C.SR, hop_length=C.HOP_LENGTH,
                             x_axis="time", y_axis="mel", ax=ax,
                             cmap=LinearSegmentedColormap.from_list("tilawah", T["spec"]))
    style_axes(fig, ax)
    st.pyplot(fig)
    plt.close(fig)


def results():
    st.header(t("results_title"), anchor=False)
    if not ss.result:
        note(t("no_result"))
        st.button(t("go_home"), on_click=go, args=("home",))
        return
    out = ss.result
    r = out["res"]
    if r.uncertain:
        md(f'<div class="card result"><div class="name">{t("unknown")}</div></div>')
    else:
        pct = r.confidence * 100
        md(f'<div class="card result"><div class="muted">{t("reciter")}</div>'
           f'<div class="name">{name_of(C.RECITERS[r.top])}</div>'
           f'<div class="ring" style="--p:{pct:.1f}" role="img" aria-label="{t("confidence")} {pct:.1f}%">'
           f'<div>{num(f"{pct:.1f}%")}</div></div><div class="muted">{t("confidence")}</div></div>')
    rows = "".join(
        f'<div class="row"><div class="head"><span>{i}. {name_of(n)}</span><b>{num(f"{p:.1%}")}</b></div>'
        f'<div class="bar"><i style="width:{p * 100:.1f}%"></i></div></div>'
        for i, (n, p) in enumerate(r.top3(), 1))
    md(f'<div class="card"><h3>{t("top3")}</h3>{rows}</div>')
    md(f'<p class="muted">{num(out["name"])} · {num(f"{r.duration:.1f}")} {t("seconds")}</p>')
    st.subheader(t("charts"), anchor=False)
    figures(out["y"])


def about():
    st.header(t("about_title"), anchor=False)
    md(f'<div class="card"><p class="lead">{t("about_p")}</p></div>')
    st.subheader(t("how_h"), anchor=False)
    md('<div class="steps">' + "".join(
        f'<div class="card"><i>{i}</i><br><b>{t(f"how_{i}h")}</b><br><span class="muted">{t(f"how_{i}")}</span></div>'
        for i in (1, 2, 3)) + "</div>")
    st.subheader(t("reciters_h"), anchor=False)
    md('<div class="grid">' + "".join(
        f"<div>{i}. {name_of(n)}</div>" for i, n in enumerate(C.RECITERS, 1)) + "</div>")


try:
    {"home": home, "results": results, "about": about}[ss.page]()
except Exception:                      # never show tracebacks or paths to users
    log.exception("Page failed")
    st.error(t("unexpected"))

md(f'<div class="foot">{t("tagline")}</div>')
