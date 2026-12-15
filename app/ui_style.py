"""Theme CSS and small HTML builders for the Streamlit app (no streamlit import; unit-testable).

All dynamic text is passed through html.escape before being placed in HTML.
"""
from html import escape

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
  --bg: #07110c; --bg2: #0d1d15; --ink: #f1ede2; --muted: #9db3a5;
  --emerald: #34d399; --lime: #a3e635; --amber: #f59e0b; --coral: #fb7185; --gold: #c9b26b;
  --glass: rgba(255,255,255,0.045); --edge: rgba(255,255,255,0.10);
  --display: 'Fraunces', Georgia, 'Times New Roman', serif;
  --body: 'Plus Jakarta Sans', 'Segoe UI', system-ui, -apple-system, Roboto, sans-serif;
}
.stApp, .stApp p, .stApp label, .stApp li, .stApp button, .stApp input, .stApp textarea, .stApp small { font-family: var(--body); }
.stApp {
  background:
    radial-gradient(900px 600px at 15% 10%, rgba(52,211,153,0.13), transparent 60%),
    radial-gradient(800px 600px at 90% 30%, rgba(163,230,53,0.08), transparent 60%),
    radial-gradient(900px 700px at 40% 100%, rgba(16,120,80,0.16), transparent 60%),
    linear-gradient(160deg, var(--bg) 0%, var(--bg2) 100%);
  background-size: 140% 140%, 140% 140%, 140% 140%, 100% 100%;
  animation: meshShift 28s ease-in-out infinite alternate;
  color: var(--ink);
}
@keyframes meshShift {
  from { background-position: 0% 0%, 100% 0%, 50% 100%, 0 0; }
  to   { background-position: 30% 20%, 70% 30%, 60% 80%, 0 0; }
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; max-width: 760px; }

/* Headings */
h1, h2, h3 { font-family: var(--display) !important; letter-spacing: -0.01em; color: var(--ink); }
h1 {
  font-size: clamp(2.4rem, 7vw, 3.6rem) !important; font-weight: 700 !important; margin-bottom: 0 !important;
  background: linear-gradient(120deg, #f1ede2 20%, var(--emerald) 60%, var(--lime) 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent !important;
}
h2, h3 { font-weight: 500 !important; }
[data-testid="stCaptionContainer"], .stCaption { color: var(--muted) !important; }

/* Hero */
.k-hero { display: flex; align-items: center; gap: 1.4rem; perspective: 900px; margin: 0.5rem 0 0.2rem; }
.k-emblem {
  width: 84px; height: 84px; flex: none; position: relative; transform-style: preserve-3d;
  animation: floatLeaf 9s ease-in-out infinite;
}
.k-emblem .face {
  position: absolute; inset: 0; border-radius: 28px 6px 28px 6px;
  background: linear-gradient(135deg, #6ee7b7 0%, #10b981 55%, #065f46 100%);
  box-shadow: 0 2px 0 rgba(255,255,255,0.35) inset, 0 -10px 18px rgba(0,0,0,0.30) inset,
              0 18px 30px rgba(0,0,0,0.45), 0 0 40px rgba(52,211,153,0.28);
  transform: translateZ(14px);
}
.k-emblem .face::after { content: ""; position: absolute; left: 50%; top: 14%; bottom: 14%; width: 2px;
  background: rgba(255,255,255,0.45); transform: rotate(35deg); border-radius: 2px; }
.k-emblem .back { position: absolute; inset: 0; border-radius: 28px 6px 28px 6px; background: #064e3b;
  transform: translateZ(0); box-shadow: 0 30px 40px rgba(0,0,0,0.5); }
@keyframes floatLeaf {
  0%, 100% { transform: rotateX(14deg) rotateY(-22deg) translateY(0); }
  50%      { transform: rotateX(-8deg) rotateY(24deg) translateY(-9px); }
}
.k-hero-text .k-eyebrow { text-transform: uppercase; letter-spacing: 0.22em; font-size: 0.72rem;
  color: var(--lime); font-weight: 600; }
.k-hero-text p { margin: 0.3rem 0 0; color: var(--muted); font-size: 1rem; }

/* Glass cards */
.k-card, [data-testid="stExpander"], [data-testid="stFileUploader"] section, [data-testid="stImage"] img {
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
}
.k-wrap { perspective: 1000px; margin: 1rem 0; }
.k-card {
  background: var(--glass); border: 1px solid var(--edge); border-radius: 20px; padding: 1.2rem 1.4rem;
  box-shadow: 0 1px 0 rgba(255,255,255,0.08) inset, 0 8px 16px rgba(0,0,0,0.25), 0 24px 48px rgba(0,0,0,0.30);
  transition: transform .35s ease, box-shadow .35s ease; transform-style: preserve-3d;
}
.k-card:hover { transform: translateY(-4px) rotateX(2.5deg);
  box-shadow: 0 1px 0 rgba(255,255,255,0.12) inset, 0 14px 24px rgba(0,0,0,0.30), 0 34px 60px rgba(0,0,0,0.38); }
.k-result { border-color: rgba(52,211,153,0.35); background: linear-gradient(160deg, rgba(52,211,153,0.10), var(--glass) 60%); }
.k-result.diseased { border-color: rgba(245,158,11,0.40); background: linear-gradient(160deg, rgba(245,158,11,0.10), var(--glass) 60%); }
.k-result.uncertain { border-color: rgba(201,178,107,0.40); background: linear-gradient(160deg, rgba(201,178,107,0.09), var(--glass) 60%); }
.k-result h2 { margin: 0.5rem 0 0.2rem; font-size: 1.7rem; }
.k-meta { color: var(--muted); font-size: 0.95rem; }
.k-meta b { color: var(--ink); }

/* Badges */
.k-badge { display: inline-block; padding: 0.22rem 0.8rem; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
  letter-spacing: 0.04em; border: 1px solid; }
.k-badge.healthy { color: #6ee7b7; background: rgba(52,211,153,0.12); border-color: rgba(52,211,153,0.4); }
.k-badge.diseased { color: #fbbf24; background: rgba(245,158,11,0.12); border-color: rgba(245,158,11,0.45); }
.k-badge.uncertain { color: var(--gold); background: rgba(201,178,107,0.12); border-color: rgba(201,178,107,0.4); }

/* Bars */
.k-matches { container-type: inline-size; }
.k-pair { display: grid; grid-template-columns: 2fr 3fr; gap: 1.5rem; }
.k-pair + .k-pair { border-top: 1px solid #ffffff26; padding: 1rem 0; }
.k-pair h3, .k-pair .k-bar { margin: 0; padding: 0; }
.k-pair ul { padding-left: 1.2rem; margin: 0; line-height: 1.5; }
.k-pair li::marker, .k-tips-title { color: var(--lime); }
.k-tips-title { display: none; }
@container (max-width: 540px) {
  .k-pair { grid-template-columns: 1fr; gap: .6rem; }
  .k-pair h3 + h3 { display: none; }
  .k-tips-title { display: block; margin-bottom: .3rem; }
}
.k-bar { margin: 0.9rem 0; }
.k-bar-head { display: flex; justify-content: space-between; gap: 1rem; font-size: 0.92rem; margin-bottom: 0.35rem; }
.k-bar-head span:last-child { color: var(--lime); font-weight: 600; font-variant-numeric: tabular-nums; }
.k-track { height: 12px; border-radius: 999px; background: rgba(0,0,0,0.35);
  box-shadow: 0 2px 4px rgba(0,0,0,0.5) inset, 0 1px 0 rgba(255,255,255,0.06); overflow: hidden; }
.k-fill { height: 100%; border-radius: 999px; background: linear-gradient(180deg, #86efac 0%, #10b981 55%, #047857 100%);
  box-shadow: 0 1px 0 rgba(255,255,255,0.5) inset, 0 0 14px rgba(52,211,153,0.55);
  animation: growBar 1s cubic-bezier(.2,.8,.2,1) both; transform-origin: left; }
@keyframes growBar { from { transform: scaleX(0); } to { transform: scaleX(1); } }

/* Sidebar */
[data-testid="stSidebar"] { background: rgba(8,20,14,0.72); backdrop-filter: blur(18px);
  border-right: 1px solid var(--edge); }
.k-metrics { display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem; margin: 0.8rem 0; }
.k-metric { background: var(--glass); border: 1px solid var(--edge); border-radius: 14px; padding: 0.6rem 0.8rem;
  box-shadow: 0 8px 18px rgba(0,0,0,0.28); transition: transform .3s ease; }
.k-metric:hover { transform: translateY(-3px); }
.k-metric .v { font-family: var(--display); font-size: 1.25rem; color: var(--emerald); font-weight: 700; }
.k-metric .l { font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.1em; color: var(--muted); }

/* Native widgets */
[data-testid="stExpander"] { background: var(--glass); border: 1px solid var(--edge) !important; border-radius: 16px;
  box-shadow: 0 10px 24px rgba(0,0,0,0.25); }
[data-testid="stExpander"] details { border: none; }
[data-testid="stFileUploader"] section { border: 1.5px dashed rgba(52,211,153,0.45); border-radius: 20px;
  background: rgba(52,211,153,0.04); padding: 1.4rem; transition: all .3s ease; }
[data-testid="stFileUploader"] section:hover { border-color: var(--lime); background: rgba(52,211,153,0.09);
  box-shadow: 0 0 34px rgba(52,211,153,0.15); }
.stButton > button, [data-testid="stFileUploader"] button, [data-testid="stCameraInput"] button {
  border-radius: 12px; border: 1px solid rgba(52,211,153,0.5);
  background: linear-gradient(180deg, rgba(52,211,153,0.28), rgba(16,185,129,0.12)); color: var(--ink);
  box-shadow: 0 1px 0 rgba(255,255,255,0.18) inset, 0 6px 14px rgba(0,0,0,0.35);
  transition: transform .2s ease, box-shadow .2s ease; }
.stButton > button:hover, [data-testid="stFileUploader"] button:hover, [data-testid="stCameraInput"] button:hover {
  transform: translateY(-2px); box-shadow: 0 1px 0 rgba(255,255,255,0.25) inset, 0 12px 22px rgba(0,0,0,0.4); }
[data-testid="stImage"] img { border-radius: 18px; border: 1px solid var(--edge);
  box-shadow: 0 20px 50px rgba(0,0,0,0.5); }
[data-testid="stAlert"] { border-radius: 14px; backdrop-filter: blur(10px); }
hr { border-color: var(--edge) !important; }

@media (max-width: 640px) {
  .k-hero { gap: 1rem; } .k-emblem { width: 60px; height: 60px; }
  .k-card { padding: 1rem; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
  .k-card:hover, .k-metric:hover { transform: none; }
}
"""


def style_tag():
    return f"<style>{CSS}</style>"


def clamp_pct(probability):
    """Probability (0-1) -> percentage clamped to 0-100."""
    try:
        p = float(probability)
    except (TypeError, ValueError):
        return 0.0
    if p != p:  # NaN
        return 0.0
    return min(max(p * 100.0, 0.0), 100.0)


def hero_html(eyebrow, tagline):
    return ('<div class="k-hero"><div class="k-emblem"><div class="back"></div><div class="face"></div></div>'
            f'<div class="k-hero-text"><div class="k-eyebrow">{escape(str(eyebrow))}</div>'
            f'<p>{escape(str(tagline))}</p></div></div>')


def badge_html(kind, text):
    kind = kind if kind in ("healthy", "diseased", "uncertain") else "uncertain"
    return f'<span class="k-badge {kind}">{escape(str(text))}</span>'


def bar_html(name, probability):
    pct = clamp_pct(probability)
    return (f'<div class="k-bar"><div class="k-bar-head"><span>{escape(str(name))}</span>'
            f'<span>{pct:.1f}%</span></div>'
            f'<div class="k-track"><div class="k-fill" style="width:{pct:.1f}%"></div></div></div>')


def metrics_html(items):
    """items: list of (label, value) pairs."""
    cells = "".join(f'<div class="k-metric"><div class="v">{escape(str(v))}</div>'
                    f'<div class="l">{escape(str(l))}</div></div>' for l, v in items)
    return f'<div class="k-metrics">{cells}</div>'


def result_card_html(label, kind, badge_text, crop=None, confidence=None):
    kind = kind if kind in ("healthy", "diseased", "uncertain") else "uncertain"
    meta = ""
    if crop is not None and confidence is not None:
        meta = (f'<div class="k-meta">Crop: <b>{escape(str(crop))}</b> &nbsp;·&nbsp; '
                f'Confidence: <b>{clamp_pct(confidence):.1f}%</b></div>')
    return (f'<div class="k-wrap"><div class="k-card k-result {kind}">{badge_html(kind, badge_text)}'
            f'<h2>{escape(str(label))}</h2>{meta}</div></div>')


def card_html(title, body, footnote=None):
    foot = f'<div class="k-meta" style="margin-top:.6rem">{escape(str(footnote))}</div>' if footnote else ""
    return (f'<div class="k-wrap"><div class="k-card"><h3 style="margin-top:0">{escape(str(title))}</h3>'
            f'<div>{escape(str(body))}</div>{foot}</div></div>')


def matches_card_html(title, matches):
    rows = []
    for match in matches:
        bar = bar_html(match["name"], match["probability"])
        tips = "".join(f"<li>{escape(tip)}</li>" for tip in match["prevention"])
        guidance = (f"<ul>{tips}</ul>" if tips else
                    "No guidance available. Try a clearer photo of a supported crop.")
        rows.append(f'<div class="k-pair">{bar}<div>'
                    f'<strong class="k-tips-title">Preventive measures</strong>{guidance}</div></div>')
    return ('<div class="k-wrap"><div class="k-card k-matches">'
            f'<div class="k-pair"><h3>{escape(title)}</h3><h3>Preventive measures</h3></div>'
            + "".join(rows) + "</div></div>")
