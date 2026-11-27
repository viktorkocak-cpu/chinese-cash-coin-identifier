"""Gradio demo (runs locally or on Hugging Face Spaces).

    python app.py
Environment:
    COINID_CATALOG   catalogue JSON (default: data/public/catalog.json)
    GEMINI_API_KEY / OPENROUTER_API_KEY / ANTHROPIC_API_KEY   optional; users can also paste a key in the UI
    COINID_PROVIDER  gemini | openrouter | anthropic (default: whichever key is set)
"""
from __future__ import annotations

import os
from pathlib import Path

import gradio as gr

from coinid import Catalog, identify, make_vision

CATALOG_PATH = Path(os.environ.get("COINID_CATALOG", "data/public/catalog.json"))
ASK_TEXT = {
    "diameter": "Measure the diameter: the top candidates differ mainly in size.",
    "reverse_photo": "Add a photo of the reverse: the top candidates differ in reverse marks.",
    "clearer_obverse_photo": "The inscription was hard to read: try a sharper, evenly lit photo of the obverse.",
    "too_many_ties": "Many catalogue entries share this inscription; the list below is only a sample. "
                     "A reverse photo (mint mark) and the diameter narrow it down.",
}


def load_catalog():
    return Catalog.load(CATALOG_PATH) if CATALOG_PATH.exists() else None


CATALOG = load_catalog()


def run(obverse, reverse, diameter, api_key, rerank, provider="auto"):
    if CATALOG is None:
        return f"Catalogue not found at `{CATALOG_PATH}`. Run the data pipeline first (see README).", []
    if obverse is None:
        return "Upload a photo of the obverse.", []
    try:
        model = make_vision(None if provider == "auto" else provider, api_key=api_key or None)
    except Exception as e:
        return (f"{e}. Paste an API key (Gemini and OpenRouter have free tiers); "
                "it is used for this request only and not stored."), []
    try:
        res = identify(model, CATALOG, obverse, reverse, diameter or None, rerank=rerank)
    except Exception as e:  # surface API errors to the user
        return f"Error: {e}", []

    r = res.reading
    md = ["### Reading",
          f"**Characters** (top / right / bottom / left): {' / '.join(r.chars[k] or '?' for k in ('top', 'right', 'bottom', 'left'))}",
          f"**Inscription:** {r.inscription or '—'} ({r.reading_order or 'order not resolved'})",
          f"**Read as:** {r.query_pinyin or 'not identified'} · **script:** {r.script or '?'} · "
          f"**metal:** {r.metal or '?'} · **confidence:** {r.confidence:.2f}"]
    if r.notes:
        md.append(f"_Model notes: {r.notes}_")
    md.append("### Candidates" + (f" (top of {res.tied} equally good matches)" if res.tied > 3 else ""))
    gallery = []
    for i, c in enumerate(res.candidates, 1):
        e = c.entry
        extra = []
        if e.description:
            extra.append(e.description)
        if e.reverse:
            extra.append(f"rev: {e.reverse}")
        for k in ("rarity", "book_page"):
            if e.refs.get(k) is not None:
                extra.append(f"{k.replace('_', ' ')} {e.refs[k]}")
        md.append(f"{i}. **{e.id}** — {e.inscription_pinyin or '?'}, {e.script or '?'} script, "
                  f"{e.diameter_mm or '?'} mm, {e.emperor or ''} {'-'.join(map(str, e.years or ()))} "
                  f"{'· ' + '; '.join(extra) if extra else ''} "
                  f"· score {c.score:.1f} ({', '.join(c.reasons) or 'weak match'})")
        for p in CATALOG.image_paths(e)[:1]:
            src = e.source or {}
            gallery.append((str(p), f"{e.id} · {src.get('author', '')} · {src.get('license', '')}"))
    if res.ask_for:
        md.append("### To narrow it down")
        md += [f"- {ASK_TEXT[a]}" for a in res.ask_for]
    md.append(f"\n<sub>API calls: {model.usage['calls']}, tokens in/out: "
              f"{model.usage['input_tokens']}/{model.usage['output_tokens']}. "
              "Identifies the type only; it cannot tell whether a coin is genuine.</sub>")
    return "\n\n".join(md), gallery


with gr.Blocks(title="Chinese cash coin identifier") as demo:
    gr.Markdown("# Chinese cash coin identifier (Northern Song, 960–1127)\n"
                "Reads the inscription, finds matching types in the catalogue, and compares calligraphy "
                "against reference photos. Reference photos: Gary Lee Todd collection, CC0, via Wikimedia Commons.")
    with gr.Row():
        obv = gr.Image(type="pil", label="Obverse (four characters)")
        rev = gr.Image(type="pil", label="Reverse (optional)")
    with gr.Row():
        diam = gr.Number(label="Diameter in mm (optional, helps a lot)", precision=1)
        prov = gr.Dropdown(["auto", "gemini", "openrouter", "anthropic"], value="auto", label="Model provider")
        key = gr.Textbox(label="API key (optional if set in the environment)", type="password")
        rr = gr.Checkbox(value=True, label="Visual re-rank of close candidates")
    btn = gr.Button("Identify", variant="primary")
    out_md = gr.Markdown()
    out_gal = gr.Gallery(label="Reference photos of the candidates", columns=3, height=320)
    btn.click(run, [obv, rev, diam, key, rr, prov], [out_md, out_gal])

if __name__ == "__main__":
    demo.launch()
