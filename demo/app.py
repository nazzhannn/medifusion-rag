"""MediFusion demo.

    python demo/app.py            open on this computer
    python demo/app.py --share    also print a temporary public link (use this on Colab)
"""
import argparse
import base64
import csv
import html
import sys
import time
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from integrated import MediFusion, query_still

EXAMPLES = ["V08", "V05", "V04", "V09"]
METHODS = [("Labels and images", "multimodal"), ("Labels only", "text_only")]
NAMES = {"TEXT": "guideline passages", "IMAGE": "images", "VIDEO": "video clips"}
CSS = """
.gradio-container{max-width:1200px!important}
#head h1{font-size:1.6rem;margin:0}#head p{margin:.25rem 0 0;max-width:46rem}
.mf-answer{border:1px solid var(--border-color-primary);border-radius:8px;padding:14px 16px;background:var(--block-background-fill)}
.mf-answer p{font-size:1.1rem;line-height:1.6;margin:0;white-space:pre-wrap;overflow-wrap:anywhere;max-width:46rem}
.mf-note{color:var(--body-text-color-subdued);font-size:.95rem;margin:.5rem 0 0}
.mf-query{display:flex;align-items:center;gap:12px;margin:0 0 16px}.mf-query img{width:160px;aspect-ratio:5/4;object-fit:contain;background:#000;border-radius:8px;margin:0}
.mf-items{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:14px}
.mf-items li{margin:0;border:1px solid var(--border-color-primary);border-radius:8px;overflow:hidden;background:var(--block-background-fill)}
.mf-items li.cited{outline:3px solid var(--color-accent);outline-offset:-1px}
.mf-items img{width:100%;aspect-ratio:5/4;object-fit:contain;background:#000;display:block;margin:0}
.mf-items .mf-missing{aspect-ratio:5/4;display:grid;place-items:center;margin:0;color:var(--body-text-color-subdued)}
.mf-items div{padding:8px 10px}.mf-items b{display:block}.mf-items span{display:block;font-size:.9rem;color:var(--body-text-color-subdued)}
"""


def picture(path):
    path = Path(path)
    kind = "jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else path.suffix[1:].lower()
    return f"data:image/{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"


def item_picture(item):
    """The preview or still as an <img>, or a note when the file is not downloaded."""
    if not item.get("frame"):
        return ""
    moving = ROOT / "data/previews" / f"{Path(item['frame']).stem}.webp"
    path = moving if moving.exists() else ROOT / item["frame"]
    if not path.exists():
        return '<p class="mf-missing">Picture not downloaded</p>'
    return f'<img src="{picture(path)}" alt="{html.escape(item["label"])}">'


def query_card(media, variant):
    if not media:
        return ""
    note = "Your image or clip" if variant == "multimodal" else "Your image or clip (not used when matching labels only)"
    return f'<div class="mf-query"><img src="{picture(query_still(media))}" alt="Query"><span>{note}</span></div>'


def cards(items, answer=""):
    out = []
    for i in items:
        cited = i["id"] in answer
        text = f'<span>{html.escape(i["text"])}</span>' if i["type"] == "TEXT" else ""
        out.append(f'<li class="{"cited" if cited else ""}">{item_picture(i)}<div><b>{html.escape(i["id"])}</b>'
                   f'{html.escape(i["label"])}{text}<span>{html.escape(i["source"])}, match {i["score"]:.2f}'
                   f'{", cited in the answer" if cited else ""}</span></div></li>')
    return f'<ul class="mf-items">{"".join(out)}</ul>'


def box(text, note=""):
    return (f'<div class="mf-answer"><p>{html.escape(text)}</p>'
            f'{f"<p class=mf-note>{html.escape(note)}</p>" if note else ""}</div>')


def ask(query, media, variant):
    query = (query or "").strip()
    if not query:
        yield box("Type a question first.", "An image or clip needs a question too, for example: "
                  "Which past videos look like this?"), ""
        return
    yield box("Searching past findings..."), ""
    t = time.perf_counter()
    try:
        shown = query_card(media, variant)
        items = system.search(query, media, variant=variant)
    except (StopIteration, RuntimeError, OSError):
        yield box("This file could not be read.", "Use a JPG or PNG image, or a clip of at least 3 seconds."), ""
        return
    found = time.perf_counter() - t
    yield box("Reading the items below...", f"Search took {found:.1f} s. The answer usually takes longer."), shown + cards(items)
    try:
        text = system.answer(query, items, media, variant)
    except Exception as e:  # the search results stay useful when the answer model is down
        print("answer failed:", repr(e), flush=True)
        yield box("The answer model is not available, so only the search results are shown.",
                  "Start Ollama with qwen2.5vl:7b, then search again."), shown + cards(items)
        return
    yield box(text, f"Search {found:.1f} s, total {time.perf_counter() - t:.1f} s."), shown + cards(items, text)


def examples():
    rows = {r["query_id"]: r for r in csv.DictReader(open(ROOT / "queries/video_owner.csv", encoding="utf-8"))}
    return [[rows[q]["query"], str(ROOT / "data/queries" / rows[q]["query_media"]) if rows[q]["query_media"] else None]
            for q in EXAMPLES]


def build():
    counts = [f"{len(r.items)} {NAMES[k]}" for k, r in system.retrievers.items()]
    with gr.Blocks(title="MediFusion") as app:
        gr.HTML(f"<h1>MediFusion</h1><p>Find past colorectal findings and get an answer that cites them. "
                f"Searching {html.escape(' and '.join(counts))}.</p>", elem_id="head")
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                query = gr.Textbox(label="Question", lines=3, placeholder="Which past videos show...")
                media = gr.File(label="Image or clip to compare (optional)", type="filepath", height=165,
                                file_types=[".jpg", ".jpeg", ".png", ".mp4", ".avi"])
                variant = gr.Radio(METHODS, value="multimodal", label="Match using")
                go = gr.Button("Search", variant="primary")
                rows = examples()
                gr.Examples(rows, [query, media], label="Example questions",
                            example_labels=[q + (" (with a file)" if m else "") for q, m in rows])
            with gr.Column(scale=2, min_width=320):
                answer = gr.HTML(box("Ask a question, or pick an example, to see past findings here."))
                results = gr.HTML()
        gr.HTML("<p class='mf-note'>For clinician review only. This is not a diagnosis. Do not upload real patient "
                "files. Images and videos: HyperKvasir, CC BY 4.0.</p>")
        gr.on([go.click, query.submit], ask, [query, media, variant], [answer, results],
              show_progress="hidden", concurrency_limit=1)
    return app


def warm_up():
    """Loads every model before the audience arrives."""
    question = "Show clips of a polyp."
    items = system.search(question)
    try:
        system.answer(question, items)
        print("Models are ready.", flush=True)
    except Exception as e:
        print("Search is ready. The answer model is not:", repr(e), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--share", action="store_true")
    a = p.parse_args()
    print("Loading models, this can take a few minutes...", flush=True)
    system = MediFusion()
    if "IMAGE" in system.retrievers and not (ROOT / "data/images").exists():
        print("The image files are missing. Run: python download_images.py", flush=True)
    warm_up()
    build().launch(share=a.share, css=CSS, show_error=True,
                   theme=gr.themes.Base(primary_hue="teal", neutral_hue="gray", font=["system-ui", "sans-serif"]).set(
                       button_primary_background_fill="#0f766e", button_primary_background_fill_dark="#0f766e",
                       button_primary_background_fill_hover="#115e59",
                       button_primary_background_fill_hover_dark="#115e59", button_primary_text_color="white"))
