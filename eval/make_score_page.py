"""One offline HTML page for the owner's faithfulness scores.

Judge scores never go into the page, so the human scores stay independent.
"""
import base64
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHOWN = 8  # the generator saw the top 8 items


def run_code(out):
    """Ties scores to the exact answers they were given for."""
    return hashlib.sha256("\n".join(out.query_id + out.variant + out.answer.fillna("")).encode()).hexdigest()[:8]


def jpeg(path):
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()


def query_image(name):
    if not name:
        return ""
    path = ROOT / "data/queries" / name
    if path.suffix == ".mp4":  # run_video.py saves the middle frame it sent to the generator
        path = ROOT / "data/frames" / f"query_{path.stem}.jpg"
    return jpeg(path)


def main():
    out = pd.read_csv(ROOT / "eval/video_outputs.csv", dtype=str).fillna("")
    items = {i["id"]: i for i in json.loads((ROOT / "data/index/video_items.json").read_text(encoding="utf-8"))}
    rows, images = [], {}
    for r in out.itertuples():
        seen = r.variant == "multimodal"
        ids = r.retrieved.split(", ")[:SHOWN]
        if seen:
            images.update({i: jpeg(ROOT / items[i]["frame"]) for i in ids if i not in images})
        rows.append({"id": r.query_id, "variant": r.variant, "q": r.query, "answer": r.answer,
                     "media": query_image(r.query_media) if seen else "",
                     "items": [{"id": i, "label": items[i]["label"]} for i in ids]})
    data = json.dumps({"code": run_code(out), "rows": rows, "images": images}).replace("</", "<\\/")
    page = (ROOT / "eval/score_template.html").read_text(encoding="utf-8").replace("/*DATA*/", f"const RUN={data};")
    path = ROOT / "eval/markah_video.html"
    path.write_text(page, encoding="utf-8")
    print(f"{len(rows)} answers, {path.stat().st_size / 1e6:.1f} MB -> {path}")


if __name__ == "__main__":
    main()
