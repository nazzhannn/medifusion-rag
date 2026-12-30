"""One offline HTML page for checking the ground truth of every video query by hand.

Candidates come from the video labels, never from search results, so the
person labelling is not steered towards what the system already finds.
"""
import base64
import csv
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = {  # query -> label groups and single videos worth looking at
    "V01": ["worms"], "V02": ["cecum", "normal_colon"], "V03": ["colitis"], "V04": ["colitis"],
    "V05": ["colitis"], "V06": ["colorectal_cancer", "cecum", "polyp_lst"],
    "V07": ["dyed_resection_margin", "bleeding_after_resection", "VID-056", "VID-068"],
    "V08": ["cecum", "colorectal_cancer"], "V09": ["polyp_lst", "polyp"],
    "V10": ["bleeding_after_resection", "polyp_bleeding"], "V11": ["colitis"],
}


def data_url(raw, kind):
    return f"data:{kind};base64,{base64.b64encode(raw).decode()}"


def preview(frames):
    """Animated WebP: browsers cannot play the source AVI files."""
    stills = [Image.fromarray(cv2.cvtColor(cv2.resize(f, (256, 205), interpolation=cv2.INTER_AREA),
                                           cv2.COLOR_BGR2RGB)) for f in frames]
    out = io.BytesIO()
    stills[0].save(out, "WEBP", save_all=True, append_images=stills[1:], duration=400, loop=0, quality=45)
    return data_url(out.getvalue(), "image/webp")


def sample(path, spans):
    """One frame per second for each (id, start, end)."""
    cap = cv2.VideoCapture(str(path))
    fps, n, frames = cap.get(cv2.CAP_PROP_FPS), 0, {s[0]: [] for s in spans}
    step = round(fps)
    while cap.grab():
        if n % step == step // 2:
            t = n / fps
            for cid, start, end in spans:
                if start <= t < end:
                    frames[cid].append(cap.retrieve()[1])
        n += 1
    return {cid: preview(f) for cid, f in frames.items() if f}


def main():
    items = json.loads((ROOT / "data/index/video_items.json").read_text(encoding="utf-8"))
    group = {r["video_id"]: r["group"] for r in
             csv.DictReader(open(ROOT / "data/selected_videos.csv", encoding="utf-8"))}
    queries, needed = [], {}
    for q in csv.DictReader(open(ROOT / "queries/video_owner.csv", encoding="utf-8")):
        draft = set(q["relevant_ids"].split(", "))
        want = set(CANDIDATES[q["query_id"]])
        clips = [i for i in items if group[i["video_id"]] in want or i["video_id"] in want or i["id"] in draft]
        for i in clips:
            needed.setdefault(i["video_id"], {})[i["id"]] = (i["id"], i["start"], i["end"])
        media = ""
        if q["query_media"].endswith(".jpg"):
            media = data_url((ROOT / "data/queries" / q["query_media"]).read_bytes(), "image/jpeg")
        elif q["query_media"]:
            path = ROOT / "data/queries" / q["query_media"]
            media = sample(path, [("q", 0, 11)])["q"]
        queries.append({"id": q["query_id"], "q": q["query"], "media": media,
                        "clips": [{"id": i["id"], "v": i["video_id"], "label": i["label"],
                                   "draft": i["id"] in draft} for i in clips]})
    with ThreadPoolExecutor(4) as pool:
        parts = pool.map(lambda v: sample(ROOT / "data/raw" / f"{v}.avi", list(needed[v].values())), needed)
        images = {cid: url for part in parts for cid, url in part.items()}
    missing = [cid for v in needed.values() for cid in v if cid not in images]
    assert not missing, missing
    page = (ROOT / "queries/review_template.html").read_text(encoding="utf-8")
    page = page.replace("/*DATA*/", f"const QUERIES={json.dumps(queries)};const IMAGES={json.dumps(images)};")
    out = ROOT / "queries/semakan_query_video.html"
    out.write_text(page, encoding="utf-8")
    print(f"{len(images)} clips, {out.stat().st_size / 1e6:.1f} MB;",
          ", ".join(f"{q['id']} {len(q['clips'])}" for q in queries))


if __name__ == "__main__":
    main()
