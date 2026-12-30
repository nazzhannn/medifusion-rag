"""Video modality: 10 s clips -> embeddings -> FAISS -> ranked clips.

    python src/video_pipeline.py build
    python src/video_pipeline.py search "polyp during colonoscopy" [--media data/queries/q.jpg]
"""
import argparse
import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import faiss
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA, INDEX, FRAMES = ROOT / "data", ROOT / "data/index", ROOT / "data/frames"
BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
BGE = "BAAI/bge-base-en-v1.5"
BGE_QUERY = "Represent this sentence for searching relevant passages: "

CLIP_S = 10
MIN_CLIP_S = 3          # a shorter tail is dropped
FRAMES_PER_CLIP = 5
LABEL_WEIGHT = 0.5      # share of the BGE label score in the multimodal run
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def stamp(s):
    s = round(s)  # 29.97 fps clips end at 9.99 s
    return f"{s // 60:02}:{s % 60:02}"


def clip_id(video_id, start, end):
    return f"{video_id} {stamp(start)}-{stamp(end)}"


def read_clips(path):
    """Yield (start_s, end_s, [RGB frames]) for each 10 s clip."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not fps:
        raise RuntimeError(f"cannot read {path}")
    per_clip = round(CLIP_S * fps)
    wanted = {int(per_clip * (i + 0.5) / FRAMES_PER_CLIP) for i in range(FRAMES_PER_CLIP)}
    n, frames = 0, []
    # Decode in order: seeking in these AVI files is not frame accurate.
    while cap.grab():
        if n % per_clip in wanted:
            ok, bgr = cap.retrieve()
            if ok:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        n += 1
        if n % per_clip == 0:
            yield (n - per_clip) / fps, n / fps, frames
            frames = []
    tail = n % per_clip
    if tail / fps >= MIN_CLIP_S and frames:
        yield (n - tail) / fps, n / fps, frames
    cap.release()


def decode_videos(rows, workers=4):
    """Yield (row, clips) in order, decoding a few videos at a time to limit memory."""
    def decode(row):
        return row, list(read_clips(DATA / "raw" / f"{row['video_id']}.avi"))
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(rows), workers):
            yield from pool.map(decode, rows[i:i + workers])


@lru_cache(1)
def clip_model():
    import open_clip
    model, preprocess = open_clip.create_model_from_pretrained(BIOMEDCLIP)
    return model.to(DEVICE).eval(), preprocess, open_clip.get_tokenizer(BIOMEDCLIP)


@lru_cache(1)
def bge_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(BGE, device=DEVICE)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@torch.no_grad()
def embed_frames(frames):
    """One vector per clip: the mean of its normalised frame vectors."""
    model, preprocess, _ = clip_model()
    batch = torch.stack([preprocess(Image.fromarray(f)) for f in frames]).to(DEVICE)
    return unit(unit(model.encode_image(batch).float().cpu().numpy()).mean(0))


@torch.no_grad()
def embed_clip_text(text):
    model, _, tokenizer = clip_model()
    tokens = tokenizer([text], context_length=256).to(DEVICE)
    return unit(model.encode_text(tokens).float().cpu().numpy())[0]


def embed_bge(texts):
    return bge_model().encode(texts, normalize_embeddings=True).astype("float32")


def load_media(path):
    path = Path(path)
    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        return [np.array(Image.open(path).convert("RGB"))]
    return next(read_clips(path))[2]


def describe(label):
    """Text that stands for a clip in the text-only run; fixes the label typos."""
    fixes = {"collitis": "colitis", "iscemich": "ischemic", "oesophagel": "oesophageal",
             "oesaphagus- varice": "oesophageal varices", "marging": "margin",
             "lst": "laterally spreading tumour (LST)", "ibd": "inflammatory bowel disease (IBD)"}
    text = label.lower().strip()
    for wrong, right in fixes.items():
        text = re.sub(rf"\b{re.escape(wrong)}\b", right, text)
    return f"Endoscopy video: {text}"


def build():
    INDEX.mkdir(exist_ok=True)
    rows = [r for r in csv.DictReader(open(DATA / "selected_videos.csv", encoding="utf-8"))
            if r["role"] == "corpus"]
    items, vectors = [], []
    for row, clips in decode_videos(rows):
        for start, end, frames in clips:
            cid = clip_id(row["video_id"], start, end)
            jpg = FRAMES / f"{cid.replace(' ', '_').replace(':', '')}.jpg"
            jpg.parent.mkdir(exist_ok=True)
            Image.fromarray(frames[len(frames) // 2]).save(jpg, quality=88)
            vectors.append(embed_frames(frames))
            items.append({"id": cid, "type": "VIDEO", "video_id": row["video_id"],
                          "start": round(start, 2), "end": round(end, 2),
                          "label": row["label"], "text": describe(row["label"]),
                          "frame": jpg.relative_to(ROOT).as_posix(), "source": "HyperKvasir"})
        print(row["video_id"], row["label"], len(items), flush=True)
    for name, matrix in (("video_clip", np.array(vectors, dtype="float32")),
                         ("video_label", embed_bge([i["text"] for i in items]))):
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        faiss.write_index(index, str(INDEX / f"{name}.faiss"))
    (INDEX / "video_items.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
    print(f"{len(items)} clips from {len({i['video_id'] for i in items})} videos")


class VideoRetriever:
    def __init__(self):
        self.items = json.loads((INDEX / "video_items.json").read_text(encoding="utf-8"))
        self.clip = faiss.read_index(str(INDEX / "video_clip.faiss"))
        self.label = faiss.read_index(str(INDEX / "video_label.faiss"))

    def _scores(self, index, vector):
        """Score of every clip, min-max scaled so the two models can be added."""
        s, i = index.search(vector[None].astype("float32"), len(self.items))
        out = np.empty(len(self.items))
        out[i[0]] = s[0]
        return (out - out.min()) / max(out.max() - out.min(), 1e-9)

    def search(self, query, media=None, k=10, variant="multimodal"):
        label = self._scores(self.label, embed_bge([BGE_QUERY + query])[0])
        if variant == "text_only":
            score = label
        else:
            vector = embed_frames(load_media(media)) if media else embed_clip_text(query)
            score = (1 - LABEL_WEIGHT) * self._scores(self.clip, vector) + LABEL_WEIGHT * label
        # Stable sort: clips of one video tie in the text-only run and keep time order.
        order = np.argsort(-score.round(6), kind="stable")[:k]
        return [{**self.items[j], "score": float(score[j])} for j in order]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["build", "search"])
    p.add_argument("query", nargs="?", default="")
    p.add_argument("--media")
    p.add_argument("--variant", default="multimodal", choices=["multimodal", "text_only"])
    a = p.parse_args()
    if a.command == "build":
        build()
    else:
        for r in VideoRetriever().search(a.query, a.media, variant=a.variant):
            print(f"{r['score']:.3f}  [{r['id']}]  {r['label']}")
