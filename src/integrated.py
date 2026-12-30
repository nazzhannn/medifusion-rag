"""All modalities in one search: each index is searched, scores are normalised, the best items are merged."""
import importlib
import tempfile
from pathlib import Path

import generate
from video_pipeline import INDEX, ROOT, load_media

MODALITIES = {"TEXT": ("text", "TextRetriever"), "IMAGE": ("image", "ImageRetriever"),
              "VIDEO": ("video", "VideoRetriever")}
CANDIDATES = 50  # taken from each index before scores are normalised


def normalise(items):
    """Min-max over the candidates, so scores from different indexes can be compared."""
    s = [i["score"] for i in items]
    low, span = min(s), max(max(s) - min(s), 1e-9)
    out, last = [], 1.0
    for i in items:
        # Never above the item before it, so near-ties keep the retriever's own order.
        last = min(last, (i["score"] - low) / span)
        out.append({**i, "score": last})
    return out


def query_still(media):
    """The generator takes images, so a query clip is shown as its middle frame."""
    if media is None or Path(media).suffix.lower() in {".jpg", ".jpeg", ".png"}:
        return media
    from PIL import Image
    frames = load_media(media)
    out = Path(tempfile.mkdtemp()) / "query.jpg"
    Image.fromarray(frames[len(frames) // 2]).save(out)
    return out


class MediFusion:
    def __init__(self):
        # A modality joins as soon as its item list is in data/index.
        self.retrievers = {}
        for kind, (name, cls) in MODALITIES.items():
            if (INDEX / f"{name}_items.json").exists():
                self.retrievers[kind] = getattr(importlib.import_module(f"{name}_pipeline"), cls)()

    def search(self, query, media=None, k=generate.TOP_ITEMS, variant="multimodal"):
        media = media if variant == "multimodal" else None
        found = []
        for retriever in self.retrievers.values():
            items = retriever.search(query, media, k=CANDIDATES, variant=variant)
            found += normalise(items) if items else []
        return sorted(found, key=lambda i: -i["score"])[:k]

    def answer(self, query, items, media=None, variant="multimodal"):
        if variant == "text_only":
            return generate.answer(query, items)
        frames = [ROOT / i["frame"] for i in items if i.get("frame")]
        return generate.answer(query, items, frames, query_still(media))
