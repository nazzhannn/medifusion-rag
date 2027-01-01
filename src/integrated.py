"""All modalities in one search: each index is searched, then the results are merged by rank."""
import importlib
import tempfile
from pathlib import Path

import generate
from video_pipeline import INDEX, ROOT, load_media

MODALITIES = {"TEXT": ("text", "TextRetriever"), "IMAGE": ("image", "ImageRetriever"),
              "VIDEO": ("video", "VideoRetriever")}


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
        # Ranks, not scores: about 1,000 images share one label and tie, which would fill or empty the whole list.
        ranked = [(n, item) for r in self.retrievers.values()
                  for n, item in enumerate(r.search(query, media, k=k, variant=variant))]
        return [item for n, item in sorted(ranked, key=lambda x: (x[0], -x[1]["score"]))[:k]]

    def answer(self, query, items, media=None, variant="multimodal"):
        if variant == "text_only":
            return generate.answer(query, items)
        frames = [ROOT / i["frame"] for i in items if i.get("frame") and (ROOT / i["frame"]).exists()]
        return generate.answer(query, items, frames, query_still(media))
