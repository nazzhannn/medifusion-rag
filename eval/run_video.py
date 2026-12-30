"""Run every video query twice (multimodal, text-only) and keep one row per answer.

--retrieval-only skips the two Ollama models, for a quick check without a GPU.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import generate
from video_pipeline import FRAMES, VideoRetriever, load_media


def still(media):
    """The generator takes images, so a query clip is shown as its middle frame."""
    if media is None or media.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        return media
    from PIL import Image
    frames = load_media(media)
    out = FRAMES / f"query_{media.stem}.jpg"
    Image.fromarray(frames[len(frames) // 2]).save(out)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--retrieval-only", action="store_true")
    a = p.parse_args()
    queries = pd.read_csv(ROOT / "queries/video_owner.csv", dtype=str).fillna("")
    retriever = VideoRetriever()
    retriever.search("warm up")
    rows, found = [], []
    for q in queries.itertuples():
        media = ROOT / "data/queries" / q.query_media if q.query_media else None
        for variant in ("multimodal", "text_only"):
            multimodal = variant == "multimodal"
            t = time.perf_counter()
            items = retriever.search(q.query, media if multimodal else None, variant=variant)
            text = ""
            if not a.retrieval_only:
                frames = [ROOT / i["frame"] for i in items[:generate.TOP_ITEMS]] if multimodal else []
                text = generate.answer(q.query, items, frames, still(media) if multimodal else None)
            ms = round((time.perf_counter() - t) * 1000)
            found.append(items)
            rows.append({"query_id": q.query_id, "owner": q.owner, "variant": variant,
                         "query": q.query, "query_media": q.query_media, "cross_modal": q.cross_modal,
                         "relevant_ids": q.relevant_ids,
                         "retrieved": ", ".join(i["id"] for i in items),
                         "retrieved_labels": " | ".join(i["label"] for i in items),
                         "answer": text, "judge": None, "human": None, "latency_ms": ms})
            print(q.query_id, variant, ms, "ms", flush=True)
    # The judge runs last so both models never share the GPU.
    if not a.retrieval_only:
        for row, items in zip(rows, found):
            row["judge"] = generate.judge(items, row["answer"])
    name = "video_retrieval_check.csv" if a.retrieval_only else "video_outputs.csv"
    out = ROOT / "eval" / name
    if out.exists() and not a.retrieval_only and pd.read_csv(out).human.notna().any():
        out.replace(out.with_name("video_outputs_previous.csv"))
        print("kept your earlier human scores in video_outputs_previous.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
