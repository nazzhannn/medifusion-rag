"""Small moving previews of every indexed clip, for the demo.

Browsers cannot play the source AVI files, and the videos are not in the repo.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from PIL import Image

DATA = Path(__file__).resolve().parent
OUT = DATA / "previews"
WIDTH, FPS = 288, 2


def save(video_id, items):
    cap = cv2.VideoCapture(str(DATA / "raw" / f"{video_id}.avi"))
    fps, n, frames = cap.get(cv2.CAP_PROP_FPS), 0, [[] for _ in items]
    step = round(fps / FPS)
    while cap.grab():
        if n % step == step // 2:
            for item, kept in zip(items, frames):
                if item["start"] <= n / fps < item["end"]:
                    f = cap.retrieve()[1]
                    f = cv2.resize(f, (WIDTH, round(f.shape[0] * WIDTH / f.shape[1])), interpolation=cv2.INTER_AREA)
                    kept.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        n += 1
    for item, kept in zip(items, frames):
        kept[0].save(OUT / (Path(item["frame"]).stem + ".webp"), save_all=True, append_images=kept[1:],
                     duration=1000 // FPS, loop=0, quality=45)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    videos = {}
    for i in json.loads((DATA / "index/video_items.json").read_text(encoding="utf-8")):
        videos.setdefault(i["video_id"], []).append(i)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(save, videos, videos.values()))
    files = list(OUT.glob("*.webp"))
    print(f"{len(files)} previews, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB")
