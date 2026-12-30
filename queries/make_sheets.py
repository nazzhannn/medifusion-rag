"""Contact sheets for labelling: one row per 10 s clip, five frames each, with its clip ID."""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from video_pipeline import clip_id, decode_videos

W, H = 240, 190


def main():
    out = ROOT / "queries/sheets"
    out.mkdir(exist_ok=True)
    def sheet_path(row):
        return out / f"{row['group']}__{row['video_id']}.jpg"

    todo = [r for r in csv.DictReader(open(ROOT / "data/selected_videos.csv", encoding="utf-8"))
            if (ROOT / "data/raw" / f"{r['video_id']}.avi").exists() and not sheet_path(r).exists()]
    for row, clips in decode_videos(todo):
        strips = []
        for start, end, frames in clips:
            strip = np.full((H + 24, W * 5, 3), 255, np.uint8)
            for i, f in enumerate(frames[:5]):
                strip[24:, i * W:(i + 1) * W] = cv2.resize(f, (W, H))[:, :, ::-1]
            cv2.putText(strip, f"{clip_id(row['video_id'], start, end)}  {row['label']}", (6, 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            strips.append(strip)
        cv2.imwrite(str(sheet_path(row)), np.vstack(strips), [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(sheet_path(row).name, len(strips), flush=True)


if __name__ == "__main__":
    main()
