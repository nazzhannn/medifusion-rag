"""Fetch the selected HyperKvasir videos without downloading the 30 GB zip.

The Simula server accepts HTTP range requests, so zipfile can read single
members remotely. Re-running skips videos that are already complete.
"""
import csv
import io
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://datasets.simula.no/downloads/hyper-kvasir/hyper-kvasir-videos.zip"
HERE = Path(__file__).parent
WORKERS = 6


class RemoteFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        head = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + offset
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size or not len(buf):
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206:
                        raise RuntimeError("server ignored the range request")
                    data = r.read()
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch(rows, worker):
    """Each worker opens its own remote zip: a ZipFile handle is not shared safely."""
    z = zipfile.ZipFile(io.BufferedReader(RemoteFile(URL), 8 << 20))
    for row in rows[worker::WORKERS]:
        info = z.getinfo(f"hyper-kvasir-videos/videos/{row['hyperkvasir_id']}.avi")
        out = HERE / "raw" / f"{row['video_id']}.avi"
        if out.exists() and out.stat().st_size == info.file_size:
            continue
        part = out.with_suffix(".part")
        with z.open(info) as src, open(part, "wb") as dst:
            while chunk := src.read(4 << 20):
                dst.write(chunk)
        part.replace(out)
        print(f"{out.name} {info.file_size / 1e6:.0f} MB {row['label']}", flush=True)


def main():
    (HERE / "raw").mkdir(exist_ok=True)
    rows = [r for r in csv.DictReader(open(HERE / "selected_videos.csv", encoding="utf-8"))
            if r["role"] != "duplicate"]
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda w: fetch(rows, w), range(WORKERS)))
    print(f"{len(list((HERE / 'raw').glob('*.avi')))} of {len(rows)} videos ready")


if __name__ == "__main__":
    main()
