
from pathlib import Path
import zipfile
import gdown

FILE_ID = "1TfYxjFc90L0bwGCKwJMCt5oK7Smi8qip"

ROOT = Path(__file__).resolve().parent
ZIP_PATH = ROOT / "data_images.zip"
IMAGE_DIR = ROOT / "data" / "images"

def main():
    print("Downloading indexed images...")

    downloaded = gdown.download(
        id=FILE_ID,
        output=str(ZIP_PATH),
        quiet=False
    )

    if not downloaded or not ZIP_PATH.exists():
        raise RuntimeError("Download failed. Check Google Drive sharing.")

    print("Download complete. Extracting...")

    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        archive.extractall(ROOT)

    if not IMAGE_DIR.exists():
        raise RuntimeError("data/images folder not found after extraction.")

    count = len(list(IMAGE_DIR.glob("*.jpg")))

    print(f"JPG images found: {count}")

    if count == 10662:
        print("SUCCESS: All 10,662 images are available!")
    else:
        print("WARNING: Expected 10,662 images. Please check the ZIP.")

if __name__ == "__main__":
    main()
