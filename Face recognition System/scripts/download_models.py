"""Download the two official dlib model files required by this project."""
from __future__ import annotations

import bz2
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import config  # noqa: E402

MODELS = {
    "shape_predictor_5_face_landmarks.dat": "https://dlib.net/files/shape_predictor_5_face_landmarks.dat.bz2",
    "dlib_face_recognition_resnet_model_v1.dat": "https://dlib.net/files/dlib_face_recognition_resnet_model_v1.dat.bz2",
}


def download_model(filename: str, url: str) -> None:
    destination = config.MODELS_DIR / filename
    if destination.is_file() and destination.stat().st_size > 0:
        print(f"Already present: {destination}")
        return
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    compressed_path = destination.with_suffix(destination.suffix + ".bz2.part")
    try:
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, compressed_path)
        with bz2.open(compressed_path, "rb") as source, destination.open("wb") as target:
            while chunk := source.read(1024 * 1024):
                target.write(chunk)
        print(f"Saved: {destination}")
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        compressed_path.unlink(missing_ok=True)


def main() -> None:
    for filename, url in MODELS.items():
        download_model(filename, url)
    print("Model download complete.")


if __name__ == "__main__":
    main()
