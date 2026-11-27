"""
Download the model files the app uses into models/ and check them
against known SHA-256 sums.

    python scripts/download_models.py            # everything below
    python scripts/download_models.py yolo11n.pt # one file

yolo11n.pt          5.6 MB   COCO detector (80 fixed classes)
yoloe-26l-seg.pt    79 MB    open-vocabulary detector for your own labels
mobileclip2_b.ts    254 MB   text encoder YOLOE uses to read label names

Files that are already present and correct are skipped.
"""

import hashlib
import sys
import urllib.request

from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

ASSETS = "https://github.com/ultralytics/assets/releases/download"

# name: (url, sha256). The sums are of the files the app and the
# evaluation were tested with.
MODELS = {
    "yolo11n.pt": (
        f"{ASSETS}/v8.3.0/yolo11n.pt",
        "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    ),
    "yoloe-26l-seg.pt": (
        f"{ASSETS}/v8.4.0/yoloe-26l-seg.pt",
        "a612d2d505f24e14d87ec82d688b823b6cb600646664f16125ce6c84ce360da9",
    ),
    "mobileclip2_b.ts": (
        f"{ASSETS}/v8.4.0/mobileclip2_b.ts",
        "35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f",
    ),
}


def sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)

    return digest.hexdigest()


def fetch(name):
    url, expected = MODELS[name]
    target = MODELS_DIR / name

    if target.exists() and sha256(target) == expected:
        print(f"ok        {name}")
        return

    partial = target.with_suffix(target.suffix + ".part")
    print(f"download  {name} from {url}")
    urllib.request.urlretrieve(url, partial)

    actual = sha256(partial)

    if actual != expected:
        partial.unlink()
        sys.exit(f"Checksum mismatch for {name}: expected {expected}, got {actual}")

    partial.replace(target)
    print(f"ok        {name}")


def main():
    names = sys.argv[1:] or list(MODELS)
    unknown = [name for name in names if name not in MODELS]

    if unknown:
        sys.exit(f"Unknown model(s): {', '.join(unknown)}. Known: {', '.join(MODELS)}")

    MODELS_DIR.mkdir(exist_ok=True)

    for name in names:
        fetch(name)


if __name__ == "__main__":
    main()
