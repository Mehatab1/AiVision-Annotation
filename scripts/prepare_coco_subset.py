"""
Build a reproducible test set from COCO val2017.

    python scripts/prepare_coco_subset.py                    # 500 images, seed 42
    python scripts/prepare_coco_subset.py --num-images 5000  # all of val2017

The pretrained YOLO11n weights were trained on COCO train2017, so
val2017 is unseen data with professional labels for the same 80
classes. A fixed seed always selects the same images.

Output in data/eval/coco_val2017_<n>_seed<seed>/:
    images/          the sampled images
    instances.json   COCO ground truth for those images
    manifest.json    source URLs, seed, image ids and SHA-256 checksums
"""

import argparse
import hashlib
import json
import random
import sys
import urllib.request
import zipfile

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANNOTATIONS_MEMBER = "annotations/instances_val2017.json"
EVAL_DIR = PROJECT_DIR / "data" / "eval"


def sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)

    return digest.hexdigest()


def download(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")

    with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as file:
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        last_report = -1

        for chunk in iter(lambda: response.read(1 << 20), b""):
            file.write(chunk)
            done += len(chunk)

            if total:
                percent = int(done * 100 / total) // 10 * 10

                if percent != last_report:
                    print(f"  {target.name}: {percent}%", flush=True)
                    last_report = percent

    partial.rename(target)


def load_val_annotations(cache_dir):
    json_path = cache_dir / "instances_val2017.json"

    if not json_path.exists():
        zip_path = cache_dir / "annotations_trainval2017.zip"

        if not zip_path.exists():
            print(f"Downloading {ANNOTATIONS_URL} (about 250 MB, once)")
            download(ANNOTATIONS_URL, zip_path)

        with zipfile.ZipFile(zip_path) as archive:
            json_path.write_bytes(archive.read(ANNOTATIONS_MEMBER))

    return json_path, json.loads(json_path.read_text())


def fetch_image(image, images_dir):
    target = images_dir / image["file_name"]

    if not target.exists():
        download(image["coco_url"], target)

    return image["file_name"], sha256(target)


def main():
    parser = argparse.ArgumentParser(description="Build a COCO val2017 test subset.")
    parser.add_argument("--num-images", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    cache_dir = EVAL_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    json_path, coco = load_val_annotations(cache_dir)

    all_ids = sorted(image["id"] for image in coco["images"])

    if not 0 < args.num_images <= len(all_ids):
        sys.exit(f"--num-images must be between 1 and {len(all_ids)}")

    chosen = set(random.Random(args.seed).sample(all_ids, args.num_images))

    out_dir = EVAL_DIR / f"coco_val2017_{args.num_images}_seed{args.seed}"
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        (image for image in coco["images"] if image["id"] in chosen),
        key=lambda image: image["id"],
    )
    annotations = [a for a in coco["annotations"] if a["image_id"] in chosen]

    print(f"Fetching {len(images)} images into {images_dir}")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        checksums = dict(pool.map(lambda image: fetch_image(image, images_dir), images))

    subset = {
        "info": {
            **coco.get("info", {}),
            "description": f"COCO val2017 subset: {args.num_images} images, seed {args.seed}",
        },
        "licenses": coco.get("licenses", []),
        "images": images,
        "annotations": annotations,
        "categories": coco["categories"],
    }

    (out_dir / "instances.json").write_text(json.dumps(subset))

    manifest = {
        "source_annotations": ANNOTATIONS_URL,
        "source_annotations_member": ANNOTATIONS_MEMBER,
        "source_annotations_sha256": sha256(json_path),
        "seed": args.seed,
        "num_images": args.num_images,
        "num_annotations": len(annotations),
        "image_ids": sorted(chosen),
        "image_sha256": checksums,
    }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(
        f"Done: {len(images)} images, {len(annotations)} boxes "
        f"({sum(a.get('iscrowd', 0) for a in annotations)} crowd) in {out_dir}"
    )


if __name__ == "__main__":
    main()
