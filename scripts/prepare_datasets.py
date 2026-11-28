"""
Download small public datasets from domains COCO does not cover and
convert them to COCO format, for testing how well the AI suggestions
generalise to new image types and new classes.

    python scripts/prepare_datasets.py                 # all datasets
    python scripts/prepare_datasets.py bccd signature  # some

Each dataset becomes

    data/eval/<name>/test/instances.json + images/        evaluated images
    data/eval/<name>/reference/instances.json + images/   pool for example boxes
    data/eval/<name>/manifest.json                        source, checksums, counts

The test split is the dataset's own validation or test split (at most
MAX_TEST_IMAGES, chosen with a fixed seed); the reference split is its
training split, so example boxes never come from evaluated images.
Downloads are checked against SHA-256 sums and cached in
data/eval/_downloads/.
"""

import hashlib
import io
import json
import random
import shutil
import sys
import urllib.request
import zipfile

from pathlib import Path, PurePosixPath

from PIL import Image, ImageOps

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.evaluation.datasets import build_coco, voc_boxes, yolo_boxes  # noqa: E402

EVAL_DIR = PROJECT_DIR / "data" / "eval"
DOWNLOAD_DIR = EVAL_DIR / "_downloads"

MAX_TEST_IMAGES = 100
SEED = 42

ULTRALYTICS = "https://github.com/ultralytics/assets/releases/download/v0.0.0"
BCCD_COMMIT = "d272fb14cdff6e473fafeeeba32aba5f560e9e43"
TOMATO_REVISION = "91481266b3674f4eec31e72310888321d0e102f2"

# domain, source, licence notes, splits, and an optional plain-English
# description per class (what a user might type as the AI description).
DATASETS = {
    "bccd": {
        "title": "BCCD blood cells",
        "domain": "medical microscopy",
        "url": f"https://github.com/Shenggan/BCCD_Dataset/archive/{BCCD_COMMIT}.zip",
        "sha256": "e2ed144a0a2c6dbe351f3ddb09fb8ff2c9ad4f947bdf42b6a52dd4f38a996ba9",
        "format": "voc",
        "root": f"BCCD_Dataset-{BCCD_COMMIT}/BCCD",
        "names": ["RBC", "WBC", "Platelets"],
        "test": "test",
        "reference": "train",
        "descriptions": {
            "RBC": "red blood cell",
            "WBC": "white blood cell",
            "Platelets": "platelet",
        },
        "licence": "MIT (Shenggan/BCCD_Dataset)",
    },
    "brain-tumor": {
        "title": "Brain tumour MRI",
        "domain": "medical imaging (MRI, greyscale)",
        "url": f"{ULTRALYTICS}/brain-tumor.zip",
        "sha256": "25befcebdcc3edd223bc9f650d96446a3aca6f7e31e5f90542c1fc83d137da68",
        "format": "yolo",
        "names": ["tumor"],
        "test": "val",
        "reference": "train",
        "descriptions": {"tumor": "brain tumor"},
        "licence": "AGPL-3.0 (Ultralytics dataset)",
    },
    "signature": {
        "title": "Signatures in documents",
        "domain": "scanned documents",
        "url": f"{ULTRALYTICS}/signature.zip",
        "sha256": "6d7bfafd89bcfffb2fdf21f79df16e1988e30f5aa006b0a27d39b51f3bcae171",
        "format": "yolo",
        "names": ["signature"],
        "test": "val",
        "reference": "train",
        "descriptions": {"signature": "handwritten signature"},
        "licence": "AGPL-3.0 (Ultralytics dataset)",
    },
    "medical-pills": {
        "title": "Medical pills",
        "domain": "products / pharmaceutical",
        "url": f"{ULTRALYTICS}/medical-pills.zip",
        "sha256": "3a15abc491af0e91a835a01bca1e437e3818bf957aab26aba19176db6495ceb5",
        "format": "yolo",
        "names": ["pill"],
        "test": "val",
        "reference": "train",
        "descriptions": {},
        "licence": "AGPL-3.0 (Ultralytics dataset)",
    },
    "african-wildlife": {
        "title": "African wildlife",
        "domain": "animals (2 of 4 classes not in COCO)",
        "url": f"{ULTRALYTICS}/african-wildlife.zip",
        "sha256": "6b97a768bd8c89a4ac6f1fd72549a5af805f68568d8846fd0fe68e30c0040061",
        "format": "yolo",
        "names": ["buffalo", "elephant", "rhino", "zebra"],
        "test": "test",
        "reference": "train",
        "descriptions": {"buffalo": "african buffalo"},
        "licence": "AGPL-3.0 (Ultralytics dataset)",
    },
    # Fruit quality: the "Tomato Defects" part of a merged tomato dataset
    # (~400 MB zip; only this part is used). Roboflow folder layout.
    "tomato-quality": {
        "title": "Tomato ripeness and rot",
        "domain": "food quality (fruit ripeness, rot)",
        "url": (
            "https://huggingface.co/datasets/ParsaVictor/tomato-ripeness-detection/"
            f"resolve/{TOMATO_REVISION}/tomato_unified_detection.zip"
        ),
        "sha256": "a2db36336cd2bd6ed298f41756659d75419b1e21409d89583a8f19f62ebdcbd4",
        "format": "yolo",
        "images_dir": "unified/u_defects/{split}/images",
        "labels_dir": "unified/u_defects/{split}/labels",
        "names": ["raw", "half_ripe", "ripe", "rotten"],
        "test": "test",
        "reference": "train",
        "descriptions": {
            "raw": "unripe green tomato",
            "half_ripe": "half-ripe tomato",
            "ripe": "ripe red tomato",
            "rotten": "rotten tomato",
        },
        "licence": (
            "CC BY 4.0 (Tomato Defects, Roboflow Universe "
            "universitas-hasanuddin-lq2k8/tomato-defects-80syu, "
            "via ParsaVictor/tomato-ripeness-detection)"
        ),
    },
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)

    return digest.hexdigest()


def download(name, spec):
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = DOWNLOAD_DIR / f"{name}.zip"

    if not path.exists() or _sha256_file(path) != spec["sha256"]:
        print(f"download  {spec['url']}")
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(spec["url"], partial)

        actual = _sha256_file(partial)

        if actual != spec["sha256"]:
            partial.unlink()
            sys.exit(f"Checksum mismatch for {name}: expected {spec['sha256']}, got {actual}")

        partial.replace(path)

    return path


def _image_size(data):
    with Image.open(io.BytesIO(data)) as image:
        return ImageOps.exif_transpose(image).size


def read_yolo(archive, spec, split):
    """[(file_name, bytes, width, height, boxes)] for one YOLO split.

    Folders default to the Ultralytics layout (images/<split>,
    labels/<split>); a dataset can set images_dir / labels_dir, e.g. the
    Roboflow layout <split>/images.
    """

    images_dir = spec.get("images_dir", "images/{split}").format(split=split)
    labels_dir = spec.get("labels_dir", "labels/{split}").format(split=split)

    names = archive.namelist()
    images = sorted(
        n for n in names
        if PurePosixPath(n).parent == PurePosixPath(images_dir)
        and PurePosixPath(n).suffix.lower() in IMAGE_SUFFIXES
    )

    entries = []
    skipped = 0

    for image_name in images:
        data = archive.read(image_name)
        width, height = _image_size(data)
        label_name = f"{labels_dir}/{PurePosixPath(image_name).stem}.txt"
        text = archive.read(label_name).decode() if label_name in names else ""
        boxes, bad = yolo_boxes(text, width, height)
        skipped += bad
        entries.append((PurePosixPath(image_name).name, data, width, height, boxes))

    return entries, skipped


def read_voc(archive, spec, split):
    """[(file_name, bytes, width, height, boxes)] for one VOC split."""

    root = spec["root"]
    ids = archive.read(f"{root}/ImageSets/Main/{split}.txt").decode().split()
    index = {name: i for i, name in enumerate(spec["names"])}

    entries = []
    skipped = 0

    for image_id in ids:
        data = archive.read(f"{root}/JPEGImages/{image_id}.jpg")
        width, height = _image_size(data)
        _, boxes, bad = voc_boxes(archive.read(f"{root}/Annotations/{image_id}.xml"), width, height)
        skipped += bad

        known = [(index[name], *box) for name, *box in boxes if name in index]
        skipped += len(boxes) - len(known)
        entries.append((f"{image_id}.jpg", data, width, height, known))

    return entries, skipped


def write_split(out_dir, entries, spec, description):
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    for file_name, data, _, _, _ in entries:
        (images_dir / file_name).write_bytes(data)

    coco = build_coco(
        [(file_name, width, height, boxes) for file_name, _, width, height, boxes in entries],
        spec["names"],
        description,
    )
    gt_path = out_dir / "instances.json"
    gt_path.write_text(json.dumps(coco))

    return {
        "images": len(coco["images"]),
        "objects": len(coco["annotations"]),
        "instances_sha256": _sha256_file(gt_path),
    }


def prepare(name):
    spec = DATASETS[name]
    zip_path = download(name, spec)
    reader = read_voc if spec["format"] == "voc" else read_yolo

    with zipfile.ZipFile(zip_path) as archive:
        test, test_skipped = reader(archive, spec, spec["test"])
        reference, reference_skipped = reader(archive, spec, spec["reference"])

    # Images without objects stay in, so false positives on them count.
    rng = random.Random(SEED)

    if len(test) > MAX_TEST_IMAGES:
        test = sorted(rng.sample(test, MAX_TEST_IMAGES), key=lambda entry: entry[0])

    out = EVAL_DIR / name

    for split in ("test", "reference"):
        shutil.rmtree(out / split, ignore_errors=True)

    summary = {
        "name": name,
        "title": spec["title"],
        "domain": spec["domain"],
        "source": spec["url"],
        "source_sha256": spec["sha256"],
        "licence": spec["licence"],
        "classes": spec["names"],
        "descriptions": spec["descriptions"],
        "seed": SEED,
        "max_test_images": MAX_TEST_IMAGES,
        "test": {"split": spec["test"], "skipped_boxes": test_skipped,
                 **write_split(out / "test", test, spec, f"{spec['title']} ({spec['test']})")},
        "reference": {"split": spec["reference"], "skipped_boxes": reference_skipped,
                      **write_split(out / "reference", reference, spec,
                                    f"{spec['title']} ({spec['reference']})")},
    }

    (out / "manifest.json").write_text(json.dumps(summary, indent=2))
    print(
        f"ok        {name}: test {summary['test']['images']} images / "
        f"{summary['test']['objects']} objects, reference {summary['reference']['images']} images"
    )
    return summary


def main():
    names = sys.argv[1:] or list(DATASETS)
    unknown = [name for name in names if name not in DATASETS]

    if unknown:
        sys.exit(f"Unknown dataset(s): {', '.join(unknown)}. Known: {', '.join(DATASETS)}")

    for name in names:
        prepare(name)


if __name__ == "__main__":
    main()
