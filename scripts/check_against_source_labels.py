"""
Compare the boxes of a project with the original labels of the images.

The Mixed domains images come from Roboflow 100 datasets that have their
own labels (docs/dataset_sources.md lists the source file of each image).
Those labels were not used while annotating; here they serve as a check
of how complete and accurate the boxes of manual and AI-assisted timed
sessions are, and give the time per correct box.

Only classes the project has a label for are compared, and only boxes
whose label the source dataset uses (e.g. "Screw" boxes on gauge images
are counted separately, because the gauge dataset does not label screws).

    python scripts/check_against_source_labels.py --project "Mixed domains"

Needs internet access to huggingface.co once (labels are cached).
"""

import argparse
import re
import sqlite3
import sys
import urllib.request

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DATABASE_PATH, DATA_DIR  # noqa: E402

SOURCES = ROOT / "docs" / "dataset_sources.md"
HF_URL = "https://huggingface.co/datasets/LibreYOLO/{dataset}/resolve/main/{path}"
CACHE = DATA_DIR / "eval" / "cache" / "source_labels"

# Source class names that mean the same as a project label.
SAME_AS = {"gauges": "gauge"}

IOU_THRESHOLD = 0.5


def fetch(dataset, path):
    """Download a file of a source dataset once and keep it in the cache."""

    local = CACHE / dataset / path

    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = urllib.request.urlopen(HF_URL.format(dataset=dataset, path=path)).read()
        except Exception:
            data = b""  # an image without objects has no label file
        local.write_bytes(data)

    return local.read_text()


def read_sources():
    """{file name: (dataset, original image path)} from dataset_sources.md."""

    sources = {}

    for line in SOURCES.read_text().splitlines():
        match = re.match(r"\| (\S+\.jpg) \| (\S+) \| `(\S+)` \|", line)
        if match:
            sources[match[1]] = (match[2], match[3])

    return sources


def class_name(name):
    name = name.lower()
    return SAME_AS.get(name, name)


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union else 0.0


def count_matches(boxes, references):
    """Boxes that overlap an unused reference of the same class (IoU >= 0.5)."""

    used = set()
    matches = 0

    for name, box in boxes:
        best, best_index = IOU_THRESHOLD, None

        for index, (ref_name, ref_box) in enumerate(references):
            if index in used or ref_name != name:
                continue
            overlap = iou(box, ref_box)
            if overlap >= best:
                best, best_index = overlap, index

        if best_index is not None:
            used.add(best_index)
            matches += 1

    return matches


def reference_boxes(dataset, image_path, width, height, project_labels):
    names = yaml.safe_load(fetch(dataset, "data.yaml"))["names"]
    label_path = image_path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    boxes = []

    for line in fetch(dataset, label_path).splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        name = class_name(names[int(parts[0])])
        cx, cy, w, h = (float(value) for value in parts[1:5])
        if name in project_labels:
            boxes.append((name, [(cx - w / 2) * width, (cy - h / 2) * height,
                                 (cx + w / 2) * width, (cy + h / 2) * height]))

    return boxes, {class_name(name) for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--project", default="Mixed domains")
    parser.add_argument("--database", default=str(DATABASE_PATH))
    parser.add_argument("--out", default=None, help="Markdown file to write")
    args = parser.parse_args()

    connection = sqlite3.connect(args.database)
    connection.row_factory = sqlite3.Row

    project_id = connection.execute(
        "SELECT project_id FROM projects WHERE name = ?", (args.project,)
    ).fetchone()[0]
    project_labels = {
        class_name(row["name"]) for row in connection.execute(
            "SELECT name FROM annotation_classes WHERE project_id = ?", (project_id,))
    }

    sessions = {}
    for row in connection.execute("""
        SELECT s.image_id, s.mode, s.duration_seconds
        FROM annotation_sessions s JOIN images i USING (image_id)
        WHERE i.project_id = ? AND s.ended_at IS NOT NULL
        ORDER BY s.started_at
    """, (project_id,)):
        sessions[row["image_id"]] = row  # the last session of an image counts

    sources = read_sources()
    totals = {mode: dict(images=0, seconds=0.0, references=0, boxes=0, correct=0, other=0)
              for mode in ("manual", "ai_assisted")}

    for image in connection.execute(
        "SELECT * FROM images WHERE project_id = ? AND annotation_status = 'Completed'",
        (project_id,)
    ):
        session = sessions.get(image["image_id"])
        if session is None or image["original_name"] not in sources:
            continue

        dataset, image_path = sources[image["original_name"]]
        references, source_classes = reference_boxes(
            dataset, image_path, image["width"], image["height"], project_labels)

        boxes = [
            (class_name(row["name"]), [row["x_min"], row["y_min"], row["x_max"], row["y_max"]])
            for row in connection.execute("""
                SELECT c.name, a.x_min, a.y_min, a.x_max, a.y_max
                FROM annotations a JOIN annotation_classes c USING (class_id)
                WHERE a.image_id = ?
            """, (image["image_id"],))
        ]
        comparable = [box for box in boxes if box[0] in source_classes]

        total = totals[session["mode"]]
        total["images"] += 1
        total["seconds"] += session["duration_seconds"]
        total["references"] += len(references)
        total["boxes"] += len(comparable)
        total["other"] += len(boxes) - len(comparable)
        total["correct"] += count_matches(comparable, references)

    lines = [
        f"# Timed-session boxes compared with the source labels ({args.project})",
        "",
        "Boxes match a source label of the same class at IoU >= 0.5. Only classes",
        "the project and the source dataset share are compared.",
        "",
        "| | Manual | AI-assisted |",
        "|---|---|---|",
    ]

    def row(label, key, digits=None):
        values = []
        for mode in ("manual", "ai_assisted"):
            value = key(totals[mode])
            values.append("–" if value is None else (f"{value:.{digits}f}" if digits is not None else str(value)))
        lines.append(f"| {label} | {values[0]} | {values[1]} |")

    row("Images", lambda t: t["images"])
    row("Source labels", lambda t: t["references"])
    row("Boxes compared", lambda t: t["boxes"])
    row("Matching boxes", lambda t: t["correct"])
    row("Recall (source labels found)", lambda t: t["correct"] / t["references"] if t["references"] else None, 2)
    row("Precision (boxes that match)", lambda t: t["correct"] / t["boxes"] if t["boxes"] else None, 2)
    row("Boxes with labels the source does not use", lambda t: t["other"])
    row("Seconds per matching box", lambda t: t["seconds"] / t["correct"] if t["correct"] else None, 1)

    manual, assisted = totals["manual"], totals["ai_assisted"]
    if manual["correct"] and assisted["correct"]:
        change = (assisted["seconds"] / assisted["correct"]) / (manual["seconds"] / manual["correct"]) - 1
        lines += ["", f"Time per matching box, AI-assisted vs manual: {change:+.0%}."]

    text = "\n".join(lines) + "\n"
    print(text)

    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
