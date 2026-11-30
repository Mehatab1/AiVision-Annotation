"""
Export annotations together with their images in standard formats.

One zip per export:

    <name>/
        images/                 image files (EXIF rotation applied)
        labels/                 YOLO labels, one .txt per image
        annotations.coco.json   COCO object detection format
        data.yaml               YOLO dataset config
        classes.txt             class names in YOLO index order
        README.txt              what was exported

Pixel boxes in the database are (x_min, y_min, x_max, y_max).
COCO uses [x, y, width, height] in pixels; YOLO uses
"class cx cy w h" normalised to 0-1.
"""

import json
import re
import zipfile

from collections import Counter
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

from config import APP_VERSION, EXPORT_DIR
from src.annotation.database import polygon_area
from src.projects import get_project, project_slug
from src.storage import ensure_default_project, get_connection, get_image_path


# Which images go into an export, by annotation status.
EXPORT_SCOPES = {
    # Only images the user marked as fully annotated.
    "completed": ("Completed",),
    # Everything that has been worked on.
    "annotated": ("Completed", "In Progress"),
}

EXIF_ORIENTATION = 0x0112


# Reading the database

def load_export_data(scope="completed", project_id=None):
    """
    Return (images, annotations, classes) for one project and scope.
    project_id None means the default project.
    """

    if scope not in EXPORT_SCOPES:
        raise ValueError(f"Unknown export scope: {scope!r}")

    statuses = EXPORT_SCOPES[scope]
    status_marks = ",".join("?" * len(statuses))

    with get_connection() as connection:
        if project_id is None:
            project_id = ensure_default_project(connection)

        images = [
            dict(row) for row in connection.execute(f"""
                SELECT image_id, original_name, stored_name,
                       width, height, annotation_status
                FROM images
                WHERE project_id = ?
                  AND annotation_status IN ({status_marks})
                ORDER BY created_at, image_id
            """, (project_id, *statuses))
        ]

        annotations = []

        if images:
            image_marks = ",".join("?" * len(images))
            annotations = [
                dict(row) for row in connection.execute(f"""
                    SELECT annotation_id, image_id, class_id,
                           x_min, y_min, x_max, y_max,
                           source, confidence, model_name, polygon
                    FROM annotations
                    WHERE image_id IN ({image_marks})
                    ORDER BY created_at, annotation_id
                """, [image["image_id"] for image in images])
            ]

        # Every label of the project, used or not, so class indices
        # stay the same across exports of the same project.
        classes = [
            dict(row) for row in connection.execute("""
                SELECT class_id, name
                FROM annotation_classes
                WHERE project_id = ?
                ORDER BY class_id
            """, (project_id,))
        ]

    return images, annotations, classes


def count_export(scope="completed", project_id=None):
    """Image and box counts for a scope, for previews in the UI."""

    images, annotations, _ = load_export_data(scope, project_id)
    return len(images), len(annotations)


# Format builders (pure functions)

def _safe_stem(name):
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem).strip("._")
    return stem or "image"


def export_file_names(images):
    """
    Readable, unique file names: the original name, with _2, _3 ...
    added when two uploads share a name. The extension follows the
    stored file, which reflects the real image format.
    """

    used = set()
    names = {}

    for image in images:
        stem = _safe_stem(image["original_name"])
        extension = Path(image["stored_name"]).suffix.lower()

        candidate = f"{stem}{extension}"
        counter = 2

        while candidate.lower() in used:
            candidate = f"{stem}_{counter}{extension}"
            counter += 1

        used.add(candidate.lower())
        names[image["image_id"]] = candidate

    return names


def build_coco(images, annotations, classes, file_names, created_at=None,
               project_name=None):
    """COCO object detection dictionary."""

    image_ids = {
        image["image_id"]: index
        for index, image in enumerate(images, start=1)
    }

    coco_images = [
        {
            "id": image_ids[image["image_id"]],
            "file_name": file_names[image["image_id"]],
            "width": int(image["width"]),
            "height": int(image["height"]),
        }
        for image in images
    ]

    coco_annotations = []

    for index, annotation in enumerate(annotations, start=1):
        x = float(annotation["x_min"])
        y = float(annotation["y_min"])
        width = float(annotation["x_max"]) - x
        height = float(annotation["y_max"]) - y

        polygon = annotation.get("polygon")

        if isinstance(polygon, str):
            polygon = json.loads(polygon)

        item = {
            "id": index,
            "image_id": image_ids[annotation["image_id"]],
            "category_id": int(annotation["class_id"]),
            "bbox": [round(x, 2), round(y, 2), round(width, 2), round(height, 2)],
            "area": round(polygon_area(polygon) if polygon else width * height, 2),
            "iscrowd": 0,
            # Not part of the COCO spec; standard tools ignore it.
            "attributes": {
                "source": annotation.get("source") or "manual",
                "confidence": annotation.get("confidence"),
                "model_name": annotation.get("model_name"),
            },
        }

        # Outlines in COCO polygon format: one flat list [x1, y1, x2, y2, ...].
        if polygon:
            item["segmentation"] = [[coord for point in polygon for coord in point]]

        coco_annotations.append(item)

    categories = [
        {"id": int(item["class_id"]), "name": item["name"], "supercategory": "object"}
        for item in classes
    ]

    return {
        "info": {
            "description": (
                f"{project_name}, exported from VisionLab"
                if project_name else "Exported from VisionLab AI-assisted annotation"
            ),
            "version": APP_VERSION,
            "date_created": created_at or datetime.now(timezone.utc).isoformat(),
        },
        "licenses": [],
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": categories,
    }


def yolo_label_lines(annotations, width, height, class_index):
    """YOLO lines 'class cx cy w h', normalised by image size."""

    lines = []

    for annotation in annotations:
        x_min = float(annotation["x_min"])
        y_min = float(annotation["y_min"])
        x_max = float(annotation["x_max"])
        y_max = float(annotation["y_max"])

        cx = (x_min + x_max) / 2 / width
        cy = (y_min + y_max) / 2 / height
        box_w = (x_max - x_min) / width
        box_h = (y_max - y_min) / height

        lines.append(
            f"{class_index[annotation['class_id']]} "
            f"{cx:.6f} {cy:.6f} {box_w:.6f} {box_h:.6f}"
        )

    return lines


def build_yolo_yaml(class_names):
    """
    Ultralytics dataset config. 'path' is omitted so it resolves to the
    folder containing data.yaml. There is no train/val split: both point
    at the same images.
    """

    lines = [
        "# YOLO dataset exported from VisionLab",
        "# No split was made; train and val use the same images.",
        "train: images",
        "val: images",
        "names:",
    ]

    for index, name in enumerate(class_names):
        lines.append(f"  {index}: {json.dumps(name)}")

    return "\n".join(lines) + "\n"


def upright_image_bytes(path):
    """
    The image bytes with EXIF rotation applied. Box coordinates are
    stored for the upright image, so a rotated file would not match
    its labels in tools that ignore EXIF. Files without rotation are
    copied unchanged.
    """

    data = Path(path).read_bytes()

    with Image.open(BytesIO(data)) as image:
        orientation = image.getexif().get(EXIF_ORIENTATION, 1)

        if orientation in (None, 1):
            return data

        image_format = image.format
        upright = ImageOps.exif_transpose(image)

        if image_format == "JPEG" and upright.mode not in ("RGB", "L"):
            upright = upright.convert("RGB")

        buffer = BytesIO()
        save_options = {"quality": 95} if image_format == "JPEG" else {}
        upright.save(buffer, format=image_format, **save_options)

        return buffer.getvalue()


# Writing the export

def export_dataset(scope="completed", out_dir=None, now=None, project_id=None):
    """
    Write a zip export of one project (the default project if None)
    and return (zip_path, summary).

    summary holds counts so callers can report what was exported.
    """

    out_dir = Path(out_dir or EXPORT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    if project_id is None:
        with get_connection() as connection:
            project_id = ensure_default_project(connection)

    project = get_project(project_id)

    if project is None:
        raise ValueError("Project not found.")

    now = now or datetime.now(timezone.utc)
    export_name = (
        f"visionlab_{project_slug(project['name'])}_{scope}_"
        f"{now.strftime('%Y%m%d-%H%M%S')}"
    )
    zip_path = out_dir / f"{export_name}.zip"

    images, annotations, classes = load_export_data(scope, project_id)

    if not images:
        raise ValueError(
            "Nothing to export: no images match this scope. "
            "Mark images as completed, or export all annotated images."
        )

    file_names = export_file_names(images)
    class_index = {item["class_id"]: index for index, item in enumerate(classes)}
    class_names = [item["name"] for item in classes]

    by_image = {image["image_id"]: [] for image in images}

    for annotation in annotations:
        by_image[annotation["image_id"]].append(annotation)

    coco = build_coco(
        images, annotations, classes, file_names, created_at=now.isoformat(),
        project_name=project["name"],
    )

    source_counts = Counter(a.get("source") or "manual" for a in annotations)
    class_counts = Counter(annotation["class_id"] for annotation in annotations)
    empty_images = sum(1 for boxes in by_image.values() if not boxes)

    summary = {
        "name": export_name,
        "project": project["name"],
        "scope": scope,
        "images": len(images),
        "annotations": len(annotations),
        "classes": len(classes),
        "empty_images": empty_images,
        "by_source": dict(sorted(source_counts.items())),
        "by_class": {
            item["name"]: class_counts.get(item["class_id"], 0) for item in classes
        },
    }

    root = export_name

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:

        for image in images:
            file_name = file_names[image["image_id"]]

            archive.writestr(
                f"{root}/images/{file_name}",
                upright_image_bytes(get_image_path(image["stored_name"])),
            )

            lines = yolo_label_lines(
                by_image[image["image_id"]],
                image["width"],
                image["height"],
                class_index,
            )

            # An empty file marks an image with no objects.
            archive.writestr(
                f"{root}/labels/{Path(file_name).stem}.txt",
                "\n".join(lines) + ("\n" if lines else ""),
            )

        archive.writestr(
            f"{root}/annotations.coco.json", json.dumps(coco, indent=2)
        )
        archive.writestr(f"{root}/data.yaml", build_yolo_yaml(class_names))
        archive.writestr(f"{root}/classes.txt", "\n".join(class_names) + "\n")
        archive.writestr(f"{root}/README.txt", _readme(summary, now))

    return zip_path, summary


def _readme(summary, now):
    by_source = ", ".join(
        f"{count} {source}" for source, count in summary["by_source"].items()
    ) or "none"

    by_class = "\n".join(
        f"  {name}: {count}" for name, count in summary["by_class"].items()
    )

    return f"""VisionLab dataset export
Project: {summary['project']}
Created: {now.isoformat()}
Scope:   {summary['scope']} ({', '.join(EXPORT_SCOPES[summary['scope']])} images)

Images:       {summary['images']} ({summary['empty_images']} with no objects)
Boxes:        {summary['annotations']} ({by_source})
Classes:      {summary['classes']}
{by_class}

Contents
  images/                 original image files (TIFF and 16-bit kept as uploaded),
                          EXIF rotation applied
  annotations.coco.json   COCO detection format; bbox = [x, y, width, height] in pixels;
                          drawn outlines also as "segmentation" polygons
  labels/                 YOLO format; "class cx cy w h", normalised 0-1
  data.yaml, classes.txt  YOLO config; class index = line in classes.txt

Box source (COCO "attributes.source"):
  manual        drawn by a person
  ai            model suggestion accepted unchanged
  ai_corrected  model suggestion moved, resized or relabelled before saving
"""
