"""
Convert public detection datasets into the COCO format the evaluation
reads. Pure functions; scripts/prepare_datasets.py does the downloads.

Supported inputs:
    YOLO   one .txt per image, "class cx cy w h" normalised to 0-1
           (polygon lines "class x1 y1 x2 y2 ..." become their bounding box)
    VOC    one .xml per image with <object><name> and <bndbox>
"""

import xml.etree.ElementTree as ET

# Boxes narrower or lower than this (pixels) after clipping are dropped
# as annotation errors.
MIN_BOX_SIDE = 1.0


def _clip_box(x_min, y_min, x_max, y_max, width, height):
    x_min, x_max = sorted((max(0.0, min(width, x_min)), max(0.0, min(width, x_max))))
    y_min, y_max = sorted((max(0.0, min(height, y_min)), max(0.0, min(height, y_max))))

    if x_max - x_min < MIN_BOX_SIDE or y_max - y_min < MIN_BOX_SIDE:
        return None

    return x_min, y_min, x_max, y_max


def yolo_boxes(text, width, height):
    """
    Boxes from a YOLO label file as [(class_index, x_min, y_min, x_max, y_max)]
    in pixels. Returns (boxes, skipped_lines).
    """

    boxes = []
    skipped = 0

    for line in text.splitlines():
        parts = line.split()

        if not parts:
            continue

        try:
            class_index = int(float(parts[0]))
            values = [float(v) for v in parts[1:]]
        except ValueError:
            skipped += 1
            continue

        if len(values) == 4:
            cx, cy, w, h = values
            corners = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        elif len(values) >= 6 and len(values) % 2 == 0:
            xs, ys = values[0::2], values[1::2]
            corners = (min(xs), min(ys), max(xs), max(ys))
        else:
            skipped += 1
            continue

        box = _clip_box(
            corners[0] * width, corners[1] * height,
            corners[2] * width, corners[3] * height,
            width, height,
        )

        if box is None:
            skipped += 1
            continue

        boxes.append((class_index, *box))

    return boxes, skipped


def voc_boxes(xml_text, width, height):
    """
    Boxes from a Pascal VOC annotation as [(class_name, x_min, y_min, x_max, y_max)],
    clipped to the real image size. Returns (file_name, boxes, skipped).
    """

    root = ET.fromstring(xml_text)
    file_name = (root.findtext("filename") or "").strip()

    boxes = []
    skipped = 0

    for item in root.iter("object"):
        name = (item.findtext("name") or "").strip()
        bndbox = item.find("bndbox")

        try:
            corners = [float(bndbox.findtext(tag)) for tag in ("xmin", "ymin", "xmax", "ymax")]
        except (AttributeError, TypeError, ValueError):
            skipped += 1
            continue

        box = _clip_box(*corners, width, height)

        if not name or box is None:
            skipped += 1
            continue

        boxes.append((name, *box))

    return file_name, boxes, skipped


def build_coco(entries, names, description=""):
    """
    COCO dict from [(file_name, width, height, [(class_index, x_min, y_min, x_max, y_max)])].
    Category ids are class_index + 1, in the order of names.
    """

    images = []
    annotations = []

    for image_id, (file_name, width, height, boxes) in enumerate(entries, start=1):
        images.append({"id": image_id, "file_name": file_name, "width": int(width), "height": int(height)})

        for class_index, x_min, y_min, x_max, y_max in boxes:
            w, h = x_max - x_min, y_max - y_min
            annotations.append({
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": class_index + 1,
                "bbox": [round(x_min, 2), round(y_min, 2), round(w, 2), round(h, 2)],
                "area": round(w * h, 2),
                "iscrowd": 0,
            })

    return {
        "info": {"description": description},
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": name} for i, name in enumerate(names)],
    }
