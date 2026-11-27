
"""
Turn model predictions into editable draft boxes, and decide how an
accepted suggestion is recorded.

A suggestion is a normal draft box with extra fields:
    source         'ai'
    suggestion_id  stable id for widget keys
    confidence     model confidence (0-1)
    model_name     e.g. 'yolo11n'
    ai_box         the box exactly as predicted
    ai_class_name  the class exactly as predicted
    label          text drawn on the canvas

The canvas keeps these fields when a box is moved or resized, so the
original prediction is still known when the user saves.
"""

import uuid

from src.annotation.database import COORDINATE_TOLERANCE


BOX_KEYS = ("x_min", "y_min", "x_max", "y_max")

# Predictions overlapping an existing box this much are not suggested again.
DEFAULT_OVERLAP_THRESHOLD = 0.7

# Boxes smaller than this (in pixels) after clipping are dropped.
MIN_BOX_SIZE = 1.0


def box_iou(a, b):
    """Intersection over union of two boxes given as dicts."""

    inter_w = min(a["x_max"], b["x_max"]) - max(a["x_min"], b["x_min"])
    inter_h = min(a["y_max"], b["y_max"]) - max(a["y_min"], b["y_min"])

    if inter_w <= 0 or inter_h <= 0:
        return 0.0

    intersection = inter_w * inter_h

    area_a = (a["x_max"] - a["x_min"]) * (a["y_max"] - a["y_min"])
    area_b = (b["x_max"] - b["x_min"]) * (b["y_max"] - b["y_min"])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def predictions_to_drafts(
    predictions,
    image_width,
    image_height,
    model_name,
    existing_boxes=(),
    overlap_threshold=DEFAULT_OVERLAP_THRESHOLD
):
    """
    Convert detector output into draft boxes for the canvas.

    Boxes are clipped to the image. Predictions that overlap an
    existing box (saved or drafted) are skipped so re-running the
    model does not suggest the same object twice.

    Returns (drafts, skipped_count).
    """

    drafts = []
    skipped = 0

    for prediction in predictions:

        box = {
            "x_min": min(max(float(prediction["x_min"]), 0.0), image_width),
            "y_min": min(max(float(prediction["y_min"]), 0.0), image_height),
            "x_max": min(max(float(prediction["x_max"]), 0.0), image_width),
            "y_max": min(max(float(prediction["y_max"]), 0.0), image_height),
        }

        if (
            box["x_max"] - box["x_min"] < MIN_BOX_SIZE
            or box["y_max"] - box["y_min"] < MIN_BOX_SIZE
        ):
            skipped += 1
            continue

        if any(
            box_iou(box, existing) >= overlap_threshold
            for existing in existing_boxes
        ):
            skipped += 1
            continue

        class_name = str(prediction["class_name"])
        confidence = round(float(prediction["confidence"]), 4)

        drafts.append({
            **box,
            "source": "ai",
            "suggestion_id": uuid.uuid4().hex[:12],
            "confidence": confidence,
            "model_name": model_name,
            "ai_box": [box[key] for key in BOX_KEYS],
            "ai_class_name": class_name,
            "label": f"AI {class_name} {confidence:.0%}",
        })

    return drafts, skipped


def is_ai_draft(draft):
    """True for a draft that came from a model suggestion."""

    return draft.get("source") == "ai" and "ai_box" in draft


def resolve_source(draft, chosen_class_name):
    """
    Decide the provenance to store for a draft being saved.

    manual        drawn by the user
    ai            suggestion accepted exactly as predicted
    ai_corrected  suggestion moved, resized or relabelled first
    """

    if not is_ai_draft(draft):
        return "manual"

    moved = any(
        abs(float(draft[key]) - float(original)) > COORDINATE_TOLERANCE
        for key, original in zip(BOX_KEYS, draft["ai_box"])
    )

    relabelled = (
        chosen_class_name.strip().lower()
        != draft["ai_class_name"].strip().lower()
    )

    return "ai_corrected" if moved or relabelled else "ai"
