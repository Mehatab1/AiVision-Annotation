"""
Tests for turning model predictions into reviewable draft boxes.

Run from the project root:
    python -m pytest tests/test_ai_suggestions.py -v
"""

import pytest

from src.annotation.ai_suggestions import (
    box_iou,
    predictions_to_drafts,
    is_ai_draft,
    resolve_source,
)


def _box(x_min, y_min, x_max, y_max):
    return {"x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max}


def _prediction(x_min, y_min, x_max, y_max, name="dog", confidence=0.87):
    return {
        **_box(x_min, y_min, x_max, y_max),
        "class_id": 16,
        "class_name": name,
        "confidence": confidence,
    }


def _one_draft(**overrides):
    prediction = _prediction(10, 20, 110, 220, **overrides)
    drafts, _ = predictions_to_drafts(
        [prediction], image_width=640, image_height=480, model_name="yolo11n"
    )
    return drafts[0]


# --------------------------------------------------
# IoU
# --------------------------------------------------

def test_iou_identical_boxes_is_one():
    assert box_iou(_box(0, 0, 10, 10), _box(0, 0, 10, 10)) == pytest.approx(1.0)


def test_iou_disjoint_and_touching_boxes_is_zero():
    assert box_iou(_box(0, 0, 10, 10), _box(20, 20, 30, 30)) == 0.0
    assert box_iou(_box(0, 0, 10, 10), _box(10, 0, 20, 10)) == 0.0


def test_iou_partial_overlap():
    # Overlap 5x10 = 50, union 100 + 100 - 50 = 150.
    assert box_iou(_box(0, 0, 10, 10), _box(5, 0, 15, 10)) == pytest.approx(1 / 3)


# --------------------------------------------------
# Predictions -> drafts
# --------------------------------------------------

def test_draft_keeps_prediction_metadata():
    draft = _one_draft()

    assert is_ai_draft(draft)
    assert draft["source"] == "ai"
    assert draft["ai_class_name"] == "dog"
    assert draft["confidence"] == pytest.approx(0.87)
    assert draft["model_name"] == "yolo11n"
    assert draft["ai_box"] == [10.0, 20.0, 110.0, 220.0]
    assert draft["label"] == "AI dog 87%"
    assert len(draft["suggestion_id"]) == 12


def test_drafts_have_unique_ids():
    predictions = [_prediction(0, 0, 50, 50), _prediction(100, 100, 200, 200)]
    drafts, _ = predictions_to_drafts(predictions, 640, 480, "yolo11n")

    assert len({d["suggestion_id"] for d in drafts}) == 2


def test_boxes_are_clipped_to_image():
    drafts, skipped = predictions_to_drafts(
        [_prediction(-5, -3, 700, 500)], 640, 480, "yolo11n"
    )

    assert skipped == 0
    assert [drafts[0][k] for k in ("x_min", "y_min", "x_max", "y_max")] == [
        0.0, 0.0, 640.0, 480.0
    ]


def test_degenerate_boxes_are_skipped():
    drafts, skipped = predictions_to_drafts(
        [_prediction(700, 10, 800, 50)], 640, 480, "yolo11n"
    )

    assert drafts == []
    assert skipped == 1


def test_predictions_overlapping_existing_boxes_are_skipped():
    existing = [_box(10, 20, 110, 220)]
    predictions = [
        _prediction(12, 22, 112, 222),    # same object, IoU > 0.9
        _prediction(300, 300, 400, 400),  # new object
    ]

    drafts, skipped = predictions_to_drafts(
        predictions, 640, 480, "yolo11n", existing_boxes=existing
    )

    assert skipped == 1
    assert len(drafts) == 1
    assert drafts[0]["x_min"] == 300.0


def test_no_predictions_gives_no_drafts():
    assert predictions_to_drafts([], 640, 480, "yolo11n") == ([], 0)


# --------------------------------------------------
# Provenance on save
# --------------------------------------------------

def test_manual_draft_is_manual():
    manual = _box(1, 2, 30, 40)

    assert not is_ai_draft(manual)
    assert resolve_source(manual, "cat") == "manual"


def test_untouched_suggestion_is_ai():
    assert resolve_source(_one_draft(), "dog") == "ai"


def test_class_match_ignores_case():
    # A YOLO 'dog' saved into an existing class 'Dog' is not a correction.
    assert resolve_source(_one_draft(), "Dog") == "ai"


def test_moved_suggestion_is_corrected():
    draft = _one_draft()
    draft["x_min"] += 5
    draft["x_max"] += 5

    assert resolve_source(draft, "dog") == "ai_corrected"


def test_resized_suggestion_is_corrected():
    draft = _one_draft()
    draft["y_max"] -= 10

    assert resolve_source(draft, "dog") == "ai_corrected"


def test_relabelled_suggestion_is_corrected():
    assert resolve_source(_one_draft(), "cat") == "ai_corrected"


def test_rounding_noise_is_not_a_correction():
    draft = _one_draft()
    draft["x_min"] += 0.005

    assert resolve_source(draft, "dog") == "ai"
