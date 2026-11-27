"""
Tests for turning a project's labels and saved boxes into prompts for
the open-vocabulary detector.

Run from the project root:
    python -m pytest tests/test_prompts.py -v
"""

from src.ai_detection.prompts import (
    describe_prompts,
    label_prompts,
    select_examples,
    to_label_predictions,
)
from src.annotation.ai_suggestions import predictions_to_drafts


def _label(class_id, name, prompt=None):
    return {"class_id": class_id, "name": name, "prompt": prompt}


def test_label_names_are_the_default_prompts():
    table = label_prompts([_label(1, "Pothole"), _label(2, "Crack")])
    assert [(text, label["class_id"]) for text, label in table] == [("Pothole", 1), ("Crack", 2)]


def test_descriptions_replace_names_and_can_list_alternatives():
    labels = [
        _label(1, "RBC", " red  blood cell ;erythrocyte; "),
        _label(2, "Platelet"),
        _label(3, "WBC", ";"),  # nothing usable: falls back to the name
    ]
    table = label_prompts(labels)

    assert [(text, label["name"]) for text, label in table] == [
        ("red blood cell", "RBC"),
        ("erythrocyte", "RBC"),
        ("Platelet", "Platelet"),
        ("WBC", "WBC"),
    ]
    assert describe_prompts(table) == "RBC (red blood cell / erythrocyte), Platelet, WBC"


def test_a_phrase_maps_to_one_label_only():
    table = label_prompts([_label(1, "Car", "car"), _label(2, "Vehicle", "CAR; truck")])
    assert [(text, label["class_id"]) for text, label in table] == [("car", 1), ("truck", 2)]


def test_predictions_get_the_project_label():
    table = label_prompts([_label(7, "RBC", "red blood cell; erythrocyte"), _label(9, "Platelet")])
    raw = [
        {"prompt_index": 1, "class_id": 1, "class_name": "erythrocyte", "confidence": 0.8,
         "x_min": 1, "y_min": 2, "x_max": 30, "y_max": 40},
        {"prompt_index": 2, "class_id": 2, "class_name": "Platelet", "confidence": 0.5,
         "x_min": 50, "y_min": 50, "x_max": 60, "y_max": 60},
    ]

    mapped = to_label_predictions(raw, table)

    assert [(p["class_id"], p["class_name"], p["prompt"]) for p in mapped] == [
        (7, "RBC", "erythrocyte"),
        (9, "Platelet", "Platelet"),
    ]

    # Drafts then carry the label name, so the label is preselected and
    # no foreign class name is offered as a new label.
    drafts, _ = predictions_to_drafts(mapped, 100, 100, "yoloe-26l-seg/text")
    assert [d["ai_class_name"] for d in drafts] == ["RBC", "Platelet"]
    assert drafts[0]["model_name"] == "yoloe-26l-seg/text"


def _box(image_id, class_id, x=0):
    return {"image_id": image_id, "class_id": class_id,
            "x_min": x, "y_min": 0, "x_max": x + 10, "y_max": 10}


def test_examples_start_with_the_current_image():
    rows = [_box("a", 1), _box("b", 1), _box("current", 2), _box("current", 2, 20)]

    examples, counts = select_examples(rows, current_image_id="current", max_images=2)

    assert examples[0][0] == "current"
    assert [class_id for class_id, _ in examples[0][1]] == [2, 2]
    assert counts == {2: 2, 1: 1}
    assert len(examples) == 2


def test_examples_prefer_images_with_rare_labels():
    rows = (
        [_box("many", 1, x) for x in range(0, 50, 10)]
        + [_box("rare", 2)]
        + [_box("also_many", 1)]
    )

    examples, counts = select_examples(rows, max_images=2, max_per_label=5)

    assert [image_id for image_id, _ in examples] == ["many", "rare"]
    assert counts == {1: 5, 2: 1}


def test_examples_respect_the_per_label_cap():
    rows = [_box(f"img{i}", 1, x) for i in range(5) for x in (0, 20)]

    examples, counts = select_examples(rows, max_images=10, max_per_label=3)

    assert counts == {1: 3}
    assert sum(len(boxes) for _, boxes in examples) == 3


def test_no_saved_boxes_means_no_examples():
    assert select_examples([], current_image_id="x") == ([], {})
