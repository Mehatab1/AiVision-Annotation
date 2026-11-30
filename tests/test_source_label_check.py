"""Tests for the comparison with the source labels (scripts/check_against_source_labels.py)."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_against_source_labels.py"
spec = importlib.util.spec_from_file_location("check_against_source_labels", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def test_iou():
    assert check.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1
    assert check.iou([0, 0, 10, 10], [5, 0, 15, 10]) == 50 / 150
    assert check.iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0


def test_each_source_label_matches_one_box():
    references = [("fish", [0, 0, 10, 10])]
    boxes = [("fish", [0, 0, 10, 10]), ("fish", [1, 1, 10, 10])]
    assert check.count_matches(boxes, references) == 1


def test_label_must_agree_and_overlap_be_enough():
    references = [("fish", [0, 0, 10, 10]), ("shark", [20, 0, 30, 10])]
    boxes = [("shark", [0, 0, 10, 10]), ("shark", [24, 0, 34, 10])]
    # Wrong label on the first; IoU 6/14 < 0.5 on the second.
    assert check.count_matches(boxes, references) == 0


def test_source_names_are_mapped_to_project_labels():
    assert check.class_name("Gauges") == "gauge"
    assert check.class_name("Fish") == "fish"
