"""The simulated annotator in scripts/simulate_effort.py."""

import importlib.util

from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def sim():
    path = Path(__file__).resolve().parents[1] / "scripts" / "simulate_effort.py"
    spec = importlib.util.spec_from_file_location("simulate_effort", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gt(box, category=1, image_id=1):
    return {"image_id": image_id, "category_id": category, "bbox": box, "iscrowd": 0}


def det(box, score, category=1, image_id=1):
    return {"image_id": image_id, "category_id": category, "bbox": box, "score": score}


def test_every_kind_of_action(sim):
    ground_truths = [
        gt([0, 0, 100, 100]),             # found tightly -> accept
        gt([200, 0, 100, 100]),           # found loosely -> adjust
        gt([400, 0, 100, 100], 2),        # found, wrong label -> relabel
        gt([600, 0, 100, 100]),           # missed -> draw
    ]
    detections = [
        det([0, 0, 100, 100], 0.9),
        det([200, 0, 140, 110], 0.8),     # IoU 0.65 with its object
        det([400, 0, 100, 100], 0.7, 1),
        det([0, 0, 100, 100], 0.6),       # duplicate -> reject
        det([900, 900, 50, 50], 0.5),     # nothing there -> reject
    ]

    counts = sim.simulate_image(ground_truths, detections, tight_iou=0.7)

    assert counts["objects"] == 4
    assert counts["shown"] == 5
    assert counts["accepted"] == 1
    assert counts["corrected"] == 2
    assert counts["adjusted"] == 1
    assert counts["relabelled"] == 1
    assert counts["rejected"] == 2
    assert counts["drawn"] == 1


def test_seconds_follow_the_costs(sim):
    costs = {"draw": 10.0, "verify": 1.0, "adjust": 4.0, "relabel": 2.0, "request": 3.0}
    counts = {"objects": 4, "shown": 5, "adjusted": 1, "relabelled": 1, "drawn": 1}

    manual, assisted = sim.seconds(counts, costs, images=1)

    assert manual == 40.0
    assert assisted == 3.0 + 5 * 1.0 + 4.0 + 2.0 + 10.0


def test_no_suggestions_means_drawing_everything(sim):
    result = sim.simulate_run(
        [gt([0, 0, 10, 10]), gt([20, 20, 10, 10])],
        [det([0, 0, 10, 10], 0.01)],      # below the confidence
        image_ids=[1],
        threshold=0.05,
        tight_iou=0.7,
        costs=sim.COSTS,
    )

    assert result["drawn"] == 2
    assert result["boxes_not_drawn"] == 0
    assert result["time_saved"] < 0      # asking the AI cost time and gave nothing
    assert result["images_slower_with_ai"] == 1


def test_image_without_objects_only_rejects(sim):
    counts = sim.simulate_image([], [det([0, 0, 10, 10], 0.9)], tight_iou=0.7)

    assert counts["rejected"] == 1
    assert counts["drawn"] == 0
