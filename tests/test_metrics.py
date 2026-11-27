"""
Tests for detection metrics, including agreement with pycocotools.

Run from the project root:
    python -m pytest tests/test_metrics.py -v
"""

import json
import random

import numpy as np
import pytest

from src.evaluation import metrics as m


def _gt(image, category, bbox, crowd=0, gid=None):
    return {
        "id": gid, "image_id": image, "category_id": category, "bbox": list(bbox),
        "area": bbox[2] * bbox[3], "iscrowd": crowd,
    }


def _det(image, category, bbox, score):
    return {"image_id": image, "category_id": category, "bbox": list(bbox), "score": score}


# --------------------------------------------------
# IoU
# --------------------------------------------------

def test_iou_basic_cases():
    assert m.box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert m.box_iou([0, 0, 10, 10], [20, 20, 5, 5]) == 0.0
    # Overlap 5x10 = 50, union 150.
    assert m.box_iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(1 / 3)


def test_crowd_iou_uses_detection_area():
    iou = m.box_iou_matrix([[0, 0, 10, 10]], [[0, 0, 100, 100]], crowd=[True])
    assert iou[0, 0] == pytest.approx(1.0)


# --------------------------------------------------
# AP and operating point on hand-made cases
# --------------------------------------------------

def test_perfect_predictions_give_ap_one():
    gts = [_gt(1, 1, (10, 10, 50, 50)), _gt(2, 1, (0, 0, 20, 30)), _gt(2, 2, (40, 40, 10, 10))]
    dets = [_det(g["image_id"], g["category_id"], g["bbox"], 0.9) for g in gts]

    summary = m.summarize(gts, dets)

    assert summary["mAP50"] == pytest.approx(1.0)
    assert summary["mAP50_95"] == pytest.approx(1.0)
    point = summary["operating_point"]
    assert (point["precision"], point["recall"], point["mean_iou"]) == (1.0, 1.0, 1.0)


def test_no_predictions_give_zero():
    gts = [_gt(1, 1, (10, 10, 50, 50))]
    summary = m.summarize(gts, [])

    assert summary["mAP50"] == 0.0
    assert summary["operating_point"]["recall"] == 0.0
    assert summary["operating_point"]["fn"] == 1


def test_operating_point_counts():
    gts = [_gt(1, 1, (0, 0, 10, 10)), _gt(1, 1, (50, 50, 10, 10))]
    dets = [
        _det(1, 1, (0, 0, 10, 10), 0.9),     # true positive
        _det(1, 1, (0, 0, 10, 10), 0.8),     # duplicate -> false positive
        _det(1, 1, (100, 100, 5, 5), 0.7),   # false positive
        _det(1, 1, (50, 50, 10, 10), 0.1),   # below threshold, ignored
    ]
    point = m.operating_point(gts, dets, score_threshold=0.25)

    assert (point["tp"], point["fp"], point["fn"]) == (1, 2, 1)
    assert point["precision"] == pytest.approx(1 / 3)
    assert point["recall"] == pytest.approx(0.5)


def test_wrong_class_is_not_a_match():
    gts = [_gt(1, 1, (0, 0, 10, 10))]
    dets = [_det(1, 2, (0, 0, 10, 10), 0.9)]
    point = m.operating_point(gts, dets)

    assert (point["tp"], point["fp"], point["fn"]) == (1 - 1, 1, 1)


def test_detection_in_crowd_region_is_ignored():
    gts = [_gt(1, 1, (0, 0, 100, 100), crowd=1)]
    dets = [_det(1, 1, (10, 10, 20, 20), 0.9)]
    point = m.operating_point(gts, dets)

    assert (point["tp"], point["fp"], point["fn"]) == (0, 0, 0)


def test_detections_on_unknown_images_are_ignored():
    gts = [_gt(1, 1, (0, 0, 10, 10))]
    dets = [_det(1, 1, (0, 0, 10, 10), 0.9), _det(99, 1, (0, 0, 10, 10), 0.95)]

    summary = m.summarize(gts, dets, image_ids=[1])
    assert summary["mAP50"] == pytest.approx(1.0)


# --------------------------------------------------
# Agreement with pycocotools
# --------------------------------------------------

def _synthetic(seed, n_images=40, n_categories=4):
    rng = random.Random(seed)
    images = list(range(1, n_images + 1))
    gts, dets = [], []
    gid = 1

    for image in images:
        for _ in range(rng.randint(0, 6)):
            category = rng.randint(1, n_categories)
            w, h = rng.uniform(5, 120), rng.uniform(5, 120)
            x, y = rng.uniform(0, 500), rng.uniform(0, 400)
            crowd = 1 if rng.random() < 0.05 else 0
            gts.append(_gt(image, category, (x, y, w, h), crowd, gid))
            gid += 1

            # Noisy detection of this object, sometimes with the wrong class.
            if rng.random() < 0.8:
                jitter = [rng.gauss(0, 0.15) * s for s in (w, h, w, h)]
                det_category = category if rng.random() < 0.85 else rng.randint(1, n_categories)
                box = (x + jitter[0], y + jitter[1], max(1, w + jitter[2]), max(1, h + jitter[3]))
                dets.append(_det(image, det_category, box, round(rng.random(), 3)))

        # Background false positives.
        for _ in range(rng.randint(0, 3)):
            box = (rng.uniform(0, 500), rng.uniform(0, 400), rng.uniform(5, 80), rng.uniform(5, 80))
            dets.append(_det(image, rng.randint(1, n_categories), box, round(rng.random() * 0.6, 3)))

    return images, gts, dets, n_categories


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_map_matches_pycocotools(tmp_path, seed):
    coco_module = pytest.importorskip("pycocotools.coco")
    cocoeval_module = pytest.importorskip("pycocotools.cocoeval")

    images, gts, dets, n_categories = _synthetic(seed)

    gt_file = tmp_path / "gt.json"
    gt_file.write_text(json.dumps({
        "images": [{"id": i, "width": 640, "height": 480} for i in images],
        "annotations": gts,
        "categories": [{"id": c, "name": f"c{c}"} for c in range(1, n_categories + 1)],
    }))

    coco_gt = coco_module.COCO(str(gt_file))
    coco_dt = coco_gt.loadRes([dict(d) for d in dets])
    evaluator = cocoeval_module.COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    ours = m.summarize(gts, dets, image_ids=images)

    assert ours["mAP50_95"] == pytest.approx(evaluator.stats[0], abs=1e-6)
    assert ours["mAP50"] == pytest.approx(evaluator.stats[1], abs=1e-6)
    assert ours["mAP75"] == pytest.approx(evaluator.stats[2], abs=1e-6)
