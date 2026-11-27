"""
Object detection metrics: IoU, precision, recall and COCO-style mAP.

Ground truth and predictions use COCO conventions:
    ground truth  {"image_id", "category_id", "bbox": [x, y, w, h],
                   "area" (optional), "iscrowd" (optional)}
    prediction    {"image_id", "category_id", "bbox": [x, y, w, h], "score"}

Average precision follows the COCO protocol (pycocotools.COCOeval,
area "all", up to 100 detections per image and class):
    - detections are matched to the unmatched ground truth with the
      highest IoU at or above the threshold, in descending score order;
    - detections matching a crowd region are ignored, not counted as
      false positives;
    - precision is made monotonic and sampled at 101 recall points;
    - mAP averages over classes that have ground truth.
tests/test_metrics.py checks the result against pycocotools.
"""

from collections import defaultdict

import numpy as np


IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALL_THRESHOLDS = np.linspace(0.0, 1.0, 101)
MAX_DETECTIONS = 100


# --------------------------------------------------
# IoU
# --------------------------------------------------

def box_iou_matrix(detections, ground_truths, crowd=None):
    """
    IoU between every detection and ground-truth box ([x, y, w, h]).

    For crowd ground truth COCO uses intersection over the detection
    area instead, so a detection inside a crowd region scores high.
    """

    detections = np.asarray(detections, dtype=float).reshape(-1, 4)
    ground_truths = np.asarray(ground_truths, dtype=float).reshape(-1, 4)

    if len(detections) == 0 or len(ground_truths) == 0:
        return np.zeros((len(detections), len(ground_truths)))

    d_x1, d_y1 = detections[:, 0:1], detections[:, 1:2]
    d_x2 = d_x1 + detections[:, 2:3]
    d_y2 = d_y1 + detections[:, 3:4]

    g_x1, g_y1 = ground_truths[:, 0], ground_truths[:, 1]
    g_x2 = g_x1 + ground_truths[:, 2]
    g_y2 = g_y1 + ground_truths[:, 3]

    inter_w = np.clip(np.minimum(d_x2, g_x2) - np.maximum(d_x1, g_x1), 0, None)
    inter_h = np.clip(np.minimum(d_y2, g_y2) - np.maximum(d_y1, g_y1), 0, None)
    intersection = inter_w * inter_h

    d_area = detections[:, 2:3] * detections[:, 3:4]
    g_area = ground_truths[:, 2] * ground_truths[:, 3]

    union = d_area + g_area - intersection

    if crowd is not None:
        crowd = np.asarray(crowd, dtype=bool)
        union = np.where(crowd[None, :], d_area, union)

    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, intersection / union, 0.0)

    return iou


def box_iou(a, b):
    """IoU of two [x, y, w, h] boxes."""

    return float(box_iou_matrix([a], [b])[0, 0])


# --------------------------------------------------
# Matching
# --------------------------------------------------

def _group(items):
    grouped = defaultdict(list)

    for item in items:
        grouped[(item["image_id"], item["category_id"])].append(item)

    return grouped


def match_image_class(detections, ground_truths, iou_threshold):
    """
    COCO greedy matching for one image and class.

    Returns (det_status, gt_matched, det_iou):
        det_status  per detection: 1 true positive, 0 false positive,
                    -1 ignored (matched a crowd region)
        gt_matched  per ground truth: index of the matching detection or -1
        det_iou     IoU of each detection with its match (0 if none)
    Detections must already be sorted by descending score.
    """

    crowd = np.array([bool(g.get("iscrowd", 0)) for g in ground_truths], dtype=bool)

    # COCO evaluates non-crowd ground truth first.
    order = np.argsort(crowd, kind="mergesort")
    ground_truths = [ground_truths[i] for i in order]
    crowd = crowd[order]

    ious = box_iou_matrix(
        [d["bbox"] for d in detections],
        [g["bbox"] for g in ground_truths],
        crowd=crowd,
    )

    gt_matched = np.full(len(ground_truths), -1)
    det_status = np.zeros(len(detections), dtype=int)
    det_iou = np.zeros(len(detections))

    for d_index in range(len(detections)):
        best_iou = min(iou_threshold, 1 - 1e-10)
        best = -1

        for g_index in range(len(ground_truths)):
            # Already matched, and not a crowd region.
            if gt_matched[g_index] >= 0 and not crowd[g_index]:
                continue

            # Prefer real objects: stop at crowds once one is matched.
            if best > -1 and not crowd[best] and crowd[g_index]:
                break

            if ious[d_index, g_index] < best_iou:
                continue

            best_iou = ious[d_index, g_index]
            best = g_index

        if best == -1:
            continue

        gt_matched[best] = d_index
        det_iou[d_index] = ious[d_index, best]
        det_status[d_index] = -1 if crowd[best] else 1

    # Map back to the caller's ground-truth order.
    original_matched = np.full(len(ground_truths), -1)
    original_matched[order] = gt_matched

    return det_status, original_matched, det_iou


# --------------------------------------------------
# Average precision
# --------------------------------------------------

def _sorted_by_score(detections, limit=None):
    order = np.argsort([-d["score"] for d in detections], kind="mergesort")

    if limit is not None:
        order = order[:limit]

    return [detections[i] for i in order]


def _interpolated_ap(scores, status, n_ground_truth):
    """101-point interpolated AP from per-detection TP/FP status."""

    if n_ground_truth == 0:
        return None

    if len(scores) == 0:
        return 0.0

    order = np.argsort(-np.asarray(scores), kind="mergesort")
    status = np.asarray(status)[order]

    keep = status >= 0
    tp = np.cumsum(status[keep] == 1)
    fp = np.cumsum(status[keep] == 0)

    if len(tp) == 0:
        return 0.0

    recall = tp / n_ground_truth
    precision = tp / np.maximum(tp + fp, np.spacing(1))

    # Precision envelope: highest precision at any higher recall.
    precision = np.maximum.accumulate(precision[::-1])[::-1]

    indices = np.searchsorted(recall, RECALL_THRESHOLDS, side="left")
    sampled = np.array([
        precision[i] if i < len(precision) else 0.0 for i in indices
    ])

    return float(sampled.mean())


def coco_average_precision(
    ground_truths,
    detections,
    image_ids=None,
    iou_thresholds=IOU_THRESHOLDS
):
    """
    Per-class AP at each IoU threshold.

    image_ids lists every image in the dataset, including images with
    no objects (their detections are false positives). Detections on
    other images are ignored, as in COCO. Defaults to every image that
    appears in the ground truth or the detections.

    Returns {category_id: [AP at each threshold]}. Classes without
    ground truth are left out, as in COCO.
    """

    if image_ids is None:
        image_ids = {g["image_id"] for g in ground_truths} | {d["image_id"] for d in detections}

    gt_by_key = _group(ground_truths)
    det_by_key = _group(detections)

    categories = sorted({g["category_id"] for g in ground_truths})
    images = sorted(set(image_ids))

    results = {}

    for category in categories:
        n_gt = sum(
            1 for g in ground_truths
            if g["category_id"] == category and not g.get("iscrowd", 0)
        )

        per_threshold = []

        for threshold in iou_thresholds:
            scores = []
            status = []

            for image in images:
                gts = gt_by_key.get((image, category), [])
                dets = _sorted_by_score(
                    det_by_key.get((image, category), []), MAX_DETECTIONS
                )

                if not dets:
                    continue

                det_status, _, _ = match_image_class(dets, gts, threshold)

                scores.extend(d["score"] for d in dets)
                status.extend(det_status.tolist())

            per_threshold.append(_interpolated_ap(scores, status, n_gt))

        if n_gt > 0:
            results[category] = per_threshold

    return results


# --------------------------------------------------
# Operating point: precision, recall, IoU at one threshold
# --------------------------------------------------

def operating_point(ground_truths, detections, score_threshold=0.25, iou_threshold=0.5):
    """
    Precision, recall and IoU for detections above a confidence,
    the way a user of the app would see them.

    Returns overall numbers, per-class counts and the matched pairs
    (useful for failure analysis).
    """

    detections = [d for d in detections if d["score"] >= score_threshold]

    gt_by_key = _group(ground_truths)
    det_by_key = _group(detections)

    per_class = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "ious": []})
    matches = []
    false_positives = []
    false_negatives = []

    for key in set(gt_by_key) | set(det_by_key):
        image, category = key
        gts = gt_by_key.get(key, [])
        dets = _sorted_by_score(det_by_key.get(key, []))

        det_status, gt_matched, det_iou = match_image_class(dets, gts, iou_threshold)
        counts = per_class[category]

        for d_index, detection in enumerate(dets):
            if det_status[d_index] == 1:
                counts["tp"] += 1
                counts["ious"].append(float(det_iou[d_index]))
                matches.append((detection, float(det_iou[d_index])))
            elif det_status[d_index] == 0:
                counts["fp"] += 1
                false_positives.append(detection)

        for g_index, ground_truth in enumerate(gts):
            if gt_matched[g_index] < 0 and not ground_truth.get("iscrowd", 0):
                counts["fn"] += 1
                false_negatives.append(ground_truth)

    tp = sum(c["tp"] for c in per_class.values())
    fp = sum(c["fp"] for c in per_class.values())
    fn = sum(c["fn"] for c in per_class.values())
    ious = [iou for c in per_class.values() for iou in c["ious"]]

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "score_threshold": score_threshold,
        "iou_threshold": iou_threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "per_class": {
            category: {
                "tp": c["tp"],
                "fp": c["fp"],
                "fn": c["fn"],
                "precision": c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0,
                "recall": c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0,
                "mean_iou": float(np.mean(c["ious"])) if c["ious"] else 0.0,
            }
            for category, c in per_class.items()
        },
        "matches": matches,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def summarize(ground_truths, detections, image_ids=None, score_threshold=0.25):
    """mAP figures plus the operating point, as one dictionary."""

    if image_ids is not None:
        allowed = set(image_ids)
        detections = [d for d in detections if d["image_id"] in allowed]

    ap = coco_average_precision(ground_truths, detections, image_ids)

    def mean_at(index):
        values = [v[index] for v in ap.values() if v[index] is not None]
        return float(np.mean(values)) if values else 0.0

    per_class_map = {c: float(np.mean(v)) for c, v in ap.items()}
    point = operating_point(ground_truths, detections, score_threshold)

    return {
        "mAP50_95": float(np.mean(list(per_class_map.values()))) if per_class_map else 0.0,
        "mAP50": mean_at(0),
        "mAP75": mean_at(5),
        "per_class_ap": {
            c: {"AP50_95": per_class_map[c], "AP50": v[0], "AP75": v[5]}
            for c, v in ap.items()
        },
        "operating_point": point,
    }
