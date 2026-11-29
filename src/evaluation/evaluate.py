"""
Evaluate the detector against labelled data in COCO format.

Runs the same detection code the app uses, matches predicted class
names to the dataset's category names, and writes:

    metrics.json      headline numbers, per-class AP, settings, environment
    per_class.csv     AP, precision, recall and IoU for each class
    predictions.json  raw predictions in COCO results format
    failures.json     categorised errors at the operating point
    failures/*.jpg    images with the most errors, boxes drawn
    report.md         readable summary of all of the above
"""

import csv
import hashlib
import json
import platform
import re
import statistics
import time

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from src.ai_detection.detector import DEFAULT_MODEL_PATH, detect_image, load_model
from src.evaluation import metrics


# COCO object sizes, by area in pixels.
SIZE_BUCKETS = (("small", 0, 32 ** 2), ("medium", 32 ** 2, 96 ** 2), ("large", 96 ** 2, float("inf")))


def _sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _size_bucket(area):
    for name, low, high in SIZE_BUCKETS:
        if low <= area < high:
            return name

    return "large"


def _environment():
    info = {"python": platform.python_version(), "platform": platform.platform()}

    try:
        import torch
        import ultralytics

        info["torch"] = torch.__version__
        info["ultralytics"] = ultralytics.__version__
        info["cuda"] = torch.cuda.is_available()

        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    return info


# --------------------------------------------------
# Running the model
# --------------------------------------------------

def load_ground_truth(gt_path):
    coco = json.loads(Path(gt_path).read_text())

    categories = {c["id"]: c["name"] for c in coco["categories"]}
    images = {image["id"]: image for image in coco["images"]}

    ground_truths = []

    for annotation in coco["annotations"]:
        x, y, w, h = annotation["bbox"]

        ground_truths.append({
            "id": annotation.get("id"),
            "image_id": annotation["image_id"],
            "category_id": annotation["category_id"],
            "bbox": [float(x), float(y), float(w), float(h)],
            "area": float(annotation.get("area") or w * h),
            "iscrowd": int(annotation.get("iscrowd", 0)),
        })

    return images, categories, ground_truths


def predict_dataset(images, images_dir, categories, model, conf, method=None):
    """
    Run the detector on every image. Returns (detections, timings,
    unmapped model classes, size mismatches).

    method: optional object with predict(image_path, conf) returning the
    same output as detect_image() (see open_vocab_eval.py); without it
    the COCO model is used.
    """

    category_by_name = {name.lower(): cid for cid, name in categories.items()}

    detections = []
    timings = []
    unmapped = Counter()
    size_mismatches = []

    for index, image in enumerate(sorted(images.values(), key=lambda i: i["id"])):
        path = Path(images_dir) / image["file_name"]

        start = time.perf_counter()

        if method is not None:
            output = method.predict(path, conf)
        else:
            output = detect_image(path, model, confidence=conf)

        elapsed_ms = (time.perf_counter() - start) * 1000

        # The first call includes CUDA warm-up.
        if index > 0:
            timings.append(elapsed_ms)

        if (output["image_width"], output["image_height"]) != (image["width"], image["height"]):
            size_mismatches.append(image["file_name"])

        for prediction in output["predictions"]:
            category = category_by_name.get(prediction["class_name"].lower())

            if category is None:
                unmapped[prediction["class_name"]] += 1
                continue

            x, y = prediction["x_min"], prediction["y_min"]
            w = prediction["x_max"] - x
            h = prediction["y_max"] - y

            detections.append({
                "image_id": image["id"],
                "category_id": category,
                "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                "score": round(prediction["confidence"], 5),
            })

    return detections, timings, unmapped, size_mismatches


# --------------------------------------------------
# Failure analysis
# --------------------------------------------------

def classify_errors(ground_truths, detections, point):
    """
    Put each false positive and false negative at the operating point
    into one bucket, so the report can say why the model fails.
    """

    threshold = point["score_threshold"]
    gts_by_image = defaultdict(list)
    dets_by_image = defaultdict(list)

    for g in ground_truths:
        if not g["iscrowd"]:
            gts_by_image[g["image_id"]].append(g)

    for d in detections:
        dets_by_image[d["image_id"]].append(d)

    def best_iou(box, others):
        if not others:
            return 0.0
        return float(metrics.box_iou_matrix([box], [o["bbox"] for o in others]).max())

    false_positives = []

    for d in point["false_positives"]:
        gts = gts_by_image[d["image_id"]]
        same = [g for g in gts if g["category_id"] == d["category_id"]]
        other = [g for g in gts if g["category_id"] != d["category_id"]]

        if best_iou(d["bbox"], same) >= 0.5:
            kind = "duplicate"
        elif best_iou(d["bbox"], other) >= 0.5:
            kind = "wrong class"
        elif best_iou(d["bbox"], same) >= 0.1:
            kind = "poor localisation"
        else:
            kind = "background"

        false_positives.append({**d, "type": kind})

    false_negatives = []

    for g in point["false_negatives"]:
        dets = dets_by_image[g["image_id"]]
        confident = [d for d in dets if d["score"] >= threshold]
        same_confident = [d for d in confident if d["category_id"] == g["category_id"]]
        other_confident = [d for d in confident if d["category_id"] != g["category_id"]]
        same_low = [d for d in dets if d["category_id"] == g["category_id"] and d["score"] < threshold]

        if best_iou(g["bbox"], other_confident) >= 0.5:
            kind = "wrong class"
        elif best_iou(g["bbox"], same_confident) >= 0.1:
            kind = "poor localisation"
        elif best_iou(g["bbox"], same_low) >= 0.5:
            kind = "below confidence threshold"
        else:
            kind = "not detected"

        false_negatives.append({**g, "type": kind, "size": _size_bucket(g["area"])})

    return false_positives, false_negatives


def recall_by_size(ground_truths, false_negatives):
    totals = Counter(_size_bucket(g["area"]) for g in ground_truths if not g["iscrowd"])
    missed = Counter(fn["size"] for fn in false_negatives)

    return {
        name: {
            "objects": totals.get(name, 0),
            "missed": missed.get(name, 0),
            "recall": (1 - missed.get(name, 0) / totals[name]) if totals.get(name) else None,
        }
        for name, _, _ in SIZE_BUCKETS
    }


def draw_failures(images, images_dir, categories, point, false_positives, false_negatives, out_dir, limit):
    """Save the images with the most errors, with every box drawn."""

    errors = Counter()

    for item in false_positives + false_negatives:
        errors[item["image_id"]] += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    for image_id, _ in errors.most_common(limit):
        image = images[image_id]

        with Image.open(Path(images_dir) / image["file_name"]) as source:
            canvas = ImageOps.exif_transpose(source).convert("RGB")

        draw = ImageDraw.Draw(canvas)

        def box(item, color, label, width=3):
            x, y, w, h = item["bbox"]
            draw.rectangle([x, y, x + w, y + h], outline=color, width=width)
            draw.text((x + 3, max(0, y - 12)), label, fill=color)

        for detection, iou in point["matches"]:
            if detection["image_id"] == image_id:
                box(detection, "#2e7d32", f"TP {categories[detection['category_id']]} {iou:.2f}")

        for item in false_negatives:
            if item["image_id"] == image_id:
                box(item, "#f9a825", f"MISSED {categories[item['category_id']]} ({item['type']})")

        for item in false_positives:
            if item["image_id"] == image_id:
                box(item, "#c62828", f"FP {categories[item['category_id']]} {item['score']:.2f} ({item['type']})")

        # Plain characters only, so the Markdown image links in report.md work.
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(image["file_name"]).stem)
        file_name = f"{image_id}_{stem}.jpg"
        canvas.save(out_dir / file_name, quality=88)
        saved.append(file_name)

    return saved


# --------------------------------------------------
# Cross-check
# --------------------------------------------------

def pycocotools_stats(gt_path, detections, image_ids):
    """Official COCO numbers for the same predictions, if available."""

    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        return None

    if not detections:
        return None

    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_path))
        coco_dt = coco_gt.loadRes([dict(d) for d in detections])
        evaluator = COCOeval(coco_gt, coco_dt, "bbox")
        evaluator.params.imgIds = sorted(image_ids)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    names = ["AP50_95", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
             "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]

    return {name: float(value) for name, value in zip(names, evaluator.stats)}


# --------------------------------------------------
# Main entry
# --------------------------------------------------

def evaluate_dataset(
    gt_path,
    images_dir,
    out_dir,
    model_path=None,
    conf=0.001,
    score_threshold=0.25,
    failure_images=12,
    dataset_name=None,
    method=None,
    command=None,
):
    """
    Evaluate on a COCO-format dataset and write the report files.

    method: an open-vocabulary prediction method (open_vocab_eval.py);
    by default the COCO detector at model_path is used. command: the
    command line shown under "Reproduce" in the report.
    """

    gt_path = Path(gt_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images, categories, ground_truths = load_ground_truth(gt_path)

    if method is not None and hasattr(method, "ignore_exemplars"):
        # Boxes the user drew as exemplars are not scored (see SameImageExemplars).
        ground_truths = method.ignore_exemplars(ground_truths)

    if method is not None:
        model = None
        model_path = Path(method.weights)
        model_classes = set(method.known_classes)
        nms = method.nms
        method_settings = dict(method.settings)
    else:
        model_path = Path(model_path or DEFAULT_MODEL_PATH)
        model = load_model(model_path)
        model_classes = {name.lower() for name in model.names.values()}
        nms = "per class (Ultralytics default, IoU 0.7)"
        method_settings = {"method": "COCO detector (fixed classes)"}

    detections, timings, unmapped, size_mismatches = predict_dataset(
        images, images_dir, categories, model, conf, method
    )

    image_ids = sorted(images)
    summary = metrics.summarize(ground_truths, detections, image_ids, score_threshold)
    point = summary["operating_point"]

    false_positives, false_negatives = classify_errors(ground_truths, detections, point)
    sizes = recall_by_size(ground_truths, false_negatives)
    official = pycocotools_stats(gt_path, detections, image_ids)

    saved_failures = draw_failures(
        images, images_dir, categories, point,
        false_positives, false_negatives, out_dir / "failures", failure_images,
    )

    gt_counts = Counter(g["category_id"] for g in ground_truths if not g["iscrowd"])

    per_class = []

    for category_id, name in sorted(categories.items()):
        if gt_counts.get(category_id, 0) == 0:
            continue

        ap = summary["per_class_ap"].get(category_id, {})
        op = point["per_class"].get(category_id, {})

        per_class.append({
            "class": name,
            "objects": gt_counts[category_id],
            "model_knows_class": name.lower() in model_classes,
            "AP50_95": ap.get("AP50_95", 0.0),
            "AP50": ap.get("AP50", 0.0),
            "precision": op.get("precision", 0.0),
            "recall": op.get("recall", 0.0),
            "mean_iou": op.get("mean_iou", 0.0),
            "tp": op.get("tp", 0),
            "fp": op.get("fp", 0),
            "fn": op.get("fn", gt_counts[category_id]),
        })

    results = {
        "dataset": dataset_name or gt_path.parent.name,
        "created": datetime.now(timezone.utc).isoformat(),
        "settings": {
            "ground_truth": str(gt_path),
            "ground_truth_sha256": _sha256(gt_path),
            "model": str(model_path),
            "model_sha256": _sha256(model_path),
            "prediction_confidence": conf,
            "operating_point_confidence": score_threshold,
            "operating_point_iou": 0.5,
            "nms": nms,
            **method_settings,
            "command": command or f"python scripts/evaluate.py --gt {_relative(gt_path)}",
        },
        "environment": _environment(),
        "data": {
            "images": len(images),
            "objects": sum(gt_counts.values()),
            "crowd_regions": sum(g["iscrowd"] for g in ground_truths),
            "classes_with_objects": len(gt_counts),
            "classes_unknown_to_model": [r["class"] for r in per_class if not r["model_knows_class"]],
            "size_mismatches": size_mismatches,
        },
        "metrics": {
            "mAP50_95": summary["mAP50_95"],
            "mAP50": summary["mAP50"],
            "mAP75": summary["mAP75"],
            "precision": point["precision"],
            "recall": point["recall"],
            "f1": point["f1"],
            "mean_iou_true_positives": point["mean_iou"],
            "tp": point["tp"],
            "fp": point["fp"],
            "fn": point["fn"],
        },
        "pycocotools": official,
        "recall_by_size": sizes,
        "error_types": {
            "false_positives": dict(Counter(fp["type"] for fp in false_positives)),
            "false_negatives": dict(Counter(fn["type"] for fn in false_negatives)),
        },
        "speed_ms_per_image": {
            "median": statistics.median(timings) if timings else None,
            "mean": statistics.mean(timings) if timings else None,
        },
        "predictions": len(detections),
        "predictions_of_classes_not_in_dataset": dict(unmapped),
        "failure_images": saved_failures,
    }

    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    (out_dir / "predictions.json").write_text(json.dumps(detections))
    (out_dir / "failures.json").write_text(json.dumps({
        "false_positives": sorted(false_positives, key=lambda d: -d["score"]),
        "false_negatives": false_negatives,
    }, indent=1))

    with open(out_dir / "per_class.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(per_class[0].keys()) if per_class else ["class"])
        writer.writeheader()
        writer.writerows(per_class)

    (out_dir / "report.md").write_text(render_report(results, per_class, false_positives, categories))

    return results


# --------------------------------------------------
# Report
# --------------------------------------------------

def _pct(value):
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _ap(value):
    # pycocotools reports -1 when a size group has no objects.
    return "n/a" if value is None or value < 0 else f"{value:.3f}"


def _relative(path):
    try:
        return Path(path).resolve().relative_to(Path.cwd().resolve())
    except ValueError:
        return path


def render_report(results, per_class, false_positives, categories):
    m = results["metrics"]
    s = results["settings"]
    d = results["data"]
    official = results["pycocotools"]
    speed = results["speed_ms_per_image"]

    lines = [
        f"# Evaluation: {results['dataset']}",
        "",
        f"Model `{Path(s['model']).name}`"
        + (f", {s['method']}," if s.get("method") else "")
        + f" on {d['images']} images with {d['objects']} labelled objects "
        f"in {d['classes_with_objects']} classes. Generated {results['created'][:19]} UTC.",
        "",
        "## Headline numbers",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| mAP@0.5:0.95 | {m['mAP50_95']:.3f} |",
        f"| mAP@0.5 | {m['mAP50']:.3f} |",
        f"| mAP@0.75 | {m['mAP75']:.3f} |",
        f"| Precision (conf ≥ {s['operating_point_confidence']}, IoU ≥ 0.5) | {_pct(m['precision'])} |",
        f"| Recall (conf ≥ {s['operating_point_confidence']}, IoU ≥ 0.5) | {_pct(m['recall'])} |",
        f"| F1 | {m['f1']:.3f} |",
        f"| Mean IoU of correct boxes | {m['mean_iou_true_positives']:.3f} |",
        f"| True / false positives, misses | {m['tp']} / {m['fp']} / {m['fn']} |",
    ]

    if speed["median"] is not None:
        lines.append(f"| Inference time per image (median, incl. loading) | {speed['median']:.1f} ms |")

    lines += [
        "",
        "mAP uses all predictions down to confidence "
        f"{s['prediction_confidence']} (COCO protocol, 101-point interpolation). "
        "Precision, recall and IoU are measured at confidence "
        f"{s['operating_point_confidence']}, i.e. what an annotator sees with the slider there.",
        "",
    ]

    if official:
        lines += [
            "## Cross-check with pycocotools",
            "",
            "| | This project | pycocotools |",
            "|---|---|---|",
            f"| mAP@0.5:0.95 | {m['mAP50_95']:.4f} | {official['AP50_95']:.4f} |",
            f"| mAP@0.5 | {m['mAP50']:.4f} | {official['AP50']:.4f} |",
            f"| mAP@0.75 | {m['mAP75']:.4f} | {official['AP75']:.4f} |",
            "",
            f"By object size (pycocotools): AP small {_ap(official['AP_small'])}, "
            f"medium {_ap(official['AP_medium'])}, large {_ap(official['AP_large'])}.",
            "",
        ]

    lines += [
        "## Recall by object size",
        "",
        "| Size | Objects | Missed | Recall |",
        "|---|---|---|---|",
    ]

    for name, row in results["recall_by_size"].items():
        lines.append(f"| {name} | {row['objects']} | {row['missed']} | {_pct(row['recall'])} |")

    lines += [
        "",
        "Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).",
        "",
        "## Why predictions fail",
        "",
        f"At confidence ≥ {s['operating_point_confidence']}:",
        "",
        "| False positives | Count | | Misses | Count |",
        "|---|---|---|---|---|",
    ]

    fp_types = sorted(results["error_types"]["false_positives"].items(), key=lambda kv: -kv[1])
    fn_types = sorted(results["error_types"]["false_negatives"].items(), key=lambda kv: -kv[1])

    for index in range(max(len(fp_types), len(fn_types))):
        fp = fp_types[index] if index < len(fp_types) else ("", "")
        fn = fn_types[index] if index < len(fn_types) else ("", "")
        lines.append(f"| {fp[0]} | {fp[1]} | | {fn[0]} | {fn[1]} |")

    lines += [
        "",
        "- *background*: box where there is no object; *wrong class*: right place, wrong label; "
        "*poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object "
        "already found; *below confidence threshold*: the model found it, but with a score under the cutoff.",
        "",
    ]

    confident_fps = [fp for fp in false_positives if fp["score"] >= 0.7][:10]

    if confident_fps:
        lines += [
            "Most confident false positives:",
            "",
            "| Image | Predicted | Score | Type |",
            "|---|---|---|---|",
        ]

        for fp in confident_fps:
            lines.append(
                f"| {fp['image_id']} | {categories[fp['category_id']]} | {fp['score']:.2f} | {fp['type']} |"
            )

        lines.append("")

    ranked = [row for row in per_class if row["objects"] >= 5] or per_class
    ranked = sorted(ranked, key=lambda row: row["AP50_95"])

    def class_table(rows):
        out = [
            "| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in rows:
            out.append(
                f"| {row['class']} | {row['objects']} | {row['AP50_95']:.3f} | {row['AP50']:.3f} | "
                f"{_pct(row['precision'])} | {_pct(row['recall'])} | {row['mean_iou']:.3f} |"
            )
        return out

    if len(ranked) > 10:
        lines += ["## Weakest classes (at least 5 objects)", ""] + class_table(ranked[:5])
        lines += ["", "## Strongest classes", ""] + class_table(ranked[-5:][::-1])
        lines += ["", "All classes are in `per_class.csv`.", ""]
    else:
        lines += ["## Per class", ""] + class_table(sorted(per_class, key=lambda r: r["class"])) + [""]

    if d["classes_unknown_to_model"]:
        lines += [
            "## Classes the model cannot predict",
            "",
            "These dataset classes cannot be predicted (no matching model class, or no "
            "example boxes for this method), so their AP is 0: "
            + ", ".join(d["classes_unknown_to_model"]) + ".",
            "",
        ]

    if results["failure_images"]:
        lines += [
            "## Failure examples",
            "",
            "Images with the most errors are in `failures/`. Green: correct, "
            "red: false positive, yellow: missed object.",
            "",
        ]

        for name in results["failure_images"][:6]:
            lines.append(f"![{name}](failures/{name})")

        lines.append("")

    env = results["environment"]
    lines += [
        "## Reproduce",
        "",
        "```",
        s.get("command") or f"python scripts/evaluate.py --gt {_relative(s['ground_truth'])}",
        "```",
        "",
        f"Ground truth SHA-256 `{s['ground_truth_sha256'][:16]}…`, "
        f"model SHA-256 `{s['model_sha256'][:16]}…`. "
        f"Python {env.get('python')}, torch {env.get('torch')}, ultralytics {env.get('ultralytics')}, "
        f"GPU {env.get('gpu', 'none')}.",
        "",
    ]

    return "\n".join(lines)
