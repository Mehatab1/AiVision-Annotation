"""
Does the AI find the objects, and does it name them right?

For each saved run of one dataset (from scripts/evaluate_generalization.py)
this compares the normal mAP@0.5 with the AP@0.5 when every class is
treated as one ("is there an object here?"), plus AP@0.5 per class.
A large gap means the boxes are found but get the wrong label, which is
the typical pattern for quality grades such as ripe / half-ripe / rotten.

    python scripts/class_agnostic_map.py tomato-quality

Needs each run's predictions.json, which is kept next to its report but
not committed. Writes reports/evaluation/generalization/<dataset>/class_agnostic.md.
"""

import csv
import json
import statistics
import sys

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.evaluation import metrics  # noqa: E402
from src.evaluation.evaluate import load_ground_truth  # noqa: E402

EVAL_DIR = PROJECT_DIR / "data" / "eval"
OUT_DIR = PROJECT_DIR / "reports" / "evaluation" / "generalization"


def any_class_ap(ground_truths, detections, image_ids):
    """(AP@0.5, AP@0.5:0.95) with all classes merged into one."""

    merged = metrics.coco_average_precision(
        [{**g, "category_id": 0} for g in ground_truths],
        [{**d, "category_id": 0} for d in detections],
        image_ids=image_ids,
    )
    ap = next(iter(merged.values()), [0.0])
    return ap[0], sum(ap) / len(ap)


def method_of(run):
    if run == "coco":
        return "COCO model"
    if run.startswith("text_"):
        return "Text: " + run[len("text_"):].replace("names", "class names")
    return "Examples: " + run.split("_")[1].replace("shot", "-shot")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)

    name = sys.argv[1]
    run_root = OUT_DIR / name
    image_ids, _, ground_truths = load_ground_truth(EVAL_DIR / name / "test" / "instances.json")
    classes = json.loads((EVAL_DIR / name / "manifest.json").read_text())["classes"]

    rows = {}

    for metrics_path in sorted(run_root.glob("*/metrics.json")):
        run_dir = metrics_path.parent
        predictions = run_dir / "predictions.json"

        if not predictions.exists():
            sys.exit(f"{predictions} is missing; rerun scripts/evaluate_generalization.py --datasets {name}")

        detections = json.loads(predictions.read_text())
        ap50, ap = any_class_ap(ground_truths, detections, image_ids)
        per_class = {r["class"]: float(r["AP50"]) for r in csv.DictReader(open(run_dir / "per_class.csv"))}
        mAP50 = json.loads(metrics_path.read_text())["metrics"]["mAP50"]
        rows.setdefault(method_of(run_dir.name), []).append((mAP50, ap50, ap, per_class))

    order = ["COCO model", "Text: class names", "Text: descriptions",
             "Examples: 1-shot", "Examples: 5-shot", "Examples: 10-shot"]
    mean = statistics.mean

    lines = [
        f"# {name}: finding objects vs naming them",
        "",
        "AP@0.5 with all classes merged shows whether the AI finds the objects at all; "
        "mAP@0.5 also needs the right class. Example runs: mean over seeds.",
        "",
        "| Method | mAP@0.5 | Any class AP@0.5 | Any class AP@0.5:0.95 | "
        + " | ".join(f"AP@0.5 {c}" for c in classes) + " |",
        "|---|---|---|---|" + "---|" * len(classes),
    ]

    for method in [m for m in order if m in rows] + [m for m in rows if m not in order]:
        r = rows[method]
        lines.append(
            f"| {method} | {mean(x[0] for x in r):.3f} | {mean(x[1] for x in r):.3f} | "
            f"{mean(x[2] for x in r):.3f} | "
            + " | ".join(f"{mean(x[3].get(c, 0.0) for x in r):.2f}" for c in classes)
            + " |"
        )

    lines += ["", f"Reproduce: `python scripts/class_agnostic_map.py {name}`", ""]
    out = run_root / "class_agnostic.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
