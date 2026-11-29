"""
How much work would the AI suggestions save? A simulated annotator.

Complements the timed sessions (scripts/effort_report.py), which measure
real annotation time but only on a handful of images by one person.
Here the ground truth of each evaluation dataset plays a perfect
annotator who works through every test image twice:

    manual       draw every ground-truth box
    AI-assisted  ask the AI once, then for each suggestion shown:
                   accept it        if it covers a ground-truth object
                                    with IoU >= --tight-iou and the right label
                   adjust it        if it covers an object (IoU >= 0.5)
                                    but too loosely (move/resize)
                   relabel it       if it covers an object with the wrong label
                   reject it        if it covers no object (false positive
                                    or duplicate)
                 and finally draw every object no suggestion covered.

Suggestions are matched to objects greedily by score, ignoring the
class (IoU >= 0.5), exactly like the class-agnostic AP in
scripts/class_agnostic_map.py; the label is checked afterwards.

Every action gets a time cost. The defaults come from the literature
or are stated assumptions (see COSTS) and can be changed on the command
line, e.g. with your own seconds per box from the timed sessions:

    python scripts/evaluate_generalization.py   # writes predictions.json per run
    python scripts/simulate_effort.py
    python scripts/simulate_effort.py --draw 12.4   # own manual time per box

Writes reports/effort/simulated/summary.md, summary.csv and summary.json.
"""

import argparse
import csv
import json
import statistics
import sys

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from config import AI_DEFAULT_CONFIDENCE, SAM3_DEFAULT_CONFIDENCE  # noqa: E402
from src.evaluation import metrics  # noqa: E402
from src.evaluation.evaluate import load_ground_truth  # noqa: E402

EVAL_DIR = PROJECT_DIR / "data" / "eval"
RUNS_DIR = PROJECT_DIR / "reports" / "evaluation" / "generalization"
OUT_DIR = PROJECT_DIR / "reports" / "effort" / "simulated"

# Seconds per action.
COSTS = {
    # Drawing one tight box. 7 s is extreme clicking, the fastest
    # published way to draw a box (Papadopoulos et al., ICCV 2017);
    # conventional corner dragging took 25.5 s plus checks (Su et al.,
    # 2012). The low value is used so that savings are not overstated.
    "draw": 7.0,
    # Deciding yes/no on a proposed box: 1.6 s on average
    # (Papadopoulos et al., CVPR 2016). Used for accept and reject.
    "verify": 1.6,
    # Assumption: fixing a loose box (drag one or two edges) costs half
    # a fresh drawing, on top of looking at it.
    "adjust": 3.5,
    # Assumption: picking another label from the list costs one more decision.
    "relabel": 1.6,
    # Assumption: clicking "Suggest boxes" and waiting, once per image.
    "request": 2.0,
}

# Method keys as written by evaluate_generalization.py.
METHOD_LABELS = {
    "coco": "COCO model (YOLO11n)",
    "text_names": "YOLOE, class names",
    "text_descriptions": "YOLOE, descriptions",
    # Optional model; its exemplar runs use a different protocol and are left out.
    "sam3_text_names": "SAM 3, class names",
    "sam3_text_descriptions": "SAM 3, descriptions",
}


def method_of(run_name):
    if run_name in METHOD_LABELS:
        return run_name, None

    if run_name.startswith("examples_"):
        shots = int(run_name.split("_")[1].replace("shot", ""))
        return f"examples_{shots}", shots

    return None, None


def method_label(method):
    if method.startswith("examples_"):
        return f"YOLOE, {method.split('_')[1]} example boxes"

    return METHOD_LABELS[method]


def app_confidence(method):
    if method.startswith("sam3"):
        return SAM3_DEFAULT_CONFIDENCE["labels"]

    if method == "coco":
        return AI_DEFAULT_CONFIDENCE["coco"]

    if method.startswith("examples"):
        return AI_DEFAULT_CONFIDENCE["examples"]

    return AI_DEFAULT_CONFIDENCE["labels"]


def simulate_image(ground_truths, detections, tight_iou):
    """Action counts for one image. Detections are already filtered by confidence."""

    counts = defaultdict(int)
    counts["objects"] = len(ground_truths)
    counts["shown"] = len(detections)

    if not detections:
        counts["drawn"] = len(ground_truths)
        return counts

    detections = sorted(detections, key=lambda d: -d["score"])

    if ground_truths:
        status, gt_match, det_iou = metrics.match_image_class(detections, ground_truths, 0.5)
    else:
        status, gt_match, det_iou = [0] * len(detections), [], [0.0] * len(detections)

    matched_gt = {int(d): g for g, d in enumerate(gt_match) if d >= 0}

    for d_index, detection in enumerate(detections):
        g_index = matched_gt.get(d_index)

        if g_index is None or status[d_index] != 1:
            counts["rejected"] += 1
            continue

        right_label = detection["category_id"] == ground_truths[g_index]["category_id"]
        tight = det_iou[d_index] >= tight_iou

        if right_label and tight:
            counts["accepted"] += 1
        else:
            counts["corrected"] += 1
            counts["adjusted"] += 0 if tight else 1
            counts["relabelled"] += 0 if right_label else 1

    counts["drawn"] = sum(1 for d in gt_match if d < 0)
    return counts


def seconds(counts, costs, images):
    manual = counts["objects"] * costs["draw"]

    assisted = (
        images * costs["request"]
        + counts["shown"] * costs["verify"]
        + counts["adjusted"] * costs["adjust"]
        + counts["relabelled"] * costs["relabel"]
        + counts["drawn"] * costs["draw"]
    )

    return manual, assisted


def simulate_run(ground_truths, detections, image_ids, threshold, tight_iou, costs):
    gts = defaultdict(list)
    dets = defaultdict(list)

    for g in ground_truths:
        if not g.get("iscrowd"):
            gts[g["image_id"]].append(g)

    for d in detections:
        if d["score"] >= threshold:
            dets[d["image_id"]].append(d)

    totals = defaultdict(int)
    slower_images = 0

    for image_id in image_ids:
        counts = simulate_image(gts[image_id], dets[image_id], tight_iou)

        for key, value in counts.items():
            totals[key] += value

        manual, assisted = seconds(counts, costs, 1)

        if assisted > manual:
            slower_images += 1

    manual, assisted = seconds(totals, costs, len(image_ids))
    objects = max(totals["objects"], 1)

    return {
        "threshold": threshold,
        "images": len(image_ids),
        "objects": totals["objects"],
        "shown": totals["shown"],
        "accepted": totals["accepted"],
        "corrected": totals["corrected"],
        "adjusted": totals["adjusted"],
        "relabelled": totals["relabelled"],
        "rejected": totals["rejected"],
        "drawn": totals["drawn"],
        "boxes_not_drawn": 1 - totals["drawn"] / objects,
        "manual_s_per_box": manual / objects,
        "assisted_s_per_box": assisted / objects,
        "time_saved": 1 - assisted / manual if manual else 0.0,
        "images_slower_with_ai": slower_images / max(len(image_ids), 1),
    }


# Confidences tried for the best-F1 setting (same grid as evaluate_generalization.py).
SWEEP = [0.01, 0.02, 0.03, 0.04] + [round(0.05 * i, 2) for i in range(1, 20)]


def best_f1_threshold(ground_truths, detections):
    """Confidence with the highest F1 at IoU 0.5 (ties: the lower one)."""

    scores = {t: metrics.operating_point(ground_truths, detections, score_threshold=t)["f1"] for t in SWEEP}
    return max(SWEEP, key=lambda t: (scores[t], -t))


def mean(values):
    return statistics.mean(values) if values else None


def pct(value):
    return "–" if value is None else f"{value * 100:.0f}%"


def secs(value):
    return "–" if value is None else f"{value:.1f}"


def main():
    parser = argparse.ArgumentParser(description="Simulated annotation effort, manual vs AI-assisted.")
    parser.add_argument("--runs-dir", default=str(RUNS_DIR),
                        help="folder written by evaluate_generalization.py (needs predictions.json per run)")
    parser.add_argument("--datasets", nargs="*", help="default: every dataset with saved runs")
    parser.add_argument("--tight-iou", type=float, default=0.7,
                        help="IoU at which a suggestion is accepted without adjusting (default 0.7)")
    parser.add_argument("--out", default=str(OUT_DIR))

    for name, value in COSTS.items():
        parser.add_argument(f"--{name}", type=float, default=value, help=f"seconds (default {value})")

    args = parser.parse_args()
    costs = {name: getattr(args, name) for name in COSTS}
    runs_dir = Path(args.runs_dir)

    rows = []

    for dataset_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        dataset = dataset_dir.name

        if args.datasets and dataset not in args.datasets:
            continue

        gt_path = EVAL_DIR / dataset / "test" / "instances.json"

        if not gt_path.exists():
            print(f"skip {dataset}: no ground truth at {gt_path} (run scripts/prepare_datasets.py)")
            continue

        images, _, ground_truths = load_ground_truth(gt_path)
        image_ids = sorted(images)

        for run_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
            method, shots = method_of(run_dir.name)
            predictions = run_dir / "predictions.json"

            if method is None or not predictions.exists():
                continue

            detections = json.loads(predictions.read_text())
            settings = {"app default": app_confidence(method)}
            settings["best F1"] = best_f1_threshold(ground_truths, detections)

            for setting, threshold in settings.items():
                result = simulate_run(ground_truths, detections, image_ids, threshold, args.tight_iou, costs)
                rows.append({"dataset": dataset, "run": run_dir.name, "method": method,
                             "shots": shots, "setting": setting, **result})

                print(f"{dataset:18} {run_dir.name:24} {setting:11} conf {threshold:<5} "
                      f"not drawn {pct(result['boxes_not_drawn']):>4}  "
                      f"time saved {pct(result['time_saved']):>5}")

    if not rows:
        sys.exit("No runs with predictions.json found. Run scripts/evaluate_generalization.py first.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fields = [k for k in rows[0] if k != "shots"] + ["shots"]

    with open(out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    (out / "summary.json").write_text(json.dumps({
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "costs_seconds": costs,
        "tight_iou": args.tight_iou,
        "rows": rows,
    }, indent=2))

    write_markdown(out / "summary.md", rows, costs, args)
    print(f"\nwrote {out / 'summary.md'}")


def write_markdown(path, rows, costs, args):
    # Average over example seeds: one row per dataset, method and setting.
    grouped = defaultdict(list)

    for row in rows:
        grouped[(row["dataset"], row["method"], row["setting"])].append(row)

    datasets = sorted({r["dataset"] for r in rows})
    methods = sorted({r["method"] for r in rows},
                     key=lambda m: (m.startswith("sam3"), m != "coco", m != "text_names",
                                    m != "text_descriptions", m))

    def cell(dataset, method, setting, key, fmt):
        group = grouped.get((dataset, method, setting))
        return fmt(mean([g[key] for g in group])) if group else "–"

    lines = [
        "# Simulated annotation effort: manual vs AI-assisted",
        "",
        f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} by "
        "`python scripts/simulate_effort.py`.",
        "",
        "The ground truth of each test set plays a perfect annotator (see the script's docstring). "
        "This is a model of the work, not a measurement of a person: it shows how many boxes the AI "
        "takes off the annotator's hands and what that is worth under stated time costs. "
        "The timed sessions (`scripts/effort_report.py`) measure the real time.",
        "",
        "Time costs in seconds: "
        + ", ".join(f"{k} {v:g}" for k, v in costs.items())
        + f". A suggestion counts as tight enough to accept unchanged at IoU ≥ {args.tight_iou:g}.",
        "",
    ]

    for setting, title, note in (
        ("app default", "With the app's default confidence",
         "What a user gets without touching the slider (0.05 for YOLOE, 0.25 for COCO, 0.5 for SAM 3)."),
        ("best F1", "With the confidence at its best-F1 value for the dataset",
         "Optimistic: the threshold was chosen on these test images."),
    ):
        if not any(r["setting"] == setting for r in rows):
            continue

        lines += [f"## {title}", "", note, "", "### Time saved per box (simulated)", ""]
        header = "| Dataset | " + " | ".join(method_label(m) for m in methods) + " |"
        lines += [header, "|---|" + "---|" * len(methods)]

        for dataset in datasets:
            lines.append(f"| {dataset} | " + " | ".join(
                cell(dataset, m, setting, "time_saved", pct) for m in methods) + " |")

        lines += ["", "### Boxes the annotator did not have to draw", "", header,
                  "|---|" + "---|" * len(methods)]

        for dataset in datasets:
            lines.append(f"| {dataset} | " + " | ".join(
                cell(dataset, m, setting, "boxes_not_drawn", pct) for m in methods) + " |")

        lines += ["", "### Actions per object (mean over example seeds)", "",
                  "| Dataset | Method | Objects | Shown | Accepted | Corrected | Rejected | Drawn | "
                  "Manual s/box | Assisted s/box | Images slower with AI |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]

        for dataset in datasets:
            for m in methods:
                group = grouped.get((dataset, m, setting))

                if not group:
                    continue

                def avg(key):
                    return mean([g[key] for g in group])

                lines.append(
                    f"| {dataset} | {method_label(m)} | {avg('objects'):.0f} | {avg('shown'):.0f} | "
                    f"{avg('accepted'):.0f} | {avg('corrected'):.0f} | {avg('rejected'):.0f} | "
                    f"{avg('drawn'):.0f} | {secs(avg('manual_s_per_box'))} | "
                    f"{secs(avg('assisted_s_per_box'))} | {pct(avg('images_slower_with_ai'))} |")

        lines.append("")

    lines += [
        "## Limits",
        "",
        "- A perfect annotator: no hesitation, no mistakes, every object found. Real people also "
        "spend time scanning the image, which both modes share and which this ignores.",
        "- `draw` and `verify` come from crowdsourcing studies; `adjust`, `relabel` and `request` "
        "are assumptions. Rerun with `--draw <seconds>` from your own timed manual sessions.",
        "- The COCO model's suggestions with class names outside the dataset are dropped by the "
        "evaluation, while the app shows them as *(new label)*; its rejections are undercounted.",
        "- Small test sets (23–100 images); the example-box rows are means over the seeds that were run.",
        "",
    ]

    path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
