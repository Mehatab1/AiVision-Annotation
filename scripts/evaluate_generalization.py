"""
How well do the AI suggestions work on image types and classes the
models were not built for?

Runs each method on each dataset prepared by scripts/prepare_datasets.py
and writes one full report per run plus a summary:

    reports/evaluation/generalization/summary.md   tables for the report
    reports/evaluation/generalization/summary.csv  one row per run
    reports/evaluation/generalization/<dataset>/<method>/report.md ...

Methods (the same ones the Annotate page offers):
    coco          YOLO11n with its fixed 80 COCO classes (baseline)
    names         YOLOE, text prompts = the class names
    descriptions  YOLOE, text prompts = a plain-English description per class
    examples      YOLOE, k example boxes per class from the reference split

    python scripts/prepare_datasets.py
    python scripts/evaluate_generalization.py
    python scripts/evaluate_generalization.py --datasets bccd --methods examples --shots 10 --seeds 0
    python scripts/evaluate_generalization.py --summary-only   # rebuild tables from saved runs

Besides mAP, each run is scored at every confidence from 0.01 to 0.95,
because no single confidence is the best setting everywhere:
the summary reports the best F1 and the confidence where it occurs,
which tells a user where to put the slider for that kind of image.
"""

import argparse
import csv
import json
import statistics
import sys

from datetime import datetime, timezone
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from config import AI_DEFAULT_CONFIDENCE  # noqa: E402
from src.evaluation import metrics  # noqa: E402
from src.evaluation.evaluate import evaluate_dataset, load_ground_truth  # noqa: E402

EVAL_DIR = PROJECT_DIR / "data" / "eval"
METHODS = ("coco", "names", "descriptions", "examples")

# Optional SAM 3 runs (need models/sam3/sam3.pt); not part of the default set.
SAM3_METHODS = ("sam3_names", "sam3_descriptions", "sam3_exemplars")

# Confidence thresholds scored for every run. Open-vocabulary scores
# are often low on unfamiliar images, hence the fine steps near zero.
SWEEP = [0.01, 0.02, 0.03, 0.04] + [round(0.05 * i, 2) for i in range(1, 20)]


def threshold_sweep(ground_truths, detections):
    """Precision, recall and F1 at each confidence in SWEEP, and the best F1."""

    points = {}

    for threshold in SWEEP:
        point = metrics.operating_point(ground_truths, detections, score_threshold=threshold)
        points[threshold] = {k: point[k] for k in ("precision", "recall", "f1")}

    best = max(SWEEP, key=lambda t: (points[t]["f1"], -t))
    return {"points": points, "best_threshold": best, **{f"best_{k}": v for k, v in points[best].items()}}


def run_record(dataset, run_dir, ground_truths):
    """One summary row from a finished run folder (metrics.json + predictions.json)."""

    results = json.loads((run_dir / "metrics.json").read_text())
    detections = json.loads((run_dir / "predictions.json").read_text())
    settings = results["settings"]
    m = results["metrics"]
    key = run_dir.name

    if settings.get("ignored_exemplars"):
        from src.evaluation.open_vocab_eval import mark_ignored

        ground_truths = mark_ignored(ground_truths, settings["ignored_exemplars"])

    if key == "coco":
        method = "coco"
    elif key.startswith("sam3_text_"):
        method = "sam3_" + key[len("sam3_text_"):]
    elif key == "sam3_exemplars":
        method = "sam3_exemplars"
    elif key.startswith("text_"):
        method = key[len("text_"):]
    else:
        method = "examples"

    sweep = threshold_sweep(ground_truths, detections)

    return {
        "dataset": dataset,
        "method": method,
        "run": key,
        "shots": settings.get("shots"),
        "seed": settings.get("seed"),
        "images": results["data"]["images"],
        "objects": results["data"]["objects"],
        "mAP50": m["mAP50"],
        "mAP50_95": m["mAP50_95"],
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "best_f1": sweep["best_f1"],
        "best_threshold": sweep["best_threshold"],
        "best_precision": sweep["best_precision"],
        "best_recall": sweep["best_recall"],
        "ms_per_image": results["speed_ms_per_image"]["median"],
        "sweep": sweep["points"],
        "settings": {k: v for k, v in settings.items()
                     if k in ("method", "prompts", "example_boxes", "example_images", "model_sha256")},
    }


def _prepared():
    # Datasets from prepare_datasets.py have a test split; the COCO subset does not.
    return sorted(p.parent.parent.name for p in EVAL_DIR.glob("*/test/instances.json"))


def _command(dataset, method, shots=None, seed=None):
    parts = [f"python scripts/evaluate_generalization.py --datasets {dataset} --methods {method}"]

    if shots is not None:
        parts.append(f"--shots {shots} --seeds {seed}")

    return " ".join(parts)


def run_dataset(name, args, detector, sam3=None):
    manifest = json.loads((EVAL_DIR / name / "manifest.json").read_text())
    test_gt = EVAL_DIR / name / "test" / "instances.json"
    test_images = test_gt.parent / "images"
    _, categories, ground_truths = load_ground_truth(test_gt)
    out_root = Path(args.out) / name
    runs = []

    def record(key):
        row = run_record(name, out_root / key, ground_truths)
        runs.append(row)
        print(f"{name:18} {key:28} mAP50 {row['mAP50']:.3f}  mAP50-95 {row['mAP50_95']:.3f}  "
              f"best F1 {row['best_f1']:.2f} at {row['best_threshold']}", flush=True)

    common = dict(
        gt_path=test_gt,
        images_dir=test_images,
        conf=args.conf,
        score_threshold=args.operating_conf,
        dataset_name=f"{manifest['title']} ({name})",
    )

    if "coco" in args.methods:
        evaluate_dataset(
            out_dir=out_root / "coco", failure_images=args.failure_images,
            command=_command(name, "coco"), **common,
        )
        record("coco")

    from src.evaluation.open_vocab_eval import ExampleBoxes, SameImageExemplars, TextPrompts

    if sam3 is not None:
        if "sam3_names" in args.methods:
            evaluate_dataset(
                out_dir=out_root / "sam3_text_names", failure_images=args.failure_images,
                method=TextPrompts(sam3, categories), command=_command(name, "sam3_names"), **common,
            )
            record("sam3_text_names")

        if "sam3_descriptions" in args.methods and manifest["descriptions"]:
            evaluate_dataset(
                out_dir=out_root / "sam3_text_descriptions", failure_images=args.failure_images,
                method=TextPrompts(sam3, categories, manifest["descriptions"]),
                command=_command(name, "sam3_descriptions"), **common,
            )
            record("sam3_text_descriptions")

        if "sam3_exemplars" in args.methods:
            images, _, _ = load_ground_truth(test_gt)
            evaluate_dataset(
                out_dir=out_root / "sam3_exemplars", failure_images=args.failure_images,
                method=SameImageExemplars(sam3, categories, images, ground_truths),
                command=_command(name, "sam3_exemplars"), **common,
            )
            record("sam3_exemplars")

    if detector is None:
        return manifest, runs

    if "names" in args.methods:
        method = TextPrompts(detector, categories)
        evaluate_dataset(
            out_dir=out_root / "text_names", failure_images=args.failure_images,
            method=method, command=_command(name, "names"), **common,
        )
        record("text_names")

    if "descriptions" in args.methods and manifest["descriptions"]:
        method = TextPrompts(detector, categories, manifest["descriptions"])
        evaluate_dataset(
            out_dir=out_root / "text_descriptions", failure_images=args.failure_images,
            method=method, command=_command(name, "descriptions"), **common,
        )
        record("text_descriptions")

    if "examples" in args.methods:
        reference_gt = EVAL_DIR / name / "reference" / "instances.json"
        ref_images, _, ref_truths = load_ground_truth(reference_gt)

        for shots in args.shots:
            for seed in args.seeds:
                method = ExampleBoxes(
                    detector, categories, ref_images, ref_truths,
                    reference_gt.parent / "images", shots, seed,
                )
                # Failure images only for one run per setting, to keep the folder small.
                primary = shots == max(args.shots) and seed == args.seeds[0]
                evaluate_dataset(
                    out_dir=out_root / method.key,
                    failure_images=args.failure_images if primary else 0,
                    method=method, command=_command(name, "examples", shots, seed), **common,
                )
                record(method.key)

    return manifest, runs


def _cell(values, digits=3):
    values = [v for v in values if v is not None]

    if not values:
        return "–"

    if len(values) == 1:
        return f"{values[0]:.{digits}f}"

    return f"{statistics.mean(values):.{digits}f} ({min(values):.{digits}f}–{max(values):.{digits}f})"


def write_summary(out, manifests, runs, args, environment):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    (out / "summary.json").write_text(json.dumps({
        "created": datetime.now(timezone.utc).isoformat(),
        "settings": {
            "prediction_confidence": args.conf,
            "operating_point_confidence": args.operating_conf,
        },
        "environment": environment,
        "datasets": manifests,
        "runs": runs,
    }, indent=2))

    fields = ["dataset", "method", "run", "shots", "seed", "images", "objects",
              "mAP50", "mAP50_95", "precision", "recall", "f1",
              "best_f1", "best_threshold", "best_precision", "best_recall", "ms_per_image"]

    with open(out / "summary.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)

    columns = [("coco", None, "COCO model (YOLO11n)"), ("names", None, "Text: class names"),
               ("descriptions", None, "Text: descriptions")]
    shots = sorted({r["shots"] for r in runs if r["method"] == "examples"})
    seeds = sorted({r["seed"] for r in runs if r["method"] == "examples"})
    columns += [("examples", k, f"Examples: {k}-shot") for k in shots]
    # Optional SAM 3 runs, shown only when present.
    sam3_columns = [("sam3_names", None, "SAM 3: class names"),
                    ("sam3_descriptions", None, "SAM 3: descriptions"),
                    ("sam3_exemplars", None, "SAM 3: 1 box in the image")]
    columns += [c for c in sam3_columns if any(r["method"] == c[0] for r in runs)]

    def values(dataset, method, shots, metric):
        return [r[metric] for r in runs
                if r["dataset"] == dataset and r["method"] == method and r["shots"] == shots]

    def table(metric, digits=3):
        lines = [
            "| Dataset | Domain | Test images / objects | " + " | ".join(c[2] for c in columns) + " |",
            "|---|---|---|" + "---|" * len(columns),
        ]

        for name, manifest in manifests.items():
            lines.append(
                f"| {manifest['title']} | {manifest['domain']} | "
                f"{manifest['test']['images']} / {manifest['test']['objects']} | "
                + " | ".join(_cell(values(name, method, shots, metric), digits)
                             for method, shots, _ in columns)
                + " |"
            )

        return lines

    # Datasets added later (partial runs) may have run on another machine.
    environments = {name: m.get("environment", environment) for name, m in manifests.items()}
    machines = {e.get("gpu") or "CPU" for e in environments.values()}
    where = f"on {machines.pop()}" if len(machines) == 1 else "(machines per dataset under Reproduce)"

    lines = [
        "# Generalisation: AI suggestions on new image types and classes",
        "",
        f"Generated {datetime.now(timezone.utc).isoformat()[:19]} UTC {where}. "
        "Each dataset is evaluated on its own "
        "validation/test images; example boxes come only from its training split.",
        "",
        *([
            "SAM 3 columns (optional model, `--methods sam3_names sam3_descriptions sam3_exemplars`): "
            "*1 box in the image* gives SAM 3 one real box per class of the image itself, as a user "
            "drawing the first box would; those boxes are excluded from scoring, so the column "
            "measures how well it finds the remaining objects.",
            "",
        ] if any(r["method"].startswith("sam3") for r in runs) else []),
        "## mAP@0.5",
        "",
        *table("mAP50"),
        "",
        "## mAP@0.5:0.95",
        "",
        *table("mAP50_95"),
        "",
        "## Best F1 over confidence thresholds",
        "",
        "What an annotator gets with the slider set well for this kind of image.",
        "",
        *table("best_f1", 2),
        "",
        "Confidence where that best F1 occurs:",
        "",
        *table("best_threshold", 2),
        "",
        f"## Recall at confidence {args.operating_conf}",
        "",
        f"The app starts the slider at {AI_DEFAULT_CONFIDENCE['labels']} for *Your labels* and "
        f"*Your example boxes*, and at {AI_DEFAULT_CONFIDENCE['coco']} for the COCO model.",
        "",
        *table("recall", 2),
        "",
        f"## Precision at confidence {args.operating_conf}",
        "",
        *table("precision", 2),
        "",
        "## How to read this",
        "",
        "- **COCO model**: YOLO11n with its 80 fixed classes. It can only score on dataset classes "
        "that are also COCO classes (here elephant and zebra); every other class is 0 by construction.",
        "- **Text: class names**: YOLOE-26l told to look for each class by its name, the way a "
        "label is typed in the app.",
        "- **Text: descriptions**: the same, with a plain-English AI description where the name "
        "is an abbreviation or unclear (e.g. RBC → red blood cell); – where none was needed.",
        f"- **Examples: k-shot**: k boxes per class from the training split, averaged into one "
        f"visual embedding per class; mean over seeds {', '.join(map(str, seeds))} with the "
        "range in brackets.",
        f"- mAP uses predictions down to confidence {args.conf} (COCO protocol). Precision and "
        "recall count a box as correct at IoU ≥ 0.5.",
        "- Each run has a full report (per class AP, error types, failure images) in "
        "`<dataset>/<method>/report.md`.",
        "",
        "## Datasets",
        "",
        "| Dataset | Classes | Descriptions used | Source | Licence |",
        "|---|---|---|---|---|",
    ]

    for name, manifest in manifests.items():
        descriptions = ", ".join(f"{k} → {v}" for k, v in manifest["descriptions"].items()) or "–"
        lines.append(
            f"| {manifest['title']} | {', '.join(manifest['classes'])} | {descriptions} | "
            f"{manifest['source']} | {manifest['licence']} |"
        )

    lines += [
        "",
        "## Reproduce",
        "",
        "```",
        "python scripts/download_models.py",
        "python scripts/prepare_datasets.py",
        "python scripts/evaluate_generalization.py",
        "```",
        "",
    ]

    def software(env):
        return (f"Python {env.get('python')}, torch {env.get('torch')}, "
                f"ultralytics {env.get('ultralytics')}")

    if len({json.dumps(e, sort_keys=True) for e in environments.values()}) == 1:
        lines += [f"{software(next(iter(environments.values())))}.", ""]
    else:
        lines += [
            f"- {manifests[name]['title']}: {env.get('gpu') or 'CPU'}, {software(env)}"
            for name, env in environments.items()
        ] + [""]

    (out / "summary.md").write_text("\n".join(lines))
    return out / "summary.md"


def main():
    parser = argparse.ArgumentParser(description="Evaluate the AI suggestions on non-COCO datasets.")
    parser.add_argument("--datasets", nargs="*", help="default: every prepared dataset")
    parser.add_argument("--methods", nargs="*", default=list(METHODS), choices=METHODS + SAM3_METHODS)
    parser.add_argument("--shots", nargs="*", type=int, default=[1, 5, 10])
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--conf", type=float, default=0.001, help="lowest confidence kept for mAP")
    parser.add_argument("--operating-conf", type=float, default=0.25)
    parser.add_argument("--failure-images", type=int, default=4)
    parser.add_argument("--out", default=str(PROJECT_DIR / "reports" / "evaluation" / "generalization"))
    parser.add_argument("--summary-only", action="store_true",
                        help="rebuild the summary from saved runs without running any model")
    args = parser.parse_args()

    datasets = args.datasets or _prepared()

    if not datasets:
        sys.exit("No prepared datasets. Run: python scripts/prepare_datasets.py")

    from src.evaluation.evaluate import _environment

    if args.summary_only:
        manifests, runs = {}, []

        for name in datasets:
            manifests[name] = json.loads((EVAL_DIR / name / "manifest.json").read_text())
            _, _, ground_truths = load_ground_truth(EVAL_DIR / name / "test" / "instances.json")

            for run_dir in sorted((Path(args.out) / name).glob("*/metrics.json")):
                runs.append(run_record(name, run_dir.parent, ground_truths))
                manifests[name].setdefault(
                    "environment", json.loads(run_dir.read_text()).get("environment")
                )

        print(f"Summary: {write_summary(args.out, manifests, runs, args, _environment())}")
        return

    detector = sam3 = None

    if set(args.methods) & {"names", "descriptions", "examples"}:
        from src.ai_detection.open_vocab import OpenVocabDetector

        detector = OpenVocabDetector()

    if set(args.methods) & set(SAM3_METHODS):
        from src.ai_detection.sam3_detector import Sam3Detector

        sam3 = Sam3Detector()

    manifests, runs = {}, []
    environment = _environment()

    for name in datasets:
        manifest, dataset_runs = run_dataset(name, args, detector, sam3)
        manifests[name] = {**manifest, "environment": environment}
        runs += dataset_runs

    # A partial run (some datasets or methods) only adds to an existing summary.
    summary_json = Path(args.out) / "summary.json"

    if summary_json.exists() and (args.datasets or set(args.methods) != set(METHODS)):
        previous = json.loads(summary_json.read_text())
        done = {(r["dataset"], r["run"]) for r in runs}
        runs = [r for r in previous["runs"] if (r["dataset"], r["run"]) not in done] + runs
        # Earlier datasets keep the machine they ran on.
        earlier = {
            name: {"environment": previous["environment"], **manifest}
            for name, manifest in previous["datasets"].items()
        }
        manifests = {**earlier, **manifests}

    path = write_summary(args.out, manifests, runs, args, environment)
    print(f"Summary: {path}")


if __name__ == "__main__":
    main()
