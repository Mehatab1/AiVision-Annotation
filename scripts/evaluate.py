"""
Evaluate the detector on labelled data and write a report.

COCO val2017 subset (run scripts/prepare_coco_subset.py first):
    python scripts/evaluate.py --gt data/eval/coco_val2017_500_seed42/instances.json

Your own annotations, from an export zip of this app:
    python scripts/evaluate.py --export data/exports/visionlab_completed_<date>.zip

Results go to reports/evaluation/<dataset name>/ unless --out is given.
"""

import argparse
import json
import sys
import tempfile
import zipfile

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.evaluation.evaluate import evaluate_dataset  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Evaluate the detector on labelled data.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--gt", help="COCO ground truth json (images are looked up next to it)")
    source.add_argument("--export", help="export zip created by this app")
    parser.add_argument("--images", help="image folder (default: images/ next to the json)")
    parser.add_argument("--out", help="output folder (default: reports/evaluation/<dataset>)")
    parser.add_argument("--model", help="weights file (default: models/yolo11n.pt)")
    parser.add_argument("--conf", type=float, default=0.001, help="lowest confidence kept for mAP")
    parser.add_argument("--operating-conf", type=float, default=0.25,
                        help="confidence for precision/recall (the app default)")
    parser.add_argument("--failure-images", type=int, default=12)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as temp:
        if args.export:
            with zipfile.ZipFile(args.export) as archive:
                archive.extractall(temp)

            root = next(Path(temp).iterdir())
            gt_path = root / "annotations.coco.json"
            images_dir = Path(args.images) if args.images else root / "images"
            name = "own_" + root.name
        else:
            gt_path = Path(args.gt)
            images_dir = Path(args.images) if args.images else gt_path.parent / "images"
            name = gt_path.parent.name

        out_dir = Path(args.out) if args.out else PROJECT_DIR / "reports" / "evaluation" / name

        results = evaluate_dataset(
            gt_path=gt_path,
            images_dir=images_dir,
            out_dir=out_dir,
            model_path=args.model,
            conf=args.conf,
            score_threshold=args.operating_conf,
            failure_images=args.failure_images,
            dataset_name=name,
        )

    print(json.dumps(results["metrics"], indent=2))

    if results["pycocotools"]:
        print("pycocotools mAP@0.5:0.95 = {:.4f}, mAP@0.5 = {:.4f}".format(
            results["pycocotools"]["AP50_95"], results["pycocotools"]["AP50"]))

    print(f"Report: {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
