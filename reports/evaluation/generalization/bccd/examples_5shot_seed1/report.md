# Evaluation: BCCD blood cells (bccd)

Model `yoloe-26l-seg.pt`, example boxes (5-shot, seed 1), on 72 images with 945 labelled objects in 3 classes. Generated 2026-11-27T23:50:38 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.110 |
| mAP@0.5 | 0.257 |
| mAP@0.75 | 0.076 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 29.4% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 0.5% |
| F1 | 0.010 |
| Mean IoU of correct boxes | 0.698 |
| True / false positives, misses | 5 / 12 / 940 |
| Inference time per image (median, incl. loading) | 15.0 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.1095 | 0.1095 |
| mAP@0.5 | 0.2570 | 0.2570 |
| mAP@0.75 | 0.0764 | 0.0764 |

By object size (pycocotools): AP small 0.003, medium 0.026, large 0.107.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 7 | 7 | 0.0% |
| medium | 295 | 293 | 0.7% |
| large | 643 | 640 | 0.5% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| poor localisation | 9 | | not detected | 696 |
| background | 3 | | below confidence threshold | 235 |
|  |  | | poor localisation | 9 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| Platelets | 69 | 0.008 | 0.046 | 15.4% | 2.9% | 0.544 |
| RBC | 805 | 0.015 | 0.056 | 0.0% | 0.0% | 0.000 |
| WBC | 71 | 0.305 | 0.669 | 75.0% | 4.2% | 0.801 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets bccd --methods examples --shots 5 --seeds 1
```

Ground truth SHA-256 `c146e0a86e0f9f4e…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
