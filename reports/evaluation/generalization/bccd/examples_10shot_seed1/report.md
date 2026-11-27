# Evaluation: BCCD blood cells (bccd)

Model `yoloe-26l-seg.pt`, example boxes (10-shot, seed 1), on 72 images with 945 labelled objects in 3 classes. Generated 2026-11-27T23:50:46 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.105 |
| mAP@0.5 | 0.246 |
| mAP@0.75 | 0.074 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 77.8% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 0.7% |
| F1 | 0.015 |
| Mean IoU of correct boxes | 0.789 |
| True / false positives, misses | 7 / 2 / 938 |
| Inference time per image (median, incl. loading) | 15.6 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.1054 | 0.1054 |
| mAP@0.5 | 0.2462 | 0.2462 |
| mAP@0.75 | 0.0740 | 0.0740 |

By object size (pycocotools): AP small 0.003, medium 0.020, large 0.103.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 7 | 7 | 0.0% |
| medium | 295 | 295 | 0.0% |
| large | 643 | 636 | 1.1% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| background | 1 | | not detected | 680 |
| poor localisation | 1 | | below confidence threshold | 257 |
|  |  | | poor localisation | 1 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| Platelets | 69 | 0.006 | 0.037 | 0.0% | 0.0% | 0.000 |
| RBC | 805 | 0.010 | 0.043 | 0.0% | 0.0% | 0.000 |
| WBC | 71 | 0.300 | 0.659 | 87.5% | 9.9% | 0.789 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets bccd --methods examples --shots 10 --seeds 1
```

Ground truth SHA-256 `c146e0a86e0f9f4e…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
