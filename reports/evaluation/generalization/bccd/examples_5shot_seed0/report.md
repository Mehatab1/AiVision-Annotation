# Evaluation: BCCD blood cells (bccd)

Model `yoloe-26l-seg.pt`, example boxes (5-shot, seed 0), on 72 images with 945 labelled objects in 3 classes. Generated 2026-11-27T23:50:36 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.093 |
| mAP@0.5 | 0.203 |
| mAP@0.75 | 0.070 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 14.6% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 0.6% |
| F1 | 0.012 |
| Mean IoU of correct boxes | 0.643 |
| True / false positives, misses | 6 / 35 / 939 |
| Inference time per image (median, incl. loading) | 15.8 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.0929 | 0.0929 |
| mAP@0.5 | 0.2033 | 0.2033 |
| mAP@0.75 | 0.0703 | 0.0703 |

By object size (pycocotools): AP small 0.002, medium 0.019, large 0.092.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 7 | 7 | 0.0% |
| medium | 295 | 291 | 1.4% |
| large | 643 | 641 | 0.3% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| background | 19 | | not detected | 807 |
| poor localisation | 16 | | below confidence threshold | 116 |
|  |  | | poor localisation | 16 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| Platelets | 69 | 0.006 | 0.034 | 10.5% | 5.8% | 0.571 |
| RBC | 805 | 0.008 | 0.016 | 0.0% | 0.0% | 0.000 |
| WBC | 71 | 0.265 | 0.560 | 66.7% | 2.8% | 0.785 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets bccd --methods examples --shots 5 --seeds 0
```

Ground truth SHA-256 `c146e0a86e0f9f4e…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
