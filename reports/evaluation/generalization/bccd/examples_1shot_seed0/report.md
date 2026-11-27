# Evaluation: BCCD blood cells (bccd)

Model `yoloe-26l-seg.pt`, example boxes (1-shot, seed 0), on 72 images with 945 labelled objects in 3 classes. Generated 2026-11-27T23:50:30 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.094 |
| mAP@0.5 | 0.238 |
| mAP@0.75 | 0.052 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 25.0% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 0.4% |
| F1 | 0.008 |
| Mean IoU of correct boxes | 0.649 |
| True / false positives, misses | 4 / 12 / 941 |
| Inference time per image (median, incl. loading) | 14.2 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.0945 | 0.0945 |
| mAP@0.5 | 0.2380 | 0.2380 |
| mAP@0.75 | 0.0519 | 0.0519 |

By object size (pycocotools): AP small 0.002, medium 0.021, large 0.093.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 7 | 7 | 0.0% |
| medium | 295 | 292 | 1.0% |
| large | 643 | 642 | 0.2% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| poor localisation | 9 | | not detected | 841 |
| background | 3 | | below confidence threshold | 91 |
|  |  | | poor localisation | 9 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| Platelets | 69 | 0.012 | 0.074 | 21.4% | 4.3% | 0.580 |
| RBC | 805 | 0.002 | 0.005 | 0.0% | 0.0% | 0.000 |
| WBC | 71 | 0.269 | 0.636 | 50.0% | 1.4% | 0.857 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets bccd --methods examples --shots 1 --seeds 0
```

Ground truth SHA-256 `c146e0a86e0f9f4e…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
