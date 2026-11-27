# Evaluation: BCCD blood cells (bccd)

Model `yoloe-26l-seg.pt`, example boxes (5-shot, seed 2), on 72 images with 945 labelled objects in 3 classes. Generated 2026-11-27T23:50:40 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.135 |
| mAP@0.5 | 0.311 |
| mAP@0.75 | 0.091 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 37.5% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 0.3% |
| F1 | 0.006 |
| Mean IoU of correct boxes | 0.755 |
| True / false positives, misses | 3 / 5 / 942 |
| Inference time per image (median, incl. loading) | 14.7 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.1351 | 0.1351 |
| mAP@0.5 | 0.3114 | 0.3114 |
| mAP@0.75 | 0.0907 | 0.0907 |

By object size (pycocotools): AP small 0.003, medium 0.064, large 0.154.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 7 | 7 | 0.0% |
| medium | 295 | 295 | 0.0% |
| large | 643 | 640 | 0.5% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| background | 3 | | below confidence threshold | 711 |
| poor localisation | 1 | | not detected | 229 |
| wrong class | 1 | | wrong class | 1 |
|  |  | | poor localisation | 1 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| Platelets | 69 | 0.009 | 0.052 | 0.0% | 0.0% | 0.000 |
| RBC | 805 | 0.154 | 0.376 | 50.0% | 0.1% | 0.685 |
| WBC | 71 | 0.242 | 0.507 | 66.7% | 2.8% | 0.790 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets bccd --methods examples --shots 5 --seeds 2
```

Ground truth SHA-256 `c146e0a86e0f9f4e…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
