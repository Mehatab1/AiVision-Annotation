# Evaluation: BCCD blood cells (bccd)

Model `yoloe-26l-seg.pt`, example boxes (10-shot, seed 2), on 72 images with 945 labelled objects in 3 classes. Generated 2026-11-27T23:50:48 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.109 |
| mAP@0.5 | 0.259 |
| mAP@0.75 | 0.071 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 44.4% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 1.3% |
| F1 | 0.025 |
| Mean IoU of correct boxes | 0.773 |
| True / false positives, misses | 12 / 15 / 933 |
| Inference time per image (median, incl. loading) | 15.5 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.1095 | 0.1095 |
| mAP@0.5 | 0.2587 | 0.2587 |
| mAP@0.75 | 0.0706 | 0.0706 |

By object size (pycocotools): AP small 0.003, medium 0.068, large 0.124.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 7 | 7 | 0.0% |
| medium | 295 | 295 | 0.0% |
| large | 643 | 631 | 1.9% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 8 | | below confidence threshold | 753 |
| poor localisation | 4 | | not detected | 168 |
| background | 3 | | wrong class | 8 |
|  |  | | poor localisation | 4 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| Platelets | 69 | 0.008 | 0.048 | 0.0% | 0.0% | 0.000 |
| RBC | 805 | 0.158 | 0.397 | 46.7% | 0.9% | 0.733 |
| WBC | 71 | 0.162 | 0.331 | 83.3% | 7.0% | 0.829 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets bccd --methods examples --shots 10 --seeds 2
```

Ground truth SHA-256 `c146e0a86e0f9f4e…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
