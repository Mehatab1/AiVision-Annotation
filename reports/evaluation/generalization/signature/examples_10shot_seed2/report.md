# Evaluation: Signatures in documents (signature)

Model `yoloe-26l-seg.pt`, example boxes (10-shot, seed 2), on 35 images with 35 labelled objects in 1 classes. Generated 2026-11-27T23:51:31 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.576 |
| mAP@0.5 | 0.924 |
| mAP@0.75 | 0.614 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 96.7% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 82.9% |
| F1 | 0.892 |
| Mean IoU of correct boxes | 0.862 |
| True / false positives, misses | 29 / 1 / 6 |
| Inference time per image (median, incl. loading) | 14.8 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.5761 | 0.5761 |
| mAP@0.5 | 0.9243 | 0.9243 |
| mAP@0.75 | 0.6136 | 0.6136 |

By object size (pycocotools): AP small n/a, medium 0.000, large 0.592.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 0 | 0 | n/a |
| medium | 1 | 1 | 0.0% |
| large | 34 | 5 | 85.3% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| poor localisation | 1 | | below confidence threshold | 4 |
|  |  | | not detected | 2 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| signature | 35 | 0.576 | 0.924 | 96.7% | 82.9% | 0.862 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets signature --methods examples --shots 10 --seeds 2
```

Ground truth SHA-256 `e3117f1b4b563b14…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
