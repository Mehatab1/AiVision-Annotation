# Evaluation: Medical pills (medical-pills)

Model `yoloe-26l-seg.pt`, example boxes (5-shot, seed 0), on 23 images with 399 labelled objects in 1 classes. Generated 2026-11-27T23:51:14 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.463 |
| mAP@0.5 | 0.968 |
| mAP@0.75 | 0.277 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 99.6% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 58.9% |
| F1 | 0.740 |
| Mean IoU of correct boxes | 0.768 |
| True / false positives, misses | 235 / 1 / 164 |
| Inference time per image (median, incl. loading) | 16.5 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.4632 | 0.4632 |
| mAP@0.5 | 0.9678 | 0.9678 |
| mAP@0.75 | 0.2772 | 0.2772 |

By object size (pycocotools): AP small n/a, medium 0.174, large 0.468.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 0 | 0 | n/a |
| medium | 7 | 6 | 14.3% |
| large | 392 | 158 | 59.7% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| background | 1 | | below confidence threshold | 161 |
|  |  | | not detected | 3 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| pill | 399 | 0.463 | 0.968 | 99.6% | 58.9% | 0.768 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets medical-pills --methods examples --shots 5 --seeds 0
```

Ground truth SHA-256 `6ae271a4b33cf792…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
