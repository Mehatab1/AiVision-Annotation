# Evaluation: Medical pills (medical-pills)

Model `yoloe-26l-seg.pt`, example boxes (5-shot, seed 2), on 23 images with 399 labelled objects in 1 classes. Generated 2026-11-27T23:51:16 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.442 |
| mAP@0.5 | 0.945 |
| mAP@0.75 | 0.250 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 97.1% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 58.9% |
| F1 | 0.733 |
| Mean IoU of correct boxes | 0.755 |
| True / false positives, misses | 235 / 7 / 164 |
| Inference time per image (median, incl. loading) | 16.5 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.4422 | 0.4422 |
| mAP@0.5 | 0.9448 | 0.9448 |
| mAP@0.75 | 0.2496 | 0.2496 |

By object size (pycocotools): AP small n/a, medium 0.172, large 0.446.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 0 | 0 | n/a |
| medium | 7 | 7 | 0.0% |
| large | 392 | 157 | 59.9% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| duplicate | 5 | | below confidence threshold | 161 |
| background | 2 | | not detected | 3 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| pill | 399 | 0.442 | 0.945 | 97.1% | 58.9% | 0.755 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets medical-pills --methods examples --shots 5 --seeds 2
```

Ground truth SHA-256 `6ae271a4b33cf792…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
