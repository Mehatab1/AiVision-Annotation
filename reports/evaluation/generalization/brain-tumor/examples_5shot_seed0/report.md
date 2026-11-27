# Evaluation: Brain tumour MRI (brain-tumor)

Model `yoloe-26l-seg.pt`, example boxes (5-shot, seed 0), on 100 images with 102 labelled objects in 1 classes. Generated 2026-11-27T23:50:59 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.413 |
| mAP@0.5 | 0.624 |
| mAP@0.75 | 0.417 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 92.3% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 23.5% |
| F1 | 0.375 |
| Mean IoU of correct boxes | 0.899 |
| True / false positives, misses | 24 / 2 / 78 |
| Inference time per image (median, incl. loading) | 12.4 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.4131 | 0.4131 |
| mAP@0.5 | 0.6235 | 0.6235 |
| mAP@0.75 | 0.4172 | 0.4172 |

By object size (pycocotools): AP small 0.389, medium 0.460, large n/a.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 43 | 34 | 20.9% |
| medium | 59 | 44 | 25.4% |
| large | 0 | 0 | n/a |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| background | 2 | | below confidence threshold | 60 |
|  |  | | not detected | 18 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| tumor | 102 | 0.413 | 0.624 | 92.3% | 23.5% | 0.899 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets brain-tumor --methods examples --shots 5 --seeds 0
```

Ground truth SHA-256 `a72cad4f9a6f1957…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
