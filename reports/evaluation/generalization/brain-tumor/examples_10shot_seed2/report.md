# Evaluation: Brain tumour MRI (brain-tumor)

Model `yoloe-26l-seg.pt`, example boxes (10-shot, seed 2), on 100 images with 102 labelled objects in 1 classes. Generated 2026-11-27T23:51:09 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.449 |
| mAP@0.5 | 0.684 |
| mAP@0.75 | 0.450 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 96.4% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 26.5% |
| F1 | 0.415 |
| Mean IoU of correct boxes | 0.889 |
| True / false positives, misses | 27 / 1 / 75 |
| Inference time per image (median, incl. loading) | 12.2 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.4488 | 0.4488 |
| mAP@0.5 | 0.6837 | 0.6837 |
| mAP@0.75 | 0.4499 | 0.4499 |

By object size (pycocotools): AP small 0.417, medium 0.492, large n/a.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 43 | 33 | 23.3% |
| medium | 59 | 42 | 28.8% |
| large | 0 | 0 | n/a |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| background | 1 | | below confidence threshold | 60 |
|  |  | | not detected | 14 |
|  |  | | poor localisation | 1 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| tumor | 102 | 0.449 | 0.684 | 96.4% | 26.5% | 0.889 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets brain-tumor --methods examples --shots 10 --seeds 2
```

Ground truth SHA-256 `a72cad4f9a6f1957…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
