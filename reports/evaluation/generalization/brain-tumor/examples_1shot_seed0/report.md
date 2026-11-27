# Evaluation: Brain tumour MRI (brain-tumor)

Model `yoloe-26l-seg.pt`, example boxes (1-shot, seed 0), on 100 images with 102 labelled objects in 1 classes. Generated 2026-11-27T23:50:54 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.365 |
| mAP@0.5 | 0.598 |
| mAP@0.75 | 0.349 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 100.0% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 4.9% |
| F1 | 0.093 |
| Mean IoU of correct boxes | 0.896 |
| True / false positives, misses | 5 / 0 / 97 |
| Inference time per image (median, incl. loading) | 12.2 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.3648 | 0.3648 |
| mAP@0.5 | 0.5981 | 0.5981 |
| mAP@0.75 | 0.3488 | 0.3488 |

By object size (pycocotools): AP small 0.334, medium 0.414, large n/a.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 43 | 42 | 2.3% |
| medium | 59 | 55 | 6.8% |
| large | 0 | 0 | n/a |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
|  |  | | below confidence threshold | 77 |
|  |  | | not detected | 20 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| tumor | 102 | 0.365 | 0.598 | 100.0% | 4.9% | 0.896 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets brain-tumor --methods examples --shots 1 --seeds 0
```

Ground truth SHA-256 `a72cad4f9a6f1957…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
