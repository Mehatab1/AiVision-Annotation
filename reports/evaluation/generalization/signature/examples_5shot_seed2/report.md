# Evaluation: Signatures in documents (signature)

Model `yoloe-26l-seg.pt`, example boxes (5-shot, seed 2), on 35 images with 35 labelled objects in 1 classes. Generated 2026-11-27T23:51:27 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.556 |
| mAP@0.5 | 0.903 |
| mAP@0.75 | 0.603 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 82.5% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 94.3% |
| F1 | 0.880 |
| Mean IoU of correct boxes | 0.839 |
| True / false positives, misses | 33 / 7 / 2 |
| Inference time per image (median, incl. loading) | 14.6 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.5562 | 0.5562 |
| mAP@0.5 | 0.9034 | 0.9034 |
| mAP@0.75 | 0.6033 | 0.6033 |

By object size (pycocotools): AP small n/a, medium 0.000, large 0.572.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 0 | 0 | n/a |
| medium | 1 | 1 | 0.0% |
| large | 34 | 1 | 97.1% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| poor localisation | 7 | | not detected | 2 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 1 | signature | 0.80 | poor localisation |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| signature | 35 | 0.556 | 0.903 | 82.5% | 94.3% | 0.839 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets signature --methods examples --shots 5 --seeds 2
```

Ground truth SHA-256 `e3117f1b4b563b14…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
