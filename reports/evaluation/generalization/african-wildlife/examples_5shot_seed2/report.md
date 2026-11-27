# Evaluation: African wildlife (african-wildlife)

Model `yoloe-26l-seg.pt`, example boxes (5-shot, seed 2), on 100 images with 163 labelled objects in 4 classes. Generated 2026-11-27T23:50:13 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.541 |
| mAP@0.5 | 0.646 |
| mAP@0.75 | 0.596 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 81.9% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 69.3% |
| F1 | 0.751 |
| Mean IoU of correct boxes | 0.913 |
| True / false positives, misses | 113 / 25 / 50 |
| Inference time per image (median, incl. loading) | 13.1 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.5407 | 0.5407 |
| mAP@0.5 | 0.6461 | 0.6461 |
| mAP@0.75 | 0.5960 | 0.5960 |

By object size (pycocotools): AP small 0.000, medium 0.453, large 0.588.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 2 | 2 | 0.0% |
| medium | 26 | 17 | 34.6% |
| large | 135 | 31 | 77.0% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 23 | | wrong class | 23 |
| duplicate | 1 | | not detected | 12 |
| background | 1 | | below confidence threshold | 10 |
|  |  | | poor localisation | 5 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 22 | rhino | 0.98 | wrong class |
| 13 | rhino | 0.87 | wrong class |
| 64 | elephant | 0.91 | wrong class |
| 64 | elephant | 0.82 | wrong class |
| 14 | rhino | 0.94 | wrong class |
| 5 | elephant | 0.85 | wrong class |
| 10 | rhino | 0.90 | wrong class |
| 12 | rhino | 0.92 | wrong class |
| 54 | elephant | 0.93 | wrong class |
| 58 | elephant | 0.90 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| buffalo | 30 | 0.422 | 0.483 | 81.2% | 43.3% | 0.929 |
| elephant | 51 | 0.558 | 0.692 | 79.5% | 68.6% | 0.897 |
| rhino | 27 | 0.378 | 0.424 | 55.6% | 55.6% | 0.945 |
| zebra | 55 | 0.804 | 0.985 | 98.0% | 90.9% | 0.910 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets african-wildlife --methods examples --shots 5 --seeds 2
```

Ground truth SHA-256 `55bd1d9ffcb556ea…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
