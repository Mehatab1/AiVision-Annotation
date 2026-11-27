# Evaluation: African wildlife (african-wildlife)

Model `yoloe-26l-seg.pt`, example boxes (10-shot, seed 1), on 100 images with 163 labelled objects in 4 classes. Generated 2026-11-27T23:50:20 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.443 |
| mAP@0.5 | 0.539 |
| mAP@0.75 | 0.498 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 75.7% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 66.9% |
| F1 | 0.710 |
| Mean IoU of correct boxes | 0.909 |
| True / false positives, misses | 109 / 35 / 54 |
| Inference time per image (median, incl. loading) | 12.9 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.4428 | 0.4428 |
| mAP@0.5 | 0.5387 | 0.5387 |
| mAP@0.75 | 0.4979 | 0.4979 |

By object size (pycocotools): AP small 0.700, medium 0.453, large 0.477.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 2 | 2 | 0.0% |
| medium | 26 | 14 | 46.2% |
| large | 135 | 38 | 71.9% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 33 | | wrong class | 33 |
| duplicate | 1 | | not detected | 9 |
| background | 1 | | below confidence threshold | 7 |
|  |  | | poor localisation | 5 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 17 | rhino | 0.97 | wrong class |
| 7 | rhino | 0.94 | wrong class |
| 18 | rhino | 0.92 | wrong class |
| 22 | rhino | 0.99 | wrong class |
| 9 | rhino | 0.94 | wrong class |
| 9 | rhino | 0.94 | wrong class |
| 64 | elephant | 0.95 | wrong class |
| 64 | elephant | 0.90 | wrong class |
| 53 | elephant | 0.96 | wrong class |
| 66 | elephant | 0.95 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| buffalo | 30 | 0.168 | 0.178 | 70.0% | 23.3% | 0.947 |
| elephant | 51 | 0.587 | 0.750 | 81.6% | 78.4% | 0.893 |
| rhino | 27 | 0.210 | 0.241 | 33.3% | 40.7% | 0.943 |
| zebra | 55 | 0.806 | 0.986 | 98.1% | 92.7% | 0.908 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets african-wildlife --methods examples --shots 10 --seeds 1
```

Ground truth SHA-256 `55bd1d9ffcb556ea…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
