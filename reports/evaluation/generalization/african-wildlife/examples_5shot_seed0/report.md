# Evaluation: African wildlife (african-wildlife)

Model `yoloe-26l-seg.pt`, example boxes (5-shot, seed 0), on 100 images with 163 labelled objects in 4 classes. Generated 2026-11-27T23:57:24 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.498 |
| mAP@0.5 | 0.632 |
| mAP@0.75 | 0.560 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 79.7% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 74.8% |
| F1 | 0.772 |
| Mean IoU of correct boxes | 0.896 |
| True / false positives, misses | 122 / 31 / 41 |
| Inference time per image (median, incl. loading) | 13.3 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.4979 | 0.4979 |
| mAP@0.5 | 0.6321 | 0.6321 |
| mAP@0.75 | 0.5598 | 0.5598 |

By object size (pycocotools): AP small 0.700, medium 0.564, large 0.502.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 2 | 2 | 0.0% |
| medium | 26 | 7 | 73.1% |
| large | 135 | 32 | 76.3% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 29 | | wrong class | 29 |
| duplicate | 1 | | below confidence threshold | 5 |
| background | 1 | | not detected | 4 |
|  |  | | poor localisation | 3 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 56 | buffalo | 0.98 | wrong class |
| 17 | rhino | 0.96 | wrong class |
| 37 | buffalo | 0.73 | wrong class |
| 65 | buffalo | 0.87 | wrong class |
| 41 | buffalo | 0.85 | wrong class |
| 64 | elephant | 0.79 | wrong class |
| 64 | elephant | 0.78 | wrong class |
| 67 | buffalo | 0.93 | wrong class |
| 54 | buffalo | 0.86 | wrong class |
| 57 | buffalo | 0.88 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| buffalo | 30 | 0.442 | 0.501 | 56.8% | 70.0% | 0.921 |
| elephant | 51 | 0.585 | 0.836 | 84.3% | 84.3% | 0.870 |
| rhino | 27 | 0.172 | 0.205 | 50.0% | 22.2% | 0.934 |
| zebra | 55 | 0.792 | 0.986 | 98.1% | 94.5% | 0.902 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets african-wildlife --methods examples --shots 5 --seeds 0
```

Ground truth SHA-256 `55bd1d9ffcb556ea…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
