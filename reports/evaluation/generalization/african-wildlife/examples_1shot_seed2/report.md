# Evaluation: African wildlife (african-wildlife)

Model `yoloe-26l-seg.pt`, example boxes (1-shot, seed 2), on 100 images with 163 labelled objects in 4 classes. Generated 2026-11-27T23:57:21 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.381 |
| mAP@0.5 | 0.458 |
| mAP@0.75 | 0.428 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 70.2% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 52.1% |
| F1 | 0.599 |
| Mean IoU of correct boxes | 0.925 |
| True / false positives, misses | 85 / 36 / 78 |
| Inference time per image (median, incl. loading) | 13.0 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.3809 | 0.3809 |
| mAP@0.5 | 0.4580 | 0.4580 |
| mAP@0.75 | 0.4279 | 0.4279 |

By object size (pycocotools): AP small 0.350, medium 0.319, large 0.427.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 2 | 2 | 0.0% |
| medium | 26 | 20 | 23.1% |
| large | 135 | 56 | 58.5% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 36 | | wrong class | 36 |
|  |  | | not detected | 16 |
|  |  | | below confidence threshold | 15 |
|  |  | | poor localisation | 11 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 56 | buffalo | 0.92 | wrong class |
| 69 | buffalo | 0.88 | wrong class |
| 7 | rhino | 0.87 | wrong class |
| 22 | rhino | 0.95 | wrong class |
| 9 | rhino | 0.84 | wrong class |
| 9 | rhino | 0.80 | wrong class |
| 13 | rhino | 0.84 | wrong class |
| 53 | elephant | 0.76 | wrong class |
| 14 | rhino | 0.91 | wrong class |
| 57 | buffalo | 0.75 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| buffalo | 30 | 0.185 | 0.203 | 43.5% | 33.3% | 0.933 |
| elephant | 51 | 0.475 | 0.592 | 80.6% | 56.9% | 0.916 |
| rhino | 27 | 0.051 | 0.062 | 23.8% | 18.5% | 0.939 |
| zebra | 55 | 0.812 | 0.976 | 100.0% | 74.5% | 0.928 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets african-wildlife --methods examples --shots 1 --seeds 2
```

Ground truth SHA-256 `55bd1d9ffcb556ea…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
