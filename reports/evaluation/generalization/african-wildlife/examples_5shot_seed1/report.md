# Evaluation: African wildlife (african-wildlife)

Model `yoloe-26l-seg.pt`, example boxes (5-shot, seed 1), on 100 images with 163 labelled objects in 4 classes. Generated 2026-11-27T23:50:11 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.444 |
| mAP@0.5 | 0.531 |
| mAP@0.75 | 0.507 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 74.3% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 63.8% |
| F1 | 0.686 |
| Mean IoU of correct boxes | 0.921 |
| True / false positives, misses | 104 / 36 / 59 |
| Inference time per image (median, incl. loading) | 12.8 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.4444 | 0.4444 |
| mAP@0.5 | 0.5312 | 0.5312 |
| mAP@0.75 | 0.5069 | 0.5069 |

By object size (pycocotools): AP small 0.700, medium 0.381, large 0.491.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 2 | 2 | 0.0% |
| medium | 26 | 18 | 30.8% |
| large | 135 | 39 | 71.1% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 34 | | wrong class | 34 |
| duplicate | 1 | | not detected | 11 |
| background | 1 | | poor localisation | 7 |
|  |  | | below confidence threshold | 7 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 17 | rhino | 0.98 | wrong class |
| 7 | rhino | 0.96 | wrong class |
| 18 | rhino | 0.94 | wrong class |
| 22 | rhino | 0.99 | wrong class |
| 9 | rhino | 0.97 | wrong class |
| 9 | rhino | 0.95 | wrong class |
| 13 | rhino | 0.93 | wrong class |
| 64 | elephant | 0.92 | wrong class |
| 64 | elephant | 0.84 | wrong class |
| 14 | rhino | 0.97 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| buffalo | 30 | 0.105 | 0.119 | 80.0% | 13.3% | 0.904 |
| elephant | 51 | 0.559 | 0.685 | 85.7% | 70.6% | 0.910 |
| rhino | 27 | 0.298 | 0.338 | 36.4% | 59.3% | 0.944 |
| zebra | 55 | 0.817 | 0.983 | 98.0% | 87.3% | 0.922 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets african-wildlife --methods examples --shots 5 --seeds 1
```

Ground truth SHA-256 `55bd1d9ffcb556ea…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
