# Evaluation: African wildlife (african-wildlife)

Model `yoloe-26l-seg.pt`, example boxes (10-shot, seed 0), on 100 images with 163 labelled objects in 4 classes. Generated 2026-11-27T23:50:17 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.651 |
| mAP@0.5 | 0.791 |
| mAP@0.75 | 0.728 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 90.4% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 81.0% |
| F1 | 0.854 |
| Mean IoU of correct boxes | 0.906 |
| True / false positives, misses | 132 / 14 / 31 |
| Inference time per image (median, incl. loading) | 12.9 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.6508 | 0.6508 |
| mAP@0.5 | 0.7910 | 0.7910 |
| mAP@0.75 | 0.7278 | 0.7278 |

By object size (pycocotools): AP small 0.350, medium 0.486, large 0.686.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 2 | 2 | 0.0% |
| medium | 26 | 10 | 61.5% |
| large | 135 | 19 | 85.9% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 12 | | wrong class | 12 |
| duplicate | 1 | | below confidence threshold | 9 |
| background | 1 | | poor localisation | 5 |
|  |  | | not detected | 5 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 56 | buffalo | 0.98 | wrong class |
| 64 | elephant | 0.85 | wrong class |
| 64 | elephant | 0.79 | wrong class |
| 67 | buffalo | 0.90 | wrong class |
| 57 | buffalo | 0.88 | wrong class |
| 72 | buffalo | 0.90 | wrong class |
| 60 | elephant | 0.77 | wrong class |
| 54 | elephant | 0.87 | wrong class |
| 58 | elephant | 0.86 | wrong class |
| 59 | buffalo | 0.97 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| buffalo | 30 | 0.672 | 0.779 | 78.8% | 86.7% | 0.918 |
| elephant | 51 | 0.665 | 0.888 | 88.0% | 86.3% | 0.882 |
| rhino | 27 | 0.464 | 0.511 | 100.0% | 44.4% | 0.951 |
| zebra | 55 | 0.802 | 0.986 | 98.0% | 90.9% | 0.910 |

## Failure examples

Images with the most errors are in `failures/`. Green: correct, red: false positive, yellow: missed object.

![64_3 (328).jpg](failures/64_3 (328).jpg)
![29_2 (130).jpg](failures/29_2 (130).jpg)
![19_1 (376).jpg](failures/19_1 (376).jpg)
![60_3 (265).jpg](failures/60_3 (265).jpg)

## Reproduce

```
python scripts/evaluate_generalization.py --datasets african-wildlife --methods examples --shots 10 --seeds 0
```

Ground truth SHA-256 `55bd1d9ffcb556ea…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
