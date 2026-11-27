# Evaluation: African wildlife (african-wildlife)

Model `yolo11n.pt`, COCO detector (fixed classes), on 100 images with 163 labelled objects in 4 classes. Generated 2026-11-27T23:49:53 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.364 |
| mAP@0.5 | 0.446 |
| mAP@0.75 | 0.401 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 70.8% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 62.6% |
| F1 | 0.664 |
| Mean IoU of correct boxes | 0.894 |
| True / false positives, misses | 102 / 42 / 61 |
| Inference time per image (median, incl. loading) | 7.8 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.3639 | 0.3639 |
| mAP@0.5 | 0.4460 | 0.4460 |
| mAP@0.75 | 0.4011 | 0.4011 |

By object size (pycocotools): AP small 0.400, medium 0.445, large 0.382.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 2 | 2 | 0.0% |
| medium | 26 | 3 | 88.5% |
| large | 135 | 56 | 58.5% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 28 | | not detected | 29 |
| background | 8 | | wrong class | 28 |
| poor localisation | 6 | | poor localisation | 4 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 64 | elephant | 0.90 | wrong class |
| 53 | elephant | 0.88 | wrong class |
| 56 | elephant | 0.95 | wrong class |
| 5 | elephant | 0.94 | wrong class |
| 73 | elephant | 0.73 | wrong class |
| 54 | elephant | 0.91 | wrong class |
| 58 | elephant | 0.93 | wrong class |
| 58 | elephant | 0.85 | wrong class |
| 69 | elephant | 0.95 | wrong class |
| 61 | elephant | 0.94 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| buffalo | 30 | 0.000 | 0.000 | 0.0% | 0.0% | 0.000 |
| elephant | 51 | 0.668 | 0.795 | 60.5% | 96.1% | 0.904 |
| rhino | 27 | 0.000 | 0.000 | 0.0% | 0.0% | 0.000 |
| zebra | 55 | 0.787 | 0.989 | 84.1% | 96.4% | 0.884 |

## Classes the model cannot predict

These dataset classes cannot be predicted (no matching model class, or no example boxes for this method), so their AP is 0: buffalo, rhino.

## Failure examples

Images with the most errors are in `failures/`. Green: correct, red: false positive, yellow: missed object.

![19_1 (376).jpg](failures/19_1 (376).jpg)
![64_3 (328).jpg](failures/64_3 (328).jpg)
![11_1 (222).jpg](failures/11_1 (222).jpg)
![83_4 (200).jpg](failures/83_4 (200).jpg)

## Reproduce

```
python scripts/evaluate_generalization.py --datasets african-wildlife --methods coco
```

Ground truth SHA-256 `55bd1d9ffcb556ea…`, model SHA-256 `0ebbc80d4a7680d1…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
