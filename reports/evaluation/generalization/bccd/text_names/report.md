# Evaluation: BCCD blood cells (bccd)

Model `yoloe-26l-seg.pt`, text prompts (class names), on 72 images with 945 labelled objects in 3 classes. Generated 2026-11-27T23:50:26 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.075 |
| mAP@0.5 | 0.171 |
| mAP@0.75 | 0.051 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 0.0% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 0.0% |
| F1 | 0.000 |
| Mean IoU of correct boxes | 0.000 |
| True / false positives, misses | 0 / 73 / 945 |
| Inference time per image (median, incl. loading) | 13.1 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.0747 | 0.0747 |
| mAP@0.5 | 0.1707 | 0.1707 |
| mAP@0.75 | 0.0505 | 0.0505 |

By object size (pycocotools): AP small 0.000, medium 0.034, large 0.094.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 7 | 7 | 0.0% |
| medium | 295 | 295 | 0.0% |
| large | 643 | 643 | 0.0% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| background | 72 | | not detected | 513 |
| wrong class | 1 | | below confidence threshold | 431 |
|  |  | | wrong class | 1 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 7 | Platelets | 0.73 | background |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| Platelets | 69 | 0.000 | 0.000 | 0.0% | 0.0% | 0.000 |
| RBC | 805 | 0.164 | 0.381 | 0.0% | 0.0% | 0.000 |
| WBC | 71 | 0.060 | 0.131 | 0.0% | 0.0% | 0.000 |

## Failure examples

Images with the most errors are in `failures/`. Green: correct, red: false positive, yellow: missed object.

![8_BloodImage_00031.jpg](failures/8_BloodImage_00031.jpg)
![5_BloodImage_00018.jpg](failures/5_BloodImage_00018.jpg)
![7_BloodImage_00021.jpg](failures/7_BloodImage_00021.jpg)
![10_BloodImage_00041.jpg](failures/10_BloodImage_00041.jpg)

## Reproduce

```
python scripts/evaluate_generalization.py --datasets bccd --methods names
```

Ground truth SHA-256 `c146e0a86e0f9f4e…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
