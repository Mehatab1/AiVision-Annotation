# Evaluation: BCCD blood cells (bccd)

Model `yoloe-26l-seg.pt`, example boxes (10-shot, seed 0), on 72 images with 945 labelled objects in 3 classes. Generated 2026-11-27T23:50:43 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.069 |
| mAP@0.5 | 0.159 |
| mAP@0.75 | 0.050 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 20.0% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 0.3% |
| F1 | 0.006 |
| Mean IoU of correct boxes | 0.729 |
| True / false positives, misses | 3 / 12 / 942 |
| Inference time per image (median, incl. loading) | 15.9 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.0694 | 0.0694 |
| mAP@0.5 | 0.1589 | 0.1589 |
| mAP@0.75 | 0.0504 | 0.0504 |

By object size (pycocotools): AP small 0.003, medium 0.021, large 0.070.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 7 | 7 | 0.0% |
| medium | 295 | 294 | 0.3% |
| large | 643 | 641 | 0.3% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| poor localisation | 7 | | not detected | 691 |
| background | 5 | | below confidence threshold | 244 |
|  |  | | poor localisation | 7 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| Platelets | 69 | 0.006 | 0.031 | 8.3% | 1.4% | 0.609 |
| RBC | 805 | 0.027 | 0.079 | 0.0% | 0.0% | 0.000 |
| WBC | 71 | 0.175 | 0.367 | 66.7% | 2.8% | 0.790 |

## Failure examples

Images with the most errors are in `failures/`. Green: correct, red: false positive, yellow: missed object.

![8_BloodImage_00031.jpg](failures/8_BloodImage_00031.jpg)
![5_BloodImage_00018.jpg](failures/5_BloodImage_00018.jpg)
![9_BloodImage_00033.jpg](failures/9_BloodImage_00033.jpg)
![2_BloodImage_00011.jpg](failures/2_BloodImage_00011.jpg)

## Reproduce

```
python scripts/evaluate_generalization.py --datasets bccd --methods examples --shots 10 --seeds 0
```

Ground truth SHA-256 `c146e0a86e0f9f4e…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
