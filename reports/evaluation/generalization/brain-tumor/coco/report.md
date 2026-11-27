# Evaluation: Brain tumour MRI (brain-tumor)

Model `yolo11n.pt`, COCO detector (fixed classes), on 100 images with 102 labelled objects in 1 classes. Generated 2026-11-27T23:50:49 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.000 |
| mAP@0.5 | 0.000 |
| mAP@0.75 | 0.000 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 0.0% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 0.0% |
| F1 | 0.000 |
| Mean IoU of correct boxes | 0.000 |
| True / false positives, misses | 0 / 0 / 102 |
| Inference time per image (median, incl. loading) | 6.0 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 43 | 43 | 0.0% |
| medium | 59 | 59 | 0.0% |
| large | 0 | 0 | n/a |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
|  |  | | not detected | 102 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| tumor | 102 | 0.000 | 0.000 | 0.0% | 0.0% | 0.000 |

## Classes the model cannot predict

These dataset classes cannot be predicted (no matching model class, or no example boxes for this method), so their AP is 0: tumor.

## Failure examples

Images with the most errors are in `failures/`. Green: correct, red: false positive, yellow: missed object.

![60_00147_170.jpg](failures/60_00147_170.jpg)
![1_00064_101.jpg](failures/1_00064_101.jpg)
![47_00121_157.jpg](failures/47_00121_157.jpg)
![58_00147_134.jpg](failures/58_00147_134.jpg)

## Reproduce

```
python scripts/evaluate_generalization.py --datasets brain-tumor --methods coco
```

Ground truth SHA-256 `a72cad4f9a6f1957…`, model SHA-256 `0ebbc80d4a7680d1…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
