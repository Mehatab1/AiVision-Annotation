# Evaluation: Brain tumour MRI (brain-tumor)

Model `yoloe-26l-seg.pt`, text prompts (class names), on 100 images with 102 labelled objects in 1 classes. Generated 2026-11-27T23:50:51 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.217 |
| mAP@0.5 | 0.305 |
| mAP@0.75 | 0.235 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 0.0% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 0.0% |
| F1 | 0.000 |
| Mean IoU of correct boxes | 0.000 |
| True / false positives, misses | 0 / 0 / 102 |
| Inference time per image (median, incl. loading) | 12.0 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.2170 | 0.2170 |
| mAP@0.5 | 0.3052 | 0.3052 |
| mAP@0.75 | 0.2349 | 0.2349 |

By object size (pycocotools): AP small 0.325, medium 0.298, large n/a.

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
|  |  | | below confidence threshold | 57 |
|  |  | | not detected | 45 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| tumor | 102 | 0.217 | 0.305 | 0.0% | 0.0% | 0.000 |

## Failure examples

Images with the most errors are in `failures/`. Green: correct, red: false positive, yellow: missed object.

![60_00147_170.jpg](failures/60_00147_170.jpg)
![1_00064_101.jpg](failures/1_00064_101.jpg)
![47_00121_157.jpg](failures/47_00121_157.jpg)
![58_00147_134.jpg](failures/58_00147_134.jpg)

## Reproduce

```
python scripts/evaluate_generalization.py --datasets brain-tumor --methods names
```

Ground truth SHA-256 `a72cad4f9a6f1957…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
