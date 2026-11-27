# Evaluation: Medical pills (medical-pills)

Model `yoloe-26l-seg.pt`, text prompts (class names), on 23 images with 399 labelled objects in 1 classes. Generated 2026-11-27T23:51:10 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.275 |
| mAP@0.5 | 0.914 |
| mAP@0.75 | 0.057 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 0.0% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 0.0% |
| F1 | 0.000 |
| Mean IoU of correct boxes | 0.000 |
| True / false positives, misses | 0 / 0 / 399 |
| Inference time per image (median, incl. loading) | 15.4 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.2751 | 0.2751 |
| mAP@0.5 | 0.9137 | 0.9137 |
| mAP@0.75 | 0.0567 | 0.0567 |

By object size (pycocotools): AP small n/a, medium 0.052, large 0.283.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 0 | 0 | n/a |
| medium | 7 | 7 | 0.0% |
| large | 392 | 392 | 0.0% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
|  |  | | below confidence threshold | 376 |
|  |  | | not detected | 23 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| pill | 399 | 0.275 | 0.914 | 0.0% | 0.0% | 0.000 |

## Failure examples

Images with the most errors are in `failures/`. Green: correct, red: false positive, yellow: missed object.

![2_Frame_172.jpg](failures/2_Frame_172.jpg)
![3_Frame_192.jpg](failures/3_Frame_192.jpg)
![20_Frame_456.jpg](failures/20_Frame_456.jpg)
![5_Frame_248.jpg](failures/5_Frame_248.jpg)

## Reproduce

```
python scripts/evaluate_generalization.py --datasets medical-pills --methods names
```

Ground truth SHA-256 `6ae271a4b33cf792…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
