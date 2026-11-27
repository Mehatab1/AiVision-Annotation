# Evaluation: Signatures in documents (signature)

Model `yoloe-26l-seg.pt`, text prompts (descriptions), on 35 images with 35 labelled objects in 1 classes. Generated 2026-11-27T23:51:21 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.431 |
| mAP@0.5 | 0.530 |
| mAP@0.75 | 0.474 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 31.4% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 62.9% |
| F1 | 0.419 |
| Mean IoU of correct boxes | 0.889 |
| True / false positives, misses | 22 / 48 / 13 |
| Inference time per image (median, incl. loading) | 15.3 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.4314 | 0.4314 |
| mAP@0.5 | 0.5305 | 0.5305 |
| mAP@0.75 | 0.4741 | 0.4741 |

By object size (pycocotools): AP small n/a, medium 0.000, large 0.444.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 0 | 0 | n/a |
| medium | 1 | 1 | 0.0% |
| large | 34 | 12 | 64.7% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| background | 35 | | below confidence threshold | 10 |
| poor localisation | 13 | | not detected | 2 |
|  |  | | poor localisation | 1 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| signature | 35 | 0.431 | 0.530 | 31.4% | 62.9% | 0.889 |

## Failure examples

Images with the most errors are in `failures/`. Green: correct, red: false positive, yellow: missed object.

![5_Frame_160.jpg](failures/5_Frame_160.jpg)
![15_Frame_312.jpg](failures/15_Frame_312.jpg)
![23_Frame_348.jpg](failures/23_Frame_348.jpg)
![27_Frame_414.jpg](failures/27_Frame_414.jpg)

## Reproduce

```
python scripts/evaluate_generalization.py --datasets signature --methods descriptions
```

Ground truth SHA-256 `e3117f1b4b563b14…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
