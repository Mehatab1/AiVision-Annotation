# Evaluation: Brain tumour MRI (brain-tumor)

Model `yoloe-26l-seg.pt`, example boxes (10-shot, seed 0), on 100 images with 102 labelled objects in 1 classes. Generated 2026-11-27T23:51:05 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.440 |
| mAP@0.5 | 0.669 |
| mAP@0.75 | 0.446 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 88.2% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 29.4% |
| F1 | 0.441 |
| Mean IoU of correct boxes | 0.878 |
| True / false positives, misses | 30 / 4 / 72 |
| Inference time per image (median, incl. loading) | 12.2 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.4401 | 0.4401 |
| mAP@0.5 | 0.6690 | 0.6690 |
| mAP@0.75 | 0.4462 | 0.4462 |

By object size (pycocotools): AP small 0.410, medium 0.483, large n/a.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 43 | 32 | 25.6% |
| medium | 59 | 40 | 32.2% |
| large | 0 | 0 | n/a |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| poor localisation | 2 | | below confidence threshold | 56 |
| background | 2 | | not detected | 13 |
|  |  | | poor localisation | 3 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| tumor | 102 | 0.440 | 0.669 | 88.2% | 29.4% | 0.878 |

## Failure examples

Images with the most errors are in `failures/`. Green: correct, red: false positive, yellow: missed object.

![5_00066_221.jpg](failures/5_00066_221.jpg)
![93_00329_87.jpg](failures/93_00329_87.jpg)
![55_00133_228.jpg](failures/55_00133_228.jpg)
![1_00064_101.jpg](failures/1_00064_101.jpg)

## Reproduce

```
python scripts/evaluate_generalization.py --datasets brain-tumor --methods examples --shots 10 --seeds 0
```

Ground truth SHA-256 `a72cad4f9a6f1957…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
