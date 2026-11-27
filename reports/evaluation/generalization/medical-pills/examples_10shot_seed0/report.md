# Evaluation: Medical pills (medical-pills)

Model `yoloe-26l-seg.pt`, example boxes (10-shot, seed 0), on 23 images with 399 labelled objects in 1 classes. Generated 2026-11-27T23:51:17 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.421 |
| mAP@0.5 | 0.931 |
| mAP@0.75 | 0.226 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 96.0% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 59.6% |
| F1 | 0.736 |
| Mean IoU of correct boxes | 0.749 |
| True / false positives, misses | 238 / 10 / 161 |
| Inference time per image (median, incl. loading) | 16.9 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.4210 | 0.4210 |
| mAP@0.5 | 0.9315 | 0.9315 |
| mAP@0.75 | 0.2261 | 0.2261 |

By object size (pycocotools): AP small n/a, medium 0.177, large 0.425.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 0 | 0 | n/a |
| medium | 7 | 6 | 14.3% |
| large | 392 | 155 | 60.5% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| duplicate | 9 | | below confidence threshold | 158 |
| background | 1 | | not detected | 3 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| pill | 399 | 0.421 | 0.931 | 96.0% | 59.6% | 0.749 |

## Failure examples

Images with the most errors are in `failures/`. Green: correct, red: false positive, yellow: missed object.

![5_Frame_248.jpg](failures/5_Frame_248.jpg)
![9_Frame_292.jpg](failures/9_Frame_292.jpg)
![6_Frame_264.jpg](failures/6_Frame_264.jpg)
![7_Frame_276.jpg](failures/7_Frame_276.jpg)

## Reproduce

```
python scripts/evaluate_generalization.py --datasets medical-pills --methods examples --shots 10 --seeds 0
```

Ground truth SHA-256 `6ae271a4b33cf792…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
