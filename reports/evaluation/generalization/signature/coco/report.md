# Evaluation: Signatures in documents (signature)

Model `yolo11n.pt`, COCO detector (fixed classes), on 35 images with 35 labelled objects in 1 classes. Generated 2026-11-27T23:51:19 UTC.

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
| True / false positives, misses | 0 / 0 / 35 |
| Inference time per image (median, incl. loading) | 9.0 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 0 | 0 | n/a |
| medium | 1 | 1 | 0.0% |
| large | 34 | 34 | 0.0% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
|  |  | | not detected | 35 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| signature | 35 | 0.000 | 0.000 | 0.0% | 0.0% | 0.000 |

## Classes the model cannot predict

These dataset classes cannot be predicted (no matching model class, or no example boxes for this method), so their AP is 0: signature.

## Failure examples

Images with the most errors are in `failures/`. Green: correct, red: false positive, yellow: missed object.

![12_Frame_298.jpg](failures/12_Frame_298.jpg)
![23_Frame_348.jpg](failures/23_Frame_348.jpg)
![34_Frame_68.jpg](failures/34_Frame_68.jpg)
![27_Frame_414.jpg](failures/27_Frame_414.jpg)

## Reproduce

```
python scripts/evaluate_generalization.py --datasets signature --methods coco
```

Ground truth SHA-256 `e3117f1b4b563b14…`, model SHA-256 `0ebbc80d4a7680d1…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
