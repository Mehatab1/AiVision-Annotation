# Evaluation: African wildlife (african-wildlife)

Model `yoloe-26l-seg.pt`, example boxes (1-shot, seed 0), on 100 images with 163 labelled objects in 4 classes. Generated 2026-11-27T23:50:00 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.484 |
| mAP@0.5 | 0.578 |
| mAP@0.75 | 0.543 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 80.7% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 58.9% |
| F1 | 0.681 |
| Mean IoU of correct boxes | 0.924 |
| True / false positives, misses | 96 / 23 / 67 |
| Inference time per image (median, incl. loading) | 12.7 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.4840 | 0.4840 |
| mAP@0.5 | 0.5782 | 0.5782 |
| mAP@0.75 | 0.5428 | 0.5428 |

By object size (pycocotools): AP small 0.000, medium 0.234, large 0.535.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 2 | 2 | 0.0% |
| medium | 26 | 20 | 23.1% |
| large | 135 | 45 | 66.7% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 23 | | wrong class | 23 |
|  |  | | not detected | 20 |
|  |  | | below confidence threshold | 15 |
|  |  | | poor localisation | 9 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 55 | elephant | 0.82 | wrong class |
| 69 | buffalo | 0.85 | wrong class |
| 56 | buffalo | 0.87 | wrong class |
| 64 | elephant | 0.72 | wrong class |
| 67 | buffalo | 0.90 | wrong class |
| 53 | elephant | 0.85 | wrong class |
| 57 | buffalo | 0.89 | wrong class |
| 63 | buffalo | 0.89 | wrong class |
| 10 | rhino | 0.79 | wrong class |
| 54 | elephant | 0.87 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| buffalo | 30 | 0.606 | 0.687 | 68.8% | 73.3% | 0.927 |
| elephant | 51 | 0.504 | 0.626 | 73.3% | 64.7% | 0.918 |
| rhino | 27 | 0.020 | 0.020 | 50.0% | 3.7% | 0.969 |
| zebra | 55 | 0.806 | 0.980 | 100.0% | 72.7% | 0.927 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets african-wildlife --methods examples --shots 1 --seeds 0
```

Ground truth SHA-256 `55bd1d9ffcb556ea…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
