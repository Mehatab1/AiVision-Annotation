# Evaluation: African wildlife (african-wildlife)

Model `yoloe-26l-seg.pt`, example boxes (10-shot, seed 2), on 100 images with 163 labelled objects in 4 classes. Generated 2026-11-27T23:57:40 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.514 |
| mAP@0.5 | 0.618 |
| mAP@0.75 | 0.578 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 80.1% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 71.8% |
| F1 | 0.757 |
| Mean IoU of correct boxes | 0.907 |
| True / false positives, misses | 117 / 29 / 46 |
| Inference time per image (median, incl. loading) | 13.3 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.5138 | 0.5138 |
| mAP@0.5 | 0.6181 | 0.6181 |
| mAP@0.75 | 0.5785 | 0.5785 |

By object size (pycocotools): AP small 0.000, medium 0.436, large 0.566.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 2 | 2 | 0.0% |
| medium | 26 | 13 | 50.0% |
| large | 135 | 31 | 77.0% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 27 | | wrong class | 27 |
| duplicate | 1 | | not detected | 10 |
| background | 1 | | below confidence threshold | 5 |
|  |  | | poor localisation | 4 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 17 | rhino | 0.95 | wrong class |
| 18 | rhino | 0.88 | wrong class |
| 22 | rhino | 0.98 | wrong class |
| 13 | rhino | 0.85 | wrong class |
| 64 | elephant | 0.95 | wrong class |
| 64 | elephant | 0.89 | wrong class |
| 53 | elephant | 0.96 | wrong class |
| 11 | elephant | 0.90 | wrong class |
| 14 | rhino | 0.94 | wrong class |
| 16 | rhino | 0.79 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| buffalo | 30 | 0.337 | 0.395 | 84.6% | 36.7% | 0.914 |
| elephant | 51 | 0.571 | 0.711 | 78.4% | 78.4% | 0.894 |
| rhino | 27 | 0.342 | 0.379 | 50.0% | 55.6% | 0.937 |
| zebra | 55 | 0.805 | 0.987 | 98.1% | 92.7% | 0.908 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets african-wildlife --methods examples --shots 10 --seeds 2
```

Ground truth SHA-256 `55bd1d9ffcb556ea…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
