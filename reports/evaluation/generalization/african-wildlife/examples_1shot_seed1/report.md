# Evaluation: African wildlife (african-wildlife)

Model `yoloe-26l-seg.pt`, example boxes (1-shot, seed 1), on 100 images with 163 labelled objects in 4 classes. Generated 2026-11-27T23:57:19 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.431 |
| mAP@0.5 | 0.505 |
| mAP@0.75 | 0.488 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 72.4% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 46.6% |
| F1 | 0.567 |
| Mean IoU of correct boxes | 0.936 |
| True / false positives, misses | 76 / 29 / 87 |
| Inference time per image (median, incl. loading) | 13.1 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.4309 | 0.4309 |
| mAP@0.5 | 0.5049 | 0.5049 |
| mAP@0.75 | 0.4877 | 0.4877 |

By object size (pycocotools): AP small 0.350, medium 0.382, large 0.486.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 2 | 2 | 0.0% |
| medium | 26 | 25 | 3.8% |
| large | 135 | 60 | 55.6% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 29 | | below confidence threshold | 31 |
|  |  | | wrong class | 29 |
|  |  | | not detected | 20 |
|  |  | | poor localisation | 7 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 17 | rhino | 0.90 | wrong class |
| 7 | rhino | 0.86 | wrong class |
| 18 | rhino | 0.72 | wrong class |
| 22 | rhino | 0.97 | wrong class |
| 9 | rhino | 0.93 | wrong class |
| 9 | rhino | 0.90 | wrong class |
| 14 | rhino | 0.91 | wrong class |
| 16 | rhino | 0.73 | wrong class |
| 10 | rhino | 0.80 | wrong class |
| 54 | elephant | 0.76 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| buffalo | 30 | 0.099 | 0.109 | 100.0% | 10.0% | 0.940 |
| elephant | 51 | 0.527 | 0.654 | 83.3% | 58.8% | 0.916 |
| rhino | 27 | 0.350 | 0.390 | 43.2% | 59.3% | 0.950 |
| zebra | 55 | 0.747 | 0.867 | 93.1% | 49.1% | 0.950 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets african-wildlife --methods examples --shots 1 --seeds 1
```

Ground truth SHA-256 `55bd1d9ffcb556ea…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
