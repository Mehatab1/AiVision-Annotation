# Evaluation: African wildlife (african-wildlife)

Model `yoloe-26l-seg.pt`, text prompts (descriptions), on 100 images with 163 labelled objects in 4 classes. Generated 2026-11-27T23:49:58 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.500 |
| mAP@0.5 | 0.623 |
| mAP@0.75 | 0.555 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 75.8% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 76.7% |
| F1 | 0.762 |
| Mean IoU of correct boxes | 0.889 |
| True / false positives, misses | 125 / 40 / 38 |
| Inference time per image (median, incl. loading) | 13.0 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.5002 | 0.5002 |
| mAP@0.5 | 0.6233 | 0.6233 |
| mAP@0.75 | 0.5551 | 0.5551 |

By object size (pycocotools): AP small 0.350, medium 0.602, large 0.512.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 2 | 1 | 50.0% |
| medium | 26 | 2 | 92.3% |
| large | 135 | 35 | 74.1% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 31 | | wrong class | 31 |
| background | 6 | | below confidence threshold | 3 |
| poor localisation | 2 | | poor localisation | 2 |
| duplicate | 1 | | not detected | 2 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 55 | elephant | 0.84 | wrong class |
| 8 | elephant | 0.74 | background |
| 64 | elephant | 0.90 | wrong class |
| 64 | elephant | 0.83 | wrong class |
| 53 | elephant | 0.84 | wrong class |
| 11 | elephant | 0.86 | wrong class |
| 66 | elephant | 0.78 | wrong class |
| 15 | elephant | 0.83 | wrong class |
| 68 | buffalo | 0.77 | wrong class |
| 56 | elephant | 0.81 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| buffalo | 30 | 0.545 | 0.637 | 70.4% | 63.3% | 0.908 |
| elephant | 51 | 0.618 | 0.801 | 64.1% | 98.0% | 0.879 |
| rhino | 27 | 0.053 | 0.066 | 66.7% | 7.4% | 0.869 |
| zebra | 55 | 0.785 | 0.989 | 94.7% | 98.2% | 0.893 |

## Failure examples

Images with the most errors are in `failures/`. Green: correct, red: false positive, yellow: missed object.

![19_1 (376).jpg](failures/19_1 (376).jpg)
![55_3 (144).jpg](failures/55_3 (144).jpg)
![64_3 (328).jpg](failures/64_3 (328).jpg)
![68_3 (55).jpg](failures/68_3 (55).jpg)

## Reproduce

```
python scripts/evaluate_generalization.py --datasets african-wildlife --methods descriptions
```

Ground truth SHA-256 `55bd1d9ffcb556ea…`, model SHA-256 `a612d2d505f24e14…`. Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
