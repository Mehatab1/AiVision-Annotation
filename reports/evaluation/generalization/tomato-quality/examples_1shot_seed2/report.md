# Evaluation: Tomato ripeness and rot (tomato-quality)

Model `yoloe-26l-seg.pt`, example boxes (1-shot, seed 2), on 86 images with 768 labelled objects in 4 classes. Generated 2026-11-28T07:16:38 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.296 |
| mAP@0.5 | 0.328 |
| mAP@0.75 | 0.318 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 53.9% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 17.8% |
| F1 | 0.268 |
| Mean IoU of correct boxes | 0.924 |
| True / false positives, misses | 137 / 117 / 631 |
| Inference time per image (median, incl. loading) | 1086.8 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at confidence 0.25, i.e. what an annotator sees with the slider there.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.2963 | 0.2963 |
| mAP@0.5 | 0.3281 | 0.3281 |
| mAP@0.75 | 0.3185 | 0.3185 |

By object size (pycocotools): AP small 0.079, medium 0.305, large 0.381.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 6 | 5 | 16.7% |
| medium | 742 | 609 | 17.9% |
| large | 20 | 17 | 15.0% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 109 | | below confidence threshold | 286 |
| background | 6 | | not detected | 234 |
| poor localisation | 2 | | wrong class | 109 |
|  |  | | poor localisation | 2 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 55 | half_ripe | 0.92 | wrong class |
| 68 | half_ripe | 0.86 | wrong class |
| 68 | half_ripe | 0.79 | wrong class |
| 6 | half_ripe | 0.96 | wrong class |
| 4 | half_ripe | 0.93 | wrong class |
| 70 | half_ripe | 0.74 | wrong class |
| 74 | half_ripe | 0.85 | wrong class |
| 74 | half_ripe | 0.81 | wrong class |
| 51 | half_ripe | 0.92 | wrong class |
| 51 | half_ripe | 0.90 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| half_ripe | 339 | 0.416 | 0.497 | 52.5% | 37.5% | 0.923 |
| raw | 186 | 0.320 | 0.334 | 100.0% | 2.2% | 0.976 |
| ripe | 196 | 0.090 | 0.100 | 75.0% | 3.1% | 0.926 |
| rotten | 47 | 0.359 | 0.380 | 0.0% | 0.0% | 0.000 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets tomato-quality --methods examples --shots 1 --seeds 2
```

Ground truth SHA-256 `001b03fbbc9752fe…`, model SHA-256 `a612d2d505f24e14…`. Python 3.12.3, torch 2.9.0+cu128, ultralytics 8.4.220, GPU none.
