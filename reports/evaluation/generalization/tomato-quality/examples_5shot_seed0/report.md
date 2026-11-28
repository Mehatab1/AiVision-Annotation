# Evaluation: Tomato ripeness and rot (tomato-quality)

Model `yoloe-26l-seg.pt`, example boxes (5-shot, seed 0), on 86 images with 768 labelled objects in 4 classes. Generated 2026-11-28T07:18:26 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.214 |
| mAP@0.5 | 0.249 |
| mAP@0.75 | 0.235 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 51.6% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 36.3% |
| F1 | 0.426 |
| Mean IoU of correct boxes | 0.929 |
| True / false positives, misses | 279 / 262 / 489 |
| Inference time per image (median, incl. loading) | 1136.4 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at confidence 0.25, i.e. what an annotator sees with the slider there.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.2141 | 0.2141 |
| mAP@0.5 | 0.2488 | 0.2488 |
| mAP@0.75 | 0.2352 | 0.2352 |

By object size (pycocotools): AP small 0.156, medium 0.210, large 0.114.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 6 | 5 | 16.7% |
| medium | 742 | 464 | 37.5% |
| large | 20 | 20 | 0.0% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 241 | | wrong class | 241 |
| background | 20 | | not detected | 150 |
| poor localisation | 1 | | below confidence threshold | 97 |
|  |  | | poor localisation | 1 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 55 | half_ripe | 0.97 | wrong class |
| 68 | half_ripe | 0.96 | wrong class |
| 68 | half_ripe | 0.92 | wrong class |
| 68 | half_ripe | 0.74 | background |
| 46 | half_ripe | 0.84 | wrong class |
| 6 | half_ripe | 0.99 | wrong class |
| 72 | half_ripe | 0.90 | wrong class |
| 4 | half_ripe | 0.99 | wrong class |
| 70 | half_ripe | 0.93 | wrong class |
| 70 | half_ripe | 0.85 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| half_ripe | 339 | 0.340 | 0.411 | 50.7% | 51.3% | 0.926 |
| raw | 186 | 0.062 | 0.076 | 75.0% | 6.5% | 0.930 |
| ripe | 196 | 0.333 | 0.384 | 51.1% | 47.4% | 0.935 |
| rotten | 47 | 0.121 | 0.124 | 0.0% | 0.0% | 0.000 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets tomato-quality --methods examples --shots 5 --seeds 0
```

Ground truth SHA-256 `001b03fbbc9752fe…`, model SHA-256 `a612d2d505f24e14…`. Python 3.12.3, torch 2.9.0+cu128, ultralytics 8.4.220, GPU none.
