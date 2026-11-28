# Evaluation: Tomato ripeness and rot (tomato-quality)

Model `yoloe-26l-seg.pt`, example boxes (10-shot, seed 1), on 86 images with 768 labelled objects in 4 classes. Generated 2026-11-28T07:25:19 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.325 |
| mAP@0.5 | 0.366 |
| mAP@0.75 | 0.350 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 64.8% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 29.9% |
| F1 | 0.410 |
| Mean IoU of correct boxes | 0.935 |
| True / false positives, misses | 230 / 125 / 538 |
| Inference time per image (median, incl. loading) | 1095.2 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at confidence 0.25, i.e. what an annotator sees with the slider there.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.3245 | 0.3245 |
| mAP@0.5 | 0.3662 | 0.3662 |
| mAP@0.75 | 0.3501 | 0.3501 |

By object size (pycocotools): AP small 0.135, medium 0.336, large 0.191.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 6 | 5 | 16.7% |
| medium | 742 | 513 | 30.9% |
| large | 20 | 20 | 0.0% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 116 | | not detected | 262 |
| background | 8 | | below confidence threshold | 159 |
| poor localisation | 1 | | wrong class | 116 |
|  |  | | poor localisation | 1 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 55 | half_ripe | 0.90 | wrong class |
| 68 | half_ripe | 0.85 | wrong class |
| 68 | half_ripe | 0.75 | wrong class |
| 6 | half_ripe | 0.96 | wrong class |
| 4 | half_ripe | 0.96 | wrong class |
| 70 | half_ripe | 0.82 | wrong class |
| 45 | ripe | 0.73 | wrong class |
| 74 | half_ripe | 0.83 | wrong class |
| 74 | half_ripe | 0.76 | wrong class |
| 9 | raw | 0.94 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| half_ripe | 339 | 0.216 | 0.263 | 65.0% | 26.3% | 0.922 |
| raw | 186 | 0.498 | 0.551 | 61.3% | 52.7% | 0.948 |
| ripe | 196 | 0.234 | 0.280 | 80.5% | 16.8% | 0.920 |
| rotten | 47 | 0.349 | 0.370 | 58.8% | 21.3% | 0.968 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets tomato-quality --methods examples --shots 10 --seeds 1
```

Ground truth SHA-256 `001b03fbbc9752fe…`, model SHA-256 `a612d2d505f24e14…`. Python 3.12.3, torch 2.9.0+cu128, ultralytics 8.4.220, GPU none.
