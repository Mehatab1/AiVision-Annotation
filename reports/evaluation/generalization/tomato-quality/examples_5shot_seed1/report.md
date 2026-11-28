# Evaluation: Tomato ripeness and rot (tomato-quality)

Model `yoloe-26l-seg.pt`, example boxes (5-shot, seed 1), on 86 images with 768 labelled objects in 4 classes. Generated 2026-11-28T07:20:08 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.250 |
| mAP@0.5 | 0.283 |
| mAP@0.75 | 0.272 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 49.9% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 36.1% |
| F1 | 0.419 |
| Mean IoU of correct boxes | 0.936 |
| True / false positives, misses | 277 / 278 / 491 |
| Inference time per image (median, incl. loading) | 1096.0 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at confidence 0.25, i.e. what an annotator sees with the slider there.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.2501 | 0.2501 |
| mAP@0.5 | 0.2830 | 0.2830 |
| mAP@0.75 | 0.2716 | 0.2716 |

By object size (pycocotools): AP small 0.000, medium 0.250, large 0.516.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 6 | 6 | 0.0% |
| medium | 742 | 465 | 37.3% |
| large | 20 | 20 | 0.0% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 261 | | wrong class | 261 |
| background | 16 | | not detected | 141 |
| poor localisation | 1 | | below confidence threshold | 87 |
|  |  | | poor localisation | 2 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 69 | raw | 0.76 | wrong class |
| 45 | raw | 0.71 | wrong class |
| 80 | raw | 0.79 | wrong class |
| 7 | raw | 0.93 | wrong class |
| 7 | raw | 0.87 | wrong class |
| 7 | raw | 0.81 | wrong class |
| 7 | raw | 0.74 | wrong class |
| 18 | raw | 0.77 | wrong class |
| 4 | half_ripe | 0.94 | wrong class |
| 45 | ripe | 0.82 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| half_ripe | 339 | 0.062 | 0.081 | 70.2% | 9.7% | 0.904 |
| raw | 186 | 0.417 | 0.454 | 40.2% | 73.1% | 0.946 |
| ripe | 196 | 0.498 | 0.574 | 63.9% | 55.1% | 0.933 |
| rotten | 47 | 0.023 | 0.023 | 0.0% | 0.0% | 0.000 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets tomato-quality --methods examples --shots 5 --seeds 1
```

Ground truth SHA-256 `001b03fbbc9752fe…`, model SHA-256 `a612d2d505f24e14…`. Python 3.12.3, torch 2.9.0+cu128, ultralytics 8.4.220, GPU none.
