# Evaluation: Tomato ripeness and rot (tomato-quality)

Model `yoloe-26l-seg.pt`, example boxes (1-shot, seed 0), on 86 images with 768 labelled objects in 4 classes. Generated 2026-11-28T07:13:18 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.204 |
| mAP@0.5 | 0.228 |
| mAP@0.75 | 0.223 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 34.3% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 9.6% |
| F1 | 0.150 |
| Mean IoU of correct boxes | 0.934 |
| True / false positives, misses | 74 / 142 / 694 |
| Inference time per image (median, incl. loading) | 1097.3 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at confidence 0.25, i.e. what an annotator sees with the slider there.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.2041 | 0.2041 |
| mAP@0.5 | 0.2281 | 0.2281 |
| mAP@0.75 | 0.2227 | 0.2227 |

By object size (pycocotools): AP small 0.000, medium 0.221, large 0.091.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 6 | 6 | 0.0% |
| medium | 742 | 668 | 10.0% |
| large | 20 | 20 | 0.0% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 138 | | not detected | 350 |
| background | 4 | | below confidence threshold | 205 |
|  |  | | wrong class | 138 |
|  |  | | poor localisation | 1 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 58 | raw | 0.93 | background |
| 58 | raw | 0.91 | wrong class |
| 45 | raw | 0.78 | wrong class |
| 56 | raw | 0.77 | wrong class |
| 69 | raw | 0.79 | wrong class |
| 69 | raw | 0.76 | wrong class |
| 69 | raw | 0.73 | wrong class |
| 69 | raw | 0.72 | wrong class |
| 46 | half_ripe | 0.83 | wrong class |
| 7 | raw | 0.82 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| half_ripe | 339 | 0.003 | 0.003 | 22.2% | 0.6% | 0.764 |
| raw | 186 | 0.290 | 0.318 | 30.4% | 31.7% | 0.939 |
| ripe | 196 | 0.263 | 0.308 | 100.0% | 6.6% | 0.939 |
| rotten | 47 | 0.260 | 0.282 | 0.0% | 0.0% | 0.000 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets tomato-quality --methods examples --shots 1 --seeds 0
```

Ground truth SHA-256 `001b03fbbc9752fe…`, model SHA-256 `a612d2d505f24e14…`. Python 3.12.3, torch 2.9.0+cu128, ultralytics 8.4.220, GPU none.
