# Evaluation: Tomato ripeness and rot (tomato-quality)

Model `yoloe-26l-seg.pt`, example boxes (1-shot, seed 1), on 86 images with 768 labelled objects in 4 classes. Generated 2026-11-28T07:14:58 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.216 |
| mAP@0.5 | 0.239 |
| mAP@0.75 | 0.235 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 46.7% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 21.4% |
| F1 | 0.293 |
| Mean IoU of correct boxes | 0.944 |
| True / false positives, misses | 164 / 187 / 604 |
| Inference time per image (median, incl. loading) | 1120.2 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at confidence 0.25, i.e. what an annotator sees with the slider there.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.2160 | 0.2160 |
| mAP@0.5 | 0.2393 | 0.2393 |
| mAP@0.75 | 0.2354 | 0.2354 |

By object size (pycocotools): AP small 0.000, medium 0.220, large 0.427.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 6 | 6 | 0.0% |
| medium | 742 | 578 | 22.1% |
| large | 20 | 20 | 0.0% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 178 | | not detected | 256 |
| background | 9 | | wrong class | 178 |
|  |  | | below confidence threshold | 169 |
|  |  | | poor localisation | 1 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 58 | raw | 0.83 | background |
| 58 | raw | 0.83 | wrong class |
| 45 | raw | 0.71 | wrong class |
| 69 | raw | 0.77 | wrong class |
| 69 | raw | 0.76 | wrong class |
| 69 | raw | 0.73 | wrong class |
| 80 | raw | 0.77 | wrong class |
| 7 | raw | 0.88 | wrong class |
| 7 | raw | 0.84 | wrong class |
| 45 | ripe | 0.79 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| half_ripe | 339 | 0.013 | 0.013 | 45.5% | 1.5% | 0.953 |
| raw | 186 | 0.347 | 0.378 | 37.3% | 44.1% | 0.947 |
| ripe | 196 | 0.468 | 0.529 | 64.2% | 39.3% | 0.939 |
| rotten | 47 | 0.037 | 0.038 | 0.0% | 0.0% | 0.000 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets tomato-quality --methods examples --shots 1 --seeds 1
```

Ground truth SHA-256 `001b03fbbc9752fe…`, model SHA-256 `a612d2d505f24e14…`. Python 3.12.3, torch 2.9.0+cu128, ultralytics 8.4.220, GPU none.
