# Evaluation: Tomato ripeness and rot (tomato-quality)

Model `yoloe-26l-seg.pt`, example boxes (10-shot, seed 2), on 86 images with 768 labelled objects in 4 classes. Generated 2026-11-28T07:27:15 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.304 |
| mAP@0.5 | 0.335 |
| mAP@0.75 | 0.331 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 41.9% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 18.6% |
| F1 | 0.258 |
| Mean IoU of correct boxes | 0.935 |
| True / false positives, misses | 143 / 198 / 625 |
| Inference time per image (median, incl. loading) | 1179.1 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at confidence 0.25, i.e. what an annotator sees with the slider there.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.3037 | 0.3037 |
| mAP@0.5 | 0.3351 | 0.3351 |
| mAP@0.75 | 0.3307 | 0.3307 |

By object size (pycocotools): AP small 0.088, medium 0.321, large 0.173.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 6 | 5 | 16.7% |
| medium | 742 | 600 | 19.1% |
| large | 20 | 20 | 0.0% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 189 | | below confidence threshold | 239 |
| background | 8 | | not detected | 195 |
| poor localisation | 1 | | wrong class | 189 |
|  |  | | poor localisation | 2 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 17 | ripe | 0.88 | wrong class |
| 46 | half_ripe | 0.77 | wrong class |
| 6 | half_ripe | 0.95 | wrong class |
| 4 | half_ripe | 0.94 | wrong class |
| 45 | ripe | 0.91 | wrong class |
| 30 | half_ripe | 0.70 | wrong class |
| 7 | ripe | 0.84 | wrong class |
| 7 | ripe | 0.81 | wrong class |
| 73 | ripe | 0.86 | wrong class |
| 73 | ripe | 0.84 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| half_ripe | 339 | 0.233 | 0.266 | 38.1% | 12.7% | 0.930 |
| raw | 186 | 0.340 | 0.368 | 100.0% | 3.2% | 0.951 |
| ripe | 196 | 0.197 | 0.233 | 41.2% | 38.3% | 0.929 |
| rotten | 47 | 0.445 | 0.473 | 47.5% | 40.4% | 0.962 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets tomato-quality --methods examples --shots 10 --seeds 2
```

Ground truth SHA-256 `001b03fbbc9752fe…`, model SHA-256 `a612d2d505f24e14…`. Python 3.12.3, torch 2.9.0+cu128, ultralytics 8.4.220, GPU none.
