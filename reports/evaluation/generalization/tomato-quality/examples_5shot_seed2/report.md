# Evaluation: Tomato ripeness and rot (tomato-quality)

Model `yoloe-26l-seg.pt`, example boxes (5-shot, seed 2), on 86 images with 768 labelled objects in 4 classes. Generated 2026-11-28T07:21:50 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.245 |
| mAP@0.5 | 0.274 |
| mAP@0.75 | 0.269 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 43.8% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 15.5% |
| F1 | 0.229 |
| Mean IoU of correct boxes | 0.929 |
| True / false positives, misses | 119 / 153 / 649 |
| Inference time per image (median, incl. loading) | 1098.3 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at confidence 0.25, i.e. what an annotator sees with the slider there.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.2454 | 0.2454 |
| mAP@0.5 | 0.2739 | 0.2739 |
| mAP@0.75 | 0.2693 | 0.2693 |

By object size (pycocotools): AP small 0.006, medium 0.255, large 0.312.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 6 | 6 | 0.0% |
| medium | 742 | 629 | 15.2% |
| large | 20 | 14 | 30.0% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 146 | | below confidence threshold | 277 |
| background | 7 | | not detected | 225 |
|  |  | | wrong class | 146 |
|  |  | | poor localisation | 1 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 17 | ripe | 0.83 | wrong class |
| 46 | half_ripe | 0.83 | wrong class |
| 6 | half_ripe | 0.93 | wrong class |
| 4 | half_ripe | 0.89 | wrong class |
| 45 | ripe | 0.87 | wrong class |
| 74 | half_ripe | 0.86 | wrong class |
| 7 | ripe | 0.70 | wrong class |
| 73 | ripe | 0.83 | wrong class |
| 73 | ripe | 0.78 | wrong class |
| 86 | ripe | 0.70 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| half_ripe | 339 | 0.254 | 0.293 | 41.7% | 13.3% | 0.925 |
| raw | 186 | 0.280 | 0.296 | 100.0% | 4.3% | 0.973 |
| ripe | 196 | 0.243 | 0.284 | 43.4% | 33.7% | 0.927 |
| rotten | 47 | 0.205 | 0.222 | 0.0% | 0.0% | 0.000 |

## Reproduce

```
python scripts/evaluate_generalization.py --datasets tomato-quality --methods examples --shots 5 --seeds 2
```

Ground truth SHA-256 `001b03fbbc9752fe…`, model SHA-256 `a612d2d505f24e14…`. Python 3.12.3, torch 2.9.0+cu128, ultralytics 8.4.220, GPU none.
