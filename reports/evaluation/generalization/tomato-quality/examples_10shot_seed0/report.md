# Evaluation: Tomato ripeness and rot (tomato-quality)

Model `yoloe-26l-seg.pt`, example boxes (10-shot, seed 0), on 86 images with 768 labelled objects in 4 classes. Generated 2026-11-28T07:23:31 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.283 |
| mAP@0.5 | 0.322 |
| mAP@0.75 | 0.310 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 56.5% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 41.9% |
| F1 | 0.481 |
| Mean IoU of correct boxes | 0.935 |
| True / false positives, misses | 322 / 248 / 446 |
| Inference time per image (median, incl. loading) | 1110.6 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at confidence 0.25, i.e. what an annotator sees with the slider there.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.2833 | 0.2833 |
| mAP@0.5 | 0.3216 | 0.3216 |
| mAP@0.75 | 0.3105 | 0.3105 |

By object size (pycocotools): AP small 0.158, medium 0.285, large 0.200.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 6 | 5 | 16.7% |
| medium | 742 | 421 | 43.3% |
| large | 20 | 20 | 0.0% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 224 | | wrong class | 224 |
| background | 22 | | below confidence threshold | 116 |
| poor localisation | 2 | | not detected | 104 |
|  |  | | poor localisation | 2 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 55 | half_ripe | 0.97 | wrong class |
| 45 | raw | 0.88 | wrong class |
| 68 | half_ripe | 0.97 | wrong class |
| 68 | half_ripe | 0.93 | wrong class |
| 68 | half_ripe | 0.80 | background |
| 46 | half_ripe | 0.88 | wrong class |
| 6 | half_ripe | 0.98 | wrong class |
| 72 | half_ripe | 0.93 | wrong class |
| 86 | raw | 0.79 | wrong class |
| 4 | half_ripe | 0.98 | wrong class |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| half_ripe | 339 | 0.346 | 0.406 | 56.0% | 49.3% | 0.930 |
| raw | 186 | 0.375 | 0.416 | 70.5% | 33.3% | 0.950 |
| ripe | 196 | 0.321 | 0.370 | 50.5% | 47.4% | 0.934 |
| rotten | 47 | 0.090 | 0.094 | 0.0% | 0.0% | 0.000 |

## Failure examples

Images with the most errors are in `failures/`. Green: correct, red: false positive, yellow: missed object.

![22_def__dataset-126-_jpg.rf.be381e744370a93ea8aa3ef0c6f7dd00.jpg](failures/22_def__dataset-126-_jpg.rf.be381e744370a93ea8aa3ef0c6f7dd00.jpg)
![20_def__dataset-122-_jpg.rf.e261f1df016d1c97517b9108a2f43dac.jpg](failures/20_def__dataset-122-_jpg.rf.e261f1df016d1c97517b9108a2f43dac.jpg)
![35_def__dataset-183-_jpg.rf.d13c3c21781c7b66b5708a3274455de6.jpg](failures/35_def__dataset-183-_jpg.rf.d13c3c21781c7b66b5708a3274455de6.jpg)
![39_def__dataset-214-_jpg.rf.73610289fdaeb9e6929753618e479076.jpg](failures/39_def__dataset-214-_jpg.rf.73610289fdaeb9e6929753618e479076.jpg)

## Reproduce

```
python scripts/evaluate_generalization.py --datasets tomato-quality --methods examples --shots 10 --seeds 0
```

Ground truth SHA-256 `001b03fbbc9752fe…`, model SHA-256 `a612d2d505f24e14…`. Python 3.12.3, torch 2.9.0+cu128, ultralytics 8.4.220, GPU none.
