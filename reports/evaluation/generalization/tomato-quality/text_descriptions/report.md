# Evaluation: Tomato ripeness and rot (tomato-quality)

Model `yoloe-26l-seg.pt`, text prompts (descriptions), on 86 images with 768 labelled objects in 4 classes. Generated 2026-11-28T07:11:37 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.364 |
| mAP@0.5 | 0.403 |
| mAP@0.75 | 0.394 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 71.0% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 6.4% |
| F1 | 0.117 |
| Mean IoU of correct boxes | 0.947 |
| True / false positives, misses | 49 / 20 / 719 |
| Inference time per image (median, incl. loading) | 1123.2 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at confidence 0.25, i.e. what an annotator sees with the slider there.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.3641 | 0.3641 |
| mAP@0.5 | 0.4031 | 0.4031 |
| mAP@0.75 | 0.3939 | 0.3939 |

By object size (pycocotools): AP small 0.045, medium 0.372, large 0.358.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 6 | 6 | 0.0% |
| medium | 742 | 698 | 5.9% |
| large | 20 | 15 | 25.0% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| wrong class | 20 | | below confidence threshold | 406 |
|  |  | | not detected | 293 |
|  |  | | wrong class | 20 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| half_ripe | 339 | 0.339 | 0.395 | 26.7% | 1.2% | 0.973 |
| raw | 186 | 0.595 | 0.641 | 100.0% | 6.5% | 0.964 |
| ripe | 196 | 0.286 | 0.325 | 85.7% | 12.2% | 0.926 |
| rotten | 47 | 0.236 | 0.252 | 64.3% | 19.1% | 0.968 |

## Failure examples

Images with the most errors are in `failures/`. Green: correct, red: false positive, yellow: missed object.

![20_def__dataset-122-_jpg.rf.e261f1df016d1c97517b9108a2f43dac.jpg](failures/20_def__dataset-122-_jpg.rf.e261f1df016d1c97517b9108a2f43dac.jpg)
![22_def__dataset-126-_jpg.rf.be381e744370a93ea8aa3ef0c6f7dd00.jpg](failures/22_def__dataset-126-_jpg.rf.be381e744370a93ea8aa3ef0c6f7dd00.jpg)
![83_def__dataset-70-_jpg.rf.090ee792ed0202c5dcd3bf9f0c53aa01.jpg](failures/83_def__dataset-70-_jpg.rf.090ee792ed0202c5dcd3bf9f0c53aa01.jpg)
![39_def__dataset-214-_jpg.rf.73610289fdaeb9e6929753618e479076.jpg](failures/39_def__dataset-214-_jpg.rf.73610289fdaeb9e6929753618e479076.jpg)

## Reproduce

```
python scripts/evaluate_generalization.py --datasets tomato-quality --methods descriptions
```

Ground truth SHA-256 `001b03fbbc9752fe…`, model SHA-256 `a612d2d505f24e14…`. Python 3.12.3, torch 2.9.0+cu128, ultralytics 8.4.220, GPU none.
