# Evaluation: Tomato ripeness and rot (tomato-quality)

Model `yoloe-26l-seg.pt`, text prompts (class names), on 86 images with 768 labelled objects in 4 classes. Generated 2026-11-28T07:09:55 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.086 |
| mAP@0.5 | 0.101 |
| mAP@0.75 | 0.095 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 0.0% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 0.0% |
| F1 | 0.000 |
| Mean IoU of correct boxes | 0.000 |
| True / false positives, misses | 0 / 3 / 768 |
| Inference time per image (median, incl. loading) | 1194.7 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at confidence 0.25, i.e. what an annotator sees with the slider there.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.0864 | 0.0864 |
| mAP@0.5 | 0.1011 | 0.1011 |
| mAP@0.75 | 0.0952 | 0.0952 |

By object size (pycocotools): AP small 0.000, medium 0.105, large 0.035.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 6 | 6 | 0.0% |
| medium | 742 | 742 | 0.0% |
| large | 20 | 20 | 0.0% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| background | 3 | | not detected | 494 |
|  |  | | below confidence threshold | 274 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 33 | ripe | 0.73 | background |

## Per class

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| half_ripe | 339 | 0.181 | 0.219 | 0.0% | 0.0% | 0.000 |
| raw | 186 | 0.007 | 0.008 | 0.0% | 0.0% | 0.000 |
| ripe | 196 | 0.135 | 0.155 | 0.0% | 0.0% | 0.000 |
| rotten | 47 | 0.022 | 0.023 | 0.0% | 0.0% | 0.000 |

## Failure examples

Images with the most errors are in `failures/`. Green: correct, red: false positive, yellow: missed object.

![20_def__dataset-122-_jpg.rf.e261f1df016d1c97517b9108a2f43dac.jpg](failures/20_def__dataset-122-_jpg.rf.e261f1df016d1c97517b9108a2f43dac.jpg)
![22_def__dataset-126-_jpg.rf.be381e744370a93ea8aa3ef0c6f7dd00.jpg](failures/22_def__dataset-126-_jpg.rf.be381e744370a93ea8aa3ef0c6f7dd00.jpg)
![39_def__dataset-214-_jpg.rf.73610289fdaeb9e6929753618e479076.jpg](failures/39_def__dataset-214-_jpg.rf.73610289fdaeb9e6929753618e479076.jpg)
![83_def__dataset-70-_jpg.rf.090ee792ed0202c5dcd3bf9f0c53aa01.jpg](failures/83_def__dataset-70-_jpg.rf.090ee792ed0202c5dcd3bf9f0c53aa01.jpg)

## Reproduce

```
python scripts/evaluate_generalization.py --datasets tomato-quality --methods names
```

Ground truth SHA-256 `001b03fbbc9752fe…`, model SHA-256 `a612d2d505f24e14…`. Python 3.12.3, torch 2.9.0+cu128, ultralytics 8.4.220, GPU none.
