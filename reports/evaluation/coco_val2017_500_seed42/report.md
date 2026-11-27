# Evaluation: coco_val2017_500_seed42

Model `yolo11n.pt` on 500 images with 3206 labelled objects in 79 classes. Generated 2026-11-27T15:30:36 UTC.

## Headline numbers

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.415 |
| mAP@0.5 | 0.598 |
| mAP@0.75 | 0.440 |
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 76.0% |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 51.4% |
| F1 | 0.613 |
| Mean IoU of correct boxes | 0.855 |
| True / false positives, misses | 1649 / 521 / 1557 |
| Inference time per image (median, incl. loading) | 9.3 ms |

mAP uses all predictions down to confidence 0.001 (COCO protocol, 101-point interpolation). Precision, recall and IoU are measured at the app's default confidence of 0.25, i.e. what an annotator actually sees.

## Cross-check with pycocotools

| | This project | pycocotools |
|---|---|---|
| mAP@0.5:0.95 | 0.4153 | 0.4153 |
| mAP@0.5 | 0.5976 | 0.5976 |
| mAP@0.75 | 0.4397 | 0.4397 |

By object size (pycocotools): AP small 0.195, medium 0.461, large 0.615.

## Recall by object size

| Size | Objects | Missed | Recall |
|---|---|---|---|
| small | 1233 | 954 | 22.6% |
| medium | 1107 | 442 | 60.1% |
| large | 866 | 161 | 81.4% |

Small: under 32×32 px, medium: up to 96×96 px, large: above (COCO definition).

## Why predictions fail

At confidence ≥ 0.25:

| False positives | Count | | Misses | Count |
|---|---|---|---|---|
| background | 247 | | below confidence threshold | 743 |
| poor localisation | 189 | | not detected | 467 |
| wrong class | 80 | | poor localisation | 276 |
| duplicate | 5 | | wrong class | 71 |

- *background*: box where there is no object; *wrong class*: right place, wrong label; *poor localisation*: right label but IoU below 0.5; *duplicate*: a second box on an object already found; *below confidence threshold*: the model found it, but with a score under the cutoff.

Most confident false positives:

| Image | Predicted | Score | Type |
|---|---|---|---|
| 377575 | teddy bear | 0.84 | wrong class |
| 246454 | horse | 0.70 | wrong class |
| 415748 | person | 0.73 | poor localisation |
| 200961 | car | 0.75 | wrong class |
| 108253 | cup | 0.75 | background |
| 52413 | remote | 0.83 | wrong class |
| 549674 | keyboard | 0.88 | background |
| 214192 | motorcycle | 0.82 | wrong class |
| 457848 | motorcycle | 0.75 | poor localisation |
| 195754 | clock | 0.75 | background |

## Weakest classes (at least 5 objects)

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| spoon | 9 | 0.052 | 0.073 | 11.1% | 11.1% | 0.946 |
| knife | 42 | 0.100 | 0.149 | 41.7% | 11.9% | 0.903 |
| orange | 22 | 0.109 | 0.187 | 10.3% | 13.6% | 0.922 |
| handbag | 42 | 0.113 | 0.227 | 75.0% | 14.3% | 0.764 |
| banana | 17 | 0.114 | 0.459 | 25.0% | 5.9% | 0.596 |

## Strongest classes

| Class | Objects | AP@0.5:0.95 | AP@0.5 | Precision | Recall | Mean IoU |
|---|---|---|---|---|---|---|
| airplane | 12 | 0.833 | 0.981 | 91.7% | 91.7% | 0.920 |
| sandwich | 7 | 0.830 | 0.913 | 58.3% | 100.0% | 0.943 |
| elephant | 13 | 0.805 | 1.000 | 100.0% | 92.3% | 0.880 |
| frisbee | 13 | 0.745 | 0.952 | 91.7% | 84.6% | 0.896 |
| snowboard | 5 | 0.722 | 0.926 | 100.0% | 80.0% | 0.858 |

All classes are in `per_class.csv`.

## Failure examples

Images with the most errors are in `failures/`. Green: correct, red: false positive, yellow: missed object.

![397681_000000397681.jpg](failures/397681_000000397681.jpg)
![89648_000000089648.jpg](failures/89648_000000089648.jpg)
![286182_000000286182.jpg](failures/286182_000000286182.jpg)
![229659_000000229659.jpg](failures/229659_000000229659.jpg)
![39405_000000039405.jpg](failures/39405_000000039405.jpg)
![190236_000000190236.jpg](failures/190236_000000190236.jpg)

## Reproduce

```
python scripts/evaluate.py --gt data/eval/coco_val2017_500_seed42/instances.json
```

Ground truth SHA-256 `657b8f0b7d173898…`, model SHA-256 `0ebbc80d4a7680d1…`. Python 3.12.3, torch 2.9.0+cu128, ultralytics 8.4.220, GPU NVIDIA RTX A6000.
