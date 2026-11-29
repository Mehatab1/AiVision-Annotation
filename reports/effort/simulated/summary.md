# Simulated annotation effort: manual vs AI-assisted

Generated 2026-11-29T12:48:07+00:00 by `python scripts/simulate_effort.py`.

The ground truth of each test set plays a perfect annotator (see the script's docstring). This is a model of the work, not a measurement of a person: it shows how many boxes the AI takes off the annotator's hands and what that is worth under stated time costs. The timed sessions (`scripts/effort_report.py`) measure the real time.

Time costs in seconds: draw 7, verify 1.6, adjust 3.5, relabel 1.6, request 2. A suggestion counts as tight enough to accept unchanged at IoU ≥ 0.7.

## With the app's default confidence

What a user gets without touching the slider (0.05 for YOLOE, 0.25 for COCO).

### Time saved per box (simulated)

| Dataset | COCO model (YOLO11n) | YOLOE, class names | YOLOE, descriptions | YOLOE, 10 example boxes |
|---|---|---|---|---|
| african-wildlife | 37% | 45% | 45% | 49% |
| bccd | -2% | -2% | -1% | 5% |
| brain-tumor | -28% | -25% | -24% | 12% |
| medical-pills | -2% | -1% | – | 49% |
| signature | -29% | -18% | -46% | 29% |

### Boxes the annotator did not have to draw

| Dataset | COCO model (YOLO11n) | YOLOE, class names | YOLOE, descriptions | YOLOE, 10 example boxes |
|---|---|---|---|---|
| african-wildlife | 80% | 98% | 98% | 96% |
| bccd | 0% | 10% | 7% | 25% |
| brain-tumor | 0% | 4% | 6% | 61% |
| medical-pills | 0% | 4% | – | 95% |
| signature | 0% | 71% | 80% | 92% |

### Actions per object (mean over example seeds)

| Dataset | Method | Objects | Shown | Accepted | Corrected | Rejected | Drawn | Manual s/box | Assisted s/box | Images slower with AI |
|---|---|---|---|---|---|---|---|---|---|---|
| african-wildlife | COCO model (YOLO11n) | 163 | 144 | 99 | 31 | 14 | 33 | 7.0 | 4.4 | 20% |
| african-wildlife | YOLOE, class names | 163 | 204 | 118 | 41 | 45 | 4 | 7.0 | 3.9 | 4% |
| african-wildlife | YOLOE, descriptions | 163 | 209 | 122 | 37 | 50 | 4 | 7.0 | 3.9 | 2% |
| african-wildlife | YOLOE, 10 example boxes | 163 | 173 | 123 | 34 | 16 | 6 | 7.0 | 3.6 | 2% |
| bccd | COCO model (YOLO11n) | 945 | 0 | 0 | 0 | 0 | 945 | 7.0 | 7.2 | 100% |
| bccd | YOLOE, class names | 945 | 247 | 26 | 66 | 155 | 853 | 7.0 | 7.1 | 65% |
| bccd | YOLOE, descriptions | 945 | 156 | 10 | 54 | 92 | 881 | 7.0 | 7.1 | 58% |
| bccd | YOLOE, 10 example boxes | 945 | 493 | 107 | 125 | 261 | 713 | 7.0 | 6.7 | 43% |
| brain-tumor | COCO model (YOLO11n) | 102 | 0 | 0 | 0 | 0 | 102 | 7.0 | 9.0 | 100% |
| brain-tumor | YOLOE, class names | 102 | 5 | 4 | 0 | 1 | 98 | 7.0 | 8.8 | 96% |
| brain-tumor | YOLOE, descriptions | 102 | 8 | 6 | 0 | 2 | 96 | 7.0 | 8.7 | 94% |
| brain-tumor | YOLOE, 10 example boxes | 102 | 75 | 53 | 9 | 13 | 40 | 7.0 | 6.2 | 47% |
| medical-pills | COCO model (YOLO11n) | 399 | 0 | 0 | 0 | 0 | 399 | 7.0 | 7.1 | 100% |
| medical-pills | YOLOE, class names | 399 | 15 | 1 | 14 | 0 | 384 | 7.0 | 7.0 | 83% |
| medical-pills | YOLOE, 10 example boxes | 399 | 479 | 246 | 132 | 101 | 21 | 7.0 | 3.6 | 0% |
| signature | COCO model (YOLO11n) | 35 | 0 | 0 | 0 | 0 | 35 | 7.0 | 9.0 | 100% |
| signature | YOLOE, class names | 35 | 85 | 21 | 4 | 60 | 10 | 7.0 | 8.3 | 40% |
| signature | YOLOE, descriptions | 35 | 139 | 23 | 5 | 111 | 7 | 7.0 | 10.3 | 86% |
| signature | YOLOE, 10 example boxes | 35 | 40 | 27 | 6 | 8 | 3 | 7.0 | 4.9 | 24% |

## With the confidence at its best-F1 value for the dataset

Optimistic: the threshold was chosen on these test images.

### Time saved per box (simulated)

| Dataset | COCO model (YOLO11n) | YOLOE, class names | YOLOE, descriptions | YOLOE, 10 example boxes |
|---|---|---|---|---|
| african-wildlife | 35% | 47% | 49% | 47% |
| bccd | -2% | 12% | 6% | 7% |
| brain-tumor | -28% | -16% | -18% | 12% |
| medical-pills | -2% | 14% | – | 48% |
| signature | -29% | -18% | -2% | 31% |

### Boxes the annotator did not have to draw

| Dataset | COCO model (YOLO11n) | YOLOE, class names | YOLOE, descriptions | YOLOE, 10 example boxes |
|---|---|---|---|---|
| african-wildlife | 74% | 93% | 95% | 90% |
| bccd | 0% | 59% | 35% | 50% |
| brain-tumor | 0% | 22% | 21% | 62% |
| medical-pills | 0% | 40% | – | 90% |
| signature | 0% | 77% | 34% | 91% |

### Actions per object (mean over example seeds)

| Dataset | Method | Objects | Shown | Accepted | Corrected | Rejected | Drawn | Manual s/box | Assisted s/box | Images slower with AI |
|---|---|---|---|---|---|---|---|---|---|---|
| african-wildlife | COCO model (YOLO11n) | 163 | 125 | 97 | 23 | 5 | 43 | 7.0 | 4.6 | 25% |
| african-wildlife | YOLOE, class names | 163 | 154 | 113 | 38 | 3 | 12 | 7.0 | 3.7 | 5% |
| african-wildlife | YOLOE, descriptions | 163 | 160 | 119 | 36 | 5 | 8 | 7.0 | 3.6 | 3% |
| african-wildlife | YOLOE, 10 example boxes | 163 | 149 | 118 | 30 | 2 | 16 | 7.0 | 3.7 | 2% |
| bccd | COCO model (YOLO11n) | 945 | 0 | 0 | 0 | 0 | 945 | 7.0 | 7.2 | 100% |
| bccd | YOLOE, class names | 945 | 1193 | 234 | 321 | 638 | 390 | 7.0 | 6.2 | 40% |
| bccd | YOLOE, descriptions | 945 | 752 | 155 | 177 | 420 | 613 | 7.0 | 6.6 | 44% |
| bccd | YOLOE, 10 example boxes | 945 | 1133 | 158 | 311 | 664 | 476 | 7.0 | 6.5 | 37% |
| brain-tumor | COCO model (YOLO11n) | 102 | 0 | 0 | 0 | 0 | 102 | 7.0 | 9.0 | 100% |
| brain-tumor | YOLOE, class names | 102 | 39 | 21 | 1 | 17 | 80 | 7.0 | 8.1 | 79% |
| brain-tumor | YOLOE, descriptions | 102 | 44 | 20 | 1 | 23 | 81 | 7.0 | 8.2 | 80% |
| brain-tumor | YOLOE, 10 example boxes | 102 | 78 | 54 | 9 | 15 | 39 | 7.0 | 6.1 | 46% |
| medical-pills | COCO model (YOLO11n) | 399 | 0 | 0 | 0 | 0 | 399 | 7.0 | 7.1 | 100% |
| medical-pills | YOLOE, class names | 399 | 166 | 36 | 125 | 5 | 238 | 7.0 | 6.1 | 4% |
| medical-pills | YOLOE, 10 example boxes | 399 | 428 | 233 | 126 | 70 | 41 | 7.0 | 3.6 | 0% |
| signature | COCO model (YOLO11n) | 35 | 0 | 0 | 0 | 0 | 35 | 7.0 | 9.0 | 100% |
| signature | YOLOE, class names | 35 | 93 | 23 | 4 | 66 | 8 | 7.0 | 8.3 | 37% |
| signature | YOLOE, descriptions | 35 | 12 | 12 | 0 | 0 | 23 | 7.0 | 7.1 | 66% |
| signature | YOLOE, 10 example boxes | 35 | 36 | 26 | 6 | 4 | 3 | 7.0 | 4.8 | 25% |

## Limits

- A perfect annotator: no hesitation, no mistakes, every object found. Real people also spend time scanning the image, which both modes share and which this ignores.
- `draw` and `verify` come from crowdsourcing studies; `adjust`, `relabel` and `request` are assumptions. Rerun with `--draw <seconds>` from your own timed manual sessions.
- The COCO model's suggestions with class names outside the dataset are dropped by the evaluation, while the app shows them as *(new label)*; its rejections are undercounted.
- Small test sets (23–100 images); the example-box rows are means over the seeds that were run.
