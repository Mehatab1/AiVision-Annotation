# Simulated annotation effort: manual vs AI-assisted

Generated 2026-11-29T12:48:19+00:00 by `python scripts/simulate_effort.py`.

The ground truth of each test set plays a perfect annotator (see the script's docstring). This is a model of the work, not a measurement of a person: it shows how many boxes the AI takes off the annotator's hands and what that is worth under stated time costs. The timed sessions (`scripts/effort_report.py`) measure the real time.

Time costs in seconds: draw 25.5, verify 1.6, adjust 3.5, relabel 1.6, request 2. A suggestion counts as tight enough to accept unchanged at IoU ≥ 0.7.

## With the app's default confidence

What a user gets without touching the slider (0.05 for YOLOE, 0.25 for COCO).

### Time saved per box (simulated)

| Dataset | COCO model (YOLO11n) | YOLOE, class names | YOLOE, descriptions | YOLOE, 10 example boxes |
|---|---|---|---|---|
| african-wildlife | 68% | 83% | 83% | 83% |
| bccd | -1% | 7% | 5% | 19% |
| brain-tumor | -8% | -4% | -2% | 48% |
| medical-pills | -0% | 3% | – | 82% |
| signature | -8% | 47% | 45% | 75% |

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
| african-wildlife | COCO model (YOLO11n) | 163 | 144 | 99 | 31 | 14 | 33 | 25.5 | 8.2 | 18% |
| african-wildlife | YOLOE, class names | 163 | 204 | 118 | 41 | 45 | 4 | 25.5 | 4.3 | 0% |
| african-wildlife | YOLOE, descriptions | 163 | 209 | 122 | 37 | 50 | 4 | 25.5 | 4.3 | 0% |
| african-wildlife | YOLOE, 10 example boxes | 163 | 173 | 123 | 34 | 16 | 6 | 25.5 | 4.3 | 0% |
| bccd | COCO model (YOLO11n) | 945 | 0 | 0 | 0 | 0 | 945 | 25.5 | 25.7 | 100% |
| bccd | YOLOE, class names | 945 | 247 | 26 | 66 | 155 | 853 | 25.5 | 23.8 | 28% |
| bccd | YOLOE, descriptions | 945 | 156 | 10 | 54 | 92 | 881 | 25.5 | 24.3 | 28% |
| bccd | YOLOE, 10 example boxes | 945 | 493 | 107 | 125 | 261 | 713 | 25.5 | 20.6 | 19% |
| brain-tumor | COCO model (YOLO11n) | 102 | 0 | 0 | 0 | 0 | 102 | 25.5 | 27.5 | 100% |
| brain-tumor | YOLOE, class names | 102 | 5 | 4 | 0 | 1 | 98 | 25.5 | 26.5 | 96% |
| brain-tumor | YOLOE, descriptions | 102 | 8 | 6 | 0 | 2 | 96 | 25.5 | 26.1 | 94% |
| brain-tumor | YOLOE, 10 example boxes | 102 | 75 | 53 | 9 | 13 | 40 | 25.5 | 13.4 | 38% |
| medical-pills | COCO model (YOLO11n) | 399 | 0 | 0 | 0 | 0 | 399 | 25.5 | 25.6 | 100% |
| medical-pills | YOLOE, class names | 399 | 15 | 1 | 14 | 0 | 384 | 25.5 | 24.8 | 61% |
| medical-pills | YOLOE, 10 example boxes | 399 | 479 | 246 | 132 | 101 | 21 | 25.5 | 4.5 | 0% |
| signature | COCO model (YOLO11n) | 35 | 0 | 0 | 0 | 0 | 35 | 25.5 | 27.5 | 100% |
| signature | YOLOE, class names | 35 | 85 | 21 | 4 | 60 | 10 | 25.5 | 13.6 | 29% |
| signature | YOLOE, descriptions | 35 | 139 | 23 | 5 | 111 | 7 | 25.5 | 14.0 | 20% |
| signature | YOLOE, 10 example boxes | 35 | 40 | 27 | 6 | 8 | 3 | 25.5 | 6.4 | 8% |

## With the confidence at its best-F1 value for the dataset

Optimistic: the threshold was chosen on these test images.

### Time saved per box (simulated)

| Dataset | COCO model (YOLO11n) | YOLOE, class names | YOLOE, descriptions | YOLOE, 10 example boxes |
|---|---|---|---|---|
| african-wildlife | 63% | 80% | 82% | 78% |
| bccd | -1% | 46% | 27% | 38% |
| brain-tumor | -8% | 11% | 10% | 48% |
| medical-pills | -0% | 33% | – | 78% |
| signature | -8% | 51% | 24% | 75% |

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
| african-wildlife | COCO model (YOLO11n) | 163 | 125 | 97 | 23 | 5 | 43 | 25.5 | 9.4 | 25% |
| african-wildlife | YOLOE, class names | 163 | 154 | 113 | 38 | 3 | 12 | 25.5 | 5.1 | 4% |
| african-wildlife | YOLOE, descriptions | 163 | 160 | 119 | 36 | 5 | 8 | 25.5 | 4.5 | 2% |
| african-wildlife | YOLOE, 10 example boxes | 163 | 149 | 118 | 30 | 2 | 16 | 25.5 | 5.5 | 1% |
| bccd | COCO model (YOLO11n) | 945 | 0 | 0 | 0 | 0 | 945 | 25.5 | 25.7 | 100% |
| bccd | YOLOE, class names | 945 | 1193 | 234 | 321 | 638 | 390 | 25.5 | 13.8 | 1% |
| bccd | YOLOE, descriptions | 945 | 752 | 155 | 177 | 420 | 613 | 25.5 | 18.6 | 6% |
| bccd | YOLOE, 10 example boxes | 945 | 1133 | 158 | 311 | 664 | 476 | 25.5 | 15.9 | 5% |
| brain-tumor | COCO model (YOLO11n) | 102 | 0 | 0 | 0 | 0 | 102 | 25.5 | 27.5 | 100% |
| brain-tumor | YOLOE, class names | 102 | 39 | 21 | 1 | 17 | 80 | 25.5 | 22.6 | 78% |
| brain-tumor | YOLOE, descriptions | 102 | 44 | 20 | 1 | 23 | 81 | 25.5 | 22.9 | 79% |
| brain-tumor | YOLOE, 10 example boxes | 102 | 78 | 54 | 9 | 15 | 39 | 25.5 | 13.2 | 37% |
| medical-pills | COCO model (YOLO11n) | 399 | 0 | 0 | 0 | 0 | 399 | 25.5 | 25.6 | 100% |
| medical-pills | YOLOE, class names | 399 | 166 | 36 | 125 | 5 | 238 | 25.5 | 17.1 | 4% |
| medical-pills | YOLOE, 10 example boxes | 399 | 428 | 233 | 126 | 70 | 41 | 25.5 | 5.5 | 0% |
| signature | COCO model (YOLO11n) | 35 | 0 | 0 | 0 | 0 | 35 | 25.5 | 27.5 | 100% |
| signature | YOLOE, class names | 35 | 93 | 23 | 4 | 66 | 8 | 25.5 | 12.5 | 23% |
| signature | YOLOE, descriptions | 35 | 12 | 12 | 0 | 0 | 23 | 25.5 | 19.3 | 66% |
| signature | YOLOE, 10 example boxes | 35 | 36 | 26 | 6 | 4 | 3 | 25.5 | 6.4 | 9% |

## Limits

- A perfect annotator: no hesitation, no mistakes, every object found. Real people also spend time scanning the image, which both modes share and which this ignores.
- `draw` and `verify` come from crowdsourcing studies; `adjust`, `relabel` and `request` are assumptions. Rerun with `--draw <seconds>` from your own timed manual sessions.
- The COCO model's suggestions with class names outside the dataset are dropped by the evaluation, while the app shows them as *(new label)*; its rejections are undercounted.
- Small test sets (23–100 images); the example-box rows are means over the seeds that were run.
