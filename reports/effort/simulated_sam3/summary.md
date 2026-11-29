# Simulated annotation effort: manual vs AI-assisted

Generated 2026-11-29T20:35:08+00:00 by `python scripts/simulate_effort.py`.

The ground truth of each test set plays a perfect annotator (see the script's docstring). This is a model of the work, not a measurement of a person: it shows how many boxes the AI takes off the annotator's hands and what that is worth under stated time costs. The timed sessions (`scripts/effort_report.py`) measure the real time.

Time costs in seconds: draw 7, verify 1.6, adjust 3.5, relabel 1.6, request 2. A suggestion counts as tight enough to accept unchanged at IoU ≥ 0.7.

## With the app's default confidence

What a user gets without touching the slider (0.05 for YOLOE, 0.25 for COCO, 0.5 for SAM 3).

### Time saved per box (simulated)

| Dataset | SAM 3, descriptions | SAM 3, class names |
|---|---|---|
| african-wildlife | 56% | 56% |
| bccd | 11% | -2% |
| brain-tumor | -28% | -31% |
| medical-pills | – | 34% |
| signature | 40% | 33% |

### Boxes the annotator did not have to draw

| Dataset | SAM 3, descriptions | SAM 3, class names |
|---|---|---|
| african-wildlife | 100% | 100% |
| bccd | 72% | 0% |
| brain-tumor | 0% | 19% |
| medical-pills | – | 97% |
| signature | 89% | 80% |

### Actions per object (mean over example seeds)

| Dataset | Method | Objects | Shown | Accepted | Corrected | Rejected | Drawn | Manual s/box | Assisted s/box | Images slower with AI |
|---|---|---|---|---|---|---|---|---|---|---|
| african-wildlife | SAM 3, descriptions | 163 | 187 | 161 | 2 | 24 | 0 | 7.0 | 3.1 | 1% |
| african-wildlife | SAM 3, class names | 163 | 186 | 160 | 3 | 23 | 0 | 7.0 | 3.1 | 1% |
| bccd | SAM 3, descriptions | 945 | 1584 | 160 | 524 | 900 | 261 | 7.0 | 6.2 | 31% |
| bccd | SAM 3, class names | 945 | 0 | 0 | 0 | 0 | 945 | 7.0 | 7.2 | 100% |
| brain-tumor | SAM 3, descriptions | 102 | 0 | 0 | 0 | 0 | 102 | 7.0 | 9.0 | 100% |
| brain-tumor | SAM 3, class names | 102 | 60 | 3 | 16 | 41 | 83 | 7.0 | 9.1 | 97% |
| medical-pills | SAM 3, class names | 399 | 464 | 110 | 278 | 76 | 11 | 7.0 | 4.6 | 0% |
| signature | SAM 3, descriptions | 35 | 31 | 31 | 0 | 0 | 4 | 7.0 | 4.2 | 11% |
| signature | SAM 3, class names | 35 | 28 | 28 | 0 | 0 | 7 | 7.0 | 4.7 | 20% |

## With the confidence at its best-F1 value for the dataset

Optimistic: the threshold was chosen on these test images.

### Time saved per box (simulated)

| Dataset | SAM 3, descriptions | SAM 3, class names |
|---|---|---|
| african-wildlife | 57% | 57% |
| bccd | 11% | -43% |
| brain-tumor | -40% | -29% |
| medical-pills | – | 36% |
| signature | 40% | 40% |

### Boxes the annotator did not have to draw

| Dataset | SAM 3, descriptions | SAM 3, class names |
|---|---|---|
| african-wildlife | 100% | 99% |
| bccd | 72% | 83% |
| brain-tumor | 0% | 19% |
| medical-pills | – | 96% |
| signature | 89% | 89% |

### Actions per object (mean over example seeds)

| Dataset | Method | Objects | Shown | Accepted | Corrected | Rejected | Drawn | Manual s/box | Assisted s/box | Images slower with AI |
|---|---|---|---|---|---|---|---|---|---|---|
| african-wildlife | SAM 3, descriptions | 163 | 174 | 161 | 2 | 11 | 0 | 7.0 | 3.0 | 0% |
| african-wildlife | SAM 3, class names | 163 | 169 | 158 | 3 | 8 | 2 | 7.0 | 3.0 | 0% |
| bccd | SAM 3, descriptions | 945 | 1584 | 160 | 524 | 900 | 261 | 7.0 | 6.2 | 31% |
| bccd | SAM 3, class names | 945 | 3774 | 9 | 778 | 2987 | 158 | 7.0 | 10.0 | 82% |
| brain-tumor | SAM 3, descriptions | 102 | 55 | 0 | 0 | 55 | 102 | 7.0 | 9.8 | 100% |
| brain-tumor | SAM 3, class names | 102 | 53 | 3 | 16 | 34 | 83 | 7.0 | 9.0 | 97% |
| medical-pills | SAM 3, class names | 399 | 411 | 107 | 278 | 26 | 14 | 7.0 | 4.4 | 0% |
| signature | SAM 3, descriptions | 35 | 31 | 31 | 0 | 0 | 4 | 7.0 | 4.2 | 11% |
| signature | SAM 3, class names | 35 | 31 | 31 | 0 | 0 | 4 | 7.0 | 4.2 | 11% |

## Limits

- A perfect annotator: no hesitation, no mistakes, every object found. Real people also spend time scanning the image, which both modes share and which this ignores.
- `draw` and `verify` come from crowdsourcing studies; `adjust`, `relabel` and `request` are assumptions. Rerun with `--draw <seconds>` from your own timed manual sessions.
- The COCO model's suggestions with class names outside the dataset are dropped by the evaluation, while the app shows them as *(new label)*; its rejections are undercounted.
- Small test sets (23–100 images); the example-box rows are means over the seeds that were run.
