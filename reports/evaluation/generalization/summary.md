# Generalisation: AI suggestions on new image types and classes

Generated 2026-11-28T07:27:15 UTC (machines per dataset under Reproduce). Each dataset is evaluated on its own validation/test images; example boxes come only from its training split.

## mAP@0.5

| Dataset | Domain | Test images / objects | COCO model (YOLO11n) | Text: class names | Text: descriptions | Examples: 1-shot | Examples: 5-shot | Examples: 10-shot |
|---|---|---|---|---|---|---|---|---|
| African wildlife | animals (2 of 4 classes not in COCO) | 100 / 163 | 0.446 | 0.604 | 0.623 | 0.514 (0.458–0.578) | 0.603 (0.531–0.646) | 0.649 (0.539–0.791) |
| BCCD blood cells | medical microscopy | 72 / 945 | 0.000 | 0.171 | 0.085 | 0.253 (0.231–0.289) | 0.257 (0.203–0.311) | 0.221 (0.159–0.259) |
| Brain tumour MRI | medical imaging (MRI, greyscale) | 100 / 102 | 0.000 | 0.305 | 0.265 | 0.421 (0.145–0.598) | 0.665 (0.624–0.703) | 0.683 (0.669–0.695) |
| Medical pills | products / pharmaceutical | 23 / 399 | 0.000 | 0.914 | – | 0.941 (0.919–0.963) | 0.942 (0.915–0.968) | 0.931 (0.905–0.956) |
| Signatures in documents | scanned documents | 35 / 35 | 0.000 | 0.305 | 0.530 | 0.698 (0.298–0.899) | 0.880 (0.831–0.907) | 0.927 (0.918–0.938) |
| Tomato ripeness and rot | food quality (fruit ripeness, rot) | 86 / 768 | 0.000 | 0.101 | 0.403 | 0.265 (0.228–0.328) | 0.269 (0.249–0.283) | 0.341 (0.322–0.366) |

## mAP@0.5:0.95

| Dataset | Domain | Test images / objects | COCO model (YOLO11n) | Text: class names | Text: descriptions | Examples: 1-shot | Examples: 5-shot | Examples: 10-shot |
|---|---|---|---|---|---|---|---|---|
| African wildlife | animals (2 of 4 classes not in COCO) | 100 / 163 | 0.364 | 0.489 | 0.500 | 0.432 (0.381–0.484) | 0.494 (0.444–0.541) | 0.536 (0.443–0.651) |
| BCCD blood cells | medical microscopy | 72 / 945 | 0.000 | 0.075 | 0.035 | 0.105 (0.094–0.122) | 0.113 (0.093–0.135) | 0.095 (0.069–0.109) |
| Brain tumour MRI | medical imaging (MRI, greyscale) | 100 / 102 | 0.000 | 0.217 | 0.189 | 0.253 (0.087–0.365) | 0.434 (0.413–0.446) | 0.448 (0.440–0.454) |
| Medical pills | products / pharmaceutical | 23 / 399 | 0.000 | 0.275 | – | 0.416 (0.332–0.459) | 0.449 (0.442–0.463) | 0.430 (0.411–0.457) |
| Signatures in documents | scanned documents | 35 / 35 | 0.000 | 0.226 | 0.431 | 0.480 (0.131–0.655) | 0.565 (0.499–0.638) | 0.603 (0.576–0.652) |
| Tomato ripeness and rot | food quality (fruit ripeness, rot) | 86 / 768 | 0.000 | 0.086 | 0.364 | 0.239 (0.204–0.296) | 0.237 (0.214–0.250) | 0.304 (0.283–0.325) |

## Best F1 over confidence thresholds

What an annotator gets with the slider set well for this kind of image.

| Dataset | Domain | Test images / objects | COCO model (YOLO11n) | Text: class names | Text: descriptions | Examples: 1-shot | Examples: 5-shot | Examples: 10-shot |
|---|---|---|---|---|---|---|---|---|
| African wildlife | animals (2 of 4 classes not in COCO) | 100 / 163 | 0.69 | 0.75 | 0.77 | 0.68 (0.63–0.74) | 0.75 (0.70–0.77) | 0.78 (0.72–0.88) |
| BCCD blood cells | medical microscopy | 72 / 945 | 0.00 | 0.31 | 0.26 | 0.12 (0.09–0.17) | 0.21 (0.06–0.45) | 0.24 (0.12–0.48) |
| Brain tumour MRI | medical imaging (MRI, greyscale) | 100 / 102 | 0.00 | 0.31 | 0.29 | 0.44 (0.21–0.60) | 0.67 (0.65–0.68) | 0.70 (0.70–0.71) |
| Medical pills | products / pharmaceutical | 23 / 399 | 0.00 | 0.57 | – | 0.88 (0.83–0.92) | 0.88 (0.85–0.92) | 0.87 (0.85–0.88) |
| Signatures in documents | scanned documents | 35 / 35 | 0.00 | 0.42 | 0.51 | 0.67 (0.23–0.89) | 0.85 (0.79–0.90) | 0.91 (0.88–0.93) |
| Tomato ripeness and rot | food quality (fruit ripeness, rot) | 86 / 768 | 0.00 | 0.27 | 0.55 | 0.41 (0.33–0.51) | 0.46 (0.45–0.47) | 0.51 (0.48–0.55) |

Confidence where that best F1 occurs:

| Dataset | Domain | Test images / objects | COCO model (YOLO11n) | Text: class names | Text: descriptions | Examples: 1-shot | Examples: 5-shot | Examples: 10-shot |
|---|---|---|---|---|---|---|---|---|
| African wildlife | animals (2 of 4 classes not in COCO) | 100 / 163 | 0.45 | 0.40 | 0.30 | 0.08 (0.03–0.10) | 0.18 (0.15–0.25) | 0.20 (0.15–0.25) |
| BCCD blood cells | medical microscopy | 72 / 945 | 0.01 | 0.01 | 0.01 | 0.02 (0.01–0.04) | 0.03 (0.01–0.04) | 0.02 (0.02–0.03) |
| Brain tumour MRI | medical imaging (MRI, greyscale) | 100 / 102 | 0.01 | 0.01 | 0.01 | 0.03 (0.02–0.05) | 0.04 (0.03–0.05) | 0.05 (0.04–0.05) |
| Medical pills | products / pharmaceutical | 23 / 399 | 0.01 | 0.01 | – | 0.02 (0.01–0.04) | 0.06 (0.04–0.10) | 0.08 (0.05–0.10) |
| Signatures in documents | scanned documents | 35 / 35 | 0.01 | 0.04 | 0.60 | 0.14 (0.01–0.20) | 0.13 (0.04–0.30) | 0.08 (0.04–0.10) |
| Tomato ripeness and rot | food quality (fruit ripeness, rot) | 86 / 768 | 0.01 | 0.01 | 0.01 | 0.01 (0.01–0.01) | 0.02 (0.01–0.04) | 0.03 (0.01–0.04) |

## Recall at confidence 0.25

The app starts the slider at 0.05 for *Your labels* and *Your example boxes*, and at 0.25 for the COCO model.

| Dataset | Domain | Test images / objects | COCO model (YOLO11n) | Text: class names | Text: descriptions | Examples: 1-shot | Examples: 5-shot | Examples: 10-shot |
|---|---|---|---|---|---|---|---|---|
| African wildlife | animals (2 of 4 classes not in COCO) | 100 / 163 | 0.63 | 0.74 | 0.77 | 0.53 (0.47–0.59) | 0.69 (0.64–0.75) | 0.73 (0.67–0.81) |
| BCCD blood cells | medical microscopy | 72 / 945 | 0.00 | 0.00 | 0.00 | 0.01 (0.00–0.01) | 0.00 (0.00–0.01) | 0.01 (0.00–0.01) |
| Brain tumour MRI | medical imaging (MRI, greyscale) | 100 / 102 | 0.00 | 0.00 | 0.00 | 0.08 (0.05–0.15) | 0.22 (0.12–0.31) | 0.26 (0.23–0.29) |
| Medical pills | products / pharmaceutical | 23 / 399 | 0.00 | 0.00 | – | 0.13 (0.04–0.26) | 0.49 (0.29–0.59) | 0.56 (0.35–0.72) |
| Signatures in documents | scanned documents | 35 / 35 | 0.00 | 0.40 | 0.63 | 0.51 (0.06–0.77) | 0.57 (0.14–0.94) | 0.71 (0.54–0.83) |
| Tomato ripeness and rot | food quality (fruit ripeness, rot) | 86 / 768 | 0.00 | 0.00 | 0.06 | 0.16 (0.10–0.21) | 0.29 (0.15–0.36) | 0.30 (0.19–0.42) |

## Precision at confidence 0.25

| Dataset | Domain | Test images / objects | COCO model (YOLO11n) | Text: class names | Text: descriptions | Examples: 1-shot | Examples: 5-shot | Examples: 10-shot |
|---|---|---|---|---|---|---|---|---|
| African wildlife | animals (2 of 4 classes not in COCO) | 100 / 163 | 0.71 | 0.74 | 0.76 | 0.74 (0.70–0.81) | 0.79 (0.74–0.82) | 0.82 (0.76–0.90) |
| BCCD blood cells | medical microscopy | 72 / 945 | 0.00 | 0.00 | 0.00 | 0.38 (0.00–0.88) | 0.27 (0.15–0.38) | 0.47 (0.20–0.78) |
| Brain tumour MRI | medical imaging (MRI, greyscale) | 100 / 102 | 0.00 | 0.00 | 0.00 | 0.85 (0.56–1.00) | 0.96 (0.92–1.00) | 0.93 (0.88–0.96) |
| Medical pills | products / pharmaceutical | 23 / 399 | 0.00 | 0.00 | – | 1.00 (1.00–1.00) | 0.99 (0.97–1.00) | 0.97 (0.96–0.99) |
| Signatures in documents | scanned documents | 35 / 35 | 0.00 | 0.36 | 0.31 | 1.00 (1.00–1.00) | 0.94 (0.82–1.00) | 0.99 (0.97–1.00) |
| Tomato ripeness and rot | food quality (fruit ripeness, rot) | 86 / 768 | 0.00 | 0.00 | 0.71 | 0.45 (0.34–0.54) | 0.48 (0.44–0.52) | 0.54 (0.42–0.65) |

## How to read this

- **COCO model**: YOLO11n with its 80 fixed classes. It can only score on dataset classes that are also COCO classes (here elephant and zebra); every other class is 0 by construction.
- **Text: class names**: YOLOE-26l told to look for each class by its name, the way a label is typed in the app.
- **Text: descriptions**: the same, with a plain-English AI description where the name is an abbreviation or unclear (e.g. RBC → red blood cell); – where none was needed.
- **Examples: k-shot**: k boxes per class from the training split, averaged into one visual embedding per class; mean over seeds 0, 1, 2 with the range in brackets.
- mAP uses predictions down to confidence 0.001 (COCO protocol). Precision and recall count a box as correct at IoU ≥ 0.5.
- Each run has a full report (per class AP, error types, failure images) in `<dataset>/<method>/report.md`.

## Datasets

| Dataset | Classes | Descriptions used | Source | Licence |
|---|---|---|---|---|
| African wildlife | buffalo, elephant, rhino, zebra | buffalo → african buffalo | https://github.com/ultralytics/assets/releases/download/v0.0.0/african-wildlife.zip | AGPL-3.0 (Ultralytics dataset) |
| BCCD blood cells | RBC, WBC, Platelets | RBC → red blood cell, WBC → white blood cell, Platelets → platelet | https://github.com/Shenggan/BCCD_Dataset/archive/d272fb14cdff6e473fafeeeba32aba5f560e9e43.zip | MIT (Shenggan/BCCD_Dataset) |
| Brain tumour MRI | tumor | tumor → brain tumor | https://github.com/ultralytics/assets/releases/download/v0.0.0/brain-tumor.zip | AGPL-3.0 (Ultralytics dataset) |
| Medical pills | pill | – | https://github.com/ultralytics/assets/releases/download/v0.0.0/medical-pills.zip | AGPL-3.0 (Ultralytics dataset) |
| Signatures in documents | signature | signature → handwritten signature | https://github.com/ultralytics/assets/releases/download/v0.0.0/signature.zip | AGPL-3.0 (Ultralytics dataset) |
| Tomato ripeness and rot | raw, half_ripe, ripe, rotten | raw → unripe green tomato, half_ripe → half-ripe tomato, ripe → ripe red tomato, rotten → rotten tomato | https://huggingface.co/datasets/ParsaVictor/tomato-ripeness-detection/resolve/91481266b3674f4eec31e72310888321d0e102f2/tomato_unified_detection.zip | CC BY 4.0 (Tomato Defects, Roboflow Universe universitas-hasanuddin-lq2k8/tomato-defects-80syu, via ParsaVictor/tomato-ripeness-detection) |

## Reproduce

```
python scripts/download_models.py
python scripts/prepare_datasets.py
python scripts/evaluate_generalization.py
```

- African wildlife: NVIDIA RTX A6000, Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220
- BCCD blood cells: NVIDIA RTX A6000, Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220
- Brain tumour MRI: NVIDIA RTX A6000, Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220
- Medical pills: NVIDIA RTX A6000, Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220
- Signatures in documents: NVIDIA RTX A6000, Python 3.11.13, torch 2.9.1+cu128, ultralytics 8.4.220
- Tomato ripeness and rot: CPU, Python 3.12.3, torch 2.9.0+cu128, ultralytics 8.4.220
