# Generalisation: AI suggestions on new image types and classes

Generated 2026-11-29T20:31:12 UTC on NVIDIA RTX A6000. Each dataset is evaluated on its own validation/test images; example boxes come only from its training split.

SAM 3 columns (optional model, `--methods sam3_names sam3_descriptions sam3_exemplars`): *1 box in the image* gives SAM 3 one real box per class of the image itself, as a user drawing the first box would; those boxes are excluded from scoring, so the column measures how well it finds the remaining objects.

## mAP@0.5

| Dataset | Domain | Test images / objects | COCO model (YOLO11n) | Text: class names | Text: descriptions | SAM 3: class names | SAM 3: descriptions | SAM 3: 1 box in the image |
|---|---|---|---|---|---|---|---|---|
| African wildlife | animals (2 of 4 classes not in COCO) | 100 / 163 | – | – | – | 0.983 | 0.984 | 0.974 |
| BCCD blood cells | medical microscopy | 72 / 945 | – | – | – | 0.015 | 0.056 | 0.169 |
| Brain tumour MRI | medical imaging (MRI, greyscale) | 100 / 102 | – | – | – | 0.184 | 0.018 | 0.835 |
| Medical pills | products / pharmaceutical | 23 / 399 | – | – | – | 0.971 | – | 0.983 |
| Signatures in documents | scanned documents | 35 / 35 | – | – | – | 0.917 | 0.928 | 0.000 |

## mAP@0.5:0.95

| Dataset | Domain | Test images / objects | COCO model (YOLO11n) | Text: class names | Text: descriptions | SAM 3: class names | SAM 3: descriptions | SAM 3: 1 box in the image |
|---|---|---|---|---|---|---|---|---|
| African wildlife | animals (2 of 4 classes not in COCO) | 100 / 163 | – | – | – | 0.862 | 0.864 | 0.802 |
| BCCD blood cells | medical microscopy | 72 / 945 | – | – | – | 0.004 | 0.026 | 0.071 |
| Brain tumour MRI | medical imaging (MRI, greyscale) | 100 / 102 | – | – | – | 0.049 | 0.005 | 0.186 |
| Medical pills | products / pharmaceutical | 23 / 399 | – | – | – | 0.297 | – | 0.432 |
| Signatures in documents | scanned documents | 35 / 35 | – | – | – | 0.803 | 0.804 | 0.000 |

## Best F1 over confidence thresholds

What an annotator gets with the slider set well for this kind of image.

| Dataset | Domain | Test images / objects | COCO model (YOLO11n) | Text: class names | Text: descriptions | SAM 3: class names | SAM 3: descriptions | SAM 3: 1 box in the image |
|---|---|---|---|---|---|---|---|---|
| African wildlife | animals (2 of 4 classes not in COCO) | 100 / 163 | – | – | – | 0.96 | 0.97 | 0.95 |
| BCCD blood cells | medical microscopy | 72 / 945 | – | – | – | 0.01 | 0.18 | 0.38 |
| Brain tumour MRI | medical imaging (MRI, greyscale) | 100 / 102 | – | – | – | 0.25 | 0.00 | 0.67 |
| Medical pills | products / pharmaceutical | 23 / 399 | – | – | – | 0.95 | – | 0.96 |
| Signatures in documents | scanned documents | 35 / 35 | – | – | – | 0.94 | 0.94 | 0.00 |

Confidence where that best F1 occurs:

| Dataset | Domain | Test images / objects | COCO model (YOLO11n) | Text: class names | Text: descriptions | SAM 3: class names | SAM 3: descriptions | SAM 3: 1 box in the image |
|---|---|---|---|---|---|---|---|---|
| African wildlife | animals (2 of 4 classes not in COCO) | 100 / 163 | – | – | – | 0.80 | 0.70 | 0.75 |
| BCCD blood cells | medical microscopy | 72 / 945 | – | – | – | 0.01 | 0.50 | 0.30 |
| Brain tumour MRI | medical imaging (MRI, greyscale) | 100 / 102 | – | – | – | 0.55 | 0.01 | 0.50 |
| Medical pills | products / pharmaceutical | 23 / 399 | – | – | – | 0.75 | – | 0.75 |
| Signatures in documents | scanned documents | 35 / 35 | – | – | – | 0.25 | 0.25 | 0.01 |

## Recall at confidence 0.25

The app starts the slider at 0.05 for *Your labels* and *Your example boxes*, and at 0.25 for the COCO model.

| Dataset | Domain | Test images / objects | COCO model (YOLO11n) | Text: class names | Text: descriptions | SAM 3: class names | SAM 3: descriptions | SAM 3: 1 box in the image |
|---|---|---|---|---|---|---|---|---|
| African wildlife | animals (2 of 4 classes not in COCO) | 100 / 163 | – | – | – | 0.99 | 1.00 | 1.00 |
| BCCD blood cells | medical microscopy | 72 / 945 | – | – | – | 0.00 | 0.31 | 0.62 |
| Brain tumour MRI | medical imaging (MRI, greyscale) | 100 / 102 | – | – | – | 0.21 | 0.00 | 1.00 |
| Medical pills | products / pharmaceutical | 23 / 399 | – | – | – | 0.98 | – | 1.00 |
| Signatures in documents | scanned documents | 35 / 35 | – | – | – | 0.89 | 0.89 | 0.00 |

## Precision at confidence 0.25

| Dataset | Domain | Test images / objects | COCO model (YOLO11n) | Text: class names | Text: descriptions | SAM 3: class names | SAM 3: descriptions | SAM 3: 1 box in the image |
|---|---|---|---|---|---|---|---|---|
| African wildlife | animals (2 of 4 classes not in COCO) | 100 / 163 | – | – | – | 0.71 | 0.71 | 0.75 |
| BCCD blood cells | medical microscopy | 72 / 945 | – | – | – | 0.00 | 0.10 | 0.26 |
| Brain tumour MRI | medical imaging (MRI, greyscale) | 100 / 102 | – | – | – | 0.21 | 0.00 | 0.25 |
| Medical pills | products / pharmaceutical | 23 / 399 | – | – | – | 0.59 | – | 0.53 |
| Signatures in documents | scanned documents | 35 / 35 | – | – | – | 1.00 | 1.00 | 0.00 |

## How to read this

- **COCO model**: YOLO11n with its 80 fixed classes. It can only score on dataset classes that are also COCO classes (here elephant and zebra); every other class is 0 by construction.
- **Text: class names**: YOLOE-26l told to look for each class by its name, the way a label is typed in the app.
- **Text: descriptions**: the same, with a plain-English AI description where the name is an abbreviation or unclear (e.g. RBC → red blood cell); – where none was needed.
- **Examples: k-shot**: k boxes per class from the training split, averaged into one visual embedding per class; mean over seeds  with the range in brackets.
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

## Reproduce

```
python scripts/download_models.py
python scripts/prepare_datasets.py
python scripts/evaluate_generalization.py
```

Python 3.12.3, torch 2.9.0+cu128, ultralytics 8.4.220.
