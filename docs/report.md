# VisionLab: AI-assisted image annotation

Project report, AI Vision course, SRH University Heidelberg.

> Sections marked **TODO** depend on work that still has to be done by
> the author (timed annotation study, demo video, final dataset). They
> are left empty on purpose rather than filled with estimates.

## 1. Problem

Object detectors need images labelled with bounding boxes. Drawing
every box by hand is slow and repetitive: a typical image has several
objects, and each box needs a precise drag and a class choice. A
pretrained detector already finds many everyday objects, so an
annotator should only have to *check and fix* its output instead of
starting from nothing. The question this project answers is how much
of that work a small pretrained model can take over, and what still
needs a person.

## 2. Target users

- Students and researchers building a small custom detection dataset
  (tens to a few thousand images) without a labelling team.
- Domain experts who know what to label but have little time.
- Anyone who wants to run everything locally: no cloud upload of
  images, one command to start, standard export formats.

## 3. Requirements and feature choices

| Need | Feature | Why this way |
|---|---|---|
| Upload and organise images | Dataset page, SHA-256 duplicate check, content-based format check, thumbnails, status filter | Prevents duplicate or broken files entering the dataset |
| Annotate | Custom canvas component: draw, select, move, resize, delete | Needed precise pixel coordinates and box metadata that survives edits, which the stock drawable-canvas component did not give |
| AI assistance | "Suggest boxes with AI" runs YOLO11n on the image; suggestions are drafts, not saved boxes | The annotator stays in control: nothing enters the dataset without being accepted |
| Review and correct | Per-suggestion Accept / Reject, move/resize on the canvas, class dropdown | Requirement: accept, reject and correct individual predictions |
| Traceability | Every box stores `source` (`manual`, `ai`, `ai_corrected`), confidence and model name | Makes it possible to measure how useful the AI was and to audit the dataset |
| Classes | Model classes map to existing classes case-insensitively; a new class is created only when a suggestion is accepted | Avoids clutter from rejected suggestions and duplicates like `Dog` / `dog` |
| Duplicate suggestions | Class-agnostic NMS in the app; suggestions overlapping existing boxes (IoU ≥ 0.7) are skipped | One object should not appear twice (e.g. cat 65% and dog 36% on the same kitten) |
| Progress | Pending / In Progress / Completed status | Export of finished images only; dashboard counts |
| Export | One zip: images + COCO JSON + YOLO labels and `data.yaml` | COCO for evaluation tools, YOLO for training with Ultralytics |
| Evaluation | Scripts with fixed seed and checksums, metrics cross-checked with pycocotools | Requirement: reproducible mAP and IoU |
| Effort | Timed sessions, manual vs AI-assisted | Requirement: measure effort saved |
| Deployment | Docker Compose, single command | Requirement: one-command start |

Deliberately left out: polygon/mask annotation, multi-user accounts and
model fine-tuning inside the app. They would add a lot of complexity
without serving the core question.

## 4. Architecture

```mermaid
flowchart LR
    U[Browser] -->|Streamlit| APP[app.py<br/>navigation]
    APP --> D[Dataset page]
    APP --> A[Annotate page]
    APP --> E[Export page]
    APP --> F[Effort page]

    A --> C[Canvas component<br/>HTML/JS]
    A --> S[ai_suggestions.py<br/>drafts, provenance]
    S --> Y[detector.py<br/>YOLO11n, PyTorch]

    D --> ST[storage.py]
    A --> DB[annotation/database.py]
    E --> X[export/dataset_export.py]
    F --> SE[effort/sessions.py]

    ST --> SQL[(SQLite<br/>database/annotations.db)]
    DB --> SQL
    X --> SQL
    SE --> SQL
    ST --> FS[(data/uploads<br/>data/thumbnails)]
    X --> ZIP[(data/exports/*.zip)]

    subgraph Offline scripts
        P[prepare_coco_subset.py] --> EV[evaluate.py]
        EV --> M[evaluation/metrics.py]
        EV --> Y
    end
```

- **Frontend and backend** are one Streamlit process. Each page is a
  script in `views/`; `app.py` sets up the page, creates tables and
  keeps image status in sync.
- **Canvas component** (`src/annotation/canvas_component/index.html`)
  draws the image and boxes on an HTML canvas and returns box
  coordinates in original image pixels. It keeps any extra fields on a
  box when it is moved or resized, which is how an edited suggestion
  still knows its original prediction.
- **Detection** (`src/ai_detection/detector.py`) loads the YOLO weights
  once per server process (`st.cache_resource`) and returns boxes in
  image pixels. The same function is used by the app and by the
  evaluation, so the evaluation measures exactly what users see.
- **Storage** is SQLite plus files on disk. Tables:

| Table | Content |
|---|---|
| `images` | id, original name, stored name, SHA-256, size, dimensions, status |
| `annotation_classes` | id, name (unique, case-insensitive) |
| `annotations` | box in pixels, class, `source`, `confidence`, `model_name`, timestamps |
| `annotation_sessions` | timed sessions: mode, duration, boxes by source, suggestions offered |

New columns are added by an idempotent migration, so databases created
before a change keep working.

## 5. Model selection

YOLO11n (Ultralytics, 2024), pretrained on COCO's 80 classes.

- **Size and speed**: 2.6 M parameters, 5.6 MB of weights. The median
  inference time measured here was 9.3 ms per image on an RTX A6000,
  including loading; it also runs on a CPU (checked in the Docker-style
  environment), which matters for a tool meant to run on a laptop.
- **Accuracy**: Ultralytics reports mAP@0.5:0.95 of 39.5 on COCO
  val2017. Larger variants are more accurate (YOLO11s 47.0, YOLO11m
  51.5) but slower; the small model was chosen because suggestions
  must appear instantly, and the annotator corrects the rest. Swapping
  in a larger model only needs a different weights file.
- **Coverage**: COCO covers many everyday objects (people, vehicles,
  animals, household items). Classes outside COCO cannot be suggested
  (see limitations).
- **Alternatives considered**: two-stage detectors such as Faster R-CNN
  are slower for interactive use; transformer detectors (DETR family)
  are heavier; open-vocabulary detectors (e.g. Grounding DINO,
  YOLO-World) could suggest arbitrary classes from text and are the
  natural next step.

## 6. Evaluation

**Data.** 500 images sampled from COCO val2017 with seed 42 (3,206
labelled objects in 79 classes, 39 crowd regions). The model was
trained on train2017, so these images are unseen. The sample, the
annotation file hash and every image hash are recorded in a manifest.

**Method.** All predictions down to confidence 0.001 are used for mAP,
following the COCO protocol (IoU thresholds 0.50–0.95, 101-point
interpolation, crowd regions ignored). Precision, recall and IoU are
also reported at confidence 0.25 and IoU 0.5, the app's default, which
is what an annotator actually sees. The metric code
(`src/evaluation/metrics.py`) was checked against pycocotools: they
agree to 1e-6 on synthetic data and give identical results here.

**Results** (`reports/evaluation/coco_val2017_500_seed42/`):

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.415 |
| mAP@0.5 | 0.598 |
| mAP@0.75 | 0.440 |
| Precision (conf ≥ 0.25) | 76.0% |
| Recall (conf ≥ 0.25) | 51.4% |
| Mean IoU of correct boxes | 0.855 |
| AP small / medium / large | 0.195 / 0.461 / 0.615 |
| Recall small / medium / large | 22.6% / 60.1% / 81.4% |

The overall mAP is close to the published 39.5 for the full val2017;
a 500-image sample varies by a couple of points.

**Failure analysis** at confidence 0.25:

- **Small objects** are the main weakness: 954 of 1,233 small objects
  were missed. Crowded scenes (rows of chairs, tableware) produce many
  misses at once.
- **Below the threshold**: 743 of the 1,557 missed objects *were*
  detected, just with a confidence under 0.25. Lowering the slider
  in the app recovers many of them at the cost of more false positives.
- **False positives** (521): 247 on background, 189 poorly localised
  (right class, IoU < 0.5), 80 with the wrong class, 5 duplicates.
  Confusions are between similar classes (e.g. teddy bear, remote,
  motorcycle).
- **Weakest classes** (≥ 5 objects): spoon, knife, orange, handbag,
  banana (AP@0.5:0.95 ≈ 0.05–0.11), all thin or small, often occluded.
  **Strongest**: airplane, sandwich, elephant, frisbee (≈ 0.75–0.83).
- When a box is correct, it is tight: mean IoU 0.855. Corrections are
  therefore mostly about *missing* objects rather than adjusting boxes.

**What this means for annotation.** At the default threshold about
three out of four suggestions are right, and half of all objects get a
suggestion. The annotator's work shifts from drawing every box to
checking suggestions and adding the small or unusual objects the model
missed.

## 7. Effort: manual vs AI-assisted

**Method.** Timed sessions on the Annotate page. A session starts on an
image with no boxes and stops when the image is marked completed. In
manual sessions the AI button is disabled. The main measure is seconds
per box (images contain different numbers of objects); a 95% bootstrap
interval is reported. Images are alternated between modes to balance
learning effects. Results: `reports/effort/effort_report.md`.

**Results. TODO**: run at least 5 sessions per mode, then
`python scripts/effort_report.py`, and copy the headline numbers here.

## 8. Testing and reproducibility

- 64 automated tests (`pytest`): database and migration, AI suggestion
  handling and provenance, export formats (COCO loads in pycocotools),
  metrics against pycocotools, the evaluation pipeline, and the effort
  statistics.
- Headless UI tests (Streamlit AppTest) exercised the full flow:
  dashboard → annotate → AI suggestions → accept/reject/relabel →
  complete → export, and timed sessions.
- The evaluation is reproducible from two commands; the dataset sample
  is fixed by a seed and checksums, and the model file is verified by
  SHA-256 in the Docker build.

## 9. Deployment

`docker compose up --build` builds a Python 3.12 image with CPU
PyTorch, downloads and verifies the YOLO11n weights, and serves the app
on port 8501. Images, database and reports are bind-mounted from the
project folder. `docker-compose.gpu.yml` switches to CUDA PyTorch and
requests NVIDIA GPUs.

## 10. Limitations and future work

- **Classes outside COCO** cannot be suggested (the sample dataset's
  `fish` gets no suggestions). Future work: open-vocabulary detection,
  or fine-tuning on the exported YOLO dataset and loading the new
  weights.
- **Small objects** are often missed (recall 22.6%); a larger model or
  higher input resolution would help, at the cost of speed.
- **Boxes only**: no polygons, masks or keypoints.
- **Single user**: SQLite and one Streamlit process; no accounts or
  concurrent editing safeguards.
- **Effort study** relies on one annotator and different images per
  mode; results are indicative.
- **Export** has no train/validation split; `data.yaml` points both at
  the same images.
- **Licence**: Ultralytics is AGPL-3.0.

## 11. References

1. G. Jocher and J. Qiu. *Ultralytics YOLO11*, 2024. https://github.com/ultralytics/ultralytics, https://docs.ultralytics.com/models/yolo11/
2. T.-Y. Lin et al. *Microsoft COCO: Common Objects in Context*. ECCV 2014.
3. COCO detection evaluation and pycocotools. https://cocodataset.org/#detection-eval, https://github.com/cocodataset/cocoapi
4. M. Everingham et al. *The PASCAL Visual Object Classes (VOC) Challenge*. IJCV 2010.
5. R. Padilla, S. L. Netto, E. A. B. da Silva. *A Survey on Performance Metrics for Object-Detection Algorithms*. IWSSIP 2020.
6. J. Redmon et al. *You Only Look Once: Unified, Real-Time Object Detection*. CVPR 2016.
7. A. Paszke et al. *PyTorch: An Imperative Style, High-Performance Deep Learning Library*. NeurIPS 2019.
8. Streamlit. https://streamlit.io
9. Related annotation tools (not used or wrapped): CVAT (https://github.com/cvat-ai/cvat), Label Studio (https://labelstud.io).
