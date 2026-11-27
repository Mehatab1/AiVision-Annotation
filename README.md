# VisionLab: AI-assisted image annotation

A web application for drawing bounding boxes on images, with a YOLO11n
object detector that suggests boxes you can accept, correct or reject.
Annotations are stored in SQLite and exported as COCO JSON and YOLO
labels together with the images. The project also includes a
reproducible evaluation of the model (mAP, IoU, precision, recall) and
a way to measure how much time the AI suggestions save.

Built for the *AI Vision* course project at SRH University Heidelberg.

## Features

- **Dataset**: upload JPG, PNG or WebP images (duplicates detected by SHA-256), gallery with status filter.
- **Annotate**: draw, move, resize and delete boxes; manage classes; browse images by class.
- **AI suggestions**: YOLO11n runs on the current image; suggestions appear as dashed amber boxes. Accept, reject, move, resize or relabel each one. Every saved box records its source: `manual`, `ai` (accepted unchanged) or `ai_corrected`.
- **Status tracking**: images are *Pending*, *In Progress* or *Completed*.
- **Export**: one zip with images, COCO JSON and YOLO labels (`data.yaml`, `labels/*.txt`).
- **Evaluation**: scripts that build a fixed COCO val2017 test set and report mAP@0.5:0.95, mAP@0.5, precision, recall and IoU, with failure analysis, cross-checked against pycocotools.
- **Effort**: timed sessions compare manual with AI-assisted annotation (seconds per box).

## Quick start with Docker

```bash
git clone https://github.com/mehatab1/ai-image-annotation.git
cd ai-image-annotation
docker compose up --build
```

Open <http://localhost:8501>. The first build downloads PyTorch (CPU) and the
YOLO11n weights (checked against a SHA-256), so it takes a few minutes.

Your images, database and reports are kept in `data/`, `database/` and
`reports/` on the host, so they survive restarts and exports appear in
`data/exports/`.

With an NVIDIA GPU on Linux (NVIDIA Container Toolkit installed):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

## Running without Docker

Python 3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # installs PyTorch via Ultralytics

# Model weights (5.6 MB), the same file used in the evaluation
mkdir -p models
python -c "import urllib.request; urllib.request.urlretrieve('https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt', 'models/yolo11n.pt')"

streamlit run app.py
```

The app uses the GPU automatically when PyTorch can see one (`cuda:0`), otherwise the CPU.

### On a JupyterHub server

Packages installed with `pip install --user` disappear when the server
restarts if only your project folder is persistent. Keep a virtual
environment inside the persistent folder instead, reusing the server's
CUDA-enabled PyTorch:

```bash
python -m venv --system-site-packages ~/vault/envs/aivision
source ~/vault/envs/aivision/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py --server.port 8504 --server.address 0.0.0.0 --server.headless true
```

To reach the app from your browser, a tunnel such as
`cloudflared tunnel --url http://localhost:8504` prints a public URL.
Anyone with that URL can open the app, so stop the tunnel when you are done.

## Using the app

1. **Dataset**: upload images. Each card has **Annotate** to open it in the workspace.
2. **Annotate**:
   - Add classes in the sidebar.
   - Draw boxes by dragging on the image, or click **🤖 Suggest boxes with AI**. The confidence slider controls how many suggestions appear.
   - Review each suggestion under *New Annotations*: **Accept**, **Reject**, or move/resize it on the canvas and change its class before accepting. A class the model proposes that you do not have yet (shown as *(new class)*) is created only when you accept it.
   - **Save All New Annotations** saves every remaining box.
   - **Mark image as completed** when every object has a box.
3. **Export**: choose *Completed images only* or *All annotated images* and download the zip.
4. **Effort**: see the timed-session comparison (below).

## Dataset export format

```
visionlab_<scope>_<timestamp>/
    images/                 image files (EXIF rotation applied)
    annotations.coco.json   COCO detection: bbox = [x, y, width, height] in pixels
    labels/<image>.txt      YOLO: "class cx cy w h", normalised to 0-1
    data.yaml, classes.txt  YOLO dataset config (no train/val split)
    README.txt              counts and field meanings
```

Each COCO annotation carries `attributes.source` (`manual`, `ai`,
`ai_corrected`), `attributes.confidence` and `attributes.model_name`.
Standard COCO tools ignore these extra fields.

From the command line: `python scripts/export_dataset.py --scope completed`.

## Model evaluation

The pretrained YOLO11n weights were trained on COCO train2017, so the
evaluation uses a fixed random sample of COCO **val2017**, which the
model has not seen, with the same 80 classes.

```bash
python scripts/prepare_coco_subset.py --num-images 500 --seed 42   # ~80 MB of images + 250 MB annotations, once
python scripts/evaluate.py --gt data/eval/coco_val2017_500_seed42/instances.json
```

Results on 500 images (3,206 objects), RTX A6000, from
[`reports/evaluation/coco_val2017_500_seed42/report.md`](reports/evaluation/coco_val2017_500_seed42/report.md):

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.415 (pycocotools: 0.415) |
| mAP@0.5 | 0.598 |
| Precision at confidence 0.25, IoU 0.5 | 76.0% |
| Recall at confidence 0.25, IoU 0.5 | 51.4% |
| Mean IoU of correct boxes | 0.855 |
| Recall on small / medium / large objects | 22.6% / 60.1% / 81.4% |
| Inference time per image (median) | 9.3 ms |

For reference, Ultralytics reports mAP@0.5:0.95 of 39.5 for YOLO11n on
the full val2017. The report also breaks errors down by type and shows
the images with the most errors.

Your own annotations can be evaluated the same way from an export:
`python scripts/evaluate.py --export data/exports/<file>.zip`.

## Measuring effort: manual vs AI-assisted

On the **Annotate** page, open a *Pending* image and use **⏱ Timed session**:
choose *Manual* (AI button disabled) or *AI-assisted*, click **Start timed
session**, annotate, then **Mark image as completed** to stop the clock.
Alternate the modes and record at least 5 images each. The **Effort** page,
or `python scripts/effort_report.py`, compares seconds per box between the
modes with a 95% bootstrap interval and writes `reports/effort/`.

## Tests

```bash
pytest
```

64 tests cover the database and its migration, AI suggestion handling,
export formats (including loading the COCO file with pycocotools), the
metrics (checked against pycocotools to 1e-6), the evaluation pipeline
and the effort statistics.

## Project structure

```
app.py                      entry point: page setup and navigation
views/                      Streamlit pages: dashboard, annotate, export, effort
src/storage.py              image upload, validation, thumbnails, images table
src/annotation/             annotation tables, canvas component, AI suggestion logic
src/ai_detection/           YOLO loading and inference
src/export/                 COCO / YOLO export
src/evaluation/             metrics and evaluation pipeline
src/effort/                 timed sessions and effort report
scripts/                    command-line export, evaluation and reports
tests/                      pytest suite
reports/                    evaluation and effort results
docs/                       project report and requirement checklist
ai_detection_test.py,       early prototypes, kept for reference
canvas_test.py
```

## Documentation

- [Project report](docs/report.md): problem, users, design, architecture, model choice, evaluation, limitations, references.
- [Requirement checklist](docs/requirements_checklist.md): status and evidence for each course requirement.

## Licence note

Ultralytics YOLO is licensed under AGPL-3.0, which applies to software
that includes it. That is fine for this course project; a commercial
closed-source product would need an Ultralytics enterprise licence or a
different detector.
