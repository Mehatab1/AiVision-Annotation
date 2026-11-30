# VisionLab: AI-assisted image annotation

A general-purpose web application for drawing bounding boxes on any
kind of image, organised in projects with their own labels, with an AI
detector that suggests boxes you can accept, correct or reject.
Annotations are stored in SQLite and exported as COCO JSON and YOLO
labels together with the images. The project also includes a
reproducible evaluation (mAP, IoU, precision, recall) on COCO and on
six non-COCO domains, including fruit quality, and a way to measure how
much time the AI suggestions save.

Built for the *AI Vision* course project at SRH University Heidelberg.

## Features

- **Projects**: one project per dataset or task (street scenes, cells, products, documents …), each with its own images, labels, exports and timed sessions. No labels are built in; you define them per project.
- **Dataset**: upload JPEG, PNG, WebP, TIFF or BMP images, including greyscale, 16-bit and transparent ones (duplicates detected by SHA-256 within a project), gallery with status filter.
- **Annotate**: draw, move, resize and delete boxes, or trace an object's outline as a polygon; add labels; browse images by label.
- **AI suggestions that follow your labels**: an open-vocabulary detector (YOLOE-26) looks for the current project's labels by name (or by a short description you give a label), or for objects similar to boxes you already saved (example boxes). The COCO detector YOLO11n is still available for everyday objects. Optionally, **SAM 3** (Meta) can be added as a second, more precise but slower model for the label and example modes (see below). Suggestions appear as dashed amber boxes under your label names; accept, reject, move, resize or relabel each one. Every saved box records its source: `manual`, `ai` (accepted unchanged) or `ai_corrected`, plus the model and prompt type.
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
model files (about 340 MB, each checked against a SHA-256), so it takes a few
minutes.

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

# Model files (about 340 MB), checked against SHA-256 sums
python scripts/download_models.py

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

## Optional: SAM 3 as a second, more precise model

[SAM 3](https://github.com/facebookresearch/sam3) (Meta) finds every object
matching a short phrase or matching a box you drew. It is usually more
accurate than YOLOE but much larger and slower: comfortable on a GPU, slow
on a laptop CPU. The app works without it; the choice **YOLOE-26 (fast) /
SAM 3 (precise, slower)** appears on the Annotate page only when its weights
are present.

Meta gates the weights, so they are not downloaded with the other models:

1. Log in at Hugging Face and request access at
   <https://huggingface.co/facebook/sam3> (short form; give your affiliation and purpose).
2. Create a read token at <https://huggingface.co/settings/tokens>.
3. Download into `models/sam3/`:

   ```bash
   pip install huggingface_hub
   hf auth login                     # paste the token once
   python scripts/download_sam3.py   # 3.45 GB, prints its SHA-256
   ```

4. Restart the app. With Docker, `models/sam3/` is mounted into the
   container, so `docker compose restart` is enough; the weights are never
   copied into the image.

## Using the app

1. **Projects**: click **New project**, name it and type its labels, one per line. The project switcher at the top right of every page changes project; every page works on the current one. Labels can be added, renamed (saved boxes follow) or deleted when unused.
2. **Dataset**: upload images, then filter by status or file name. Each image has **Annotate** to open it in the workspace.
3. **Annotate**: the image sits on a dark stage; the bar above it moves between images (**Previous**, **Next**, *Find by label*, *Add image*), and the panel beside it holds the AI, the review list, saved boxes, the timed session and the project's labels.
   - Draw boxes by dragging on the image, or switch the canvas to **Polygon** and click around an object to trace its outline (click the first point, double-click or press Enter to close; Backspace removes the last point, Esc cancels). An outline is saved with its bounding box, so it works everywhere a box does. Or click **Suggest boxes**. Under *AI suggestions* choose what it looks for:
     - *Your labels*: each label by its name, or by its AI description from the Projects page (useful for abbreviations, e.g. `RBC: red blood cell`).
     - *Your example boxes*: objects that look like boxes already saved with each label in this project, including ones on the current image. Draw one or two, save them, and let the AI find the rest.
     - *Everyday objects (COCO)*: YOLO11n with its 80 fixed classes.

     If SAM 3 is installed, a **Model** choice appears for the first two modes. With SAM 3, *Your labels* works the same way; *Your example boxes* uses the boxes saved **on the current image**: draw and save one box of a label, and SAM 3 finds the other objects like it in that image.

     The confidence slider controls how many suggestions appear. It starts at 0.05 for the first two modes with YOLOE, 0.25 for COCO and 0.5 for SAM 3, based on the evaluation below.
   - Saved boxes are cyan, AI suggestions dashed magenta, the selected box white. Review each suggestion under *Review*: **Accept**, **Reject**, or move/resize it on the canvas and change its label before accepting. A label the model proposes that the project does not have yet (shown as *(new label)*) is created only when you accept it.
   - **Save box** (or **Save all N boxes**) saves every remaining box.
   - **Mark as completed** when every object has a box.
4. **Export**: choose *Completed images* or *Completed and in progress* and download the current project's zip.
5. **Effort**: see the timed-session comparison for the current project (below).

Databases from before projects existed are migrated on start: all images
and labels move into a *Default project*, which can be renamed.

### Image types

Uploads are stored unchanged and exported unchanged. For the canvas and
the AI, TIFF, 16-bit, greyscale and transparent images get an 8-bit RGB
copy: high bit depth images are contrast-stretched between the 0.5th and
99.5th percentile (so a 12-bit scan is not shown almost black), and
transparent areas are shown on white. Multi-page TIFFs use the first
page. DICOM (`.dcm`) is not supported; convert to TIFF or PNG first.

## Dataset export format

```
visionlab_<project>_<scope>_<timestamp>/
    images/                 original image files (EXIF rotation applied)
    annotations.coco.json   COCO detection: bbox = [x, y, width, height] in pixels
    labels/<image>.txt      YOLO: "class cx cy w h", normalised to 0-1
    data.yaml, classes.txt  YOLO dataset config, every project label (no train/val split)
    README.txt              counts and field meanings
```

Each COCO annotation carries `attributes.source` (`manual`, `ai`,
`ai_corrected`), `attributes.confidence` and `attributes.model_name`.
Standard COCO tools ignore these extra fields.

From the command line: `python scripts/export_dataset.py --project "<name>" --scope completed`
(`--list` shows the projects; `--project` can be left out when there is only one).

### The annotated dataset in this repository

[`dataset/mixed-domains/`](dataset/mixed-domains/) is an export made with the
app: 21 images (underwater animals, gauges, X-ray fractures), 110 boxes, 18
labels, in COCO and YOLO format. The boxes come from the timed study (24 drawn
by hand, 85 accepted from SAM 3, 1 corrected). Images are from Roboflow 100
under CC BY 4.0; [`SOURCES.md`](dataset/mixed-domains/SOURCES.md) lists the
source of each image.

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

### New image types and new classes

To check that the AI still helps outside COCO, six small public
datasets from other domains are evaluated on their own test images,
with example boxes taken only from their training images:

```bash
python scripts/prepare_datasets.py          # ~530 MB download, once
python scripts/evaluate_generalization.py   # a few minutes on a GPU
```

mAP@0.5 from [`reports/evaluation/generalization/summary.md`](reports/evaluation/generalization/summary.md)
(example boxes: mean of three random choices):

| Dataset (domain) | COCO model | YOLOE, class names | YOLOE, 10 example boxes per class |
|---|---|---|---|
| Signatures (scanned documents) | 0.000 | 0.305 | 0.927 |
| Medical pills (products) | 0.000 | 0.914 | 0.931 |
| Brain tumour (MRI) | 0.000 | 0.305 | 0.683 |
| African wildlife (animals) | 0.446 | 0.604 | 0.649 |
| BCCD blood cells (microscopy) | 0.000 | 0.171 | 0.221 |
| Tomato ripeness and rot (food quality) | 0.000 | 0.101 | 0.341 |

The COCO model cannot find anything it was not trained on. A few
example boxes per class work best on new domains; dense, tiny objects
(blood cells) remain hard. Quality grades are the other hard case: the
AI finds the tomatoes (AP@0.5 0.95 with 10 example boxes when ripeness
is ignored) but often gives the wrong grade, especially *rotten*; see
[`class_agnostic.md`](reports/evaluation/generalization/tomato-quality/class_agnostic.md)
(`python scripts/class_agnostic_map.py tomato-quality`). On unfamiliar images the open-vocabulary
scores are low, so the app starts the confidence slider at 0.05 for
*Your labels* and *Your example boxes* (0.25 for the COCO model); the
summary also lists the best confidence per dataset.

With SAM 3 installed (see above), the same script evaluates it too; its
runs are added to the summary as extra columns:

```bash
python scripts/evaluate_generalization.py --methods sam3_names sam3_descriptions sam3_exemplars
```

*sam3_exemplars* mirrors the app's SAM 3 example mode: one real box per
class of each test image is given as the exemplar and left out of the
score, so it measures how well SAM 3 finds the remaining objects.

mAP@0.5 on the same test sets ([`reports/evaluation/sam3/summary.md`](reports/evaluation/sam3/summary.md), RTX A6000):

| Dataset | YOLOE, class names | YOLOE, 10 example boxes | SAM 3, class names | SAM 3, 1 box in the image |
|---|---|---|---|---|
| African wildlife | 0.604 | 0.649 | **0.983** | 0.974 |
| Medical pills | 0.914 | 0.931 | 0.971 | **0.983** |
| Signatures | 0.305 | **0.927** | 0.917 | n/a (one signature per image) |
| Brain tumour (MRI) | 0.305 | **0.683** | 0.184 | n/a (2 objects left to score) |
| BCCD blood cells | 0.171 | **0.221** | 0.015 | 0.169 |

SAM 3 is far better than YOLOE at finding things that a short phrase
describes (animals, pills, signatures) and needs no example boxes for
it; it fails on abbreviations and specialist concepts (RBC/WBC, tumour),
where YOLOE's example boxes stay ahead. That is why it is offered next
to YOLOE rather than instead of it. It takes about 0.2 s per image on
the A6000 (YOLOE: 15 ms) and about 7 s on 8 CPU threads. Its slider
starts at 0.5, the median best-F1 confidence over these datasets.

## Measuring effort: manual vs AI-assisted

On the **Annotate** page, open a *Pending* image and use *Timed session*:
choose *Manual* (AI button disabled) or *AI-assisted*, click **Start timed
session**, annotate, then **Mark as completed** to stop the clock.
Alternate the modes and record at least 5 images each. The **Effort** page
compares seconds per box between the modes for the current project, with a
95% bootstrap interval, and writes `reports/effort/<project>/`.
`python scripts/effort_report.py --project "<name>"` does the same from the
command line (without `--project` it pools all projects).

**Result** (`reports/effort/mixed-domains/`, report section 7.2): 13 manual
and 10 AI-assisted sessions with SAM 3 on X-ray, underwater and gauge
images. AI assistance took 62% less time per box (95% interval −81% to
−49%); counting only boxes that match the original labels of the images
(`python scripts/check_against_source_labels.py`), 42% less, at the same
recall and precision. It did not help on fractures.

### Simulated effort on the evaluation datasets

A timed study with one person covers only a few images, so the
evaluation datasets are also replayed by a simulated annotator: their
ground truth is drawn by hand in one pass, and in the other the AI is
asked once and each suggestion is accepted, adjusted, relabelled or
rejected, with the missed objects drawn by hand. Each action has a time
cost (7 s per drawn box and 1.6 s per accept/reject decision from the
literature; the rest are stated assumptions, all changeable):

```bash
python scripts/evaluate_generalization.py   # saves predictions.json per run
python scripts/simulate_effort.py           # writes reports/effort/simulated/
python scripts/simulate_effort.py --draw 12 # e.g. your own seconds per box
```

See [`reports/effort/simulated/summary.md`](reports/effort/simulated/summary.md).

## Tests

```bash
pytest
```

The tests cover the database and its migrations (including moving a
single-project database into projects), per-project labels, image types
(TIFF, BMP, 16-bit, greyscale, transparent, multi-page, EXIF rotation),
AI suggestion handling, prompt building and example selection, the YOLOE
wrapper with the real model (skipped when CLIP or the model files are missing),
export formats (including loading the COCO file with pycocotools), the
metrics (checked against pycocotools to 1e-6), the evaluation pipeline,
dataset conversion, the effort statistics and the simulated annotator.

## Project structure

```
app.py                      entry point: page setup and navigation
views/                      Streamlit pages: projects, dataset, annotate, export, effort
src/projects.py             projects and their label sets
src/project_context.py      current project and the project switcher in page headers
src/ui.py                   shared page header, sections, tables and the theme CSS (see docs/design.md)
src/storage.py              image upload, validation, thumbnails, projects and images tables
src/imaging.py              8-bit RGB copies of TIFF / 16-bit / transparent images
src/annotation/             annotation tables, canvas component, AI suggestion logic
src/ai_detection/           YOLO11n (COCO), YOLOE (open vocabulary), optional SAM 3, prompts from labels and saved boxes
src/export/                 COCO / YOLO export
src/evaluation/             metrics, evaluation pipeline, dataset conversion, open-vocabulary methods
src/effort/                 timed sessions and effort report
scripts/                    model and dataset downloads, export, evaluation and reports
tests/                      pytest suite
reports/                    evaluation and effort results
docs/                       project report, requirement checklist, dataset sources
dataset/mixed-domains/      the annotated dataset exported from the app (COCO + YOLO)
models/sam3/                optional SAM 3 weights (not in git or the Docker image)
```

## Documentation

- [Project report](docs/report.md): problem, users, design, architecture, model choice, evaluation, limitations, references.
- [Requirement checklist](docs/requirements_checklist.md): status and evidence for each course requirement.

## Licence note

Ultralytics YOLO is licensed under AGPL-3.0, which applies to software
that includes it; the optional SAM 3 weights are under Meta's SAM License
(downloaded by each user after accepting it, never redistributed here); the four Ultralytics datasets used in the evaluation
are AGPL-3.0 too, BCCD is MIT, and the tomato data and the Roboflow 100 images in `dataset/mixed-domains/` are CC BY 4.0. That is fine for this course project; a commercial
closed-source product would need an Ultralytics enterprise licence or a
different detector.
