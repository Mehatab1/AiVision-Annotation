# VisionLab: general-purpose AI-assisted image annotation

Project report, AI Vision course, SRH University Heidelberg.

> Still to be added by the author: the demo video link (section 9 and the
> README).

## 1. Problem

Object detectors need images labelled with bounding boxes. Drawing
every box by hand is slow and repetitive. A pretrained detector can
propose boxes so that an annotator only has to *check and fix* them,
but a detector trained on a fixed list of classes only helps when the
images and classes are the ones it was trained on.

The course requires a **general-purpose** annotation tool, like
Roboflow: any image domain (street scenes, medical images, products,
documents, animals), label sets defined by the users per project, and
AI assistance that still helps on new image types and new classes. The
questions this project answers are:

1. Can one tool handle any image type and any label set without code
   changes?
2. How much does AI assistance help on domains and classes its models
   were not trained for, and which kind of assistance works where?
3. How much annotation time does it save?

## 2. Target users

- Students and researchers building a small custom detection dataset
  (tens to a few thousand images) in their own domain, without a
  labelling team.
- Domain experts (medicine, inspection, documents) who know what to
  label but have little time, and whose classes no pretrained model
  knows by name.
- Anyone who wants to run everything locally: no cloud upload of
  images, one command to start, standard export formats.

## 3. Requirements and feature choices

| Need | Feature | Why this way |
|---|---|---|
| Several datasets in one tool | **Projects**, each with its own images, labels, exports and timed sessions; project switcher on every page | One project per dataset or task, as in Roboflow; nothing leaks between projects |
| User-defined labels | Labels are created per project (when the project is made, on the Annotate page, or on the Projects page), renamed or deleted when unused; none are built in | Required: no hard-coded labels. Names are unique per project, ignoring case |
| Any image type | JPEG (incl. phone MPO), PNG, WebP, TIFF, BMP; greyscale, 16-bit, transparent and multi-page images | Medical scans, microscopy and scanned documents are often TIFF or 16-bit; originals are stored and exported unchanged |
| Annotate | Custom canvas: draw, select, move, resize, delete | Precise pixel coordinates and box metadata that survives edits |
| AI that follows the project's labels | *Your labels*: an open-vocabulary detector (YOLOE-26l) looks for each label by name or by an optional AI description | Required: the AI must help with new classes. Suggestions use the project's label names |
| AI for things words do not describe | *Your example boxes*: boxes already saved in the project, including on the current image, become visual prompts | Many domain classes (a defect, a cell type) have no good name for a text model |
| Everyday objects | *Everyday objects (COCO)*: YOLO11n with 80 fixed classes | Fast and accurate when the classes happen to be COCO ones |
| More precision when it matters | Optional second model, **SAM 3**, for *Your labels* and *Your example boxes*; offered only when its weights are installed | YOLOE misses objects on hard images; SAM 3 is more accurate but slower, so the user chooses per image. With SAM 3, example mode becomes "draw one box, find the rest in this image" |
| Review and correct | Each suggestion is a draft: Accept / Reject, move/resize on the canvas, change its label | Nothing enters the dataset without being accepted |
| Traceability | Every box stores `source` (`manual`, `ai`, `ai_corrected`), confidence and model with prompt type (e.g. `yoloe-26l-seg/examples`) | Measures how useful each kind of AI help was |
| Progress | Pending / In Progress / Completed per image | Export of finished images only |
| Export | One zip per project: original images + COCO JSON + YOLO labels and `data.yaml`, all project labels in a fixed order | COCO for evaluation tools, YOLO for training |
| Evaluation | COCO baseline plus six non-COCO domains (one of them fruit quality), fixed seeds and checksums | Required: reproducible mAP/IoU, and evidence of generalisation |
| Effort | Timed sessions, manual vs AI-assisted, per project | Required: measure effort saved |
| Deployment | Docker Compose, one command; models downloaded and checksummed at build | Required: one-command start |

Polygon outlines can be drawn by hand (stored with their bounding box and
exported as COCO segmentation); AI suggestions stay boxes.
Deliberately left out: AI-suggested masks, multi-user accounts,
DICOM import and training a model inside the app (see section 10).

## 4. Architecture

```mermaid
flowchart LR
    U[Browser] -->|Streamlit| APP[app.py<br/>navigation, project picker]
    APP --> P[Projects page]
    APP --> D[Dataset page]
    APP --> A[Annotate page]
    APP --> E[Export page]
    APP --> F[Effort page]

    A --> C[Canvas component<br/>HTML/JS]
    A --> S[ai_suggestions.py<br/>drafts, provenance]
    A --> PR[prompts.py<br/>labels and saved boxes to prompts]
    PR --> OV[open_vocab.py<br/>YOLOE-26l, text and visual prompts]
    PR --> S3[sam3_detector.py<br/>optional SAM 3, text and in-image boxes]
    A --> Y[detector.py<br/>YOLO11n, COCO]
    OV --> IM[imaging.py<br/>8-bit RGB copies]
    S3 --> IM
    Y --> IM

    P --> PJ[projects.py]
    D --> ST[storage.py]
    A --> DB[annotation/database.py]
    E --> X[export/dataset_export.py]
    F --> SE[effort/sessions.py]

    PJ --> SQL[(SQLite<br/>database/annotations.db)]
    ST --> SQL
    DB --> SQL
    X --> SQL
    SE --> SQL
    ST --> FS[(data/uploads<br/>data/thumbnails)]
    X --> ZIP[(data/exports/*.zip)]

    subgraph Offline scripts
        DM[download_models.py]
        PC[prepare_coco_subset.py] --> EV[evaluate.py]
        PD[prepare_datasets.py] --> EG[evaluate_generalization.py]
        EG --> EV
        EV --> M[evaluation/metrics.py]
    end
```

- **Frontend and backend** are one Streamlit process. Each page is a
  script in `views/`. `app.py` creates and migrates the tables, keeps
  image status in sync and draws the project picker; pages read the
  current project from it (`src/project_context.py`).
- **Canvas component** draws the image and boxes on an HTML canvas and
  returns coordinates in original image pixels. Extra fields on a box
  survive moves and resizes, which is how an edited suggestion still
  knows its original prediction.
- **Images** (`src/imaging.py`): uploads are stored unchanged. For the
  canvas, thumbnails and the detectors, TIFF, 16-bit, greyscale,
  transparent and multi-page files get an 8-bit RGB copy (EXIF rotation
  applied, high bit depth contrast-stretched between the 0.5th and
  99.5th percentile). Ordinary JPEG/PNG files go to the detector as
  before, so the COCO evaluation is unaffected.
- **AI** (`src/ai_detection/`): YOLO11n for COCO classes and one shared
  YOLOE-26l model for everything else. YOLOE's class list is replaced
  at run time by embeddings: text embeddings of the label names or
  descriptions (MobileCLIP2 text encoder), or visual embeddings of
  saved boxes (averaged per label over up to 8 images, 16 boxes per
  label). Changing classes and predicting happen under a lock, since
  all sessions share the model. `prompts.py` maps every prediction back
  to a project label, so a suggestion can never introduce a foreign
  class name. The same code is used by the evaluation.
- **Optional SAM 3** (`src/ai_detection/sam3_detector.py`): when
  `models/sam3/sam3.pt` exists, the Annotate page offers it next to
  YOLOE. It wraps Ultralytics' `SAM3SemanticPredictor`: the image is
  encoded once, then each label's phrase (or each label's boxes on the
  current image, with its phrase) is decoded against it. Results go
  through the same class-agnostic duplicate removal (IoU 0.7) and the
  same label mapping as YOLOE, so the rest of the app does not know
  which model answered; the stored `model_name` (`sam3/text`,
  `sam3/exemplars`) records it. The weights are gated by Meta and
  about 3.5 GB, so they are not part of the image: Docker mounts
  `models/sam3/` read-only, and without the file the app is unchanged.
- **Storage** is SQLite plus files on disk:

| Table | Content |
|---|---|
| `projects` | id, name (unique, case-insensitive), description |
| `images` | id, project, original and stored name, SHA-256 (unique per project), size, dimensions, status |
| `annotation_classes` | label id, project, name (unique per project), optional AI description |
| `annotations` | box in pixels, label, `source`, `confidence`, `model_name`, timestamps |
| `annotation_sessions` | timed sessions: mode, duration, boxes by source, suggestions offered |

Older databases are migrated on start. Where SQLite cannot alter a
constraint in place (the per-project uniqueness), the table is rebuilt
following SQLite's documented procedure in one transaction with a
foreign-key check, so a failed migration changes nothing. Existing
images and labels move into a "Default project"; label ids are kept,
so saved boxes keep their labels. This was tested on a copy of the
author's real database (6 images, 5 boxes, 3 labels: unchanged).

## 5. Model selection

**YOLOE-26l** (Ultralytics, based on YOLOE [1]) for the project's own
labels.

- **Open vocabulary**: classes are given at run time as text or as
  example boxes, which is exactly what user-defined labels need. One
  model serves every project.
- **Text and visual prompts in one model**: text works when a class has
  a common name; example boxes work for classes that words do not
  describe. Roboflow similarly combines prompts to foundation models
  (Auto Label) with help from models trained on the user's own labels
  (Label Assist).
- **Size**: the large variant (79 MB) was chosen over the small one
  after a check on the sample images: YOLOE-26s did not find the fish
  even at confidence 0.05, YOLOE-26l found it at 0.55. Inference took a
  median of 13–15 ms per image on an RTX A6000 in the evaluation and
  about 0.1 s per small image on 4 CPU threads, fast enough for
  interactive use. The text encoder (254 MB) is loaded once.
- **Alternatives**: Grounding DINO and OWL-ViT are open-vocabulary too
  but slower and heavier; YOLO-World only takes text prompts.
  Fine-tuning a detector per project would be more accurate for one
  domain but needs labelled data first, which is what the tool is for.

**SAM 3** (Meta [17], through Ultralytics) as an optional second model.

- **Problem it solves**: in user tests YOLOE missed many objects and
  placed some boxes loosely on harder images (e.g. the mixed dataset of
  section 7.2). SAM 3 is a much larger model trained on far more
  concepts; its authors report it doubles the accuracy of earlier
  systems on open-vocabulary concept segmentation [17].
- **Same prompts as the app already uses**: SAM 3 takes a short noun
  phrase or boxes around examples, so it fits the label and
  example-box modes without changing how users work. Its examples
  must come from the image being searched, which gives a different
  and useful workflow: draw one box, and SAM 3 boxes the other
  objects like it.
- **Why optional, not a replacement**: it is far slower, especially on
  a CPU (about 0.2 s per image on an RTX A6000 and 7 s on 8 CPU threads, against 15 ms and 0.1 s for YOLOE; section 6.3), and its weights are gated, so a
  one-command start cannot download them. YOLOE remains the default
  and the one-command start works without SAM 3.
- **Licence**: Meta's SAM License; each user downloads the weights after
  accepting it, and they are not redistributed with the project.

**YOLO11n** (Ultralytics [2]) stays as the *Everyday objects* option:
2.6 M parameters and 9.3 ms per image here, evaluated on COCO in 6.1.

## 6. Evaluation

### 6.1 COCO baseline (YOLO11n)

**Data.** 500 images sampled from COCO val2017 with seed 42 (3,206
objects in 79 classes), unseen by the model, recorded with hashes.

**Method.** All predictions down to confidence 0.001 are used for mAP
(COCO protocol, IoU 0.50–0.95, 101-point interpolation). Precision,
recall and IoU are also reported at confidence 0.25, the app default
for this model. The metric code agrees with pycocotools to 1e-6.

**Results** (`reports/evaluation/coco_val2017_500_seed42/`):

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.415 |
| mAP@0.5 | 0.598 |
| Precision / recall (conf ≥ 0.25) | 76.0% / 51.4% |
| Mean IoU of correct boxes | 0.855 |
| Recall small / medium / large | 22.6% / 60.1% / 81.4% |

Small objects are the main weakness, and 743 of the 1,557 misses were
found but below the 0.25 cut-off.

### 6.2 Generalisation to new image types and classes

**Data.** Six public datasets from domains COCO does not cover, each
evaluated on its own validation or test images (at most 100, seed 42).
Example boxes come only from the dataset's training split.

| Dataset | Domain | Classes | Test images / objects |
|---|---|---|---|
| BCCD [7] | blood smear microscopy | RBC, WBC, Platelets | 72 / 945 |
| Brain tumour [8] | MRI, greyscale | tumor | 100 / 102 |
| Signatures [8] | scanned documents | signature | 35 / 35 |
| Medical pills [8] | products | pill | 23 / 399 |
| African wildlife [8] | animals | buffalo, elephant, rhino, zebra | 100 / 163 |
| Tomato ripeness and rot [13] | food quality, close-up photos of tomatoes | raw (unripe), half_ripe, ripe, rotten | 86 / 768 |

**Methods** (the options of the Annotate page): the COCO model; YOLOE
with the class names as text prompts; YOLOE with a plain-English
description where the name is an abbreviation or unclear (RBC → red
blood cell, raw → unripe green tomato); YOLOE with 1, 5 or 10 example boxes per class, averaged
over three random choices of examples.

**Results** (`reports/evaluation/generalization/summary.md`). mAP@0.5:

| Dataset | COCO model | Text: names | Text: descriptions | Examples 1 | Examples 5 | Examples 10 |
|---|---|---|---|---|---|---|
| Blood cells | 0.000 | 0.171 | 0.085 | 0.253 | 0.257 | 0.221 |
| Brain tumour | 0.000 | 0.305 | 0.265 | 0.421 | 0.665 | 0.683 |
| Signatures | 0.000 | 0.305 | 0.530 | 0.698 | 0.880 | 0.927 |
| Medical pills | 0.000 | 0.914 | – | 0.941 | 0.942 | 0.931 |
| African wildlife | 0.446 | 0.604 | 0.623 | 0.514 | 0.603 | 0.649 |
| Tomato ripeness and rot | 0.000 | 0.101 | 0.403 | 0.265 | 0.269 | 0.341 |

Best F1 over confidence thresholds (what an annotator gets with the
slider set well), 10 example boxes per class: signatures 0.91, pills
0.87, wildlife 0.78, brain tumour 0.70, tomato ripeness 0.51, blood
cells 0.24 (means over three example choices).

**Findings.**

- **A fixed-class model does not generalise.** YOLO11n scores 0 on
  every domain without COCO classes; on wildlife it only finds the two
  COCO classes (elephant, zebra), and it boxes tomatoes as "donut",
  "orange" or "apple".
- **Text prompts help where the class has a common name** (pills,
  wildlife including buffalo and rhino) and less on specialised images
  (MRI, microscopy). A description helped on signatures ("handwritten
  signature": 0.305 → 0.530) and a lot on tomatoes, whose class names
  (raw, half_ripe) mean little on their own (0.101 → 0.403), but not
  everywhere: "red blood cell" was worse than "RBC". Descriptions are
  worth trying, not a guaranteed gain.
- **A few example boxes are the most reliable help** on new domains:
  with 5–10 boxes per class mAP@0.5 is 0.60–0.94 on four of six
  domains, without any training. The choice of examples matters with
  1 example (signatures: 0.30–0.90 depending on which one), much less
  with 10.
- **Dense, tiny, overlapping objects stay hard.** Blood cells (13 per
  image on average, touching each other) reach a mean mAP@0.5 of at
  most 0.26, and
  here the class names did slightly better than examples (best F1 0.31
  vs 0.24). For such data the realistic route is to annotate a first
  batch and train a dedicated detector on the export.
- **Quality grades: found, but often graded wrong.** On tomatoes the AI
  finds the fruit well: with all four classes merged, AP@0.5 is 0.82
  (class names) to 0.95 (10 example boxes). With the grade required it
  is 0.10–0.40, and *rotten* has the lowest AP (0.02–0.31). Ripeness
  stages differ only in colour and texture, which neither a word nor a
  few averaged example boxes pin down reliably. For quality inspection
  the AI is a good box finder, while the grade needs the annotator or a
  model trained on the project's own labels
  (`reports/evaluation/generalization/tomato-quality/class_agnostic.md`).
- **Confidence scale.** On unfamiliar images the open-vocabulary scores
  are low: the best threshold was 0.05 or lower in 46 of 65 runs, and
  the mean F1 of the 10-example runs was 0.65 at 0.05 against 0.52 at
  0.25. The app therefore starts the slider at 0.05 for *Your labels*
  and *Your example boxes*, and at 0.25 for the COCO model.

**Limits of this evaluation.** Small test sets (23–100 images), one
run per setting (on one GPU; the tomato runs on CPU), descriptions
written by the author, and
mAP measured against each dataset's own labelling conventions (e.g.
BCCD does not label every cell). The app's default confidence (0.05)
was chosen from the best-F1 thresholds of these same test sets, so the
F1 at that default is slightly optimistic for new data; mAP, which uses
all thresholds, is not affected. The numbers show trends between
methods rather than precise accuracy.

### 6.3 Optional SAM 3 compared with YOLOE

Optional SAM 3 [17] was run through the same script on the same test
images (RTX A6000, image size 1008 px, its native resolution); the
tomato set was not rerun for lack of time. *1 box in the image* gives
SAM 3 one real box per class of each image, as a user drawing the
first box would, and leaves those boxes out of the score, so it counts
only the remaining objects (`reports/evaluation/sam3/`).

| Dataset | YOLOE names | YOLOE 10 example boxes | SAM 3 names | SAM 3 descriptions | SAM 3 1 box in the image (objects scored) |
|---|---|---|---|---|---|
| African wildlife | 0.604 | 0.649 | 0.983 | 0.984 | 0.974 (63) |
| Medical pills | 0.914 | 0.931 | 0.971 | – | 0.983 (376) |
| Signatures | 0.305 | 0.927 | 0.917 | 0.928 | n/a (0) |
| Brain tumour (MRI) | 0.305 | 0.683 | 0.184 | 0.018 | n/a (2) |
| BCCD blood cells | 0.171 | 0.221 | 0.015 | 0.056 | 0.169 (769) |

(mAP@0.5. *n/a*: these images hold one object of a class, so nothing
is left to score once it is used as the example.)

- **Nameable objects**: from the class name alone SAM 3 matches or beats
  YOLOE with 10 example boxes (wildlife 0.98 vs 0.65, signatures 0.92
  vs 0.93, pills 0.97 vs 0.93) and its boxes are tight on wildlife and
  signatures (mAP@0.5:0.95 0.86 and 0.80). On pills the boxes are found
  but loose (mAP@0.5:0.95 0.30), so many need adjusting.
- **Specialist concepts fail**: blood-cell abbreviations (RBC, WBC,
  Platelets) give 0.015, plain-English descriptions only 0.056; brain
  tumours by text 0.18. Here YOLOE with example boxes stays better. One
  box drawn in the image helps SAM 3 on blood cells (0.17) but not
  beyond YOLOE.
- **Effort** (simulated as in 7.1, SAM 3 at its default confidence 0.5,
  `reports/effort/simulated_sam3/`): wildlife 56% time saved (YOLOE
  names 45%), pills 34% (YOLOE names −1%), signatures 33% (YOLOE names
  −18%), blood cells −2% with names and 11% with descriptions, brain
  MRI −31%.
- **Cost**: median 0.17–0.28 s per image on the A6000 (YOLOE 13–15 ms)
  and about 7 s per image on 8 CPU threads, against about 0.1 s for
  YOLOE. Acceptable for one image at a time on a GPU, slow on a laptop.
- **Confidence**: its best-F1 thresholds were 0.25–0.8 (median about
  0.55), so the app starts SAM 3's slider at 0.5. As with YOLOE, this
  was tuned on the same test images.

So the two models complement each other: SAM 3 for objects a phrase
describes, YOLOE with example boxes for specialist classes and for
speed. The app therefore offers SAM 3 as a choice, not a replacement.

## 7. Effort: manual vs AI-assisted

Effort is measured in two complementary ways: a simulated annotator on
the evaluation datasets (many images, but a model of the work) and
timed sessions in the app (real time, but one person and few images).

### 7.1 Simulated annotator on the evaluation datasets

**Method** (`scripts/simulate_effort.py`). The ground truth of each test
set plays a perfect annotator who labels every image twice. *Manual*:
draw every box. *AI-assisted*: ask the AI once, then decide on each
suggestion shown at the app's default confidence: **accept** it if it
covers an object with the right label and IoU ≥ 0.7, **adjust** it if it
covers an object only loosely (0.5 ≤ IoU < 0.7), **relabel** it if the
label is wrong, **reject** it if it covers no object; finally **draw**
every object that no suggestion covered. Suggestions are matched to
objects greedily by score at IoU 0.5, ignoring the class, as in the
class-agnostic AP. Time costs: 7 s to draw a box (extreme clicking, the
fastest published way to draw one [15]; conventional drawing took
25.5 s [16]), 1.6 s per accept/reject decision [14], and three
assumptions: 3.5 s to adjust a box, 1.6 s to relabel it, 2 s per image
to ask the AI. The low drawing cost keeps the savings conservative.
Example-box results are means over three random choices of 10 boxes per
class. The tomato set is not included yet. Results in
`reports/effort/simulated/` (and `draw_25.5s/` for the higher drawing cost).

**Results**: time saved per box with the slider at its default, and in
brackets the share of objects the annotator did not have to draw.

| Dataset | COCO model | YOLOE, class names | YOLOE, 10 example boxes | Example boxes, at 25.5 s per drawn box |
|---|---|---|---|---|
| African wildlife | 37% (80%) | 45% (98%) | 49% (96%) | 83% |
| Medical pills | −2% (0%) | −1% (4%) | 49% (95%) | 82% |
| Signatures | −29% (0%) | −18% (71%) | 29% (92%) | 75% |
| Brain tumour (MRI) | −28% (0%) | −25% (4%) | 12% (61%) | 48% |
| Blood cells | −2% (0%) | −2% (10%) | 5% (25%) | 19% |

**Findings.**

- **Where the AI finds the objects, it removes most of the drawing.** With
  10 example boxes per class the annotator draws only 4–8% of the
  objects on wildlife, pills and signatures and saves 29–49% of the time
  at 7 s per box, 75–83% at 25.5 s. The rest of the time goes into
  checking suggestions, so saving is bounded by how fast a person can
  accept a box.
- **The confidence setting decides whether text prompts pay off.** On
  pills the class-name prompt has a high mAP@0.5 (0.91) but its scores
  are almost all below the default 0.05, so only 15 boxes are shown for
  399 pills. At the dataset's best-F1 confidence (0.01) the same
  prompt saves 14% (`summary.md`, second part). On signatures the
  opposite happens: the description prompt shows 139 boxes for 35
  signatures at 0.05, and rejecting them costs more than drawing (−46%).
  A per-project default confidence, learned from accepted and rejected
  suggestions, is the obvious improvement (section 10).
- **When the AI finds nothing, asking it costs a little time** (the
  request plus any rejections): up to 29% slower per box in this model,
  because there are few objects per image. The annotator learns this
  after one or two images and stops asking, which the simulation does
  not do. Example boxes turn the MRI case from −25% into +12%.
- **Dense, tiny objects** (blood cells, 13 per image) see almost no gain,
  consistent with their low mAP.
- **Corrections are common.** With example boxes, 15–35% of the useful
  suggestions needed an adjustment or a new label (e.g. pills: 246
  accepted unchanged, 132 corrected, means over the three example
  choices), which is why the app
  treats every suggestion as an editable draft and records
  `ai_corrected` separately.

**Limits.** A perfect annotator with no search time, no hesitation and
no mistakes; two costs from crowdsourcing studies and three assumed;
the COCO model's foreign class names are dropped by the evaluation,
whereas the app shows them as *(new label)*, so its rejections are
undercounted. The simulation shows where and why the assistance helps;
the timed sessions below measure how much.

### 7.2 Timed sessions

**Method.** Timed sessions on the Annotate page, per project. A session
starts on an image with no boxes and stops when the image is marked
completed. In manual sessions the AI button is disabled. The main
measure is seconds per box with a 95% bootstrap interval. Because a box
only counts if it is right, the boxes were also compared with the
original labels of the images, which were not used while annotating
(`scripts/check_against_source_labels.py`).

**Setup.** One annotator (the author), project *Mixed domains* with its
18 labels fixed beforehand, 30 November 2026 on the GPU server. All
AI-assisted sessions used SAM 3 with *Your labels* (confidence 0.46–0.5).
23 sessions on 21 images of three domains: X-ray fractures, underwater
animals and gauges (`reports/effort/mixed-domains/`).

**Results.**

| | Manual | AI-assisted |
|---|---|---|
| Sessions | 13 | 10 |
| Boxes | 27 | 86 |
| Seconds per box | 17.4 | 6.6 |
| Seconds per image | 36.1 | 56.6 |
| Recall against the source labels | 0.74 | 0.78 |
| Precision against the source labels | 0.64 | 0.67 |
| Seconds per box that matches a source label | 25.6 | 14.9 |

- AI-assisted annotation took **62% less time per box** (95% bootstrap
  interval −81% to −49%). Leaving out the two images that were timed in
  both modes (below) gives −63% (−83% to −49%).
- The boxes were **as good in both modes**: about three quarters of the
  source labels were found and two thirds of the boxes match one. Counted
  only by matching boxes, AI assistance saved **42%** of the time, which
  is inside the 33–56% the simulation predicted for these kinds of data
  (7.1). This is the more conservative number.
- Time per *image* went up (+57%), because the AI-assisted images had
  more objects (8.6 boxes per image against 2.1): the AI made it
  practical to box every penguin in a crowd.
- 85 of 86 AI-assisted boxes were accepted unchanged and 11 suggestions
  were rejected; no box had to be drawn by hand. 29 of them carry labels
  the source datasets do not use (screws, nails and nuts on gauge
  images), so they could not be checked.
- **Failure case: fractures.** In both AI-assisted X-ray sessions all
  suggestions were rejected and the images were completed without boxes,
  although the source labels show four fractures. SAM 3 does not find
  fractures (as with blood-cell abbreviations in 6.3, mAP@0.5 0.015),
  and after rejecting its wrong suggestions the annotator did not draw
  the fractures by hand, while manual sessions on other X-rays found
  most of them. For such specialist domains the example-box mode or
  manual annotation is the better choice. The fractures on these two
  images were added by hand afterwards (untimed) for the dataset; the
  quality numbers above describe the boxes as they were at the end of
  each session.

**Limitations of this study.** One annotator, 23 sessions, and different
images in each mode. The modes were not strictly alternated (mostly
manual first, then AI-assisted), so practice may favour the AI-assisted
sessions. Two underwater images were timed manually and later again with
AI assistance; the result barely changes without them (see above).
## 8. Testing and reproducibility

- 139 automated tests (`pytest`): database, migrations (including a
  single-project database moving into projects, and a failed rebuild
  leaving the table unchanged), per-project labels, image types (TIFF,
  BMP, 16-bit, greyscale, transparent, multi-page, EXIF rotation), AI
  suggestion handling, prompt building and example selection, the YOLOE
  wrapper with the real model, polygon outlines (bounds, moving, relabelling, COCO segmentation), export formats (COCO loads in
  pycocotools), metrics against pycocotools, the evaluation pipeline,
  dataset conversion (both YOLO folder layouts), the effort statistics,
  the simulated annotator, and the optional SAM 3 wrapper and its
  evaluation method (with a stand-in model; one test runs the real
  SAM 3 when its weights are installed).
- Headless UI tests (Streamlit AppTest) on the GPU server: projects and
  labels, a 16-bit TIFF in its own project, and all three AI modes on
  real images (the fish the COCO model could not find is suggested as
  "fish" by *Your labels*). Repeated on a fresh clone of the pushed
  branch on CPU: three new projects (wildlife, pills, a 16-bit TIFF MRI),
  all three AI modes, corrections stored as `ai_corrected`, a timed
  session and a per-project export that loads in pycocotools.
- Independent rerun: 11 of the generalisation runs (signatures and
  pills, all methods) repeated from a fresh clone on CPU matched the GPU
  results within 0.0001 mAP@0.5, and the datasets rebuilt with the same
  ground-truth checksums.
- Models and datasets are downloaded by scripts that check SHA-256
  sums; dataset splits use fixed seeds; every report records the model
  and ground-truth hashes and the command that produced it.

## 9. Deployment

`docker compose up --build` builds a Python 3.12 image with CPU
PyTorch, downloads and verifies YOLO11n, YOLOE-26l and its text encoder
(about 340 MB), and serves the app on port 8501. Images, database and
reports are bind-mounted from the project folder.
`docker-compose.gpu.yml` switches to CUDA PyTorch.

**Dataset.** `dataset/mixed-domains/` holds the annotated dataset, exported
with the app: 21 images from three domains, 110 boxes (24 drawn by hand,
85 accepted from SAM 3, 1 corrected) in COCO and YOLO format, with the
source and licence (CC BY 4.0) of every image in `SOURCES.md`.

## 10. Limitations and future work

- **Hard domains**: dense, tiny objects (blood cells) get little help
  from any prompt. Future work: train a detector inside the app on the
  project's completed images (YOLOE fine-tuning or YOLO training on the
  export) and use it as the project's assistant.
- **Confidence needs tuning per domain**: defaults come from six
  datasets; a project-specific default (learned from accepted vs
  rejected suggestions) would be better.
- **Image formats**: no DICOM; multi-page TIFFs use the first page; the
  same file can be in several projects, but duplicates are only
  detected within one project.
- **Outlines are drawn by hand only**: polygons can be drawn, moved and
  exported (COCO segmentation), but not reshaped point by point, and the
  AI suggests boxes only, although YOLOE and SAM 3 also predict masks.
  The YOLO export and the evaluation use the bounding boxes. No keypoints.
- **Quality grading** (e.g. fruit): the AI finds the objects but not
  their grade. Future work: train a project model on the completed
  images, and masks so that a grade can follow from the defect area.
- **Single user**: SQLite and one Streamlit process; the shared AI
  model is locked per call, so many simultaneous users would wait.
- **Effort study** relies on one annotator; results are indicative. The
  simulated annotator (7.1) covers more images but models the work
  with partly assumed action costs.
- **Export** has no train/validation split.
- **SAM 3** is optional and needs a GPU for interactive speed; access to
  its weights depends on Meta approving each user's request.
- **Licences**: Ultralytics and the four Ultralytics datasets are
  AGPL-3.0; BCCD is MIT; the tomato data is CC BY 4.0; the optional
  SAM 3 weights are under Meta's SAM License.

## 11. References

1. A. Wang, L. Liu, H. Chen, Z. Lin, J. Han, G. Ding. *YOLOE: Real-Time Seeing Anything*. ICCV 2025, pp. 24591–24602. https://arxiv.org/abs/2503.07465
2. G. Jocher, J. Qiu et al. *Ultralytics YOLO* (YOLO11, YOLOE-26). https://github.com/ultralytics/ultralytics, https://docs.ultralytics.com
3. T.-Y. Lin et al. *Microsoft COCO: Common Objects in Context*. ECCV 2014.
4. COCO detection evaluation and pycocotools. https://cocodataset.org/#detection-eval, https://github.com/cocodataset/cocoapi
5. M. Everingham et al. *The PASCAL Visual Object Classes (VOC) Challenge*. IJCV 2010.
6. R. Padilla, S. L. Netto, E. A. B. da Silva. *A Survey on Performance Metrics for Object-Detection Algorithms*. IWSSIP 2020.
7. BCCD Dataset (blood cell count and detection), MIT licence. https://github.com/Shenggan/BCCD_Dataset
8. Ultralytics datasets: brain-tumor, signature, medical-pills, african-wildlife. https://docs.ultralytics.com/datasets/detect/
9. Roboflow, Label Assist and Auto Label (the course's example of a general-purpose tool). https://docs.roboflow.com
10. A. Paszke et al. *PyTorch: An Imperative Style, High-Performance Deep Learning Library*. NeurIPS 2019.
11. Streamlit. https://streamlit.io
12. Related annotation tools (not used or wrapped): CVAT (https://github.com/cvat-ai/cvat), Label Studio (https://labelstud.io).
13. Tomato Defects dataset (Roboflow Universe, universitas-hasanuddin-lq2k8/tomato-defects-80syu), CC BY 4.0, as merged in ParsaVictor, *Unified Tomato Detection & Ripeness Dataset*, revision 9148126. https://huggingface.co/datasets/ParsaVictor/tomato-ripeness-detection
14. D. P. Papadopoulos, J. R. R. Uijlings, F. Keller, V. Ferrari. *We Don't Need No Bounding-Boxes: Training Object Class Detectors Using Only Human Verification*. CVPR 2016. https://arxiv.org/abs/1602.08405
15. D. P. Papadopoulos, J. R. R. Uijlings, F. Keller, V. Ferrari. *Extreme Clicking for Efficient Object Annotation*. ICCV 2017, pp. 4930–4939. https://arxiv.org/abs/1708.02750
16. H. Su, J. Deng, L. Fei-Fei. *Crowdsourcing Annotations for Visual Object Detection*. AAAI Workshop on Human Computation, 2012.
17. N. Carion et al. (Meta). *SAM 3: Segment Anything with Concepts*. ICLR 2026. https://arxiv.org/abs/2511.16719. Weights and SAM License: https://huggingface.co/facebook/sam3; code: https://github.com/facebookresearch/sam3
18. F. Ciaglia, F. S. Zuppichini, P. Guerrie, M. McQuade, J. Solawetz. *Roboflow 100: A Rich, Multi-Domain Object Detection Benchmark*. arXiv:2211.13523, 2022. Six of its datasets (CC BY 4.0) provide the images of the *Mixed domains* dataset; sources per image in `docs/dataset_sources.md`.
