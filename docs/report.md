# VisionLab: a general-purpose, AI-assisted image annotation tool

Project report, AI Vision course, SRH University Heidelberg

| | |
|---|---|
| Author | Mehatab |
| Matriculation number | 100007043 |
| Course | AI Vision |
| Lecturer | Prof. Dr.-Ing. Binh Vu |
| Repository | https://github.com/Mehatab1/AiVision-Annotation |
| Demo video | [AiVision.mp4 on OneDrive](https://srhk-my.sharepoint.com/:v:/r/personal/100007043_stud_srh-university_de/Documents/Projects/Ai%20Vision/AiVision.mp4?d=w60bc4fc634174a8b8f0c4bedb02bc398&csf=1&web=1&e=Z2kv6f&nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJTdHJlYW1XZWJBcHAiLCJyZWZlcnJhbFZpZXciOiJTaGFyZURpYWxvZy1MaW5rIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXcifX0%3D) |

## Abstract

Labelling images with bounding boxes by hand is slow, and most
pretrained detectors only help when your classes happen to be the ones
they were trained on. For this project I built VisionLab, a web app in
which users create projects with their own labels, upload images of
any kind and get box suggestions from AI models that take those labels
as input. It combines an open-vocabulary detector (YOLOE-26l), an
optional and more precise model (SAM 3) and a standard COCO detector
(YOLO11n). I evaluated the models on a COCO baseline and on six
datasets from domains COCO does not cover, simulated the annotation
effort on five of them, and ran a timed study in the app itself. In
that study, AI assistance cut the time per box by 62%, or by 42% if
only boxes that match the official labels are counted, with the same
box quality as manual work. The help depends strongly on the domain:
it works well for objects that can be named, such as animals or pills,
and hardly at all for specialist concepts such as bone fractures or
blood cells.

## Public links

| What | Link |
|---|---|
| Source code | https://github.com/Mehatab1/AiVision-Annotation |
| Demo video | [AiVision.mp4 on OneDrive](https://srhk-my.sharepoint.com/:v:/r/personal/100007043_stud_srh-university_de/Documents/Projects/Ai%20Vision/AiVision.mp4?d=w60bc4fc634174a8b8f0c4bedb02bc398&csf=1&web=1&e=Z2kv6f&nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJTdHJlYW1XZWJBcHAiLCJyZWZlcnJhbFZpZXciOiJTaGFyZURpYWxvZy1MaW5rIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXcifX0%3D) |
| Annotated dataset (21 images, 110 boxes, COCO and YOLO format, CC BY 4.0) | https://github.com/Mehatab1/AiVision-Annotation/tree/main/dataset/mixed-domains |
| Models | No model was trained in this project; the app uses pretrained models (section 5): |
| – YOLOE-26l-seg (open-vocabulary detector) | https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26l-seg.pt |
| – MobileCLIP2 text encoder used by YOLOE | https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip2_b.ts |
| – YOLO11n (COCO detector) | https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt |
| – SAM 3 (optional, access granted by Meta on request) | https://huggingface.co/facebook/sam3 |

All three Ultralytics files are downloaded and checksummed automatically
by `scripts/download_models.py` (and by the Docker build).

## 1. Problem

To train an object detector you need images with boxes drawn around
every object, and drawing those boxes by hand is tedious. A pretrained
detector can do a first pass, so that the annotator only checks and
corrects its suggestions. The catch is that a normal detector knows a
fixed list of classes. If your images show tumours, signatures or
machine parts, a model trained on everyday photos has nothing to
offer.

The course asked for a general-purpose tool in the spirit of Roboflow.
It should accept images from any domain (street scenes, medical
images, products, documents, animals), let users define their own
labels per project, and still give useful AI help on new kinds of
images and new classes. That led to three questions:

1. Can one tool handle any image type and any label set without
   changing the code?
2. How much does AI assistance help on domains and classes the models
   were never trained on, and which kind of assistance works where?
3. How much annotation time does it actually save?

## 2. Target users

I had three groups of users in mind. The first are students and
researchers who need a small custom detection dataset, from a few
dozen up to a few thousand images, and have no labelling team. The
second are domain experts, for example in medicine, inspection or
document processing, who know exactly what to label but have little
time, and whose classes no pretrained model knows by name. The third
are people who simply want to keep their images on their own machine:
no cloud upload, one command to start, and standard export formats at
the end.

## 3. Requirements and feature choices

The table lists what each need turned into and why I chose that
design.

| Need | Feature | Reasoning |
|---|---|---|
| Several datasets in one tool | **Projects**, each with its own images, labels, exports and timed sessions; a project switcher on every page | One project per dataset or task, as in Roboflow, and nothing leaks between projects |
| User-defined labels | Labels are created per project (when the project is made, on the Annotate page or on the Projects page) and can be renamed, or deleted while unused; none are built in | Required by the course. Names are unique within a project, ignoring case |
| Any image type | JPEG (including the MPO files phones write), PNG, WebP, TIFF, BMP; greyscale, 16-bit, transparent and multi-page images | Medical scans, microscopy and scanned documents are often TIFF or 16-bit. Originals are stored and exported unchanged |
| Annotation | A custom canvas to draw, select, move, resize and delete boxes | Exact pixel coordinates, and extra data on a box survives edits |
| AI that follows the project's labels | *Your labels*: an open-vocabulary detector (YOLOE-26l) looks for each label by its name or by an optional description | The AI has to help with new classes, so it must take the project's labels as input |
| AI for things that are hard to put into words | *Your example boxes*: boxes already saved in the project, including on the current image, are used as visual prompts | Many domain classes (a defect, a cell type) have no name a text model would understand |
| Everyday objects | *Everyday objects (COCO)*: YOLO11n with its 80 fixed classes | Fast and accurate when the classes happen to be COCO classes |
| More precision when it matters | An optional second model, **SAM 3**, for *Your labels* and *Your example boxes*, shown only when its weights are installed | YOLOE misses objects on harder images. SAM 3 is more accurate but slower, so the user picks per image. With SAM 3, example mode becomes "draw one box, find the rest in this image" |
| Review and correction | Every suggestion is a draft: accept or reject it, move or resize it, change its label | Nothing gets into the dataset without being accepted |
| Traceability | Each box stores its `source` (`manual`, `ai`, `ai_corrected`), the confidence, and the model with the prompt type (e.g. `yoloe-26l-seg/examples`) | Needed to measure how useful each kind of AI help was |
| Progress | Each image is Pending, In Progress or Completed | So that only finished images are exported |
| Export | One zip per project: original images, COCO JSON, YOLO labels and `data.yaml`, with all project labels in a fixed order | COCO for evaluation tools, YOLO for training |
| Evaluation | A COCO baseline plus six non-COCO domains (one about fruit quality), with fixed seeds and checksums | The course asks for reproducible mAP/IoU and for evidence that the AI generalises |
| Effort | Timed sessions per project, manual versus AI-assisted | The course asks for a measurement of the effort saved |
| Deployment | Docker Compose with a single command; models are downloaded and checksummed during the build | The course asks for a one-command start |

Besides boxes, users can trace polygon outlines by hand. An outline is
stored together with its bounding box and exported as COCO
segmentation, but AI suggestions are always boxes. I deliberately left
out AI-suggested masks, multi-user accounts, DICOM import and training
a model inside the app (section 10 comes back to these).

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

The whole app is one Streamlit process; there is no separate backend
server. Each page is a script in `views/`. `app.py` creates and
migrates the database tables, keeps the image status up to date and
draws the project picker, and the pages read the current project from
there (`src/project_context.py`).

**Canvas.** Streamlit has no drawing widget that fit, so the canvas is
a small HTML/JavaScript component. It draws the image and the boxes and
returns coordinates in the pixels of the original image. Any extra
fields on a box stay attached when the box is moved or resized. This
is how an edited AI suggestion still knows which prediction it came
from, so it can be saved as `ai_corrected`.

**Images** (`src/imaging.py`). Uploads are stored exactly as they come
in. For the canvas, the thumbnails and the models, TIFF, 16-bit,
greyscale, transparent and multi-page files get an 8-bit RGB copy:
EXIF rotation is applied, and high bit depths are contrast-stretched
between the 0.5th and the 99.5th percentile. Ordinary JPEG and PNG
files go to the models unchanged, so the COCO evaluation is not
affected by this step.

**AI** (`src/ai_detection/`). YOLO11n handles the COCO classes, and a
single shared YOLOE-26l model handles everything else. Instead of a
fixed class list, YOLOE gets embeddings at run time: text embeddings of
the label names or descriptions (from the MobileCLIP2 text encoder), or
visual embeddings of saved boxes, averaged per label over up to 8
images and 16 boxes. Since all browser sessions share the one model,
switching classes and predicting happen under a lock. `prompts.py`
maps every prediction back to a label of the project, so a suggestion
can never bring in a class name the user did not create. The
evaluation uses this same code.

**SAM 3** (`src/ai_detection/sam3_detector.py`). If the file
`models/sam3/sam3.pt` exists, the Annotate page offers SAM 3 next to
YOLOE. The wrapper uses Ultralytics' `SAM3SemanticPredictor`. It
encodes the image once and then decodes each label's phrase against it
(or, in example mode, each label's boxes on the current image together
with its phrase). The results go through the same duplicate removal
(class-agnostic, IoU 0.7) and the same label mapping as YOLOE's, so the
rest of the app does not care which model answered. The stored
`model_name` (`sam3/text` or `sam3/exemplars`) records it. The weights
are about 3.5 GB and Meta only releases them on request, so they are
not part of the Docker image. Docker mounts `models/sam3/` read-only,
and without the file the app works exactly as before.

**Storage.** SQLite holds the metadata and the image files sit on disk:

| Table | Content |
|---|---|
| `projects` | id, name (unique, case-insensitive), description |
| `images` | id, project, original and stored name, SHA-256 (unique per project), size, dimensions, status |
| `annotation_classes` | label id, project, name (unique per project), optional AI description |
| `annotations` | box in pixels, optional polygon, label, `source`, `confidence`, `model_name`, timestamps |
| `annotation_sessions` | timed sessions: mode, duration, boxes by source, suggestions offered |

The app grew in stages, so older databases are migrated when it
starts. Some changes, such as making label names unique per project
instead of globally, cannot be made to an SQLite table in place. In
those cases the table is rebuilt the way the SQLite documentation
describes, inside one transaction and with a foreign-key check at the
end, so a failed migration leaves everything as it was. Existing
images and labels move into a "Default project" and keep their label
ids, so saved boxes keep their labels. I tested this on a copy of my
own working database (6 images, 5 boxes, 3 labels), and nothing
changed apart from the new project.

## 5. Model selection

### YOLOE-26l for the project's own labels

YOLOE-26l (Ultralytics, based on YOLOE [1]) is an open-vocabulary
detector: you tell it the classes at run time, either as text or as
example boxes. That is exactly what user-defined labels need, and one
model can serve every project. Having both prompt types in the same
model matters, because text only works when a class has a common name,
while example boxes also work for classes that words describe badly.
Roboflow follows a similar idea: it prompts large foundation models
(Auto Label) and adds help from models trained on the user's own
labels (Label Assist) [9].

I picked the large variant (79 MB) over the small one after trying
both on my sample images. YOLOE-26s did not find the fish in one test
image even at confidence 0.05, while YOLOE-26l found it at 0.55.
Inference took a median of 13–15 ms per image on an RTX A6000 during
the evaluation and about 0.1 s per small image on 4 CPU threads, which
is fast enough to use interactively. The text encoder (254 MB) is
loaded once.

I also considered other options. Grounding DINO and OWL-ViT are
open-vocabulary as well, but slower and heavier. YOLO-World only
accepts text prompts. Fine-tuning a detector for each project would be
more accurate within one domain, but it needs labelled data first, and
producing that data is the whole point of the tool.

### SAM 3 as an optional second model

When I tested the app on harder images (for example the mixed dataset
used in section 7.2), YOLOE missed many objects and drew some boxes
loosely. SAM 3 (Meta [17], used through Ultralytics) is a much larger
model trained on far more concepts, and its authors report about twice
the accuracy of earlier systems on open-vocabulary concept
segmentation [17]. It also accepts the same kinds of prompts the app
already uses, a short phrase or boxes around examples, so it fits the
existing modes without changing how people work. One difference turned
out to be useful: SAM 3's examples have to come from the image being
searched. This gives a natural workflow where you draw one box and SAM
3 finds the other objects like it.

I made SAM 3 optional rather than replacing YOLOE for two reasons.
First, it is much slower: about 0.2 s per image on an RTX A6000 and
about 7 s on 8 CPU threads, compared with 15 ms and 0.1 s for YOLOE
(section 6.3). Second, its weights are gated, so a one-command start
cannot download them. YOLOE stays the default, and the one-command
start works without SAM 3. The weights fall under Meta's SAM License;
each user downloads them after accepting it, and they are not shipped
with this project.

### YOLO11n for everyday objects

YOLO11n (Ultralytics [2]) remains available as the *Everyday objects*
option. It has 2.6 M parameters and took 9.3 ms per image in my tests.
Section 6.1 evaluates it on COCO.

## 6. Evaluation

### 6.1 COCO baseline (YOLO11n)

**Data.** I sampled 500 images from COCO val2017 with seed 42. They
contain 3,206 objects from 79 classes, the model never saw them in
training, and the sample is recorded with file hashes.

**Method.** For mAP, all predictions down to confidence 0.001 are used,
following the COCO protocol (IoU from 0.50 to 0.95, 101-point
interpolation). I also report precision, recall and IoU at confidence
0.25, which is the app's default for this model, because that is what
a user actually sees. My metric code agrees with pycocotools to within
1e-6.

**Results** (`reports/evaluation/coco_val2017_500_seed42/`):

| Metric | Value |
|---|---|
| mAP@0.5:0.95 | 0.415 |
| mAP@0.5 | 0.598 |
| Precision / recall (conf ≥ 0.25) | 76.0% / 51.4% |
| Mean IoU of correct boxes | 0.855 |
| Recall small / medium / large | 22.6% / 60.1% / 81.4% |

Small objects are the clear weakness. Of the 1,557 objects the model
missed, 743 were actually detected but with a confidence below the
0.25 cut-off.

### 6.2 Generalisation to new image types and classes

**Data.** Six public datasets from domains that COCO does not cover.
Each one is evaluated on its own validation or test images (at most
100, chosen with seed 42). Example boxes are only ever taken from the
training split of the same dataset.

| Dataset | Domain | Classes | Test images / objects |
|---|---|---|---|
| BCCD [7] | blood smear microscopy | RBC, WBC, Platelets | 72 / 945 |
| Brain tumour [8] | MRI, greyscale | tumor | 100 / 102 |
| Signatures [8] | scanned documents | signature | 35 / 35 |
| Medical pills [8] | products | pill | 23 / 399 |
| African wildlife [8] | animals | buffalo, elephant, rhino, zebra | 100 / 163 |
| Tomato ripeness and rot [13] | food quality, close-up photos of tomatoes | raw (unripe), half_ripe, ripe, rotten | 86 / 768 |

**Methods.** These are the same options a user has on the Annotate
page: the COCO model; YOLOE with the class names as text prompts; YOLOE
with a plain-English description where the name is an abbreviation or
unclear (RBC → red blood cell, raw → unripe green tomato); and YOLOE
with 1, 5 or 10 example boxes per class, averaged over three random
choices of examples.

**Results** (`reports/evaluation/generalization/summary.md`), mAP@0.5:

| Dataset | COCO model | Text: names | Text: descriptions | Examples 1 | Examples 5 | Examples 10 |
|---|---|---|---|---|---|---|
| Blood cells | 0.000 | 0.171 | 0.085 | 0.253 | 0.257 | 0.221 |
| Brain tumour | 0.000 | 0.305 | 0.265 | 0.421 | 0.665 | 0.683 |
| Signatures | 0.000 | 0.305 | 0.530 | 0.698 | 0.880 | 0.927 |
| Medical pills | 0.000 | 0.914 | – | 0.941 | 0.942 | 0.931 |
| African wildlife | 0.446 | 0.604 | 0.623 | 0.514 | 0.603 | 0.649 |
| Tomato ripeness and rot | 0.000 | 0.101 | 0.403 | 0.265 | 0.269 | 0.341 |

mAP summarises all thresholds, but an annotator works with one slider
setting. With the slider set to its best value and 10 example boxes
per class, the best F1 was 0.91 for signatures, 0.87 for pills, 0.78
for wildlife, 0.70 for brain tumours, 0.51 for tomato ripeness and
0.24 for blood cells (means over three choices of examples).

**What the numbers show.**

*A fixed-class model does not generalise.* YOLO11n scores 0 on every
dataset without COCO classes. On the wildlife set it only finds the
two classes that also exist in COCO (elephant and zebra), and it boxes
tomatoes as "donut", "orange" or "apple".

*Text prompts work when the class has a common name.* They do well on
pills and on wildlife, including buffalo and rhino, which are not COCO
classes, and much worse on specialised images such as MRI scans or
microscopy. A description helped on signatures ("handwritten
signature", 0.305 → 0.530) and a lot on tomatoes, whose class names
(raw, half_ripe) mean little on their own (0.101 → 0.403). It did not
help everywhere, though: "red blood cell" did worse than "RBC". So a
description is worth trying, but it is not a guaranteed improvement.

*A few example boxes are the most reliable help on a new domain.* With
5–10 boxes per class, mAP@0.5 reaches 0.60–0.94 on four of the six
datasets, without any training. Which examples you pick matters a lot
when there is only one (signatures range from 0.30 to 0.90 depending on
the box), and much less with ten.

*Dense, tiny, overlapping objects stay hard.* Blood smears have about
13 cells per image, often touching. Here the mean mAP@0.5 never gets
above 0.26, and the class names even did slightly better than examples
(best F1 0.31 against 0.24). For data like this, the realistic route
is to annotate a first batch by hand and train a dedicated detector on
the export.

*Quality grades are found but often graded wrong.* The models find
tomatoes well: if the four classes are merged into one, AP@0.5 is 0.82
with class names and 0.95 with 10 example boxes. With the grade
required, it drops to 0.10–0.40, and *rotten* gets the lowest AP
(0.02–0.31). Ripeness stages differ only in colour and texture, and
neither a word nor a few averaged example boxes capture that reliably.
For quality inspection, the AI is a good box finder, but the grade
still needs the annotator or a model trained on the project's own
labels (`reports/evaluation/generalization/tomato-quality/class_agnostic.md`).

*The confidence scale is different on unfamiliar images.* The
open-vocabulary scores are low: the best threshold was 0.05 or lower in
46 of 65 runs, and the mean F1 of the 10-example runs was 0.65 at 0.05
compared with 0.52 at 0.25. Because of this, the app starts the slider
at 0.05 for *Your labels* and *Your example boxes*, and at 0.25 for the
COCO model.

**Limits of this evaluation.** The test sets are small (23–100
images), each setting was run once (on one GPU; the tomato runs on a
CPU), I wrote the descriptions myself, and mAP is measured against each
dataset's own labelling conventions (BCCD, for example, does not label
every cell). The default confidence of 0.05 was chosen from the best-F1
thresholds of these same test sets, so the F1 at that default is a bit
optimistic for new data. mAP uses all thresholds and is not affected.
Overall, the numbers show trends between methods rather than precise
accuracies.

### 6.3 Optional SAM 3 compared with YOLOE

I ran SAM 3 [17] through the same evaluation script on the same test
images (RTX A6000, image size 1008 px, which is its native
resolution). I did not rerun the tomato set because I ran out of time.
In the column *1 box in the image*, SAM 3 gets one real box per class
from each image, the way a user would draw the first box, and those
boxes are left out of the score, so only the remaining objects count
(`reports/evaluation/sam3/`).

| Dataset | YOLOE names | YOLOE 10 example boxes | SAM 3 names | SAM 3 descriptions | SAM 3 1 box in the image (objects scored) |
|---|---|---|---|---|---|
| African wildlife | 0.604 | 0.649 | 0.983 | 0.984 | 0.974 (63) |
| Medical pills | 0.914 | 0.931 | 0.971 | – | 0.983 (376) |
| Signatures | 0.305 | 0.927 | 0.917 | 0.928 | n/a (0) |
| Brain tumour (MRI) | 0.305 | 0.683 | 0.184 | 0.018 | n/a (2) |
| BCCD blood cells | 0.171 | 0.221 | 0.015 | 0.056 | 0.169 (769) |

(mAP@0.5. *n/a* means these images contain only one object of a
class, so nothing is left to score once that object is used as the
example.)

For objects that a phrase describes, SAM 3 is impressive. From the
class name alone it matches or beats YOLOE with 10 example boxes
(wildlife 0.98 against 0.65, signatures 0.92 against 0.93, pills 0.97
against 0.93), and on wildlife and signatures its boxes are also tight
(mAP@0.5:0.95 of 0.86 and 0.80). On pills it finds the objects but the
boxes are loose (mAP@0.5:0.95 0.30), so many of them would need
adjusting.

For specialist concepts it fails. The blood-cell abbreviations (RBC,
WBC, Platelets) give 0.015, and plain-English descriptions only 0.056.
Brain tumours by text reach 0.18. On these datasets YOLOE with example
boxes stays better. One box drawn in the image raises SAM 3 to 0.17 on
blood cells, but that is still not better than YOLOE.

I also ran the effort simulation from section 7.1 with SAM 3 at its
default confidence of 0.5 (`reports/effort/simulated_sam3/`). It saved
56% of the time on wildlife (YOLOE with names: 45%), 34% on pills
(YOLOE: −1%) and 33% on signatures (YOLOE: −18%). On blood cells it
saved −2% with names and 11% with descriptions, and on brain MRI it
cost 31% extra.

The price is speed: a median of 0.17–0.28 s per image on the A6000
(YOLOE: 13–15 ms) and about 7 s per image on 8 CPU threads (YOLOE:
about 0.1 s). That is fine for one image at a time on a GPU, but slow
on a laptop. Its best-F1 thresholds were between 0.25 and 0.8 (median
about 0.55), so the app starts SAM 3's slider at 0.5. As with YOLOE,
this was tuned on the same test images.

The two models therefore complement each other. SAM 3 is the better
choice for objects that a phrase describes, while YOLOE with example
boxes is better for specialist classes and much faster. This is why
the app offers SAM 3 as an option and not as a replacement.

## 7. Effort: manual versus AI-assisted

I measured effort in two ways that complement each other. A simulated
annotator on the evaluation datasets covers many images, but it is
only a model of the work. Timed sessions in the app measure real time,
but with one person and a limited number of images.

### 7.1 Simulated annotator on the evaluation datasets

**Method** (`scripts/simulate_effort.py`). The ground truth of each
test set plays the role of a perfect annotator who labels every image
twice. In the *manual* pass, every box is drawn. In the *AI-assisted*
pass, the annotator asks the AI once and then decides on each
suggestion shown at the app's default confidence. A suggestion is
**accepted** if it covers an object with the right label and an IoU of
at least 0.7, **adjusted** if it covers an object only loosely (IoU
between 0.5 and 0.7), **relabelled** if the label is wrong, and
**rejected** if it covers no object. Finally, every object that no
suggestion covered is **drawn**. Suggestions are matched to objects
greedily by score at IoU 0.5, ignoring the class, as in class-agnostic
AP.

The time costs come partly from the literature and partly from
assumptions. Drawing a box costs 7 s, which is the time for extreme
clicking, the fastest published way to draw one [15]; conventional
drawing took 25.5 s [16]. An accept or reject decision costs 1.6 s
[14]. I assumed 3.5 s to adjust a box, 1.6 s to relabel one and 2 s
per image to ask the AI. Using the low drawing cost keeps the
estimated savings on the conservative side. Results with example boxes
are means over three random choices of 10 boxes per class. The tomato
set is not included yet. The results are in `reports/effort/simulated/`
(and in `draw_25.5s/` for the higher drawing cost).

**Results.** Time saved per box with the slider at its default; in
brackets, the share of objects the annotator did not have to draw.

| Dataset | COCO model | YOLOE, class names | YOLOE, 10 example boxes | Example boxes, at 25.5 s per drawn box |
|---|---|---|---|---|
| African wildlife | 37% (80%) | 45% (98%) | 49% (96%) | 83% |
| Medical pills | −2% (0%) | −1% (4%) | 49% (95%) | 82% |
| Signatures | −29% (0%) | −18% (71%) | 29% (92%) | 75% |
| Brain tumour (MRI) | −28% (0%) | −25% (4%) | 12% (61%) | 48% |
| Blood cells | −2% (0%) | −2% (10%) | 5% (25%) | 19% |

**Discussion.** Where the AI finds the objects, it removes most of the
drawing. With 10 example boxes per class, the annotator only draws
4–8% of the objects on wildlife, pills and signatures, and saves 29–49%
of the time at 7 s per box, or 75–83% at 25.5 s per box. The remaining
time goes into checking suggestions, so the saving is limited by how
fast a person can accept a box.

The confidence setting decides whether text prompts pay off. On pills,
the class-name prompt has a high mAP@0.5 (0.91), but almost all its
scores are below the default of 0.05, so only 15 boxes are shown for
399 pills. At the best-F1 confidence for this dataset (0.01), the same
prompt saves 14% (`summary.md`, second part). On signatures the
opposite happens: the description prompt shows 139 boxes for 35
signatures at 0.05, and rejecting them costs more than drawing would
(−46%). A default confidence per project, learned from accepted and
rejected suggestions, would be the obvious improvement (section 10).

When the AI finds nothing, asking it costs a little time, namely the
request itself plus any rejections. In this model that makes the work
up to 29% slower per box, because these images have few objects each.
A real annotator would notice this after one or two images and stop
asking, which the simulation does not do. Example boxes turn the MRI
case from −25% into +12%. Dense, tiny objects (blood cells, 13 per
image) see almost no gain, which fits their low mAP.

Corrections turned out to be common. With example boxes, 15–35% of the
useful suggestions needed an adjustment or a new label (for pills, 246
were accepted unchanged and 132 corrected, as means over the three
example choices). This supports the decision to treat every suggestion
as an editable draft and to store `ai_corrected` separately.

**Limits.** The simulated annotator is perfect: it has no search time,
never hesitates and makes no mistakes. Two of the costs come from
crowdsourcing studies and three are my own assumptions. Also, the
evaluation drops the COCO model's foreign class names, whereas the app
shows them as *(new label)*, so the rejections for that model are
undercounted. The simulation is good at showing where and why the
assistance helps; the timed sessions below measure how much it helps
in practice.

### 7.2 Timed sessions

**Method.** A timed session runs on the Annotate page within a project.
It starts on an image that has no boxes yet and stops when the image is
marked as completed. In manual sessions the AI button is switched off.
The main measure is seconds per box, with a 95% bootstrap interval.
Since a fast box is only worth something if it is correct, I also
compared the boxes with the original labels of the images afterwards
(`scripts/check_against_source_labels.py`). Those labels were not used
while annotating.

**Setup.** I was the only annotator. I used the project *Mixed
domains* and fixed its 18 labels before starting. The sessions ran on
30 November 2026 on the GPU server. All AI-assisted sessions used SAM 3
with *Your labels* at a confidence of 0.46–0.5. In total there were 23
sessions on 21 images from three domains: X-ray fractures, underwater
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

AI-assisted annotation took 62% less time per box (95% bootstrap
interval −81% to −49%). If the two images that were timed in both
modes are left out (see the limitations below), the result is −63%
(−83% to −49%), so they hardly matter.

The boxes were about equally good in both modes. Around three quarters
of the source labels were found, and around two thirds of my boxes
match one of them. If only matching boxes are counted, AI assistance
saved 42% of the time. That is inside the 33–56% range the simulation
predicted for this kind of data (section 7.1), and I consider it the
more honest of the two numbers.

The time per *image* went up by 57%. This is because the AI-assisted
images happened to contain more objects (8.6 boxes per image against
2.1). In practice, the AI made it realistic to box every single
penguin in a crowd, which I would probably not have done by hand.

85 of the 86 AI-assisted boxes were accepted unchanged, 11 suggestions
were rejected, and no box had to be drawn by hand. 29 of these boxes
carry labels the source datasets do not use (screws, nails and nuts on
gauge images), so they could not be checked against the source labels.

The fractures were a clear failure case. In both AI-assisted X-ray
sessions I rejected all suggestions and completed the images without
any boxes, even though the source labels show four fractures. SAM 3
does not find fractures, just as it failed on blood-cell abbreviations
in section 6.3 (mAP@0.5 0.015). After rejecting its wrong suggestions I
did not go on to draw the fractures myself, while in the manual
sessions on other X-rays I found most of them. For specialist domains
like this, the example-box mode or plain manual annotation is the
better choice. I added the fractures on these two images by hand
afterwards (untimed) for the dataset; the quality numbers above
describe the boxes as they were at the end of each session.

**Limitations of this study.** There was one annotator, 23 sessions,
and each mode used different images. I did not strictly alternate the
modes; most manual sessions came first and the AI-assisted ones later,
so practice may have favoured the AI-assisted sessions. Two underwater
images were timed manually and later again with AI assistance, but as
shown above, the result barely changes without them.

**What the sessions showed in practice.** The session logs make the
difference between the two modes concrete. In manual mode, most of the
time went into drawing: the slowest manual image took 83 seconds for
four fish. In AI-assisted mode the work shifted to checking. The
longest session, 139 seconds for 26 penguins, was spent almost
entirely on accepting suggestions one after another, and nearly every
suggestion was accepted as it was. That speed has a downside, which
the fracture images show: when the suggestions are wrong, it is easy
to reject them all and move on without looking for what the model
missed. If I ran the study again, I would alternate the modes strictly
image by image, use the same number of images per domain in both
modes, and add a short rule for the annotator to scan the image once
more after the last suggestion is handled.

## 8. Testing and reproducibility

The project has 139 automated tests (`pytest`). They cover the
database and its migrations (including moving a single-project
database into projects, and a failed rebuild leaving the table
unchanged), per-project labels, the image types (TIFF, BMP, 16-bit,
greyscale, transparent, multi-page, EXIF rotation), the handling of AI
suggestions, prompt building and example selection, the YOLOE wrapper
with the real model, polygon outlines (bounds, moving, relabelling,
COCO segmentation), the export formats (the COCO file loads in
pycocotools), the metrics against pycocotools, the evaluation
pipeline, the dataset conversion (both YOLO folder layouts), the
effort statistics, the simulated annotator, the comparison with source
labels, and the optional SAM 3 wrapper and its evaluation method. The
SAM 3 tests use a stand-in model, plus one test that runs the real
SAM 3 when its weights are installed.

On top of that I ran headless UI tests (Streamlit AppTest) on the GPU
server: projects and labels, a 16-bit TIFF in its own project, and all
three AI modes on real images. One example: the fish that the COCO
model could not find was suggested as "fish" by *Your labels*. I
repeated these tests on a fresh clone of the repository on a CPU, with
three new projects (wildlife, pills, a 16-bit TIFF MRI), all three AI
modes, corrections stored as `ai_corrected`, a timed session and a
per-project export that loads in pycocotools. The polygon tool was also
tested in a real browser: an outline was drawn, saved with a label and
moved, and the database was checked after each step.

To check reproducibility, I repeated 11 of the generalisation runs
(signatures and pills, all methods) from a fresh clone on a CPU. They
matched the GPU results to within 0.0001 mAP@0.5, and the rebuilt
datasets had the same ground-truth checksums. Models and datasets are
downloaded by scripts that verify SHA-256 sums, dataset splits use
fixed seeds, and every report records the model and ground-truth
hashes and the command that produced it.

## 9. Deployment and deliverables

`docker compose up --build` builds a Python 3.12 image with CPU
PyTorch, downloads and verifies YOLO11n, YOLOE-26l and its text encoder
(about 340 MB in total), and serves the app on port 8501. Images,
database and reports are mounted from the project folder, so nothing
is lost when the container stops. `docker-compose.gpu.yml` switches to
CUDA PyTorch.

**Dataset.** The folder `dataset/mixed-domains/` contains the annotated
dataset, exported with the app: 21 images from three domains and 110
boxes (24 drawn by hand, 85 accepted from SAM 3, 1 corrected), in COCO
and YOLO format. `SOURCES.md` lists the source and the licence (CC BY
4.0) of every image.

**Demo video.** The demo video shows the app in use, recorded on the
GPU server. Because of its file size it is shared through OneDrive:
[AiVision.mp4](https://srhk-my.sharepoint.com/:v:/r/personal/100007043_stud_srh-university_de/Documents/Projects/Ai%20Vision/AiVision.mp4?d=w60bc4fc634174a8b8f0c4bedb02bc398&csf=1&web=1&e=Z2kv6f&nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJTdHJlYW1XZWJBcHAiLCJyZWZlcnJhbFZpZXciOiJTaGFyZURpYWxvZy1MaW5rIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXcifX0%3D).

## 10. Limitations and future work

**Hard domains.** Dense, tiny objects such as blood cells get little
help from any kind of prompt. The natural next step would be to train
a detector inside the app on a project's completed images (YOLOE
fine-tuning, or YOLO training on the export) and use that as the
project's own assistant.

**Confidence.** The default thresholds come from six datasets. A
default per project, learned from which suggestions get accepted and
which get rejected, would work better.

**Image formats.** DICOM is not supported, and multi-page TIFFs only
use the first page. The same file can be added to several projects,
but duplicates are only detected within one project.

**Outlines.** Polygons can be drawn, moved and exported as COCO
segmentation, but not reshaped point by point, and the AI only
suggests boxes, even though YOLOE and SAM 3 also predict masks. The
YOLO export and the evaluation use the bounding boxes. Keypoints are
not supported.

**Quality grading.** For tasks like fruit grading, the AI finds the
objects but not their grade. A model trained on the project's
completed images could help, and masks would allow a grade to be
derived from the size of a defect.

**Single user.** The app uses SQLite and one Streamlit process. The
shared AI model is locked per call, so many simultaneous users would
have to wait for each other.

**Effort study.** The timed study relies on one annotator, so its
results are indicative. The simulated annotator (7.1) covers more
images but models the work with partly assumed action costs.

**Export.** There is no train/validation split in the export.

**SAM 3.** It is optional, needs a GPU for interactive speed, and
access to its weights depends on Meta approving each user's request.

**Licences.** Ultralytics and the four Ultralytics datasets are under
AGPL-3.0, BCCD under MIT, the tomato data and the Roboflow 100 images
in the dataset under CC BY 4.0, and the optional SAM 3 weights under
Meta's SAM License.

## 11. Conclusion

This project set out to answer three questions, and the results give
a fairly clear answer to each of them.

First, one tool can handle any image type and any label set without
code changes. Projects, user-defined labels and support for TIFF,
16-bit and greyscale images were enough to work with street photos,
MRI scans, documents, X-rays, gauges and underwater images in the same
app and the same evaluation pipeline. The AI side follows the project's labels because the
open-vocabulary models take the label names, descriptions or example
boxes as input at run time.

Second, how much the AI helps depends far more on the domain than on
the model alone. A fixed COCO detector was useless outside its 80
classes. For objects with a common name, such as animals, pills or
signatures, text prompts worked well, and SAM 3 was close to perfect
from the class name alone. For specialist concepts like blood cells,
brain tumours or bone fractures, text prompts failed, and a few
example boxes with YOLOE were the most reliable help. No single mode
was best everywhere, which is why the app offers all of them and lets
the user switch per image.

Third, the time saving is real but smaller than the raw numbers
suggest. In the timed study, AI assistance cut the time per box by
62%, but counted by boxes that match the official labels, the saving
was 42%, at the same quality as manual work. That matches the 33–56%
the simulation predicted for these kinds of data. The study also
showed the main risk: on images where the model is wrong, it can lead
the annotator to skip objects instead of saving time.

The obvious next step is to let each project train its own detector
on the images that are already completed, and to learn a confidence
threshold per project from accepted and rejected suggestions. Both
would help most in exactly the domains where the current models
struggle.

## 12. References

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
