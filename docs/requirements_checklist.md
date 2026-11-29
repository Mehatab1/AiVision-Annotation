# Requirement checklist

Status as of the last update of this file. "Done" means implemented,
tested, and backed by the evidence listed. Anything not finished is
marked as such.

## Scope: a general-purpose annotation platform

| Rule | Status | Test performed | Evidence | Remaining limitations |
|---|---|---|---|---|
| Any image domain, no assumed dataset | Done | Upload of JPEG, PNG, WebP, TIFF, BMP, 16-bit, greyscale, transparent and multi-page images (unit tests); a 16-bit TIFF annotated with AI suggestions on the GPU server; evaluation on microscopy, MRI, documents, products, animals and fruit quality | `src/imaging.py`, `src/storage.py`, `tests/test_imaging.py`, `reports/evaluation/generalization/` | No DICOM; multi-page TIFFs use the first page |
| User-defined labels per project, none hard-coded | Done | Projects created, labels added, renamed, described and deleted per project (unit + headless UI tests); same label name in two projects; a box cannot use another project's label; old databases migrated into a "Default project" (tested on a copy of the real database) | `src/projects.py`, `views/projects.py`, `src/annotation/database.py`, `tests/test_projects.py` | – |
| AI assistance that generalises to new image types and classes | Done | YOLOE-26l prompted by the project's labels or by saved example boxes; real-model checks in the app (the fish COCO cannot find is suggested as "fish"); evaluated on six non-COCO datasets, one of them fruit quality | `src/ai_detection/open_vocab.py`, `src/ai_detection/prompts.py`, `reports/evaluation/generalization/summary.md` | Dense, tiny objects (blood cells) get little help: best F1 0.24–0.31. Quality grades: tomatoes are found (AP@0.5 0.82–0.95 ignoring the grade) but often graded wrong (mAP@0.5 0.10–0.40) |

## Course requirements

| # | Requirement | Status | Test performed | Evidence | Remaining limitations |
|---|---|---|---|---|---|
| 1 | Web app to upload and annotate images | Done | Manual browser test; headless AppTest of projects, upload, AI suggestions, accept/reject, export | `views/`, canvas component | Boxes only (no polygons) |
| 2 | Computer vision model integrated in the app | Done | YOLOE-26l (labels and example boxes) and YOLO11n (COCO) run from the Annotate page on GPU and CPU | `src/ai_detection/`, `views/annotate.py` section 8A | One shared model; simultaneous users wait for each other |
| 3 | Review, correct and save AI annotations | Done | Accept, reject, move/resize, relabel; stored as `ai` / `ai_corrected` with model and prompt type | `src/annotation/ai_suggestions.py`, `tests/test_ai_suggestions.py`, `tests/test_prompts.py` | – |
| 4 | Persistent storage and standard export | Done | Per-project export loads in pycocotools; YOLO labels checked; TIFF exported byte-identical | SQLite schema, `src/export/`, `tests/test_export.py`, `tests/test_projects.py` | No train/val split in the export |
| 5 | Evaluate with mAP and IoU | Done | COCO: mAP@0.5:0.95 0.415, mean IoU 0.855 (identical to pycocotools). Six other domains: mAP and best F1 for every AI mode | `reports/evaluation/coco_val2017_500_seed42/`, `reports/evaluation/generalization/` | Small test sets (23–100 images) |
| 6 | Measure effort saved, manual vs AI-assisted | Simulation done; **timed study not yet run** | Session recording and statistics tested (unit + headless UI). Simulated annotator on five evaluation datasets (accept / adjust / relabel / reject / draw, literature time costs), unit-tested | `src/effort/`, `views/effort.py`, `tests/test_effort.py`, `scripts/simulate_effort.py`, `tests/test_simulate_effort.py`, `reports/effort/simulated/` | **TODO**: record ≥ 10 sessions per mode in one project and write `reports/effort/<project>/` (see `docs/submission_guide.md`). Tomato set not in the simulation yet |
| 7 | Documentation | Done except timed-study results, dataset and demo links | – | `docs/report.md`, `README.md`, `docs/submission_guide.md` | **TODO**: add timed-study results, dataset link and demo link |
| 8 | Git repository with README | Done | – | `README.md`; `main` | **TODO**: merge the final branch (redesign + submission prep) into `main`, since the README's `git clone` gets `main` |
| 9 | Reproducible evaluation | Done | Both evaluations ran end to end from the documented commands; fixed seeds; SHA-256 checks of models, datasets and ground truth; 11 generalisation runs repeated from a fresh clone on CPU matched the GPU results within 0.0001 mAP@0.5; on 29 Nov 2026 the COCO, class-name, description and 10-example runs of five datasets were repeated on CPU (Python 3.13, Ultralytics 8.4.220) and matched the committed mAP@0.5 to three decimals | `scripts/download_models.py`, `scripts/prepare_coco_subset.py`, `scripts/prepare_datasets.py`, `scripts/evaluate.py`, `scripts/evaluate_generalization.py` | Needs internet access once for models and data |
| 10 | One-command startup (Docker Compose) | Done | 29 Nov 2026: `git clone` + `docker compose up --build` on the author's laptop (Docker Desktop). In that container: label created, image uploaded, *Suggest boxes* (YOLOE-26l on CPU) found the dog at 85%, suggestion accepted, image completed, export zip written to `data/exports/` | `Dockerfile`, `docker-compose.yml`, `docker-compose.gpu.yml` | – |
| 11 | Demo video | **Not done** | – | – | **TODO**: record a project in a non-COCO domain: create labels → upload → AI suggestions by label and by example boxes → correction → export |
| 12 | Exported dataset with images | Export works; **final dataset not produced** | Per-project export verified | `data/exports/` | **TODO**: annotate and complete the final image set, then export |
