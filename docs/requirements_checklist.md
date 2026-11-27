# Requirement checklist

Status as of the last update of this file. "Done" means implemented,
tested, and backed by the evidence listed. Anything not finished is
marked as such.

| # | Requirement | Status | Test performed | Evidence | Remaining limitations |
|---|---|---|---|---|---|
| 1 | Web app to upload and annotate images | Done | Manual browser test (upload, draw, move, relabel, delete); headless AppTest of the full flow | `views/dashboard.py`, `views/annotate.py`, canvas component | Boxes only (no polygons) |
| 2 | Computer vision model integrated in the app | Done | Real YOLO11n runs from the Annotate page on GPU (`cuda:0`) and CPU; suggestions visible on the canvas | `src/ai_detection/detector.py`, `views/annotate.py` section 8A | Only COCO's 80 classes can be suggested |
| 3 | Review, correct and save AI annotations | Done | Accept, reject, move/resize, relabel tested headlessly with real YOLO; stored as `ai` / `ai_corrected` | `src/annotation/ai_suggestions.py`, `tests/test_ai_suggestions.py`, `tests/test_annotation_database.py` | – |
| 4 | Persistent storage and standard export | Done | Export of real data loads in pycocotools; YOLO labels checked numerically | SQLite schema, `src/export/`, `tests/test_export.py` | No train/val split in the export |
| 5 | Evaluate with mAP and IoU | Done | 500 COCO val2017 images: mAP@0.5:0.95 0.415, mAP@0.5 0.598, mean IoU 0.855; identical to pycocotools | `reports/evaluation/coco_val2017_500_seed42/`, `tests/test_metrics.py` | 500-image sample, not the full val2017 |
| 6 | Measure effort saved, manual vs AI-assisted | Tool done; **study not yet run** | Session recording and statistics tested (unit + headless UI) | `src/effort/`, `views/effort.py`, `tests/test_effort.py` | **TODO**: record ≥ 5 sessions per mode and write `reports/effort/` |
| 7 | Documentation | Draft done | – | `docs/report.md`, `README.md` | Effort results and demo link still to add |
| 8 | Git repository with README | Done | – | `README.md`; commits on `feature/ai-assisted-annotation` | Branch still to be pushed and merged |
| 9 | Reproducible evaluation | Done | Ran end to end from the two documented commands; fixed seed, image and annotation hashes, model SHA-256 | `scripts/prepare_coco_subset.py`, `scripts/evaluate.py`, `manifest.json` | Needs internet access to download COCO once |
| 10 | One-command startup (Docker Compose) | Written; **not yet run in Docker** | Compose files validated (`docker compose config`); Dockerfile steps replayed in a clean Python 3.12 environment (CPU PyTorch, pinned requirements, model checksum, tests, app health check, YOLO on CPU) | `Dockerfile`, `docker-compose.yml`, `docker-compose.gpu.yml` | **TODO**: run `docker compose up --build` on a machine with Docker |
| 11 | Demo video | **Not done** | – | – | **TODO**: record upload → AI suggestions → correction → export |
| 12 | Exported dataset with images | Export works; **final dataset not produced** | Export of current data verified | `data/exports/` | **TODO**: annotate and complete the final image set, then export |
