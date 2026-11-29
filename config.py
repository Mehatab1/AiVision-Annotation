
import os

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
THUMBNAIL_DIR = DATA_DIR / "thumbnails"
EXPORT_DIR = DATA_DIR / "exports"

MODELS_DIR = PROJECT_DIR / "models"

# Open-vocabulary detector used for AI suggestions from a project's own
# labels. Other sizes: yoloe-26s-seg.pt (faster, weaker), yoloe-26x-seg.pt.
OPEN_VOCAB_WEIGHTS = os.environ.get("VISIONLAB_OPEN_VOCAB_MODEL", "yoloe-26l-seg.pt")

# Optional high-accuracy detector, SAM 3 (Meta). Its weights are gated
# on Hugging Face, so they are not downloaded with the other models:
# put sam3.pt in models/sam3/ (scripts/download_sam3.py). The app offers
# SAM 3 only when the file is there. docker-compose.yml mounts the folder.
SAM3_DIR = Path(os.environ.get("VISIONLAB_SAM3_DIR", MODELS_DIR / "sam3"))
SAM3_WEIGHTS = os.environ.get("VISIONLAB_SAM3_MODEL", "sam3.pt")


def sam3_available():
    return (SAM3_DIR / SAM3_WEIGHTS).is_file()

DATABASE_DIR = PROJECT_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "annotations.db"

ALLOWED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp",
}
MAX_UPLOAD_MB = 20
THUMBNAIL_SIZE = (480, 320)

# Where the AI confidence slider starts, per AI mode. The open-vocabulary
# model gives low scores on unfamiliar images: across the test domains in
# reports/evaluation/generalization the mean F1 of the 10-example runs was
# highest at 0.05.
# 0.25 stays for the COCO model, as evaluated on COCO.
AI_DEFAULT_CONFIDENCE = {"labels": 0.05, "examples": 0.05, "coco": 0.25}

# SAM 3 multiplies each box score by a "presence" score for the whole
# image, so its scores are on a different scale from YOLOE's.
SAM3_DEFAULT_CONFIDENCE = {"labels": 0.25, "examples": 0.25}

APP_TITLE = "VisionLab"
APP_VERSION = "0.3.0"

for directory in [
    UPLOAD_DIR,
    THUMBNAIL_DIR,
    EXPORT_DIR,
    DATABASE_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)
