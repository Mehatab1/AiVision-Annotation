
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

DATABASE_DIR = PROJECT_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "annotations.db"

ALLOWED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp",
}
MAX_UPLOAD_MB = 20
THUMBNAIL_SIZE = (480, 320)

APP_TITLE = "AI Image Annotation Platform"
APP_VERSION = "0.2.0"

for directory in [
    UPLOAD_DIR,
    THUMBNAIL_DIR,
    EXPORT_DIR,
    DATABASE_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)
