
from pathlib import Path

import torch
from ultralytics import YOLO

from src.imaging import detector_input


PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_DIR / "models" / "yolo11n.pt"


def load_model(model_path=None):
    """
    Load the locally stored YOLO model.

    Uses GPU 0 when CUDA is available.
    """

    if model_path is None:
        model_path = DEFAULT_MODEL_PATH

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"YOLO model weights not found: {model_path}"
        )

    model = YOLO(str(model_path))

    return model


def detect_image(
    image_path,
    model,
    confidence=0.25,
    device=None,
    agnostic_nms=False
):
    """
    Run YOLO object detection on one image.

    Returns image dimensions and structured predictions.
    Bounding-box coordinates are in original image pixels.

    agnostic_nms=True merges overlapping boxes across classes, so one
    object is not suggested twice (e.g. 'cat' and 'dog'). Keep the
    default (per-class NMS) for evaluation, which is the standard setup.
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # TIFF, 16-bit, transparent and multi-page images are converted to
    # the same 8-bit RGB picture the user sees; other files go in as is.
    results = model.predict(
        source=detector_input(image_path),
        conf=confidence,
        device=device,
        agnostic_nms=agnostic_nms,
        save=False,
        verbose=False
    )

    result = results[0]

    image_height, image_width = result.orig_shape

    predictions = []

    for box in result.boxes:

        class_id = int(box.cls[0].item())
        score = float(box.conf[0].item())

        x_min, y_min, x_max, y_max = (
            box.xyxy[0].cpu().tolist()
        )

        predictions.append({
            "class_id": class_id,
            "class_name": result.names[class_id],
            "confidence": score,
            "x_min": float(x_min),
            "y_min": float(y_min),
            "x_max": float(x_max),
            "y_max": float(y_max),
        })

    return {
        "image_path": str(image_path),
        "image_width": int(image_width),
        "image_height": int(image_height),
        "device": str(device),
        "predictions": predictions,
        "count": len(predictions),
    }
