"""
Optional high-accuracy detector: SAM 3 (Meta, "Segment Anything with
Concepts"), run through Ultralytics' SAM3SemanticPredictor.

SAM 3 finds every instance of a concept, given either

text        a short noun phrase per label ("hard hat", "starfish"), or
exemplars   one or more boxes drawn around objects *in the same image*;
            it then finds the other objects that look like them.

Compared with YOLOE-26 (src/ai_detection/open_vocab.py) it is much
larger and slower, especially on a CPU, so it is offered as an option
next to YOLOE rather than replacing it. The app only shows it when the
weights are present (config.sam3_available()).

The weights are gated by Meta on Hugging Face and are therefore not
downloaded with the other models; see scripts/download_sam3.py.

Output has the same format as OpenVocabDetector, so the Annotate page
and the evaluation treat both the same way.
"""

import threading

from pathlib import Path

import torch

from config import SAM3_DIR, SAM3_WEIGHTS
from src.imaging import detector_input


DOWNLOAD_HINT = (
    "SAM 3 is optional. Accept Meta's licence at https://huggingface.co/facebook/sam3, "
    "then run: python scripts/download_sam3.py"
)

# SAM 3's native input size (its image encoder is built for 1008 x 1008).
# Ultralytics would otherwise use its general default of 640.
IMGSZ = 1008

# Same class-agnostic duplicate removal as the YOLOE path (IoU 0.7).
NMS_IOU = 0.7


def load_bgr(image_path):
    """
    The image as an 8-bit BGR array, read exactly as Ultralytics reads
    it for YOLOE, so both models report the same image size.
    """

    from ultralytics.utils.patches import imread

    source = detector_input(image_path)

    if not isinstance(source, str):
        return source

    image = imread(source)

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    return image


class Sam3Detector:
    """
    One SAM 3 model shared by all app sessions. Setting the image and
    predicting happen under a lock, because the predictor keeps the
    current image's features between calls.
    """

    def __init__(self, weights=None, device=None):
        weights = Path(weights or SAM3_DIR / SAM3_WEIGHTS)

        if not weights.is_file():
            raise FileNotFoundError(f"SAM 3 weights not found: {weights}. {DOWNLOAD_HINT}")

        from ultralytics.models.sam import SAM3SemanticPredictor

        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.weights = weights
        self.name = weights.stem

        self.predictor = SAM3SemanticPredictor(overrides=dict(
            task="segment",
            mode="predict",
            model=str(weights),
            device=self.device,
            half=self.device.startswith("cuda"),
            imgsz=IMGSZ,
            conf=0.25,
            iou=NMS_IOU,
            agnostic_nms=True,
            save=False,
            verbose=False,
        ))
        # Load now, so the app's loading spinner covers it.
        self.predictor.setup_model(verbose=False)

        self._lock = threading.Lock()

    # ----------------------------------------------
    # Detection
    # ----------------------------------------------

    def _query(self, features, shape, text, bboxes=None):
        """[(query_class_index, score, (x_min, y_min, x_max, y_max))] for one call."""

        _, boxes = self.predictor.inference_features(
            features, shape, bboxes=bboxes, text=text
        )

        found = []

        for row in boxes.float().cpu().tolist():
            x_min, y_min, x_max, y_max, score, index = row[:6]
            found.append((int(index), float(score), (x_min, y_min, x_max, y_max)))

        return found

    def _run(self, image_path, queries, confidence):
        """
        queries: [(text, bboxes or None)]. Text queries are sent together
        when there are no boxes; box queries are sent one label at a time.
        Returns [(query_index, score, box)] after class-agnostic NMS.
        """

        image = load_bgr(image_path)
        shape = image.shape[:2]

        with self._lock:
            self.predictor.args.conf = confidence
            self.predictor.set_image(image)
            features = self.predictor.features

            if all(bboxes is None for _, bboxes in queries):
                found = self._query(features, shape, [text for text, _ in queries])
            else:
                found = []

                for query_index, (text, bboxes) in enumerate(queries):
                    for _, score, box in self._query(features, shape, [text], bboxes):
                        found.append((query_index, score, box))

        return image.shape, merge_overlaps(found)

    @staticmethod
    def _output(image_path, image_shape, found, names, device):
        image_height, image_width = image_shape[:2]

        predictions = [
            {
                "prompt_index": index,
                "class_id": index,
                "class_name": names[index],
                "confidence": score,
                "x_min": float(box[0]),
                "y_min": float(box[1]),
                "x_max": float(box[2]),
                "y_max": float(box[3]),
            }
            for index, score, box in found
        ]

        return {
            "image_path": str(image_path),
            "image_width": int(image_width),
            "image_height": int(image_height),
            "device": str(device),
            "predictions": predictions,
            "count": len(predictions),
        }

    def detect_text(self, image_path, prompts, confidence=0.25):
        """Find objects matching any of the phrases. prompt_index refers to prompts."""

        prompts = list(prompts)

        if not prompts:
            raise ValueError("Nothing to look for: the project has no labels.")

        shape, found = self._run(image_path, [(text, None) for text in prompts], confidence)
        return self._output(image_path, shape, found, prompts, self.device)

    def detect_exemplars(self, image_path, exemplars, confidence=0.25):
        """
        Find more objects like the boxes already drawn in this image.

        exemplars: [(text, [(x_min, y_min, x_max, y_max), ...])], one entry
        per label: the label's prompt text and its boxes in this image,
        in image pixels. prompt_index refers to exemplars. The exemplar
        boxes themselves are usually found again; the app drops
        suggestions that overlap saved boxes.
        """

        exemplars = [(text, list(boxes)) for text, boxes in exemplars if boxes]

        if not exemplars:
            raise ValueError("Draw and save a box of a label on this image first.")

        queries = [(text, [list(map(float, box)) for box in boxes]) for text, boxes in exemplars]
        shape, found = self._run(image_path, queries, confidence)
        return self._output(image_path, shape, found, [text for text, _ in exemplars], self.device)


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge_overlaps(found, iou=NMS_IOU):
    """
    Class-agnostic NMS over [(index, score, box)]: one suggestion per
    object, the highest-scoring label wins (as YOLOE's agnostic_nms).
    """

    kept = []

    for item in sorted(found, key=lambda f: -f[1]):
        if all(box_iou(item[2], other[2]) < iou for other in kept):
            kept.append(item)

    return kept
