"""
Open-vocabulary detection with YOLOE-26 (Ultralytics).

Unlike YOLO11n, which only knows the 80 COCO classes, YOLOE is told
what to look for at run time:

text prompts     a word or phrase per class ("platelet", "pothole")
example boxes    boxes already drawn around objects of that class

Both are turned into class embeddings that replace the detector's
class list. The project's labels therefore decide what is found, and
suggestions come back under the project's own label names (see
src/ai_detection/prompts.py for the mapping).

Weights and the text encoder are read from models/; get them with
    python scripts/download_models.py
"""

import threading

from pathlib import Path

import numpy as np
import torch

from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe import YOLOEVPDetectPredictor, YOLOEVPSegPredictor
from ultralytics.nn.text_model import MobileCLIPTS

from config import MODELS_DIR, OPEN_VOCAB_WEIGHTS
from src.imaging import detector_input


# Text encoder file for each YOLOE text-model variant.
TEXT_ENCODER_FILES = {
    "mobileclip2:b": "mobileclip2_b.ts",
    "mobileclip:blt": "mobileclip_blt.ts",
}

DOWNLOAD_HINT = "Run: python scripts/download_models.py"

# Visual-prompt embeddings kept per example image.
EXAMPLE_CACHE_SIZE = 256


class OpenVocabDetector:
    """
    One YOLOE model shared by all app sessions. Changing the class list
    and predicting happen under a lock, so two users with different
    projects cannot mix up each other's classes.
    """

    def __init__(self, weights=None, device=None, imgsz=640):
        weights = Path(weights or MODELS_DIR / OPEN_VOCAB_WEIGHTS)

        if not weights.exists():
            raise FileNotFoundError(f"Model weights not found: {weights}. {DOWNLOAD_HINT}")

        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.imgsz = imgsz
        self.weights = weights
        self.name = weights.stem

        self.model = YOLOE(str(weights))
        self.model.model.to(self.device)

        variant = getattr(self.model.model, "text_model", "mobileclip:blt")
        encoder = MODELS_DIR / TEXT_ENCODER_FILES.get(variant, "")

        if not encoder.is_file():
            raise FileNotFoundError(
                f"Text encoder for {variant} not found in {MODELS_DIR}. {DOWNLOAD_HINT}"
            )

        # Loaded once and kept; Ultralytics would otherwise reload the
        # 250 MB encoder for every new class list.
        self.model.model.clip_model = MobileCLIPTS(torch.device(self.device), weight=str(encoder))

        self._lock = threading.Lock()
        self._text_cache = {}
        self._example_cache = {}
        self._classes_key = None

    # ----------------------------------------------
    # Class embeddings
    # ----------------------------------------------

    def text_embeddings(self, prompts):
        """(1, n, dim) embeddings for a list of phrases, cached per phrase."""

        missing = [text for text in dict.fromkeys(prompts) if text not in self._text_cache]

        if missing:
            embeddings = self.model.model.get_text_pe(missing, cache_clip_model=True)

            for text, embedding in zip(missing, embeddings[0]):
                self._text_cache[text] = embedding

        return torch.stack([self._text_cache[text] for text in prompts]).unsqueeze(0)

    def _image_embeddings(self, image_path, boxes, classes):
        """One embedding per class index present in one example image."""

        predictor_class = (
            YOLOEVPSegPredictor if self.model.task == "segment" else YOLOEVPDetectPredictor
        )
        predictor = predictor_class(overrides=dict(
            task=self.model.task, mode="predict", save=False, batch=1,
            verbose=False, imgsz=self.imgsz, device=self.device,
        ))
        predictor.set_prompts({
            "bboxes": np.asarray(boxes, dtype=np.float32),
            "cls": np.asarray(classes, dtype=int),
        })
        predictor.setup_model(model=self.model.model, verbose=False)

        return predictor.get_vpe(detector_input(image_path))[0]

    def example_embeddings(self, examples, label_ids):
        """
        (1, len(label_ids), dim) embeddings from example boxes.

        examples: [(cache_key, image_path, [(label_id, box), ...])]. Each
        image gives one embedding per label it shows; a label's
        embeddings from all images are averaged.
        """

        collected = {label_id: [] for label_id in label_ids}

        for cache_key, image_path, boxes in examples:
            present = sorted({label_id for label_id, _ in boxes})
            index = {label_id: i for i, label_id in enumerate(present)}

            if cache_key not in self._example_cache:
                if len(self._example_cache) >= EXAMPLE_CACHE_SIZE:
                    self._example_cache.pop(next(iter(self._example_cache)))

                embeddings = self._image_embeddings(
                    image_path,
                    [box for _, box in boxes],
                    [index[label_id] for label_id, _ in boxes],
                )
                self._example_cache[cache_key] = dict(zip(present, embeddings))

            for label_id, embedding in self._example_cache[cache_key].items():
                if label_id in collected:
                    collected[label_id].append(embedding)

        missing = [label_id for label_id, items in collected.items() if not items]

        if missing:
            raise ValueError(f"No example boxes for label ids {missing}.")

        means = [torch.stack(collected[label_id]).mean(0) for label_id in label_ids]
        return torch.nn.functional.normalize(torch.stack(means), dim=-1).unsqueeze(0)

    # ----------------------------------------------
    # Detection
    # ----------------------------------------------

    def _detect(self, image_path, classes_key, names, make_embeddings, confidence):
        with self._lock:
            if classes_key != self._classes_key:
                self.model.set_classes(list(names), make_embeddings())
                self._classes_key = classes_key

            result = self.model.predict(
                source=detector_input(image_path),
                conf=confidence,
                imgsz=self.imgsz,
                device=self.device,
                # One box per object even if two prompts match it.
                agnostic_nms=True,
                save=False,
                verbose=False,
            )[0]

        image_height, image_width = result.orig_shape
        predictions = []

        for box in result.boxes:
            x_min, y_min, x_max, y_max = box.xyxy[0].cpu().tolist()
            index = int(box.cls[0].item())

            predictions.append({
                "prompt_index": index,
                "class_id": index,
                "class_name": names[index],
                "confidence": float(box.conf[0].item()),
                "x_min": float(x_min),
                "y_min": float(y_min),
                "x_max": float(x_max),
                "y_max": float(y_max),
            })

        return {
            "image_path": str(image_path),
            "image_width": int(image_width),
            "image_height": int(image_height),
            "device": str(self.device),
            "predictions": predictions,
            "count": len(predictions),
        }

    def detect_text(self, image_path, prompts, confidence=0.25):
        """Find objects matching any of the phrases. prompt_index refers to prompts."""

        prompts = list(prompts)

        if not prompts:
            raise ValueError("Nothing to look for: the project has no labels.")

        return self._detect(
            image_path,
            ("text", tuple(prompts)),
            prompts,
            lambda: self.text_embeddings(prompts),
            confidence,
        )

    def detect_examples(self, image_path, examples, label_ids, names, confidence=0.25):
        """
        Find objects that look like the example boxes. prompt_index
        refers to label_ids / names.
        """

        if not label_ids:
            raise ValueError("No example boxes yet: save a box of a label first.")

        return self._detect(
            image_path,
            ("examples", tuple(label_ids), tuple(key for key, _, _ in examples)),
            list(names),
            lambda: self.example_embeddings(examples, list(label_ids)),
            confidence,
        )
