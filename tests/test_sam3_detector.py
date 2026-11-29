"""
The optional SAM 3 detector (src/ai_detection/sam3_detector.py).

Most tests replace Ultralytics' predictor with a fake, so they run
without the gated weights. The last test runs the real model and is
skipped unless models/sam3/sam3.pt is present.
"""

import threading

import numpy as np
import pytest
import torch

from PIL import Image

import config

from src.ai_detection import sam3_detector
from src.ai_detection.sam3_detector import Sam3Detector, merge_overlaps


class FakePredictor:
    """
    Stands in for SAM3SemanticPredictor. Each call returns the boxes
    registered for its text (class index = position in the text list).
    """

    def __init__(self, boxes_by_text):
        self.boxes_by_text = boxes_by_text
        self.args = type("Args", (), {"conf": None})()
        self.features = None
        self.calls = []

    def set_image(self, image):
        self.features = {"shape": image.shape}

    def inference_features(self, features, src_shape, bboxes=None, labels=None, text=None):
        self.calls.append({"text": list(text), "bboxes": bboxes, "conf": self.args.conf})
        rows = []

        for index, phrase in enumerate(text):
            for score, box in self.boxes_by_text.get(phrase, []):
                if score > self.args.conf:
                    rows.append([*box, score, index])

        return None, torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)


def fake_detector(boxes_by_text):
    detector = object.__new__(Sam3Detector)
    detector.predictor = FakePredictor(boxes_by_text)
    detector.device = "cpu"
    detector.name = "sam3"
    detector._lock = threading.Lock()
    return detector


@pytest.fixture
def picture(tmp_path):
    path = tmp_path / "scene.png"
    Image.new("RGB", (200, 100), "white").save(path)
    return path


def test_text_prompts_go_in_one_call_and_keep_their_index(picture):
    detector = fake_detector({
        "hard hat": [(0.9, (10, 10, 40, 40))],
        "vest": [(0.6, (100, 20, 150, 90)), (0.1, (0, 0, 5, 5))],
    })

    output = detector.detect_text(picture, ["hard hat", "vest"], confidence=0.3)

    assert len(detector.predictor.calls) == 1
    assert detector.predictor.calls[0]["text"] == ["hard hat", "vest"]
    assert detector.predictor.calls[0]["conf"] == 0.3
    assert (output["image_width"], output["image_height"]) == (200, 100)
    assert [(p["prompt_index"], p["class_name"]) for p in output["predictions"]] == [
        (0, "hard hat"), (1, "vest"),
    ]
    assert output["count"] == 2


def test_exemplars_are_sent_per_label_with_their_boxes(picture):
    detector = fake_detector({
        "starfish": [(0.8, (10, 10, 30, 30)), (0.7, (50, 50, 70, 70))],
        "shark": [(0.5, (120, 10, 190, 60))],
    })

    output = detector.detect_exemplars(
        picture,
        [("starfish", [(10, 10, 30, 30)]), ("shark", [(120, 10, 190, 60)]), ("fish", [])],
        confidence=0.2,
    )

    calls = detector.predictor.calls
    assert [c["text"] for c in calls] == [["starfish"], ["shark"]]  # labels without boxes skipped
    assert calls[0]["bboxes"] == [[10.0, 10.0, 30.0, 30.0]]
    assert sorted((p["prompt_index"], p["class_name"]) for p in output["predictions"]) == [
        (0, "starfish"), (0, "starfish"), (1, "shark"),
    ]


def test_one_suggestion_per_object_across_labels(picture):
    detector = fake_detector({
        "nut": [(0.4, (10, 10, 50, 50))],
        "coin": [(0.9, (11, 11, 50, 50))],
    })

    output = detector.detect_exemplars(
        picture, [("nut", [(10, 10, 50, 50)]), ("coin", [(11, 11, 50, 50)])], confidence=0.1
    )

    assert [p["class_name"] for p in output["predictions"]] == ["coin"]


def test_nothing_to_look_for_is_refused(picture):
    detector = fake_detector({})

    with pytest.raises(ValueError):
        detector.detect_text(picture, [], 0.25)

    with pytest.raises(ValueError):
        detector.detect_exemplars(picture, [("fish", [])], 0.25)


def test_merge_overlaps_keeps_the_best_box():
    found = [
        (0, 0.5, (0, 0, 10, 10)),
        (1, 0.9, (1, 1, 10, 10)),
        (2, 0.3, (50, 50, 60, 60)),
    ]

    assert [index for index, _, _ in merge_overlaps(found)] == [1, 2]


def test_grey_and_16_bit_images_come_in_as_8_bit_bgr(tmp_path):
    path = tmp_path / "scan.png"
    Image.fromarray((np.arange(60 * 40, dtype=np.uint16).reshape(40, 60) * 20)).save(path)

    image = sam3_detector.load_bgr(path)

    assert image.shape == (40, 60, 3)
    assert image.dtype == np.uint8


def test_missing_weights_explain_how_to_get_them(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_sam3.py"):
        Sam3Detector(weights=tmp_path / "sam3.pt")


def test_sam3_is_offered_only_when_the_weights_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SAM3_DIR", tmp_path)

    assert not config.sam3_available()

    (tmp_path / config.SAM3_WEIGHTS).write_bytes(b"x")

    assert config.sam3_available()


@pytest.mark.skipif(not config.sam3_available(), reason="SAM 3 weights not in models/sam3/")
def test_real_model_finds_a_drawn_square(tmp_path):
    image = np.full((480, 640, 3), 255, np.uint8)
    image[100:300, 200:400] = (0, 0, 220)  # a red square, BGR
    path = tmp_path / "square.png"
    Image.fromarray(image[:, :, ::-1]).save(path)

    detector = Sam3Detector()
    output = detector.detect_text(path, ["red square"], confidence=0.2)

    assert output["count"] >= 1
    best = max(output["predictions"], key=lambda p: p["confidence"])
    assert abs(best["x_min"] - 200) < 25 and abs(best["y_max"] - 300) < 25
