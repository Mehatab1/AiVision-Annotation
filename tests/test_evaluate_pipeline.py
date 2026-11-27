"""
End-to-end test of the evaluation pipeline with a stand-in detector.

Needs the app's dependencies (ultralytics) to import the detector
module; no GPU or model weights are used.

Run from the project root:
    python -m pytest tests/test_evaluate_pipeline.py -v
"""

import json

import pytest

from PIL import Image

pytest.importorskip("ultralytics")

from src.evaluation import evaluate as ev  # noqa: E402


CATEGORIES = [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}, {"id": 3, "name": "fish"}]


class FakeModel:
    names = {0: "cat", 1: "dog", 2: "person"}


@pytest.fixture
def dataset(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()

    images, annotations = [], []

    for image_id in range(1, 5):
        file_name = f"{image_id}.jpg"
        Image.new("RGB", (200, 100), (image_id * 40, 0, 0)).save(images_dir / file_name)
        images.append({"id": image_id, "file_name": file_name, "width": 200, "height": 100})

    def box(aid, image_id, category, bbox):
        annotations.append({
            "id": aid, "image_id": image_id, "category_id": category,
            "bbox": bbox, "area": bbox[2] * bbox[3], "iscrowd": 0,
        })

    box(1, 1, 1, [10, 10, 50, 50])    # found exactly
    box(2, 2, 2, [100, 20, 60, 60])   # found with a shifted box
    box(3, 3, 1, [5, 5, 20, 20])      # missed
    box(4, 4, 3, [50, 20, 40, 40])    # fish: unknown to the model

    gt_path = tmp_path / "instances.json"
    gt_path.write_text(json.dumps({"images": images, "annotations": annotations, "categories": CATEGORIES}))

    (tmp_path / "model.pt").write_bytes(b"fake weights")

    return gt_path, images_dir, tmp_path


def fake_detect(image_path, model, confidence=0.25, device=None, agnostic_nms=False):
    predictions = {
        "1.jpg": [("cat", 0.9, (10, 10, 60, 60))],
        "2.jpg": [("dog", 0.8, (110, 25, 170, 85)), ("person", 0.6, (0, 0, 20, 20))],
        "3.jpg": [("dog", 0.7, (150, 50, 190, 90))],
        "4.jpg": [],
    }[image_path.name]

    return {
        "image_path": str(image_path),
        "image_width": 200,
        "image_height": 100,
        "device": "fake",
        "predictions": [
            {"class_id": 0, "class_name": name, "confidence": score,
             "x_min": b[0], "y_min": b[1], "x_max": b[2], "y_max": b[3]}
            for name, score, b in predictions if score >= confidence
        ],
        "count": len(predictions),
    }


def test_pipeline_writes_all_outputs(dataset, monkeypatch):
    gt_path, images_dir, tmp_path = dataset
    monkeypatch.setattr(ev, "detect_image", fake_detect)
    monkeypatch.setattr(ev, "load_model", lambda path=None: FakeModel())

    out_dir = tmp_path / "report"
    results = ev.evaluate_dataset(
        gt_path, images_dir, out_dir, model_path=tmp_path / "model.pt", failure_images=3
    )

    for name in ["metrics.json", "per_class.csv", "predictions.json", "failures.json", "report.md"]:
        assert (out_dir / name).exists(), name

    m = results["metrics"]
    # TP: cat on image 1, dog on image 2. FP: dog on image 3. FN: cat on 3, fish on 4.
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 2)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 4)

    # 'person' has no category in this dataset, so it is not scored.
    assert results["predictions_of_classes_not_in_dataset"] == {"person": 1}
    assert results["data"]["classes_unknown_to_model"] == ["fish"]

    assert results["error_types"]["false_positives"] == {"background": 1}
    assert results["error_types"]["false_negatives"] == {"not detected": 2}
    assert results["recall_by_size"]["small"]["objects"] == 1

    assert len(list((out_dir / "failures").glob("*.jpg"))) >= 1

    report = (out_dir / "report.md").read_text()
    for heading in ["## Headline numbers", "## Recall by object size", "## Why predictions fail",
                    "## Classes the model cannot predict", "## Reproduce"]:
        assert heading in report


class FakeMethod:
    """Stands in for an open-vocabulary method (see open_vocab_eval.py)."""

    def __init__(self, weights):
        self.weights = weights
        self.known_classes = {"cat", "dog", "fish"}
        self.nms = "class-agnostic"
        self.settings = {"method": "text prompts (class names)", "prompts": {"fish": "fish"}}

    def predict(self, image_path, conf):
        output = fake_detect(image_path, None, confidence=conf)

        if image_path.name == "4.jpg":
            output["predictions"].append({
                "class_id": 2, "class_name": "fish", "confidence": 0.8,
                "x_min": 50, "y_min": 20, "x_max": 90, "y_max": 60,
            })

        return output


def test_pipeline_with_an_open_vocabulary_method(dataset, monkeypatch):
    gt_path, images_dir, tmp_path = dataset
    monkeypatch.setattr(ev, "load_model", lambda path=None: pytest.fail("COCO model must not load"))

    results = ev.evaluate_dataset(
        gt_path, images_dir, tmp_path / "open", failure_images=0,
        method=FakeMethod(tmp_path / "model.pt"), command="python run_it.py",
    )

    # The fish the COCO model could not know is now found.
    assert (results["metrics"]["tp"], results["metrics"]["fn"]) == (3, 1)
    assert results["data"]["classes_unknown_to_model"] == []
    assert results["settings"]["method"] == "text prompts (class names)"
    assert results["settings"]["nms"] == "class-agnostic"

    report = (tmp_path / "open" / "report.md").read_text()
    assert "text prompts (class names)" in report
    assert "python run_it.py" in report
