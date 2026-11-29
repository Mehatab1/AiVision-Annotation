"""
Evaluating SAM 3's same-image exemplar mode (SameImageExemplars): the
exemplar boxes the simulated user draws must not be scored.
"""

import json

from pathlib import Path

from PIL import Image

from src.evaluation.evaluate import evaluate_dataset, load_ground_truth
from src.evaluation.open_vocab_eval import SameImageExemplars, mark_ignored


def make_dataset(root):
    images_dir = root / "images"
    images_dir.mkdir()
    images, annotations = [], []
    boxes = {
        1: [(1, [10, 10, 30, 30]), (1, [60, 10, 30, 30]), (2, [10, 60, 30, 30])],
        2: [(1, [20, 20, 40, 40])],
        3: [],
    }
    next_id = 1

    for image_id, items in boxes.items():
        name = f"im{image_id}.png"
        Image.new("RGB", (120, 100), "white").save(images_dir / name)
        images.append({"id": image_id, "file_name": name, "width": 120, "height": 100})

        for cid, bbox in items:
            annotations.append({"id": next_id, "image_id": image_id, "category_id": cid,
                                "bbox": bbox, "area": bbox[2] * bbox[3], "iscrowd": 0})
            next_id += 1

    gt_path = root / "instances.json"
    gt_path.write_text(json.dumps({
        "images": images, "annotations": annotations,
        "categories": [{"id": 1, "name": "starfish"}, {"id": 2, "name": "shark"}],
    }))
    return gt_path, images_dir


class PerfectSam3:
    """Returns every ground-truth box of the exemplar's class, as SAM 3 would at its best."""

    device = "cpu"
    weights = Path("sam3.pt")

    def __init__(self, gt_path):
        self.images, self.categories, self.truths = load_ground_truth(gt_path)
        self.by_file = {img["file_name"]: i for i, img in self.images.items()}
        self.calls = []

    def detect_exemplars(self, image_path, exemplars, confidence):
        image_id = self.by_file[Path(image_path).name]
        self.calls.append((image_id, exemplars))
        predictions = []

        for index, (text, _) in enumerate(exemplars):
            for g in self.truths:
                if g["image_id"] == image_id and self.categories[g["category_id"]] == text:
                    x, y, w, h = g["bbox"]
                    predictions.append({"prompt_index": index, "class_id": index, "class_name": text,
                                        "confidence": 0.9, "x_min": x, "y_min": y,
                                        "x_max": x + w, "y_max": y + h})

        return {"image_path": str(image_path), "image_width": 120, "image_height": 100,
                "device": "cpu", "predictions": predictions, "count": len(predictions)}


def test_one_exemplar_per_class_and_image(tmp_path):
    gt_path, _ = make_dataset(tmp_path)
    images, categories, truths = load_ground_truth(gt_path)

    method = SameImageExemplars(PerfectSam3(gt_path), categories, images, truths, seed=0)

    assert sorted((i, c) for i, items in method.exemplars.items() for c, _ in items) == [
        (1, 1), (1, 2), (2, 1),
    ]
    ignored = mark_ignored(truths, method.settings["ignored_exemplars"])
    assert sum(g["iscrowd"] for g in ignored) == 3
    assert sum(g["iscrowd"] for g in truths) == 0  # the original is not changed


def test_found_exemplars_are_neither_hits_nor_false_positives(tmp_path):
    gt_path, images_dir = make_dataset(tmp_path)
    images, categories, truths = load_ground_truth(gt_path)
    detector = PerfectSam3(gt_path)
    detector.weights = tmp_path / "sam3.pt"
    detector.weights.write_bytes(b"weights")  # the report records its checksum
    method = SameImageExemplars(detector, categories, images, truths, seed=0)

    evaluate_dataset(gt_path=gt_path, images_dir=images_dir, out_dir=tmp_path / "run",
                     failure_images=0, method=method)

    results = json.loads((tmp_path / "run" / "metrics.json").read_text())

    # Only the second starfish of image 1 is scored, and it is found.
    assert results["metrics"]["mAP50"] == 1.0
    assert results["metrics"]["recall"] == 1.0
    assert [image_id for image_id, _ in detector.calls] == [1, 2]  # image 3 has nothing to draw from
