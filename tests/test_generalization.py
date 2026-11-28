"""
Tests for the generalisation evaluation: dataset conversion and the
open-vocabulary prediction methods (with a stand-in detector).

Run from the project root:
    python -m pytest tests/test_generalization.py -v
"""

import pytest

from src.evaluation.datasets import build_coco, voc_boxes, yolo_boxes
from src.evaluation.open_vocab_eval import ExampleBoxes, TextPrompts, choose_examples


# --------------------------------------------------
# Dataset conversion
# --------------------------------------------------

def test_yolo_boxes_handle_boxes_polygons_and_bad_lines():
    text = "\n".join([
        "0 0.5 0.5 0.2 0.4",            # box
        "1 0.1 0.1 0.3 0.1 0.3 0.3",    # polygon -> bounding box
        "2 0.95 0.5 0.2 0.2",           # sticks out: clipped
        "3 0.5 0.5 0 0.1",              # zero width: dropped
        "x 1 2 3 4",                    # not a number
        "4 0.5 0.5",                    # too few values
        "",
    ])

    boxes, skipped = yolo_boxes(text, width=200, height=100)

    assert boxes[0] == (0, 80.0, 30.0, 120.0, 70.0)
    assert boxes[1] == pytest.approx((1, 20.0, 10.0, 60.0, 30.0))
    assert boxes[2] == pytest.approx((2, 170.0, 40.0, 200.0, 60.0))
    assert len(boxes) == 3 and skipped == 3


def test_voc_boxes_are_clipped_to_the_real_image():
    xml = """<annotation><filename>a.jpg</filename>
        <object><name>RBC</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>50</xmax><ymax>60</ymax></bndbox></object>
        <object><name>WBC</name><bndbox><xmin>600</xmin><ymin>400</ymin><xmax>700</xmax><ymax>500</ymax></bndbox></object>
        <object><name>Platelets</name><bndbox><xmin>5</xmin><ymin>5</ymin><xmax>5</xmax><ymax>9</ymax></bndbox></object>
        <object><name></name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>9</xmax><ymax>9</ymax></bndbox></object>
        <object><name>RBC</name></object>
    </annotation>"""

    file_name, boxes, skipped = voc_boxes(xml, width=640, height=480)

    assert file_name == "a.jpg"
    assert boxes == [("RBC", 10.0, 20.0, 50.0, 60.0), ("WBC", 600.0, 400.0, 640.0, 480.0)]
    assert skipped == 3


def test_build_coco():
    coco = build_coco(
        [("a.jpg", 100, 50, [(0, 10, 10, 30, 20)]), ("b.jpg", 80, 80, [])],
        ["cell", "dust"],
    )

    assert [c["name"] for c in coco["categories"]] == ["cell", "dust"]
    assert [(i["id"], i["file_name"]) for i in coco["images"]] == [(1, "a.jpg"), (2, "b.jpg")]
    assert coco["annotations"] == [{
        "id": 1, "image_id": 1, "category_id": 1,
        "bbox": [10, 10, 20, 10], "area": 200, "iscrowd": 0,
    }]


# --------------------------------------------------
# Choosing example boxes
# --------------------------------------------------

def _gt(image_id, category_id, size=20, iscrowd=0):
    return {"image_id": image_id, "category_id": category_id,
            "bbox": [0, 0, size, size], "iscrowd": iscrowd}


IMAGES = {i: {"id": i, "file_name": f"{i}.jpg"} for i in range(1, 7)}


def test_choose_examples_caps_shots_and_is_reproducible():
    truths = [_gt(i, 1) for i in range(1, 7) for _ in range(2)] + [_gt(6, 2)]

    first = choose_examples(IMAGES, truths, {1, 2}, shots=3, seed=7)
    again = choose_examples(IMAGES, truths, {1, 2}, shots=3, seed=7)

    assert first == again
    assert first[1] == {1: 3, 2: 1}
    assert sum(len(boxes) for _, boxes in first[0]) == 4
    # Image 6 holds the only example of class 2, so it is always used.
    assert 6 in [image_id for image_id, _ in first[0]]


def test_choose_examples_skips_tiny_crowd_and_other_classes():
    truths = [_gt(1, 1, size=2), _gt(2, 1, iscrowd=1), _gt(3, 9), _gt(4, 1)]

    examples, counts = choose_examples(IMAGES, truths, {1}, shots=5, seed=0)

    assert counts == {1: 1}
    assert examples == [(4, [(1, (0, 0, 20, 20))])]


# --------------------------------------------------
# Methods with a stand-in detector
# --------------------------------------------------

class FakeDetector:
    weights = "models/fake.pt"

    def __init__(self):
        self.calls = []

    def _output(self, index):
        return {"image_width": 10, "image_height": 10, "device": "fake", "count": 1,
                "predictions": [{"prompt_index": index, "class_id": index, "class_name": "x",
                                 "confidence": 0.9, "x_min": 1, "y_min": 1, "x_max": 5, "y_max": 5}]}

    def detect_text(self, image_path, prompts, confidence):
        self.calls.append(("text", list(prompts), confidence))
        return self._output(len(prompts) - 1)

    def detect_examples(self, image_path, examples, label_ids, names, confidence):
        self.calls.append(("examples", list(label_ids), list(names), len(examples)))
        return self._output(0)


def test_text_prompts_use_names_or_descriptions():
    detector = FakeDetector()
    categories = {1: "RBC", 2: "Platelets"}

    by_name = TextPrompts(detector, categories)
    assert (by_name.key, by_name.prompts) == ("names", ["RBC", "Platelets"])

    described = TextPrompts(detector, categories, {"RBC": "red blood cell"})
    assert (described.key, described.prompts) == ("descriptions", ["red blood cell", "Platelets"])
    assert described.settings["prompts"] == {"RBC": "red blood cell", "Platelets": "Platelets"}

    output = described.predict("img.jpg", 0.001)
    assert output["predictions"][0]["class_name"] == "Platelets"
    assert detector.calls[-1] == ("text", ["red blood cell", "Platelets"], 0.001)


def test_example_boxes_only_use_classes_with_examples():
    detector = FakeDetector()
    truths = [_gt(1, 1), _gt(2, 1), _gt(3, 1)]

    method = ExampleBoxes(detector, {1: "pill", 2: "capsule"}, IMAGES, truths, "ref", shots=2, seed=0)

    assert method.label_ids == [1] and method.names == ["pill"]
    assert method.known_classes == {"pill"}
    assert method.settings["example_boxes"] == {"pill": 2, "capsule": 0}
    assert method.key == "examples_2shot_seed0"
    assert all(key.startswith("ref/") for key, _, _ in method.examples)

    output = method.predict("img.jpg", 0.01)
    assert output["predictions"][0]["class_name"] == "pill"
    assert detector.calls[-1] == ("examples", [1], ["pill"], 2)


# --------------------------------------------------
# Summary script
# --------------------------------------------------

def _load_summary_script():
    import importlib.util
    from pathlib import Path

    pytest.importorskip("ultralytics")  # the script imports the evaluation module
    path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_generalization.py"
    spec = importlib.util.spec_from_file_location("evaluate_generalization", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_threshold_sweep_finds_the_best_confidence():
    script = _load_summary_script()

    truths = [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "iscrowd": 0},
              {"image_id": 1, "category_id": 1, "bbox": [50, 50, 10, 10], "iscrowd": 0}]
    detections = [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.12},
        {"image_id": 1, "category_id": 1, "bbox": [50, 50, 10, 10], "score": 0.08},
        {"image_id": 1, "category_id": 1, "bbox": [90, 90, 5, 5], "score": 0.03},
    ]

    sweep = script.threshold_sweep(truths, detections)

    # Both objects are only found below the app default of 0.25.
    assert sweep["points"][0.25]["recall"] == 0.0
    # The lowest threshold that already drops the 0.03 false positive.
    assert sweep["best_threshold"] == 0.04
    assert sweep["best_f1"] == pytest.approx(1.0)


def _summary_inputs():
    gpu = {"python": "3.11", "torch": "2.9.1", "ultralytics": "8.4.220", "gpu": "NVIDIA RTX A6000"}
    cpu = {"python": "3.12", "torch": "2.9.0", "ultralytics": "8.4.220"}

    def manifest(title, environment):
        return {"title": title, "domain": "d", "classes": ["a"], "descriptions": {},
                "source": "s", "licence": "l", "environment": environment,
                "test": {"images": 1, "objects": 1}}

    def run(dataset):
        return {"dataset": dataset, "method": "names", "run": "text_names", "shots": None,
                "seed": None, "mAP50": 0.5, "mAP50_95": 0.3, "precision": 0.5, "recall": 0.5,
                "f1": 0.5, "best_f1": 0.6, "best_threshold": 0.05}

    return gpu, cpu, manifest, run


def test_summary_names_the_machine_of_each_dataset(tmp_path):
    import argparse

    script = _load_summary_script()
    gpu, cpu, manifest, run = _summary_inputs()
    args = argparse.Namespace(conf=0.001, operating_conf=0.25)

    script.write_summary(tmp_path / "one", {"a": manifest("A", gpu), "b": manifest("B", gpu)},
                         [run("a"), run("b")], args, cpu)
    same = (tmp_path / "one" / "summary.md").read_text()
    assert "UTC on NVIDIA RTX A6000." in same
    assert "Python 3.11, torch 2.9.1, ultralytics 8.4.220." in same

    script.write_summary(tmp_path / "two", {"a": manifest("A", gpu), "b": manifest("B", cpu)},
                         [run("a"), run("b")], args, cpu)
    mixed = (tmp_path / "two" / "summary.md").read_text()
    assert "(machines per dataset under Reproduce)" in mixed
    assert "- A: NVIDIA RTX A6000, Python 3.11, torch 2.9.1" in mixed
    assert "- B: CPU, Python 3.12, torch 2.9.0" in mixed


def _load_prepare_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "prepare_datasets.py"
    spec = importlib.util.spec_from_file_location("prepare_datasets", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _zip_with(files):
    import io
    import zipfile

    from PIL import Image

    buffer = io.BytesIO()

    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            if content is None:
                image = io.BytesIO()
                Image.new("RGB", (100, 50)).save(image, format="JPEG")
                content = image.getvalue()
            archive.writestr(name, content)

    buffer.seek(0)
    return zipfile.ZipFile(buffer)


def test_read_yolo_supports_both_folder_layouts():
    prepare = _load_prepare_script()

    ultralytics_layout = _zip_with({
        "images/val/a.jpg": None,
        "labels/val/a.txt": "0 0.5 0.5 0.2 0.4\n",
        "images/train/b.jpg": None,
    })
    entries, skipped = prepare.read_yolo(ultralytics_layout, {}, "val")
    assert [(e[0], e[2], e[3]) for e in entries] == [("a.jpg", 100, 50)]
    assert len(entries[0][4]) == 1 and skipped == 0

    roboflow_layout = _zip_with({
        "unified/u_x/test/images/a.jpg": None,
        "unified/u_x/test/labels/a.txt": "1 0.5 0.5 0.2 0.4\n",
        "unified/u_x/test/images/empty.jpg": None,
        "unified/u_x/train/images/b.jpg": None,
    })
    spec = {"images_dir": "unified/u_x/{split}/images", "labels_dir": "unified/u_x/{split}/labels"}
    entries, _ = prepare.read_yolo(roboflow_layout, spec, "test")
    assert [e[0] for e in entries] == ["a.jpg", "empty.jpg"]
    assert [len(e[4]) for e in entries] == [1, 0]  # images without boxes stay in
