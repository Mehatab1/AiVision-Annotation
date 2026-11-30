"""
Tests for COCO / YOLO dataset export.

Run from the project root:
    python -m pytest tests/test_export.py -v
"""

import json
import zipfile

from datetime import datetime, timezone
from io import BytesIO

import pytest

from PIL import Image

import src.storage as storage
from src.annotation import database as db
from src.export import dataset_export as ex


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Temporary database, upload and export folders."""

    monkeypatch.setattr(storage, "DATABASE_PATH", tmp_path / "test.db")
    monkeypatch.setattr(storage, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(storage, "THUMBNAIL_DIR", tmp_path / "thumbs")
    (tmp_path / "uploads").mkdir()
    (tmp_path / "thumbs").mkdir()

    storage.initialize_database()
    db.initialize_annotation_tables()
    return tmp_path


def _upload(name, size=(200, 100), color=(10, 20, 30), exif_orientation=None):
    image = Image.new("RGB", size, color)
    buffer = BytesIO()

    if exif_orientation:
        exif = Image.Exif()
        exif[ex.EXIF_ORIENTATION] = exif_orientation
        image.save(buffer, "JPEG", exif=exif)
    else:
        image.save(buffer, "JPEG")

    record, _ = storage.save_uploaded_image(name, buffer.getvalue())
    return record


def _export(workspace, scope="completed"):
    now = datetime(2026, 11, 27, 12, 0, 0, tzinfo=timezone.utc)
    zip_path, summary = ex.export_dataset(scope, out_dir=workspace / "out", now=now)
    archive = zipfile.ZipFile(zip_path)
    root = summary["name"]
    return archive, root, summary


def _dataset(workspace):
    """Two completed images (one with boxes, one empty), one in progress."""

    cat = db.add_class("cat")
    dog = db.add_class("dog")

    first = _upload("street.jpg", color=(1, 1, 1))
    db.create_annotation(first["image_id"], cat, 10, 20, 50, 60)
    db.create_annotation(
        first["image_id"], dog, 100, 0, 200, 100,
        source="ai", confidence=0.9, model_name="yolo11n",
    )
    db.set_image_completed(first["image_id"], True)

    empty = _upload("empty.jpg", color=(2, 2, 2))
    db.set_image_completed(empty["image_id"], True)

    in_progress = _upload("later.jpg", color=(3, 3, 3))
    db.create_annotation(in_progress["image_id"], cat, 0, 0, 10, 10)

    _upload("untouched.jpg", color=(4, 4, 4))

    db.sync_all_annotation_statuses()
    return cat, dog


# Pure helpers

def test_yolo_lines_are_normalised():
    lines = ex.yolo_label_lines(
        [{"class_id": 7, "x_min": 10, "y_min": 20, "x_max": 50, "y_max": 60}],
        width=200, height=100, class_index={7: 0},
    )
    # cx = 30/200, cy = 40/100, w = 40/200, h = 40/100
    assert lines == ["0 0.150000 0.400000 0.200000 0.400000"]


def test_coco_bbox_is_xywh():
    images = [{"image_id": "a", "width": 200, "height": 100}]
    annotations = [{
        "image_id": "a", "class_id": 3,
        "x_min": 10, "y_min": 20, "x_max": 50, "y_max": 60,
        "source": "ai", "confidence": 0.8, "model_name": "yolo11n",
    }]
    coco = ex.build_coco(images, annotations, [{"class_id": 3, "name": "cat"}], {"a": "a.jpg"})

    assert coco["images"] == [{"id": 1, "file_name": "a.jpg", "width": 200, "height": 100}]
    assert coco["annotations"][0]["bbox"] == [10.0, 20.0, 40.0, 40.0]
    assert coco["annotations"][0]["area"] == 1600.0
    assert coco["annotations"][0]["category_id"] == 3
    assert coco["annotations"][0]["attributes"]["source"] == "ai"
    assert coco["categories"] == [{"id": 3, "name": "cat", "supercategory": "object"}]


def test_duplicate_names_get_unique_files():
    images = [
        {"image_id": "1", "original_name": "photo.jpeg", "stored_name": "x.jpg"},
        {"image_id": "2", "original_name": "photo.jpeg", "stored_name": "y.jpg"},
        {"image_id": "3", "original_name": "my photo!.png", "stored_name": "z.png"},
    ]
    names = ex.export_file_names(images)

    assert names == {"1": "photo.jpg", "2": "photo_2.jpg", "3": "my_photo.png"}


def test_yaml_lists_class_names_in_order():
    text = ex.build_yolo_yaml(["cat", "traffic light"])

    assert "train: images" in text
    assert '  0: "cat"' in text
    assert '  1: "traffic light"' in text


# Full export

def test_completed_scope_contents(workspace):
    _dataset(workspace)
    archive, root, summary = _export(workspace, "completed")
    names = set(archive.namelist())

    assert summary["images"] == 2
    assert summary["annotations"] == 2
    assert summary["empty_images"] == 1
    assert summary["by_source"] == {"ai": 1, "manual": 1}

    for path in [
        "images/street.jpg", "images/empty.jpg",
        "labels/street.txt", "labels/empty.txt",
        "annotations.coco.json", "data.yaml", "classes.txt", "README.txt",
    ]:
        assert f"{root}/{path}" in names

    # In-progress and untouched images are excluded.
    assert not any("later" in name or "untouched" in name for name in names)

    assert archive.read(f"{root}/labels/empty.txt") == b""
    street = archive.read(f"{root}/labels/street.txt").decode().splitlines()
    assert street == [
        "0 0.150000 0.400000 0.200000 0.400000",
        "1 0.750000 0.500000 0.500000 1.000000",
    ]

    coco = json.loads(archive.read(f"{root}/annotations.coco.json"))
    assert [image["file_name"] for image in coco["images"]] == ["street.jpg", "empty.jpg"]
    assert len(coco["annotations"]) == 2
    assert archive.read(f"{root}/classes.txt").decode().split() == ["cat", "dog"]


def test_annotated_scope_includes_in_progress(workspace):
    _dataset(workspace)
    _, _, summary = _export(workspace, "annotated")

    assert summary["images"] == 3
    assert summary["annotations"] == 3


def test_empty_scope_raises(workspace):
    _upload("untouched.jpg")
    db.sync_all_annotation_statuses()

    with pytest.raises(ValueError):
        _export(workspace, "completed")


def test_exif_rotated_image_is_exported_upright(workspace):
    cat = db.add_class("cat")
    # Stored 200x100 with "rotate 90" EXIF: upright it is 100x200.
    record = _upload("phone.jpg", size=(200, 100), exif_orientation=6)
    assert (record["width"], record["height"]) == (100, 200)

    db.create_annotation(record["image_id"], cat, 10, 10, 90, 190)
    db.set_image_completed(record["image_id"], True)

    archive, root, _ = _export(workspace)
    exported = Image.open(BytesIO(archive.read(f"{root}/images/phone.jpg")))

    assert exported.size == (100, 200)
    assert exported.getexif().get(ex.EXIF_ORIENTATION, 1) in (None, 1)


def test_coco_loads_in_pycocotools(workspace, tmp_path):
    coco_module = pytest.importorskip("pycocotools.coco")

    _dataset(workspace)
    archive, root, _ = _export(workspace, "annotated")
    path = tmp_path / "instances.json"
    path.write_bytes(archive.read(f"{root}/annotations.coco.json"))

    coco = coco_module.COCO(str(path))
    assert len(coco.getImgIds()) == 3
    assert len(coco.getAnnIds()) == 3
    assert {c["name"] for c in coco.loadCats(coco.getCatIds())} == {"cat", "dog"}


def test_yaml_parses(workspace):
    yaml = pytest.importorskip("yaml")

    _dataset(workspace)
    archive, root, _ = _export(workspace)
    config = yaml.safe_load(archive.read(f"{root}/data.yaml"))

    assert config["names"] == {0: "cat", 1: "dog"}
    assert config["train"] == "images"


def test_polygon_is_exported_as_coco_segmentation(workspace, tmp_path):
    record = _upload("shape.jpg")
    class_id = db.get_or_create_class("dog")
    outline = [[10, 10], [110, 10], [60, 90]]
    db.create_annotation(
        image_id=record["image_id"], class_id=class_id,
        x_min=0, y_min=0, x_max=1, y_max=1, polygon=outline,
    )
    db.create_annotation(
        image_id=record["image_id"], class_id=class_id,
        x_min=150, y_min=20, x_max=190, y_max=60,
    )
    db.set_image_completed(record["image_id"], True)

    archive, root, _ = _export(workspace, "completed")
    coco = json.loads(archive.read(f"{root}/annotations.coco.json"))
    shape, box = coco["annotations"]

    assert shape["segmentation"] == [[10, 10, 110, 10, 60, 90]]
    assert shape["bbox"] == [10, 10, 100, 80]
    assert shape["area"] == 4000
    assert "segmentation" not in box

    # The YOLO label still has one box per object.
    assert len(archive.read(f"{root}/labels/shape.txt").decode().splitlines()) == 2

    coco_module = pytest.importorskip("pycocotools.coco")
    path = tmp_path / "instances.json"
    path.write_text(json.dumps(coco))
    loaded = coco_module.COCO(str(path))
    mask = loaded.annToMask(loaded.loadAnns(loaded.getAnnIds())[0])
    assert 3500 < mask.sum() < 4500
