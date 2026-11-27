"""
Tests for projects, per-project labels and the migration of databases
from before projects existed.

Run from the project root:
    python -m pytest tests/test_projects.py -v
"""

import json
import sqlite3
import zipfile

from datetime import datetime, timedelta, timezone
from io import BytesIO

import pytest

from PIL import Image

import src.storage as storage
from src import projects as pr
from src.annotation import database as db
from src.effort import sessions as es
from src.export import dataset_export as ex


T0 = datetime(2026, 11, 27, 10, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATABASE_PATH", tmp_path / "test.db")
    monkeypatch.setattr(storage, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(storage, "THUMBNAIL_DIR", tmp_path / "thumbs")
    (tmp_path / "uploads").mkdir()
    (tmp_path / "thumbs").mkdir()
    return tmp_path


def _init():
    storage.initialize_database()
    db.initialize_annotation_tables()
    es.initialize_session_table()


def _jpeg(color=(10, 20, 30), size=(200, 100)):
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, "JPEG")
    return buffer.getvalue()


# --------------------------------------------------
# Migration from the single-project schema
# --------------------------------------------------

LEGACY_SCHEMA = """
CREATE TABLE images (
    image_id TEXT PRIMARY KEY,
    original_name TEXT NOT NULL,
    stored_name TEXT NOT NULL,
    file_hash TEXT NOT NULL UNIQUE,
    mime_type TEXT,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    file_size INTEGER NOT NULL,
    annotation_status TEXT DEFAULT 'Pending',
    created_at TEXT NOT NULL
);
CREATE TABLE annotation_classes (
    class_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL COLLATE NOCASE UNIQUE,
    created_at TEXT NOT NULL
);
CREATE TABLE annotations (
    annotation_id TEXT PRIMARY KEY,
    image_id TEXT NOT NULL,
    class_id INTEGER NOT NULL,
    x_min REAL NOT NULL, y_min REAL NOT NULL,
    x_max REAL NOT NULL, y_max REAL NOT NULL,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'manual',
    confidence REAL, model_name TEXT,
    FOREIGN KEY (image_id) REFERENCES images(image_id) ON DELETE CASCADE,
    FOREIGN KEY (class_id) REFERENCES annotation_classes(class_id) ON DELETE RESTRICT,
    CHECK (x_min >= 0), CHECK (y_min >= 0),
    CHECK (x_max > x_min), CHECK (y_max > y_min)
);
INSERT INTO images VALUES
    ('img-1', 'cat.jpg', 'img-1.jpg', 'hash-1', 'image/jpeg', 640, 480, 10, 'Completed', '2026-01-01'),
    ('img-2', 'dog.jpg', 'img-2.jpg', 'hash-2', 'image/jpeg', 640, 480, 10, 'In Progress', '2026-01-02');
INSERT INTO annotation_classes (class_id, name, created_at) VALUES
    (1, 'cat', '2026-01-01'), (5, 'dog', '2026-01-01');
INSERT INTO annotations VALUES
    ('a-1', 'img-1', 1, 1, 1, 50, 50, 't', 't', 'manual', NULL, NULL),
    ('a-2', 'img-2', 5, 2, 2, 60, 60, 't', 't', 'ai', 0.8, 'yolo11n');
"""


def _legacy_database(path):
    with sqlite3.connect(path) as connection:
        connection.executescript(LEGACY_SCHEMA)


def test_migration_moves_everything_into_default_project(workspace):
    _legacy_database(workspace / "test.db")

    _init()
    _init()  # running twice must be harmless

    projects = pr.list_projects()
    assert len(projects) == 1

    default = projects[0]
    assert default["name"] == storage.DEFAULT_PROJECT_NAME
    assert (default["images"], default["labels"], default["boxes"]) == (2, 2, 2)
    assert default["completed"] == 1

    images = storage.get_all_images(default["project_id"])
    assert {image["image_id"] for image in images} == {"img-1", "img-2"}
    assert {image["annotation_status"] for image in images} == {"Completed", "In Progress"}

    # Label ids are kept, so saved boxes keep their label and provenance.
    labels = {item["name"]: item["class_id"] for item in db.get_classes(default["project_id"])}
    assert labels == {"cat": 1, "dog": 5}

    box = db.get_annotations_for_image("img-2")[0]
    assert (box["class_name"], box["source"], box["confidence"]) == ("dog", "ai", 0.8)

    with storage.get_connection() as connection:
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_migrated_database_keeps_its_rules(workspace):
    _legacy_database(workspace / "test.db")
    _init()

    # New label ids continue after the old ones.
    assert db.add_class("bird") > 5

    # Labels in use still cannot be deleted.
    with pytest.raises(ValueError):
        db.delete_class(1)

    # Deleting an image still deletes its boxes.
    storage.delete_image("img-1")
    assert db.get_annotations_for_image("img-1") == []


def test_fresh_database_starts_with_one_project(workspace):
    _init()

    projects = pr.list_projects()
    assert [p["name"] for p in projects] == [storage.DEFAULT_PROJECT_NAME]
    assert projects[0]["images"] == 0


# --------------------------------------------------
# Projects and labels
# --------------------------------------------------

def test_create_project_with_labels(workspace):
    _init()

    labels = pr.parse_label_lines("RBC: red  blood cell\n\nPlatelet\nrbc: duplicate\n")
    assert labels == [("RBC", "red blood cell"), ("Platelet", None)]

    project_id = pr.create_project("  Blood   cells ", "Microscopy", labels)
    project = pr.get_project(project_id)
    assert (project["name"], project["description"]) == ("Blood cells", "Microscopy")

    stored = {item["name"]: item["prompt"] for item in db.get_classes(project_id)}
    assert stored == {"RBC": "red blood cell", "Platelet": None}

    with pytest.raises(ValueError, match="already exists"):
        pr.create_project("blood cells")

    with pytest.raises(ValueError):
        pr.create_project("   ")


def test_labels_are_separate_per_project(workspace):
    _init()

    streets = pr.create_project("Streets")
    cells = pr.create_project("Cells")

    car = db.add_class("Car", streets)
    cell_car = db.add_class("car", cells)  # same name, other project
    assert car != cell_car

    with pytest.raises(ValueError, match="already exists"):
        db.add_class("CAR", streets)

    assert db.get_or_create_class("car", streets) == car
    assert db.get_or_create_class("car", cells) == cell_car
    assert [c["name"] for c in db.get_classes(streets)] == ["Car"]


def test_rename_label_and_set_prompt(workspace):
    _init()
    project = pr.create_project("Parts")
    bolt = db.add_class("bolt", project)
    db.add_class("nut", project)

    db.update_class(bolt, name="Bolt", prompt="  metal   bolt ")
    label = next(c for c in db.get_classes(project) if c["class_id"] == bolt)
    assert (label["name"], label["prompt"]) == ("Bolt", "metal bolt")

    db.update_class(bolt, prompt="")
    label = next(c for c in db.get_classes(project) if c["class_id"] == bolt)
    assert label["prompt"] is None

    with pytest.raises(ValueError, match="already exists"):
        db.update_class(bolt, name="NUT")


def test_boxes_cannot_use_labels_from_another_project(workspace):
    _init()
    streets = pr.create_project("Streets")
    cells = pr.create_project("Cells")

    record, _ = storage.save_uploaded_image("street.jpg", _jpeg(), streets)
    car = db.add_class("car", streets)
    cell = db.add_class("cell", cells)

    with pytest.raises(ValueError, match="different project"):
        db.create_annotation(record["image_id"], cell, 1, 1, 20, 20)

    annotation_id = db.create_annotation(record["image_id"], car, 1, 1, 20, 20)

    with pytest.raises(ValueError, match="different project"):
        db.update_annotation(annotation_id, cell, 1, 1, 20, 20)


def test_same_file_can_be_in_two_projects_once_each(workspace):
    _init()
    first = pr.create_project("First")
    second = pr.create_project("Second")
    data = _jpeg()

    a, created_a = storage.save_uploaded_image("x.jpg", data, first)
    b, created_b = storage.save_uploaded_image("x.jpg", data, second)
    again, created_again = storage.save_uploaded_image("copy.jpg", data, first)

    assert created_a and created_b and not created_again
    assert a["image_id"] != b["image_id"]
    assert again["image_id"] == a["image_id"]
    assert len(storage.get_all_images(first)) == 1
    assert len(storage.get_all_images()) == 2

    with pytest.raises(ValueError, match="Project not found"):
        storage.save_uploaded_image("x.jpg", data, 999)


def test_delete_project_rules(workspace):
    _init()
    keep = pr.create_project("Keep")
    empty = pr.create_project("Empty", labels=[("thing", None)])

    storage.save_uploaded_image("x.jpg", _jpeg(), keep)

    with pytest.raises(ValueError, match="still has 1 image"):
        pr.delete_project(keep)

    pr.delete_project(empty)
    assert pr.get_project(empty) is None
    assert db.get_classes(empty) == []

    default = pr.find_project(storage.DEFAULT_PROJECT_NAME)["project_id"]
    pr.delete_project(default)

    storage.delete_image(storage.get_all_images(keep)[0]["image_id"])

    with pytest.raises(ValueError, match="at least one project"):
        pr.delete_project(keep)


def test_rename_project(workspace):
    _init()
    a = pr.create_project("A")
    pr.create_project("B")

    pr.update_project(a, name="Animals", description="Wildlife photos")
    assert pr.get_project(a)["name"] == "Animals"
    assert pr.find_project("animals")["project_id"] == a

    with pytest.raises(ValueError, match="already exists"):
        pr.update_project(a, name="b")


# --------------------------------------------------
# Export and effort are per project
# --------------------------------------------------

def test_export_contains_only_one_project(workspace):
    _init()
    streets = pr.create_project("Street scenes")
    cells = pr.create_project("Cells")

    street, _ = storage.save_uploaded_image("street.jpg", _jpeg((1, 1, 1)), streets)
    cell, _ = storage.save_uploaded_image("cell.jpg", _jpeg((2, 2, 2)), cells)

    car = db.add_class("car", streets)
    db.add_class("bus", streets)  # unused labels are still exported
    rbc = db.add_class("rbc", cells)

    db.create_annotation(street["image_id"], car, 1, 1, 20, 20)
    db.create_annotation(cell["image_id"], rbc, 1, 1, 20, 20)
    db.set_image_completed(street["image_id"], True)
    db.set_image_completed(cell["image_id"], True)

    zip_path, summary = ex.export_dataset(
        "completed", out_dir=workspace / "out", project_id=streets,
        now=datetime(2026, 11, 27, tzinfo=timezone.utc),
    )

    assert summary["name"].startswith("visionlab_street-scenes_completed_")
    assert summary["project"] == "Street scenes"
    assert (summary["images"], summary["annotations"]) == (1, 1)

    with zipfile.ZipFile(zip_path) as archive:
        root = summary["name"]
        coco = json.loads(archive.read(f"{root}/annotations.coco.json"))
        classes = archive.read(f"{root}/classes.txt").decode().split()

    assert [c["name"] for c in coco["categories"]] == ["car", "bus"]
    assert classes == ["car", "bus"]
    assert [i["file_name"] for i in coco["images"]] == ["street.jpg"]
    assert coco["info"]["description"].startswith("Street scenes")

    assert ex.count_export("completed", cells) == (1, 1)


def test_sessions_can_be_listed_per_project(workspace):
    _init()
    first = pr.create_project("First")
    second = pr.create_project("Second")

    a, _ = storage.save_uploaded_image("a.jpg", _jpeg((1, 1, 1)), first)
    b, _ = storage.save_uploaded_image("b.jpg", _jpeg((2, 2, 2)), second)

    for record, project in ((a, first), (b, second)):
        session = es.start_session(record["image_id"], "manual", now=T0)
        db.create_annotation(record["image_id"], db.add_class("x", project), 0, 0, 10, 10)
        es.finish_session(session, now=T0 + timedelta(seconds=30))

    assert len(es.list_sessions()) == 2
    assert [s["original_name"] for s in es.list_sessions(project_id=second)] == ["b.jpg"]


def test_failed_rebuild_leaves_the_table_unchanged(workspace):
    _legacy_database(workspace / "test.db")

    with storage.get_connection() as connection:
        with pytest.raises(sqlite3.Error):
            storage.rebuild_table(
                connection, "images", storage.IMAGES_TABLE,
                "INSERT INTO {new} SELECT no_such_column FROM {old}",
            )

        skipped = storage.rebuild_table(
            connection, "images", storage.IMAGES_TABLE, "unused",
            still_needed=lambda c: False,
        )

        columns = {row["name"] for row in connection.execute("PRAGMA table_info(images)")}
        count = connection.execute("SELECT COUNT(*) FROM images").fetchone()[0]
        foreign_keys = connection.execute("PRAGMA foreign_keys").fetchone()[0]

    assert skipped is False
    assert "project_id" not in columns and count == 2
    assert foreign_keys == 1
