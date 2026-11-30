"""
Tests for annotation provenance (source / confidence / model_name).

Run from the project root:
    python -m pytest tests/test_annotation_database.py -v

Each test uses a temporary database, so the real
database/annotations.db is never touched.
"""

import sqlite3
import uuid

import pytest

import src.storage as storage
from src.annotation import database as db


IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

# Schema of the annotations table before provenance columns were added.
LEGACY_ANNOTATIONS_TABLE = """
    CREATE TABLE annotations (
        annotation_id TEXT PRIMARY KEY,
        image_id TEXT NOT NULL,
        class_id INTEGER NOT NULL,
        x_min REAL NOT NULL,
        y_min REAL NOT NULL,
        x_max REAL NOT NULL,
        y_max REAL NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (image_id) REFERENCES images(image_id) ON DELETE CASCADE,
        FOREIGN KEY (class_id) REFERENCES annotation_classes(class_id) ON DELETE RESTRICT,
        CHECK (x_min >= 0),
        CHECK (y_min >= 0),
        CHECK (x_max > x_min),
        CHECK (y_max > y_min)
    )
"""


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    """Point the app at an empty temporary database."""

    path = tmp_path / "test_annotations.db"
    monkeypatch.setattr(storage, "DATABASE_PATH", path)
    storage.initialize_database()
    return path


def _insert_image(path):
    image_id = str(uuid.uuid4())

    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            INSERT INTO images (
                image_id, project_id, original_name, stored_name, file_hash,
                mime_type, width, height, file_size,
                annotation_status, created_at
            )
            VALUES (?, (SELECT MIN(project_id) FROM projects),
                    ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                image_id, "test.jpg", f"{image_id}.jpg", uuid.uuid4().hex,
                "image/jpeg", IMAGE_WIDTH, IMAGE_HEIGHT, 1234,
                "Pending", "2026-01-01T00:00:00+00:00",
            ),
        )

    return image_id


def _columns(path):
    with sqlite3.connect(path) as connection:
        return {
            row[1] for row in connection.execute("PRAGMA table_info(annotations)")
        }


def _ai_box(temp_db):
    image_id = _insert_image(temp_db)
    class_id = db.get_or_create_class("dog")

    annotation_id = db.create_annotation(
        image_id=image_id,
        class_id=class_id,
        x_min=10, y_min=20, x_max=110, y_max=220,
        source="ai",
        confidence=0.87,
        model_name="yolo11n",
    )

    return image_id, class_id, annotation_id


def _get(image_id, annotation_id):
    rows = db.get_annotations_for_image(image_id)
    return next(row for row in rows if row["annotation_id"] == annotation_id)


# Migration

def test_migration_keeps_existing_rows_as_manual(temp_db):
    with sqlite3.connect(temp_db) as connection:
        connection.execute("""
            CREATE TABLE annotation_classes (
                class_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL COLLATE NOCASE UNIQUE,
                created_at TEXT NOT NULL
            )
        """)
        connection.execute(LEGACY_ANNOTATIONS_TABLE)
        connection.execute(
            "INSERT INTO annotation_classes (name, created_at) VALUES ('cat', 'now')"
        )

    image_id = _insert_image(temp_db)

    with sqlite3.connect(temp_db) as connection:
        connection.execute(
            """
            INSERT INTO annotations VALUES
            ('old-1', ?, 1, 5, 5, 50, 50, 'now', 'now')
            """,
            (image_id,),
        )

    assert "source" not in _columns(temp_db)

    # Running twice must be harmless.
    db.initialize_annotation_tables()
    db.initialize_annotation_tables()

    assert {"source", "confidence", "model_name"} <= _columns(temp_db)

    row = _get(image_id, "old-1")
    assert row["source"] == "manual"
    assert row["confidence"] is None
    assert row["model_name"] is None
    assert row["class_name"] == "cat"


def test_fresh_database_has_provenance_columns(temp_db):
    db.initialize_annotation_tables()
    assert {"source", "confidence", "model_name"} <= _columns(temp_db)


# Classes

def test_get_or_create_class_is_case_insensitive(temp_db):
    db.initialize_annotation_tables()

    existing_id = db.add_class("Dog")

    assert db.get_or_create_class("dog") == existing_id
    assert db.get_or_create_class("  DOG ") == existing_id

    new_id = db.get_or_create_class("person")
    assert new_id != existing_id
    assert len(db.get_classes()) == 2


def test_get_or_create_class_rejects_empty_name(temp_db):
    db.initialize_annotation_tables()

    with pytest.raises(ValueError):
        db.get_or_create_class("   ")


# Creating annotations

def test_manual_annotation_defaults_unchanged(temp_db):
    db.initialize_annotation_tables()
    image_id = _insert_image(temp_db)
    class_id = db.add_class("cat")

    # Same call as annotation_test.py makes today.
    annotation_id = db.create_annotation(
        image_id=image_id,
        class_id=class_id,
        x_min=1, y_min=2, x_max=30, y_max=40,
    )

    row = _get(image_id, annotation_id)
    assert row["source"] == "manual"
    assert row["confidence"] is None
    assert row["model_name"] is None


def test_ai_annotation_round_trip(temp_db):
    db.initialize_annotation_tables()
    image_id, class_id, annotation_id = _ai_box(temp_db)

    row = _get(image_id, annotation_id)
    assert row["source"] == "ai"
    assert row["confidence"] == pytest.approx(0.87)
    assert row["model_name"] == "yolo11n"
    assert row["class_name"] == "dog"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"source": "robot"},
        {"source": "manual", "confidence": 0.5},
        {"source": "manual", "model_name": "yolo11n"},
        {"source": "ai", "confidence": 1.5},
        {"source": "ai", "confidence": float("nan")},
    ],
)
def test_invalid_provenance_is_rejected(temp_db, kwargs):
    db.initialize_annotation_tables()
    image_id = _insert_image(temp_db)
    class_id = db.add_class("cat")

    with pytest.raises(ValueError):
        db.create_annotation(
            image_id=image_id,
            class_id=class_id,
            x_min=1, y_min=2, x_max=30, y_max=40,
            **kwargs,
        )

    assert db.get_annotations_for_image(image_id) == []


# Updating annotations

def test_moving_ai_box_marks_it_corrected(temp_db):
    db.initialize_annotation_tables()
    image_id, class_id, annotation_id = _ai_box(temp_db)

    db.update_annotation(annotation_id, class_id, 15, 20, 110, 220)

    row = _get(image_id, annotation_id)
    assert row["source"] == "ai_corrected"
    assert row["confidence"] == pytest.approx(0.87)
    assert row["model_name"] == "yolo11n"


def test_changing_ai_class_marks_it_corrected(temp_db):
    db.initialize_annotation_tables()
    image_id, _, annotation_id = _ai_box(temp_db)
    cat_id = db.get_or_create_class("cat")

    db.update_annotation(annotation_id, cat_id, 10, 20, 110, 220)

    row = _get(image_id, annotation_id)
    assert row["source"] == "ai_corrected"
    assert row["class_name"] == "cat"


def test_unchanged_ai_box_stays_ai(temp_db):
    db.initialize_annotation_tables()
    image_id, class_id, annotation_id = _ai_box(temp_db)

    # Below the 0.01 px tolerance: canvas rounding noise, not a correction.
    db.update_annotation(annotation_id, class_id, 10.005, 20, 110, 220)

    assert _get(image_id, annotation_id)["source"] == "ai"


def test_editing_manual_box_stays_manual(temp_db):
    db.initialize_annotation_tables()
    image_id = _insert_image(temp_db)
    class_id = db.add_class("cat")

    annotation_id = db.create_annotation(
        image_id=image_id,
        class_id=class_id,
        x_min=1, y_min=2, x_max=30, y_max=40,
    )

    db.update_annotation(annotation_id, class_id, 5, 5, 60, 60)

    assert _get(image_id, annotation_id)["source"] == "manual"


# Image status

def _status(path, image_id):
    with sqlite3.connect(path) as connection:
        return connection.execute(
            "SELECT annotation_status FROM images WHERE image_id = ?",
            (image_id,),
        ).fetchone()[0]


def test_status_follows_annotations(temp_db):
    db.initialize_annotation_tables()
    image_id = _insert_image(temp_db)
    class_id = db.add_class("cat")

    db.sync_all_annotation_statuses()
    assert _status(temp_db, image_id) == "Pending"

    annotation_id = db.create_annotation(image_id, class_id, 1, 2, 30, 40)
    db.sync_all_annotation_statuses()
    assert _status(temp_db, image_id) == "In Progress"

    db.delete_annotation(annotation_id)
    db.sync_all_annotation_statuses()
    assert _status(temp_db, image_id) == "Pending"


def test_completed_is_kept_until_reopened(temp_db):
    db.initialize_annotation_tables()
    image_id = _insert_image(temp_db)

    # An image with no objects can still be marked completed.
    db.set_image_completed(image_id, True)
    db.sync_all_annotation_statuses()
    assert _status(temp_db, image_id) == "Completed"

    db.set_image_completed(image_id, False)
    assert _status(temp_db, image_id) == "Pending"


def test_set_image_completed_unknown_image(temp_db):
    db.initialize_annotation_tables()

    with pytest.raises(ValueError):
        db.set_image_completed("missing", True)


# Polygons (outlines drawn by the user)

TRIANGLE = [[10, 20], [110, 20], [60, 120]]


def test_new_database_has_polygon_column(temp_db):
    db.initialize_annotation_tables()
    assert "polygon" in _columns(temp_db)


def test_polygon_is_saved_with_its_bounding_box(temp_db):
    db.initialize_annotation_tables()
    image_id = _insert_image(temp_db)
    class_id = db.get_or_create_class("dog")

    # The box arguments are replaced by the outline's bounds.
    annotation_id = db.create_annotation(
        image_id=image_id, class_id=class_id,
        x_min=0, y_min=0, x_max=1, y_max=1,
        polygon=TRIANGLE,
    )

    row = _get(image_id, annotation_id)
    assert row["polygon"] == TRIANGLE
    assert (row["x_min"], row["y_min"], row["x_max"], row["y_max"]) == (10, 20, 110, 120)


def test_plain_box_has_no_polygon(temp_db):
    db.initialize_annotation_tables()
    image_id, _, annotation_id = _ai_box(temp_db)
    assert _get(image_id, annotation_id)["polygon"] is None


def test_polygon_needs_three_points(temp_db):
    db.initialize_annotation_tables()
    image_id = _insert_image(temp_db)
    class_id = db.get_or_create_class("dog")

    with pytest.raises(ValueError):
        db.create_annotation(
            image_id=image_id, class_id=class_id,
            x_min=10, y_min=20, x_max=110, y_max=20,
            polygon=[[10, 20], [110, 20]],
        )


def test_polygon_outside_image_is_rejected(temp_db):
    db.initialize_annotation_tables()
    image_id = _insert_image(temp_db)
    class_id = db.get_or_create_class("dog")

    with pytest.raises(ValueError):
        db.create_annotation(
            image_id=image_id, class_id=class_id,
            x_min=0, y_min=0, x_max=1, y_max=1,
            polygon=[[10, 20], [IMAGE_WIDTH + 50, 20], [60, 120]],
        )


def test_moving_a_polygon_updates_points_and_box(temp_db):
    db.initialize_annotation_tables()
    image_id = _insert_image(temp_db)
    class_id = db.get_or_create_class("dog")
    annotation_id = db.create_annotation(
        image_id=image_id, class_id=class_id,
        x_min=0, y_min=0, x_max=1, y_max=1, polygon=TRIANGLE,
    )

    moved = [[x + 5, y + 7] for x, y in TRIANGLE]
    db.update_annotation(annotation_id, class_id, 15, 27, 115, 127, polygon=moved)

    row = _get(image_id, annotation_id)
    assert row["polygon"] == moved
    assert (row["x_min"], row["y_max"]) == (15, 127)


def test_relabelling_keeps_the_polygon(temp_db):
    db.initialize_annotation_tables()
    image_id = _insert_image(temp_db)
    dog = db.get_or_create_class("dog")
    cat = db.get_or_create_class("cat")
    annotation_id = db.create_annotation(
        image_id=image_id, class_id=dog,
        x_min=0, y_min=0, x_max=1, y_max=1, polygon=TRIANGLE,
    )

    db.update_annotation(annotation_id, cat, 10, 20, 110, 120)

    row = _get(image_id, annotation_id)
    assert row["class_name"] == "cat"
    assert row["polygon"] == TRIANGLE


def test_polygon_area():
    assert db.polygon_area(TRIANGLE) == pytest.approx(100 * 100 / 2)
    assert db.polygon_area([[0, 0], [4, 0], [4, 3], [0, 3]]) == 12
