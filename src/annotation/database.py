
import math
import sqlite3
import uuid

from datetime import datetime, timezone

from src.storage import get_connection


# Where a saved box came from:
#   manual       - drawn by the user
#   ai           - AI prediction accepted without changes
#   ai_corrected - AI prediction whose box or class the user changed
ANNOTATION_SOURCES = ("manual", "ai", "ai_corrected")

# Coordinate changes smaller than this (in pixels) are ignored.
COORDINATE_TOLERANCE = 0.01


def initialize_annotation_tables():
    """Create annotation and class tables."""

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS annotation_classes (
                class_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL COLLATE NOCASE UNIQUE,
                created_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS annotations (
                annotation_id TEXT PRIMARY KEY,
                image_id TEXT NOT NULL,
                class_id INTEGER NOT NULL,
                x_min REAL NOT NULL,
                y_min REAL NOT NULL,
                x_max REAL NOT NULL,
                y_max REAL NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,

                FOREIGN KEY (image_id)
                    REFERENCES images(image_id)
                    ON DELETE CASCADE,

                FOREIGN KEY (class_id)
                    REFERENCES annotation_classes(class_id)
                    ON DELETE RESTRICT,

                CHECK (x_min >= 0),
                CHECK (y_min >= 0),
                CHECK (x_max > x_min),
                CHECK (y_max > y_min)
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_annotations_image
            ON annotations(image_id)
        """)

        _add_missing_annotation_columns(connection)

        connection.commit()


def _add_missing_annotation_columns(connection):
    """
    Add AI provenance columns to databases created before they existed.

    Safe to run repeatedly. Existing rows become source = 'manual'.
    """

    existing = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(annotations)")
    }

    new_columns = {
        "source": "TEXT NOT NULL DEFAULT 'manual'",
        "confidence": "REAL",
        "model_name": "TEXT",
    }

    for name, definition in new_columns.items():
        if name not in existing:
            connection.execute(
                f"ALTER TABLE annotations ADD COLUMN {name} {definition}"
            )


def add_class(name):
    """Add a new annotation class."""

    name = name.strip()

    if not name:
        raise ValueError("Class name cannot be empty.")

    with get_connection() as connection:
        try:
            cursor = connection.execute("""
                INSERT INTO annotation_classes (name, created_at)
                VALUES (?, ?)
            """, (
                name,
                datetime.now(timezone.utc).isoformat()
            ))

            connection.commit()
            return cursor.lastrowid

        except sqlite3.IntegrityError:
            raise ValueError(
                f"Class '{name}' already exists."
            )


def get_or_create_class(name):
    """
    Return the class_id for a class name, creating the class if needed.

    Matching is case-insensitive, so a YOLO label 'dog' reuses an
    existing class 'Dog' instead of creating a duplicate.
    """

    name = name.strip()

    if not name:
        raise ValueError("Class name cannot be empty.")

    with get_connection() as connection:
        row = connection.execute(
            "SELECT class_id FROM annotation_classes WHERE name = ?",
            (name,)
        ).fetchone()

    if row is not None:
        return row["class_id"]

    try:
        return add_class(name)

    except ValueError:
        # Another session created the same class in the meantime.
        with get_connection() as connection:
            row = connection.execute(
                "SELECT class_id FROM annotation_classes WHERE name = ?",
                (name,)
            ).fetchone()

        if row is None:
            raise

        return row["class_id"]


def get_classes():
    """Return all annotation classes."""

    with get_connection() as connection:
        rows = connection.execute("""
            SELECT class_id, name, created_at
            FROM annotation_classes
            ORDER BY name
        """).fetchall()

    return [dict(row) for row in rows]


def delete_class(class_id):
    """Delete a class only if no annotations use it."""

    with get_connection() as connection:
        try:
            connection.execute(
                "DELETE FROM annotation_classes WHERE class_id = ?",
                (class_id,)
            )
            connection.commit()

        except sqlite3.IntegrityError:
            raise ValueError(
                "This class is being used by existing annotations."
            )


def _validate_provenance(source, confidence, model_name):

    if source not in ANNOTATION_SOURCES:
        raise ValueError(
            f"Invalid annotation source: {source!r}. "
            f"Expected one of {ANNOTATION_SOURCES}."
        )

    if source == "manual" and (confidence is not None or model_name):
        raise ValueError(
            "Manual annotations cannot have a confidence or model name."
        )

    if confidence is not None:
        confidence = float(confidence)

        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("Confidence must be between 0 and 1.")

    if model_name is not None:
        model_name = str(model_name).strip() or None

    return source, confidence, model_name


def _validate_box(image_id, x_min, y_min, x_max, y_max):

    coordinates = [x_min, y_min, x_max, y_max]

    if not all(math.isfinite(float(v)) for v in coordinates):
        raise ValueError("Coordinates must be finite numbers.")

    x_min, y_min, x_max, y_max = map(float, coordinates)

    if x_min < 0 or y_min < 0:
        raise ValueError("Coordinates cannot be negative.")

    if x_max <= x_min or y_max <= y_min:
        raise ValueError("Bounding box must have positive width and height.")

    with get_connection() as connection:
        image = connection.execute("""
            SELECT width, height
            FROM images
            WHERE image_id = ?
        """, (image_id,)).fetchone()

    if image is None:
        raise ValueError("Image not found.")

    if x_max > image["width"] or y_max > image["height"]:
        raise ValueError("Bounding box exceeds image dimensions.")

    return x_min, y_min, x_max, y_max


def create_annotation(
    image_id,
    class_id,
    x_min,
    y_min,
    x_max,
    y_max,
    source="manual",
    confidence=None,
    model_name=None
):
    """
    Save a new bounding-box annotation.

    For accepted AI predictions pass source='ai' (or 'ai_corrected'
    if the user edited the box before saving), plus the model
    confidence and model name.
    """

    box = _validate_box(
        image_id, x_min, y_min, x_max, y_max
    )

    source, confidence, model_name = _validate_provenance(
        source, confidence, model_name
    )

    annotation_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:

        connection.execute("""
            INSERT INTO annotations (
                annotation_id,
                image_id,
                class_id,
                x_min,
                y_min,
                x_max,
                y_max,
                source,
                confidence,
                model_name,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            annotation_id,
            image_id,
            class_id,
            *box,
            source,
            confidence,
            model_name,
            timestamp,
            timestamp
        ))

        connection.commit()

    return annotation_id


def get_annotations_for_image(image_id):
    """Get all annotations for an image, including class names."""

    with get_connection() as connection:
        rows = connection.execute("""
            SELECT
                a.annotation_id,
                a.image_id,
                a.class_id,
                c.name AS class_name,
                a.x_min,
                a.y_min,
                a.x_max,
                a.y_max,
                a.source,
                a.confidence,
                a.model_name,
                a.created_at,
                a.updated_at
            FROM annotations a
            JOIN annotation_classes c
                ON a.class_id = c.class_id
            WHERE a.image_id = ?
            ORDER BY a.created_at
        """, (image_id,)).fetchall()

    return [dict(row) for row in rows]


def update_annotation(
    annotation_id,
    class_id,
    x_min,
    y_min,
    x_max,
    y_max
):
    """
    Update an existing bounding box.

    An accepted AI box ('ai') becomes 'ai_corrected' when its
    coordinates or class change.
    """

    with get_connection() as connection:
        row = connection.execute("""
            SELECT image_id, class_id, x_min, y_min, x_max, y_max, source
            FROM annotations
            WHERE annotation_id = ?
        """, (annotation_id,)).fetchone()

    if row is None:
        raise ValueError("Annotation not found.")

    image_id = row["image_id"]

    box = _validate_box(
        image_id, x_min, y_min, x_max, y_max
    )

    old_box = (row["x_min"], row["y_min"], row["x_max"], row["y_max"])

    box_changed = any(
        abs(new - old) > COORDINATE_TOLERANCE
        for new, old in zip(box, old_box)
    )

    class_changed = int(class_id) != int(row["class_id"])

    source = row["source"]

    if source == "ai" and (box_changed or class_changed):
        source = "ai_corrected"

    with get_connection() as connection:
        cursor = connection.execute("""
            UPDATE annotations
            SET
                class_id = ?,
                x_min = ?,
                y_min = ?,
                x_max = ?,
                y_max = ?,
                source = ?,
                updated_at = ?
            WHERE annotation_id = ?
        """, (
            class_id,
            *box,
            source,
            datetime.now(timezone.utc).isoformat(),
            annotation_id
        ))

        connection.commit()

        if cursor.rowcount == 0:
            raise ValueError("Annotation not found.")


def delete_annotation(annotation_id):
    """Delete one bounding-box annotation."""

    with get_connection() as connection:
        connection.execute("""
            DELETE FROM annotations
            WHERE annotation_id = ?
        """, (annotation_id,))

        connection.commit()

def sync_all_annotation_statuses():
    """
    Keep image status in line with its annotations.

    Pending      no boxes yet
    In Progress  at least one box
    Completed    set only by the user, never changed here
    """

    with get_connection() as connection:
        connection.execute("""
            UPDATE images
            SET annotation_status = CASE
                WHEN EXISTS (
                    SELECT 1 FROM annotations a
                    WHERE a.image_id = images.image_id
                ) THEN 'In Progress'
                ELSE 'Pending'
            END
            WHERE annotation_status IS NULL
               OR annotation_status != 'Completed'
        """)

        connection.commit()


def set_image_completed(image_id, completed):
    """Mark an image as fully annotated, or reopen it."""

    with get_connection() as connection:
        cursor = connection.execute(
            "UPDATE images SET annotation_status = ? WHERE image_id = ?",
            ("Completed" if completed else "In Progress", image_id)
        )

        connection.commit()

        if cursor.rowcount == 0:
            raise ValueError("Image not found.")

    if not completed:
        # Reopened images go back to Pending or In Progress.
        sync_all_annotation_statuses()


def get_images_for_class(class_id):
    """Return all images containing at least one annotation of this class."""

    with get_connection() as connection:
        rows = connection.execute("""
            SELECT DISTINCT
                i.image_id,
                i.original_name,
                i.stored_name,
                i.mime_type,
                i.width,
                i.height,
                i.file_size
            FROM images AS i
            INNER JOIN annotations AS a
                ON i.image_id = a.image_id
            WHERE a.class_id = ?
            ORDER BY i.original_name COLLATE NOCASE
        """, (class_id,)).fetchall()

    return [dict(row) for row in rows]
