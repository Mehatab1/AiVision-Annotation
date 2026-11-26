
import math
import sqlite3
import uuid

from datetime import datetime, timezone

from src.storage import get_connection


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

        connection.commit()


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
    y_max
):
    """Save a new bounding-box annotation."""

    box = _validate_box(
        image_id, x_min, y_min, x_max, y_max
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
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            annotation_id,
            image_id,
            class_id,
            *box,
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
    """Update an existing bounding box."""

    with get_connection() as connection:
        row = connection.execute("""
            SELECT image_id
            FROM annotations
            WHERE annotation_id = ?
        """, (annotation_id,)).fetchone()

    if row is None:
        raise ValueError("Annotation not found.")

    image_id = row["image_id"]

    box = _validate_box(
        image_id, x_min, y_min, x_max, y_max
    )

    with get_connection() as connection:
        cursor = connection.execute("""
            UPDATE annotations
            SET
                class_id = ?,
                x_min = ?,
                y_min = ?,
                x_max = ?,
                y_max = ?,
                updated_at = ?
            WHERE annotation_id = ?
        """, (
            class_id,
            *box,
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
