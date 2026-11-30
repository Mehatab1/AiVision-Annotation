
import json
import math
import sqlite3
import uuid

from datetime import datetime, timezone

from src.storage import (
    PROJECTS_TABLE,
    ensure_default_project,
    get_connection,
    rebuild_table,
)


# Where a saved box came from:
#   manual       - drawn by the user
#   ai           - AI prediction accepted without changes
#   ai_corrected - AI prediction whose box or class the user changed
ANNOTATION_SOURCES = ("manual", "ai", "ai_corrected")

# Coordinate changes smaller than this (in pixels) are ignored.
COORDINATE_TOLERANCE = 0.01

# An outline needs at least three points; more than this is surely an error.
MAX_POLYGON_POINTS = 1000

# Labels ("classes") belong to one project. Names are unique within a
# project, ignoring case. prompt is an optional description the AI can
# search for, e.g. "red blood cell" for a label "RBC".
CLASSES_TABLE = """
    CREATE TABLE {name} (
        class_id INTEGER PRIMARY KEY AUTOINCREMENT,
        project_id INTEGER NOT NULL
            REFERENCES projects(project_id) ON DELETE CASCADE,
        name TEXT NOT NULL COLLATE NOCASE,
        prompt TEXT,
        created_at TEXT NOT NULL,
        UNIQUE (project_id, name)
    )
"""


def _table_exists(connection, table):
    return connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
    ).fetchone() is not None


def _migrate_classes_to_projects(connection):
    """
    Labels from before projects existed move into the default project.
    Their class_id stays the same, so saved boxes keep their label.
    """

    def needs_migration(connection):
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(annotation_classes)")
        }
        return "project_id" not in columns

    if not needs_migration(connection):
        return

    default_project = ensure_default_project(connection)

    rebuild_table(
        connection,
        "annotation_classes",
        CLASSES_TABLE,
        "INSERT INTO {new} (class_id, project_id, name, prompt, created_at) "
        f"SELECT class_id, {int(default_project)}, name, NULL, created_at FROM {{old}}",
        still_needed=needs_migration,
    )


def initialize_annotation_tables():
    """Create annotation and label tables, migrating older databases."""

    with get_connection() as connection:

        connection.execute(PROJECTS_TABLE)

        if _table_exists(connection, "annotation_classes"):
            _migrate_classes_to_projects(connection)
        else:
            connection.execute(CLASSES_TABLE.format(name="annotation_classes"))

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_classes_project
            ON annotation_classes(project_id)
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
    Add AI provenance and polygon columns to databases created before
    they existed.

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
        # Optional outline drawn by the user, JSON [[x, y], ...] in pixels.
        # The box columns always hold its bounding box.
        "polygon": "TEXT",
    }

    for name, definition in new_columns.items():
        if name not in existing:
            connection.execute(
                f"ALTER TABLE annotations ADD COLUMN {name} {definition}"
            )


def _project_or_default(connection, project_id):
    if project_id is None:
        return ensure_default_project(connection)

    found = connection.execute(
        "SELECT 1 FROM projects WHERE project_id = ?", (project_id,)
    ).fetchone()

    if found is None:
        raise ValueError("Project not found.")

    return project_id


def _clean_prompt(prompt):
    if prompt is None:
        return None

    return " ".join(str(prompt).split()) or None


def add_class(name, project_id=None, prompt=None):
    """Add a label to a project (the default project if None)."""

    name = name.strip()

    if not name:
        raise ValueError("Label name cannot be empty.")

    with get_connection() as connection:
        project_id = _project_or_default(connection, project_id)

        try:
            cursor = connection.execute("""
                INSERT INTO annotation_classes (project_id, name, prompt, created_at)
                VALUES (?, ?, ?, ?)
            """, (
                project_id,
                name,
                _clean_prompt(prompt),
                datetime.now(timezone.utc).isoformat()
            ))

            connection.commit()
            return cursor.lastrowid

        except sqlite3.IntegrityError:
            raise ValueError(
                f"Label '{name}' already exists in this project."
            )


def _find_class(name, project_id):
    with get_connection() as connection:
        project_id = _project_or_default(connection, project_id)

        row = connection.execute(
            "SELECT class_id FROM annotation_classes "
            "WHERE project_id = ? AND name = ?",
            (project_id, name)
        ).fetchone()

    return row["class_id"] if row else None


def get_or_create_class(name, project_id=None):
    """
    Return the class_id for a label name in a project, creating the
    label if needed.

    Matching is case-insensitive, so 'dog' reuses an existing label
    'Dog' instead of creating a duplicate.
    """

    name = name.strip()

    if not name:
        raise ValueError("Label name cannot be empty.")

    class_id = _find_class(name, project_id)

    if class_id is not None:
        return class_id

    try:
        return add_class(name, project_id)

    except ValueError:
        # Another session created the same label in the meantime.
        class_id = _find_class(name, project_id)

        if class_id is None:
            raise

        return class_id


def get_classes(project_id=None):
    """Labels of one project, by name. None lists every project's labels."""

    query = """
        SELECT class_id, project_id, name, prompt, created_at
        FROM annotation_classes
    """
    parameters = ()

    if project_id is not None:
        query += " WHERE project_id = ?"
        parameters = (project_id,)

    with get_connection() as connection:
        rows = connection.execute(
            query + " ORDER BY name", parameters
        ).fetchall()

    return [dict(row) for row in rows]


def count_class_usage(project_id):
    """{class_id: number of saved boxes} for a project's labels."""

    with get_connection() as connection:
        rows = connection.execute("""
            SELECT c.class_id, COUNT(a.annotation_id) AS boxes
            FROM annotation_classes c
            LEFT JOIN annotations a ON a.class_id = c.class_id
            WHERE c.project_id = ?
            GROUP BY c.class_id
        """, (project_id,)).fetchall()

    return {row["class_id"]: row["boxes"] for row in rows}


def update_class(class_id, name=None, prompt=None):
    """Rename a label and/or change its AI prompt. Boxes keep the label."""

    with get_connection() as connection:
        row = connection.execute(
            "SELECT name, prompt FROM annotation_classes WHERE class_id = ?",
            (class_id,)
        ).fetchone()

        if row is None:
            raise ValueError("Label not found.")

        new_name = row["name"] if name is None else name.strip()

        if not new_name:
            raise ValueError("Label name cannot be empty.")

        new_prompt = row["prompt"] if prompt is None else _clean_prompt(prompt)

        try:
            connection.execute(
                "UPDATE annotation_classes SET name = ?, prompt = ? WHERE class_id = ?",
                (new_name, new_prompt, class_id)
            )
            connection.commit()

        except sqlite3.IntegrityError:
            raise ValueError(
                f"Label '{new_name}' already exists in this project."
            )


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
                "This label is used by saved boxes. Delete or relabel them first."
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


def _validate_class_for_image(image_id, class_id):
    """A box can only use a label from its image's project."""

    with get_connection() as connection:
        row = connection.execute("""
            SELECT i.project_id AS image_project, c.project_id AS class_project
            FROM images i, annotation_classes c
            WHERE i.image_id = ? AND c.class_id = ?
        """, (image_id, class_id)).fetchone()

    if row is None:
        raise ValueError("Image or label not found.")

    if row["image_project"] != row["class_project"]:
        raise ValueError("This label belongs to a different project.")


def clean_polygon(points):
    """
    Check an outline and return it as [[x, y], ...] rounded to 0.01 px.
    Raises ValueError for fewer than three points or invalid numbers.
    """

    if not isinstance(points, (list, tuple)):
        raise ValueError("A polygon must be a list of points.")

    if not 3 <= len(points) <= MAX_POLYGON_POINTS:
        raise ValueError(f"A polygon needs 3 to {MAX_POLYGON_POINTS} points.")

    cleaned = []

    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("Each polygon point must be [x, y].")

        x, y = float(point[0]), float(point[1])

        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Polygon points must be finite numbers.")

        cleaned.append([round(x, 2), round(y, 2)])

    return cleaned


def polygon_bounds(points):
    """(x_min, y_min, x_max, y_max) of an outline."""

    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    return min(xs), min(ys), max(xs), max(ys)


def polygon_area(points):
    """Area enclosed by an outline (shoelace formula)."""

    total = 0.0

    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        total += x1 * y2 - x2 * y1

    return abs(total) / 2


def _load_polygon(row):
    """Row dict with its polygon column decoded (None for plain boxes)."""

    if row.get("polygon"):
        row["polygon"] = json.loads(row["polygon"])
    else:
        row["polygon"] = None
    return row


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
    model_name=None,
    polygon=None
):
    """
    Save a new bounding-box annotation.

    For accepted AI predictions pass source='ai' (or 'ai_corrected'
    if the user edited the box before saving), plus the model
    confidence and model name. For an outline pass polygon as
    [[x, y], ...]; the box is then its bounding box.
    """

    polygon_text = None

    if polygon is not None:
        polygon = clean_polygon(polygon)
        x_min, y_min, x_max, y_max = polygon_bounds(polygon)
        polygon_text = json.dumps(polygon)

    box = _validate_box(
        image_id, x_min, y_min, x_max, y_max
    )

    source, confidence, model_name = _validate_provenance(
        source, confidence, model_name
    )

    _validate_class_for_image(image_id, class_id)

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
                polygon,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            annotation_id,
            image_id,
            class_id,
            *box,
            source,
            confidence,
            model_name,
            polygon_text,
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
                a.polygon,
                a.created_at,
                a.updated_at
            FROM annotations a
            JOIN annotation_classes c
                ON a.class_id = c.class_id
            WHERE a.image_id = ?
            ORDER BY a.created_at
        """, (image_id,)).fetchall()

    return [_load_polygon(dict(row)) for row in rows]


def update_annotation(
    annotation_id,
    class_id,
    x_min,
    y_min,
    x_max,
    y_max,
    polygon=None
):
    """
    Update an existing bounding box.

    An accepted AI box ('ai') becomes 'ai_corrected' when its
    coordinates or class change. polygon=None keeps the stored outline
    (if any); a new outline replaces it and sets the box to its bounds.
    """

    with get_connection() as connection:
        row = connection.execute("""
            SELECT image_id, class_id, x_min, y_min, x_max, y_max, source, polygon
            FROM annotations
            WHERE annotation_id = ?
        """, (annotation_id,)).fetchone()

    if row is None:
        raise ValueError("Annotation not found.")

    image_id = row["image_id"]
    polygon_text = row["polygon"]

    if polygon is not None:
        polygon = clean_polygon(polygon)
        x_min, y_min, x_max, y_max = polygon_bounds(polygon)
        polygon_text = json.dumps(polygon)

    box = _validate_box(
        image_id, x_min, y_min, x_max, y_max
    )

    old_box = (row["x_min"], row["y_min"], row["x_max"], row["y_max"])

    box_changed = any(
        abs(new - old) > COORDINATE_TOLERANCE
        for new, old in zip(box, old_box)
    )

    class_changed = int(class_id) != int(row["class_id"])

    if class_changed:
        _validate_class_for_image(image_id, class_id)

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
                polygon = ?,
                updated_at = ?
            WHERE annotation_id = ?
        """, (
            class_id,
            *box,
            source,
            polygon_text,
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


def get_project_annotations(project_id):
    """Every saved box of a project with its image's file and label name."""

    with get_connection() as connection:
        rows = connection.execute("""
            SELECT
                a.annotation_id,
                a.image_id,
                i.stored_name,
                a.class_id,
                c.name AS class_name,
                a.x_min,
                a.y_min,
                a.x_max,
                a.y_max,
                a.updated_at
            FROM annotations a
            JOIN images i ON i.image_id = a.image_id
            JOIN annotation_classes c ON c.class_id = a.class_id
            WHERE i.project_id = ?
            ORDER BY i.created_at, a.created_at
        """, (project_id,)).fetchall()

    return [dict(row) for row in rows]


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
