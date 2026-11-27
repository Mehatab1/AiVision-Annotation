
import sqlite3
import uuid
import hashlib
import mimetypes

from io import BytesIO
from pathlib import Path
from datetime import datetime, timezone

from PIL import Image, UnidentifiedImageError

from config import (
    DATABASE_PATH,
    UPLOAD_DIR,
    THUMBNAIL_DIR,
    ALLOWED_EXTENSIONS,
    MAX_UPLOAD_MB,
    THUMBNAIL_SIZE,
)
from src.imaging import open_upright, to_rgb8


def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


# Image file formats accepted, by detected content, and the extension
# the stored copy gets. MPO is the multi-picture JPEG many phones write.
CONTENT_FORMATS = {
    "JPEG": ".jpg",
    "MPO": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "TIFF": ".tif",
    "BMP": ".bmp",
}

DEFAULT_PROJECT_NAME = "Default project"

PROJECTS_TABLE = """
    CREATE TABLE IF NOT EXISTS projects (
        project_id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL COLLATE NOCASE UNIQUE,
        description TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL
    )
"""

# {name} is filled in so the same definition can build a replacement
# table during migrations.
IMAGES_TABLE = """
    CREATE TABLE {name} (
        image_id TEXT PRIMARY KEY,
        project_id INTEGER NOT NULL
            REFERENCES projects(project_id) ON DELETE RESTRICT,
        original_name TEXT NOT NULL,
        stored_name TEXT NOT NULL,
        file_hash TEXT NOT NULL,
        mime_type TEXT,
        width INTEGER NOT NULL,
        height INTEGER NOT NULL,
        file_size INTEGER NOT NULL,
        annotation_status TEXT DEFAULT 'Pending',
        created_at TEXT NOT NULL,

        -- The same file can be used in several projects, once each.
        UNIQUE (project_id, file_hash)
    )
"""

IMAGE_COLUMNS = (
    "image_id", "original_name", "stored_name", "file_hash", "mime_type",
    "width", "height", "file_size", "annotation_status", "created_at",
)


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def _table_columns(connection, table):
    return {
        row["name"] for row in connection.execute(f"PRAGMA table_info({table})")
    }


def rebuild_table(connection, table, create_sql, copy_sql, after=(), still_needed=None):
    """
    Replace a table with a new definition, keeping its rows.

    SQLite cannot drop a UNIQUE constraint or add a NOT NULL foreign
    key in place, so this follows SQLite's documented procedure: with
    foreign keys off, create the new table, copy, drop, rename, check
    foreign keys, all in one transaction. Nothing changes on failure.

    create_sql has a {name} placeholder; copy_sql has {new} and {old}.
    still_needed(connection) is checked again once the write lock is
    held, so two app sessions starting together migrate only once.
    Returns True if the table was rebuilt.
    """

    connection.commit()
    isolation = connection.isolation_level
    connection.isolation_level = None

    try:
        connection.execute("PRAGMA foreign_keys = OFF")
        connection.execute("BEGIN IMMEDIATE")

        try:
            if still_needed is not None and not still_needed(connection):
                connection.execute("ROLLBACK")
                return False

            new = f"{table}_new"
            connection.execute(create_sql.format(name=new))
            connection.execute(copy_sql.format(new=new, old=table))
            connection.execute(f"DROP TABLE {table}")
            connection.execute(f"ALTER TABLE {new} RENAME TO {table}")

            for statement in after:
                connection.execute(statement)

            problems = connection.execute("PRAGMA foreign_key_check").fetchall()

            if problems:
                raise RuntimeError(
                    f"Migration of {table} would break {len(problems)} reference(s)."
                )

            connection.execute("COMMIT")
            return True

        except Exception:
            connection.execute("ROLLBACK")
            raise

    finally:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.isolation_level = isolation


def ensure_default_project(connection):
    """Return the oldest project's id, creating a project if there is none."""

    row = connection.execute("SELECT MIN(project_id) FROM projects").fetchone()

    if row[0] is not None:
        return row[0]

    # OR IGNORE: another session may have created it a moment ago.
    connection.execute(
        "INSERT OR IGNORE INTO projects (name, description, created_at) VALUES (?, ?, ?)",
        (DEFAULT_PROJECT_NAME, "", _now_iso()),
    )
    connection.commit()

    return connection.execute("SELECT MIN(project_id) FROM projects").fetchone()[0]


def get_default_project_id():
    with get_connection() as connection:
        return ensure_default_project(connection)


def initialize_database():
    """
    Create the projects and images tables.

    Databases from before projects existed are migrated: every image
    moves into one "Default project" and can then be re-filed. Safe to
    run repeatedly.
    """

    with get_connection() as connection:

        connection.execute(PROJECTS_TABLE)
        default_project = ensure_default_project(connection)

        exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'images'"
        ).fetchone()

        if not exists:
            connection.execute(IMAGES_TABLE.format(name="images"))

        elif "project_id" not in _table_columns(connection, "images"):
            columns = ", ".join(IMAGE_COLUMNS)

            rebuild_table(
                connection,
                "images",
                IMAGES_TABLE,
                f"INSERT INTO {{new}} (project_id, {columns}) "
                f"SELECT {int(default_project)}, {columns} FROM {{old}}",
                still_needed=lambda c: "project_id" not in _table_columns(c, "images"),
            )

        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_images_project ON images(project_id)"
        )

        connection.commit()


def save_uploaded_image(filename, file_bytes, project_id=None):
    """
    Store an uploaded image in a project (the default project if None).

    Returns (record, created). created is False when the same file is
    already in this project; the existing record is returned.
    """

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format: {extension}"
        )

    if not file_bytes:
        raise ValueError("Empty image file.")

    max_bytes = MAX_UPLOAD_MB * 1024 * 1024

    if len(file_bytes) > max_bytes:
        raise ValueError(
            f"Image exceeds {MAX_UPLOAD_MB} MB limit."
        )

    # Detect duplicate uploads using SHA-256.
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    with get_connection() as connection:

        if project_id is None:
            project_id = ensure_default_project(connection)

        project = connection.execute(
            "SELECT 1 FROM projects WHERE project_id = ?", (project_id,)
        ).fetchone()

        if project is None:
            raise ValueError("Project not found.")

        existing = connection.execute(
            "SELECT * FROM images WHERE file_hash = ? AND project_id = ?",
            (file_hash, project_id)
        ).fetchone()

        if existing:
            return dict(existing), False

    # Validate actual image content, not just extension.
    try:
        image = Image.open(BytesIO(file_bytes))

        if image.format not in CONTENT_FORMATS:
            raise ValueError("Unsupported image content.")

        image.verify()

        image = Image.open(BytesIO(file_bytes))
        image_format = image.format

        width, height = image.size

        if width <= 0 or height <= 0:
            raise ValueError("Invalid image dimensions.")

        if width * height > 100_000_000:
            raise ValueError("Image dimensions are too large.")

        # First frame, upright. Width and height are stored for the
        # upright image, which is what the canvas and the AI see.
        image = open_upright(file_bytes)
        width, height = image.size

        # 8-bit RGB, so 16-bit, greyscale and transparent images
        # get a sensible preview.
        thumbnail = to_rgb8(image)
        thumbnail.thumbnail(THUMBNAIL_SIZE)

    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("Uploaded file is not a valid image.") from error

    image_id = str(uuid.uuid4())

    # Use content-derived format for the stored extension.
    format_extension = CONTENT_FORMATS[image_format]

    stored_name = image_id + format_extension

    original_path = UPLOAD_DIR / stored_name
    thumbnail_path = THUMBNAIL_DIR / f"{image_id}.jpg"

    original_path.write_bytes(file_bytes)

    thumbnail.save(
        thumbnail_path,
        format="JPEG",
        quality=85
    )

    mime_type = mimetypes.guess_type(stored_name)[0]

    record = {
        "image_id": image_id,
        "project_id": project_id,
        "original_name": Path(filename).name,
        "stored_name": stored_name,
        "file_hash": file_hash,
        "mime_type": mime_type,
        "width": width,
        "height": height,
        "file_size": len(file_bytes),
        "annotation_status": "Pending",
        "created_at": _now_iso(),
    }

    try:
        with get_connection() as connection:

            connection.execute("""
                INSERT INTO images (
                    image_id,
                    project_id,
                    original_name,
                    stored_name,
                    file_hash,
                    mime_type,
                    width,
                    height,
                    file_size,
                    annotation_status,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, tuple(record.values()))

            connection.commit()

    except sqlite3.IntegrityError:
        original_path.unlink(missing_ok=True)
        thumbnail_path.unlink(missing_ok=True)

        with get_connection() as connection:
            existing = connection.execute(
                "SELECT * FROM images WHERE file_hash = ? AND project_id = ?",
                (file_hash, project_id)
            ).fetchone()

        if existing:
            return dict(existing), False

        raise

    return record, True


def get_all_images(project_id=None):
    """Images in one project, newest first. None lists every project."""

    query = "SELECT * FROM images"
    parameters = ()

    if project_id is not None:
        query += " WHERE project_id = ?"
        parameters = (project_id,)

    with get_connection() as connection:
        rows = connection.execute(
            query + " ORDER BY created_at DESC", parameters
        ).fetchall()

    return [dict(row) for row in rows]


def delete_image(image_id):

    with get_connection() as connection:

        record = connection.execute(
            "SELECT * FROM images WHERE image_id = ?",
            (image_id,)
        ).fetchone()

        if record is None:
            return False

        connection.execute(
            "DELETE FROM images WHERE image_id = ?",
            (image_id,)
        )

        connection.commit()

    (UPLOAD_DIR / record["stored_name"]).unlink(
        missing_ok=True
    )

    (THUMBNAIL_DIR / f"{image_id}.jpg").unlink(
        missing_ok=True
    )

    return True


def get_image_path(stored_name):

    return UPLOAD_DIR / stored_name


def get_thumbnail_path(image_id):

    return THUMBNAIL_DIR / f"{image_id}.jpg"


def update_annotation_status(image_id, status):

    allowed = ["Pending", "In Progress", "Completed"]

    if status not in allowed:
        raise ValueError("Invalid annotation status.")

    with get_connection() as connection:

        connection.execute(
            """
            UPDATE images
            SET annotation_status = ?
            WHERE image_id = ?
            """,
            (status, image_id)
        )

        connection.commit()
