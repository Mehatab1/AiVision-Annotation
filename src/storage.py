
import sqlite3
import uuid
import hashlib
import mimetypes

from io import BytesIO
from pathlib import Path
from datetime import datetime, timezone

from PIL import Image, ImageOps, UnidentifiedImageError

from config import (
    DATABASE_PATH,
    UPLOAD_DIR,
    THUMBNAIL_DIR,
    ALLOWED_EXTENSIONS,
    MAX_UPLOAD_MB,
    THUMBNAIL_SIZE,
)


def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS images (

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

            )
        """)

        connection.commit()


def save_uploaded_image(filename, file_bytes):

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

        existing = connection.execute(
            "SELECT * FROM images WHERE file_hash = ?",
            (file_hash,)
        ).fetchone()

        if existing:
            return dict(existing), False

    # Validate actual image content, not just extension.
    try:
        image = Image.open(BytesIO(file_bytes))

        if image.format not in ["JPEG", "PNG", "WEBP"]:
            raise ValueError("Unsupported image content.")

        image.verify()

        image = Image.open(BytesIO(file_bytes))
        image_format = image.format
        image = ImageOps.exif_transpose(image)

        width, height = image.size

        if width <= 0 or height <= 0:
            raise ValueError("Invalid image dimensions.")

        if width * height > 100_000_000:
            raise ValueError("Image dimensions are too large.")

        thumbnail = image.copy()
        thumbnail.thumbnail(THUMBNAIL_SIZE)

        if thumbnail.mode not in ["RGB", "L"]:
            thumbnail = thumbnail.convert("RGB")

    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("Uploaded file is not a valid image.") from error

    image_id = str(uuid.uuid4())

    # Use content-derived format for the stored extension.
    format_extension = {
        "JPEG": ".jpg",
        "PNG": ".png",
        "WEBP": ".webp",
    }[image_format]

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
        "original_name": Path(filename).name,
        "stored_name": stored_name,
        "file_hash": file_hash,
        "mime_type": mime_type,
        "width": width,
        "height": height,
        "file_size": len(file_bytes),
        "annotation_status": "Pending",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    try:
        with get_connection() as connection:

            connection.execute("""
                INSERT INTO images (
                    image_id,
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
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, tuple(record.values()))

            connection.commit()

    except sqlite3.IntegrityError:
        original_path.unlink(missing_ok=True)
        thumbnail_path.unlink(missing_ok=True)

        with get_connection() as connection:
            existing = connection.execute(
                "SELECT * FROM images WHERE file_hash = ?",
                (file_hash,)
            ).fetchone()

        if existing:
            return dict(existing), False

        raise

    return record, True


def get_all_images():

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT *
            FROM images
            ORDER BY created_at DESC
        """).fetchall()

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
