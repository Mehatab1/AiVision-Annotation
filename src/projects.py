"""
Projects: each one has its own images, labels, exports and timed
sessions. Nothing about a project's content is fixed in code; users
create projects and their label sets in the app.
"""

import re
import sqlite3

from datetime import datetime, timezone

from src.storage import ensure_default_project, get_connection


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def _clean_name(name):
    name = " ".join(str(name or "").split())

    if not name:
        raise ValueError("Project name cannot be empty.")

    if len(name) > 80:
        raise ValueError("Project name is too long (80 characters at most).")

    return name


def parse_label_lines(text):
    """
    Labels typed one per line, optionally with an AI description:

        RBC: red blood cell
        Platelet

    Returns [(name, prompt or None)], skipping blank lines and repeats.
    """

    labels = []
    seen = set()

    for line in str(text or "").splitlines():
        name, _, prompt = line.partition(":")
        name = " ".join(name.split())
        prompt = " ".join(prompt.split()) or None

        if not name or name.lower() in seen:
            continue

        seen.add(name.lower())
        labels.append((name, prompt))

    return labels


def create_project(name, description="", labels=()):
    """
    Create a project, optionally with its first labels as
    [(name, prompt)] pairs. Returns the new project_id.
    """

    name = _clean_name(name)

    with get_connection() as connection:
        try:
            cursor = connection.execute(
                "INSERT INTO projects (name, description, created_at) VALUES (?, ?, ?)",
                (name, (description or "").strip(), _now_iso()),
            )

        except sqlite3.IntegrityError:
            raise ValueError(f"A project called '{name}' already exists.")

        project_id = cursor.lastrowid
        created = _now_iso()

        for label, prompt in labels:
            connection.execute(
                "INSERT OR IGNORE INTO annotation_classes "
                "(project_id, name, prompt, created_at) VALUES (?, ?, ?, ?)",
                (project_id, label, prompt, created),
            )

        connection.commit()

    return project_id


def list_projects():
    """All projects, oldest first, with image, label and box counts."""

    with get_connection() as connection:
        ensure_default_project(connection)

        rows = connection.execute("""
            SELECT
                p.project_id,
                p.name,
                p.description,
                p.created_at,
                (SELECT COUNT(*) FROM images i
                  WHERE i.project_id = p.project_id) AS images,
                (SELECT COUNT(*) FROM images i
                  WHERE i.project_id = p.project_id
                    AND i.annotation_status = 'Completed') AS completed,
                (SELECT COUNT(*) FROM annotation_classes c
                  WHERE c.project_id = p.project_id) AS labels,
                (SELECT COUNT(*) FROM annotations a
                  JOIN images i ON i.image_id = a.image_id
                  WHERE i.project_id = p.project_id) AS boxes
            FROM projects p
            ORDER BY p.project_id
        """).fetchall()

    return [dict(row) for row in rows]


def get_project(project_id):
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM projects WHERE project_id = ?", (project_id,)
        ).fetchone()

    return dict(row) if row else None


def find_project(name):
    """A project by name, ignoring case, or None."""

    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM projects WHERE name = ?", (_clean_name(name),)
        ).fetchone()

    return dict(row) if row else None


def update_project(project_id, name=None, description=None):
    if get_project(project_id) is None:
        raise ValueError("Project not found.")

    with get_connection() as connection:
        try:
            if name is not None:
                connection.execute(
                    "UPDATE projects SET name = ? WHERE project_id = ?",
                    (_clean_name(name), project_id),
                )

            if description is not None:
                connection.execute(
                    "UPDATE projects SET description = ? WHERE project_id = ?",
                    (description.strip(), project_id),
                )

            connection.commit()

        except sqlite3.IntegrityError:
            raise ValueError(f"A project called '{_clean_name(name)}' already exists.")


def delete_project(project_id):
    """
    Delete an empty project and its labels. Projects that still hold
    images are refused, so no annotation work is lost by accident.
    The last remaining project cannot be deleted.
    """

    with get_connection() as connection:
        images = connection.execute(
            "SELECT COUNT(*) FROM images WHERE project_id = ?", (project_id,)
        ).fetchone()[0]

        if images:
            raise ValueError(
                f"This project still has {images} image(s). Delete them first."
            )

        remaining = connection.execute("SELECT COUNT(*) FROM projects").fetchone()[0]

        if remaining <= 1:
            raise ValueError("You need at least one project.")

        cursor = connection.execute(
            "DELETE FROM projects WHERE project_id = ?", (project_id,)
        )
        connection.commit()

    if cursor.rowcount == 0:
        raise ValueError("Project not found.")


def project_slug(name):
    """A file-name-safe version of a project name."""

    slug = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()
    return slug or "project"
