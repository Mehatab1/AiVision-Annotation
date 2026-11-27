"""
Timed annotation sessions: manual versus AI-assisted.

A session times one image from "Start" to "Mark image as completed".
Sessions start only on images without boxes, so the time covers the
whole job. In manual sessions the AI button is disabled.

At the end the session records how many boxes the image has and where
they came from (manual / ai / ai_corrected), plus how many AI
suggestions were offered. summarize_sessions() compares the two modes.
"""

import random
import statistics
import uuid

from datetime import datetime, timezone

from src.storage import get_connection


MODES = ("manual", "ai_assisted")


def initialize_session_table():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS annotation_sessions (
                session_id TEXT PRIMARY KEY,
                image_id TEXT NOT NULL,
                mode TEXT NOT NULL,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                duration_seconds REAL,
                boxes_total INTEGER,
                boxes_manual INTEGER,
                boxes_ai INTEGER,
                boxes_ai_corrected INTEGER,
                suggestions_offered INTEGER NOT NULL DEFAULT 0,

                FOREIGN KEY (image_id)
                    REFERENCES images(image_id)
                    ON DELETE CASCADE,

                CHECK (mode IN ('manual', 'ai_assisted'))
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_sessions_image
            ON annotation_sessions(image_id)
        """)

        connection.commit()


def _now():
    return datetime.now(timezone.utc)


def get_open_session(image_id):
    """The unfinished session for an image, or None."""

    with get_connection() as connection:
        row = connection.execute("""
            SELECT * FROM annotation_sessions
            WHERE image_id = ? AND ended_at IS NULL
            ORDER BY started_at DESC
            LIMIT 1
        """, (image_id,)).fetchone()

    return dict(row) if row else None


def start_session(image_id, mode, now=None):
    """Start timing an image. The image must have no boxes yet."""

    if mode not in MODES:
        raise ValueError(f"Mode must be one of {MODES}.")

    existing = get_open_session(image_id)

    if existing:
        return existing["session_id"]

    with get_connection() as connection:
        boxes = connection.execute(
            "SELECT COUNT(*) FROM annotations WHERE image_id = ?", (image_id,)
        ).fetchone()[0]

        if boxes:
            raise ValueError(
                "Timed sessions start on images without boxes, so the time "
                "covers the whole job. Pick a Pending image."
            )

        session_id = str(uuid.uuid4())

        connection.execute("""
            INSERT INTO annotation_sessions (session_id, image_id, mode, started_at)
            VALUES (?, ?, ?, ?)
        """, (session_id, image_id, mode, (now or _now()).isoformat()))

        connection.commit()

    return session_id


def add_suggestions_offered(session_id, count):
    with get_connection() as connection:
        connection.execute("""
            UPDATE annotation_sessions
            SET suggestions_offered = suggestions_offered + ?
            WHERE session_id = ? AND ended_at IS NULL
        """, (int(count), session_id))

        connection.commit()


def cancel_session(session_id):
    with get_connection() as connection:
        connection.execute(
            "DELETE FROM annotation_sessions WHERE session_id = ? AND ended_at IS NULL",
            (session_id,),
        )

        connection.commit()


def finish_session(session_id, now=None):
    """Stop the clock and record the boxes the image ended up with."""

    now = now or _now()

    with get_connection() as connection:
        session = connection.execute(
            "SELECT * FROM annotation_sessions WHERE session_id = ?", (session_id,)
        ).fetchone()

        if session is None:
            raise ValueError("Session not found.")

        if session["ended_at"] is not None:
            return dict(session)

        counts = dict(connection.execute("""
            SELECT source, COUNT(*) FROM annotations
            WHERE image_id = ?
            GROUP BY source
        """, (session["image_id"],)).fetchall())

        started = datetime.fromisoformat(session["started_at"])
        duration = max(0.0, (now - started).total_seconds())

        connection.execute("""
            UPDATE annotation_sessions
            SET ended_at = ?,
                duration_seconds = ?,
                boxes_total = ?,
                boxes_manual = ?,
                boxes_ai = ?,
                boxes_ai_corrected = ?
            WHERE session_id = ?
        """, (
            now.isoformat(),
            duration,
            sum(counts.values()),
            counts.get("manual", 0),
            counts.get("ai", 0),
            counts.get("ai_corrected", 0),
            session_id,
        ))

        connection.commit()

    return get_session(session_id)


def get_session(session_id):
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM annotation_sessions WHERE session_id = ?", (session_id,)
        ).fetchone()

    return dict(row) if row else None


def list_sessions(finished_only=True, project_id=None):
    """Sessions with their image name. project_id None lists every project."""

    query = """
        SELECT s.*, i.original_name, i.project_id
        FROM annotation_sessions s
        JOIN images i ON i.image_id = s.image_id
    """

    conditions = []
    parameters = []

    if finished_only:
        conditions.append("s.ended_at IS NOT NULL")

    if project_id is not None:
        conditions.append("i.project_id = ?")
        parameters.append(project_id)

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    with get_connection() as connection:
        rows = connection.execute(
            query + " ORDER BY s.started_at", parameters
        ).fetchall()

    return [dict(row) for row in rows]


# --------------------------------------------------
# Analysis
# --------------------------------------------------

def _bootstrap_ci(manual, assisted, statistic, samples=5000, seed=0):
    """95% bootstrap interval for statistic(assisted) / statistic(manual) - 1."""

    rng = random.Random(seed)
    ratios = []

    for _ in range(samples):
        m = [rng.choice(manual) for _ in manual]
        a = [rng.choice(assisted) for _ in assisted]
        base = statistic(m)

        if base > 0:
            ratios.append(statistic(a) / base - 1)

    if not ratios:
        return None

    ratios.sort()
    return ratios[int(0.025 * len(ratios))], ratios[int(0.975 * len(ratios)) - 1]


def summarize_sessions(sessions):
    """
    Compare manual and AI-assisted sessions.

    The main measure is seconds per box, because images differ in how
    many objects they contain. "change" is (AI-assisted / manual) - 1:
    -0.40 means AI-assisted annotation took 40% less time per box.
    """

    by_mode = {mode: [s for s in sessions if s["mode"] == mode and s["ended_at"]] for mode in MODES}

    def per_box(session):
        return session["duration_seconds"] / session["boxes_total"] if session["boxes_total"] else None

    modes = {}

    for mode, items in by_mode.items():
        durations = [s["duration_seconds"] for s in items]
        rates = [r for r in (per_box(s) for s in items) if r is not None]
        boxes = sum(s["boxes_total"] for s in items)

        modes[mode] = {
            "sessions": len(items),
            "boxes": boxes,
            "total_seconds": sum(durations),
            "mean_seconds_per_image": statistics.mean(durations) if durations else None,
            "median_seconds_per_image": statistics.median(durations) if durations else None,
            "seconds_per_box": sum(durations) / boxes if boxes else None,
            "median_seconds_per_box": statistics.median(rates) if rates else None,
            "boxes_per_image": boxes / len(items) if items else None,
        }

    assisted = by_mode["ai_assisted"]
    offered = sum(s["suggestions_offered"] for s in assisted)
    accepted = sum(s["boxes_ai"] for s in assisted)
    corrected = sum(s["boxes_ai_corrected"] for s in assisted)
    added_manually = sum(s["boxes_manual"] for s in assisted)

    modes["ai_assisted"].update({
        "suggestions_offered": offered,
        "accepted_unchanged": accepted,
        "accepted_after_correction": corrected,
        "not_used": max(0, offered - accepted - corrected),
        "drawn_manually": added_manually,
        "share_of_boxes_from_ai": (accepted + corrected) / modes["ai_assisted"]["boxes"]
        if modes["ai_assisted"]["boxes"] else None,
    })

    manual_rate = modes["manual"]["seconds_per_box"]
    assisted_rate = modes["ai_assisted"]["seconds_per_box"]

    comparison = {
        "change_in_seconds_per_box": (assisted_rate / manual_rate - 1)
        if manual_rate and assisted_rate else None,
        "change_in_seconds_per_image": (
            modes["ai_assisted"]["mean_seconds_per_image"] / modes["manual"]["mean_seconds_per_image"] - 1
        ) if modes["manual"]["mean_seconds_per_image"] and modes["ai_assisted"]["mean_seconds_per_image"] else None,
        "ci95_change_in_seconds_per_box": None,
        "enough_data": all(modes[m]["sessions"] >= 5 for m in MODES),
    }

    manual_sessions = [s for s in by_mode["manual"] if s["boxes_total"]]
    assisted_sessions = [s for s in assisted if s["boxes_total"]]

    if len(manual_sessions) >= 2 and len(assisted_sessions) >= 2:
        def pooled_rate(items):
            boxes = sum(s["boxes_total"] for s in items)
            return sum(s["duration_seconds"] for s in items) / boxes if boxes else 0

        comparison["ci95_change_in_seconds_per_box"] = _bootstrap_ci(
            manual_sessions, assisted_sessions, pooled_rate
        )

    return {"modes": modes, "comparison": comparison}
