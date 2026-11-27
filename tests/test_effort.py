"""
Tests for timed annotation sessions and the effort comparison.

Run from the project root:
    python -m pytest tests/test_effort.py -v
"""

import uuid

from datetime import datetime, timedelta, timezone

import pytest

import src.storage as storage
from src.annotation import database as db
from src.effort import sessions as es
from src.effort.report import headline, render_report


T0 = datetime(2026, 11, 27, 10, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATABASE_PATH", tmp_path / "test.db")
    storage.initialize_database()
    db.initialize_annotation_tables()
    es.initialize_session_table()
    return tmp_path


def _image(name="img.jpg"):
    image_id = str(uuid.uuid4())

    with storage.get_connection() as connection:
        connection.execute(
            """
            INSERT INTO images (image_id, project_id, original_name, stored_name, file_hash,
                                mime_type, width, height, file_size, annotation_status, created_at)
            VALUES (?, (SELECT MIN(project_id) FROM projects),
                    ?, ?, ?, 'image/jpeg', 640, 480, 1, 'Pending', ?)
            """,
            (image_id, name, f"{image_id}.jpg", uuid.uuid4().hex, T0.isoformat()),
        )

    return image_id


# --------------------------------------------------
# Recording sessions
# --------------------------------------------------

def test_session_records_time_and_box_sources(temp_db):
    image = _image()
    cat = db.add_class("cat")

    session_id = es.start_session(image, "ai_assisted", now=T0)
    es.add_suggestions_offered(session_id, 3)

    db.create_annotation(image, cat, 0, 0, 10, 10, source="ai", confidence=0.9, model_name="yolo11n")
    db.create_annotation(image, cat, 20, 20, 40, 40, source="ai_corrected", confidence=0.5, model_name="yolo11n")
    db.create_annotation(image, cat, 50, 50, 60, 60)

    finished = es.finish_session(session_id, now=T0 + timedelta(seconds=42))

    assert finished["duration_seconds"] == pytest.approx(42)
    assert finished["boxes_total"] == 3
    assert (finished["boxes_manual"], finished["boxes_ai"], finished["boxes_ai_corrected"]) == (1, 1, 1)
    assert finished["suggestions_offered"] == 3
    assert es.get_open_session(image) is None


def test_start_requires_empty_image(temp_db):
    image = _image()
    db.create_annotation(image, db.add_class("cat"), 0, 0, 10, 10)

    with pytest.raises(ValueError):
        es.start_session(image, "manual")


def test_start_is_idempotent_and_cancel_removes(temp_db):
    image = _image()

    first = es.start_session(image, "manual")
    assert es.start_session(image, "manual") == first

    es.cancel_session(first)
    assert es.get_open_session(image) is None
    assert es.list_sessions(finished_only=False) == []


def test_invalid_mode_rejected(temp_db):
    with pytest.raises(ValueError):
        es.start_session(_image(), "robot")


def test_finishing_twice_keeps_first_result(temp_db):
    image = _image()
    session_id = es.start_session(image, "manual", now=T0)

    es.finish_session(session_id, now=T0 + timedelta(seconds=10))
    again = es.finish_session(session_id, now=T0 + timedelta(seconds=99))

    assert again["duration_seconds"] == pytest.approx(10)


# --------------------------------------------------
# Comparison
# --------------------------------------------------

def _session(mode, seconds, boxes, ai=0, corrected=0, offered=0):
    return {
        "mode": mode, "ended_at": "x", "duration_seconds": seconds, "boxes_total": boxes,
        "boxes_manual": boxes - ai - corrected, "boxes_ai": ai, "boxes_ai_corrected": corrected,
        "suggestions_offered": offered, "original_name": f"{mode}.jpg",
    }


def test_summary_compares_seconds_per_box():
    sessions = [
        _session("manual", 60, 4), _session("manual", 40, 4),            # 100 s / 8 boxes
        _session("ai_assisted", 20, 4, ai=3, offered=5),
        _session("ai_assisted", 30, 4, ai=2, corrected=1, offered=4),    # 50 s / 8 boxes
    ]
    summary = es.summarize_sessions(sessions)

    assert summary["modes"]["manual"]["seconds_per_box"] == pytest.approx(12.5)
    assert summary["modes"]["ai_assisted"]["seconds_per_box"] == pytest.approx(6.25)
    assert summary["comparison"]["change_in_seconds_per_box"] == pytest.approx(-0.5)

    assisted = summary["modes"]["ai_assisted"]
    assert (assisted["accepted_unchanged"], assisted["accepted_after_correction"]) == (5, 1)
    assert assisted["not_used"] == 3
    assert assisted["share_of_boxes_from_ai"] == pytest.approx(6 / 8)

    low, high = summary["comparison"]["ci95_change_in_seconds_per_box"]
    assert low <= -0.5 <= high
    assert summary["comparison"]["enough_data"] is False

    assert "50% less time per box" in headline(summary)


def test_summary_without_both_modes():
    summary = es.summarize_sessions([_session("manual", 30, 3)])

    assert summary["comparison"]["change_in_seconds_per_box"] is None
    assert "Record at least one" in headline(summary)


def test_report_lists_sessions():
    sessions = [_session("manual", 30, 3), _session("ai_assisted", 12, 3, ai=3, offered=3)]
    text = render_report(sessions, es.summarize_sessions(sessions), created=T0)

    assert "# Effort: manual vs AI-assisted annotation" in text
    assert "| manual.jpg | Manual | 30.0 | 3 |" in text
    assert "## Limitations" in text
