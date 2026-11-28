"""
Checks of the YOLOE wrapper with the real model. Skipped unless
Ultralytics, CLIP (see requirements.txt) and the model files are
installed:

    python scripts/download_models.py
    python -m pytest tests/test_open_vocab.py -v

How well it finds objects is measured by scripts/evaluate.py; these
tests only check the plumbing: shapes, caching, class switching and
that results come back in the caller's prompt order.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ultralytics")
# YOLOE's text encoder needs CLIP's tokenizer. Without it, Ultralytics
# would try to pip-install CLIP while the tests are being collected.
pytest.importorskip("clip", reason="CLIP not installed (pip install -r requirements.txt)")

from PIL import Image  # noqa: E402

from config import MODELS_DIR, OPEN_VOCAB_WEIGHTS  # noqa: E402

if not (MODELS_DIR / OPEN_VOCAB_WEIGHTS).exists() or not (MODELS_DIR / "mobileclip2_b.ts").exists():
    pytest.skip("YOLOE model files not downloaded", allow_module_level=True)

from src.ai_detection.open_vocab import OpenVocabDetector  # noqa: E402


@pytest.fixture(scope="module")
def detector():
    return OpenVocabDetector()


@pytest.fixture
def picture(tmp_path):
    """A simple scene: a red disc and a blue square on grey."""

    array = np.full((240, 320, 3), 128, dtype=np.uint8)
    yy, xx = np.mgrid[:240, :320]
    array[(yy - 80) ** 2 + (xx - 80) ** 2 < 40 ** 2] = (220, 30, 30)
    array[150:220, 200:280] = (30, 30, 220)

    path = tmp_path / "scene.png"
    Image.fromarray(array).save(path)
    return path


def test_text_embeddings_are_cached_and_ordered(detector):
    first = detector.text_embeddings(["red circle", "blue square"])
    again = detector.text_embeddings(["blue square", "red circle"])

    assert first.shape[:2] == (1, 2)
    assert np.allclose(first[0, 0].cpu().numpy(), again[0, 1].cpu().numpy())


def test_detect_text_reports_prompt_indices(detector, picture):
    output = detector.detect_text(picture, ["red circle", "blue square"], confidence=0.01)

    assert (output["image_width"], output["image_height"]) == (320, 240)
    assert output["count"] == len(output["predictions"])

    for prediction in output["predictions"]:
        assert prediction["prompt_index"] in (0, 1)
        assert 0 <= prediction["x_min"] < prediction["x_max"] <= 320
        assert 0 <= prediction["y_min"] < prediction["y_max"] <= 240


def test_example_boxes_find_the_same_kind_of_object(detector, picture):
    examples = [("scene:v1", picture, [(5, (40, 40, 120, 120)), (9, (200, 150, 280, 220))])]

    embeddings = detector.example_embeddings(examples, [9, 5])
    assert embeddings.shape[:2] == (1, 2)
    assert np.allclose(embeddings.norm(dim=-1).cpu().numpy(), 1.0, atol=1e-4)

    output = detector.detect_examples(
        picture, examples, [5, 9], ["disc", "square"], confidence=0.05
    )
    found = {p["prompt_index"] for p in output["predictions"]}
    assert found <= {0, 1}


def test_missing_examples_and_prompts_are_refused(detector, picture):
    with pytest.raises(ValueError):
        detector.detect_text(picture, [])

    with pytest.raises(ValueError):
        detector.example_embeddings([("scene:v2", Path(picture), [(1, (0, 0, 10, 10))])], [1, 2])
