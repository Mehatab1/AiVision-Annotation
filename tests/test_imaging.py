"""
Tests for image types beyond JPEG/PNG: TIFF, BMP, 16-bit, greyscale,
transparent and multi-page images.

Run from the project root:
    python -m pytest tests/test_imaging.py -v
"""

import hashlib
import zipfile

from io import BytesIO

import numpy as np
import pytest

from PIL import Image

import src.storage as storage
from src import imaging
from src.annotation import database as db
from src.export import dataset_export as ex


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATABASE_PATH", tmp_path / "test.db")
    monkeypatch.setattr(storage, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(storage, "THUMBNAIL_DIR", tmp_path / "thumbs")
    (tmp_path / "uploads").mkdir()
    (tmp_path / "thumbs").mkdir()
    storage.initialize_database()
    db.initialize_annotation_tables()
    return tmp_path


def _encode(image, fmt, **options):
    buffer = BytesIO()
    image.save(buffer, fmt, **options)
    return buffer.getvalue()


def _scan_16bit(width=64, height=48):
    """A 12-bit gradient in a 16-bit container, like many scanners and microscopes."""

    values = np.linspace(100, 4000, width * height).reshape(height, width)
    return Image.fromarray(values.astype(np.uint16))


def _upload(name, data):
    record, created = storage.save_uploaded_image(name, data)
    assert created
    return record, storage.get_image_path(record["stored_name"])


def _decode(data):
    return Image.open(BytesIO(data))


# --------------------------------------------------
# Upload
# --------------------------------------------------

@pytest.mark.parametrize("fmt, name, mime", [
    ("TIFF", "scan.tiff", "image/tiff"),
    ("BMP", "old.bmp", "image/bmp"),
])
def test_new_formats_are_accepted(workspace, fmt, name, mime):
    data = _encode(Image.new("RGB", (40, 30), (200, 10, 10)), fmt)
    record, path = _upload(name, data)

    assert (record["width"], record["height"]) == (40, 30)
    assert path.suffix == {"TIFF": ".tif", "BMP": ".bmp"}[fmt]
    assert path.read_bytes() == data  # stored unchanged
    assert record["mime_type"] in (mime, "image/x-ms-bmp")
    assert storage.get_thumbnail_path(record["image_id"]).exists()


def test_unsupported_formats_are_rejected(workspace):
    gif = _encode(Image.new("RGB", (10, 10)), "GIF")

    with pytest.raises(ValueError, match="Unsupported image format"):
        storage.save_uploaded_image("anim.gif", gif)

    # Right extension, wrong content.
    with pytest.raises(ValueError, match="Unsupported image content"):
        storage.save_uploaded_image("fake.png", gif)


def test_16bit_scan_gets_a_visible_thumbnail(workspace):
    record, _ = _upload("scan.png", _encode(_scan_16bit(), "PNG"))

    thumbnail = Image.open(storage.get_thumbnail_path(record["image_id"]))
    pixels = np.asarray(thumbnail.convert("L"))

    # Plain 8-bit conversion would clip this to white or shift it to
    # nearly black; the stretch uses the full range.
    assert pixels.min() <= 10 and pixels.max() >= 245


def test_multipage_tiff_uses_first_page(workspace):
    pages = [Image.new("L", (30, 20), 50), Image.new("L", (60, 40), 200)]
    data = _encode(pages[0], "TIFF", save_all=True, append_images=pages[1:])

    record, path = _upload("stack.tif", data)
    assert (record["width"], record["height"]) == (30, 20)

    shown = _decode(imaging.display_bytes(path)[0])
    assert shown.size == (30, 20)


def test_exif_rotated_tiff_is_stored_upright(workspace):
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    data = _encode(Image.new("RGB", (80, 20), (0, 100, 0)), "TIFF", exif=exif)

    record, path = _upload("rotated.tif", data)
    assert (record["width"], record["height"]) == (20, 80)

    assert _decode(imaging.display_bytes(path)[0]).size == (20, 80)
    assert imaging.detector_input(path).shape == (80, 20, 3)


# --------------------------------------------------
# Display and detector input
# --------------------------------------------------

def test_browser_formats_are_passed_through(workspace):
    data = _encode(Image.new("RGB", (40, 30), (1, 2, 3)), "JPEG")
    _, path = _upload("photo.jpg", data)

    shown, mime = imaging.display_bytes(path, "image/jpeg")
    assert (shown, mime) == (data, "image/jpeg")

    # The detector reads ordinary files itself, as before.
    assert imaging.detector_input(path) == str(path)


def test_tiff_and_16bit_are_converted_for_display_and_ai(workspace):
    _, tiff_path = _upload("scan.tif", _encode(_scan_16bit(), "TIFF"))

    shown, mime = imaging.display_bytes(tiff_path, "image/tiff")
    picture = _decode(shown)
    assert mime == "image/png"
    assert (picture.mode, picture.size) == ("RGB", (64, 48))

    array = imaging.detector_input(tiff_path)
    assert array.dtype == np.uint8 and array.shape == (48, 64, 3)
    assert array.min() <= 10 and array.max() >= 245
    assert array.flags["C_CONTIGUOUS"]


def test_transparent_png_is_flattened_on_white(workspace):
    image = Image.new("RGBA", (10, 10), (255, 0, 0, 0))
    image.putpixel((0, 0), (0, 0, 255, 255))
    _, path = _upload("logo.png", _encode(image, "PNG"))

    array = imaging.detector_input(path)  # BGR
    assert tuple(array[0, 0]) == (255, 0, 0)  # opaque blue pixel
    assert tuple(array[5, 5]) == (255, 255, 255)  # transparent -> white


def test_greyscale_becomes_three_channels():
    grey = Image.new("L", (5, 4), 77)
    rgb = imaging.to_rgb8(grey)
    assert rgb.mode == "RGB" and rgb.getpixel((0, 0)) == (77, 77, 77)


def test_float_images_with_nan_and_flat_images():
    values = np.full((4, 6), 3.5, dtype=np.float32)
    values[0, 0] = np.nan
    rgb = imaging.to_rgb8(Image.fromarray(values, mode="F"))
    assert rgb.mode == "RGB" and rgb.size == (6, 4)

    flat16 = Image.fromarray(np.full((4, 4), 1000, dtype=np.uint16))
    assert imaging.to_rgb8(flat16).getpixel((1, 1)) == (0, 0, 0)


# --------------------------------------------------
# Export keeps the original files
# --------------------------------------------------

def test_export_keeps_original_tiff(workspace):
    data = _encode(_scan_16bit(), "TIFF")
    record, _ = _upload("scan.tif", data)

    label = db.add_class("cell")
    db.create_annotation(record["image_id"], label, 1, 1, 20, 20)
    db.set_image_completed(record["image_id"], True)

    zip_path, summary = ex.export_dataset("completed", out_dir=workspace / "out")

    with zipfile.ZipFile(zip_path) as archive:
        exported = archive.read(f"{summary['name']}/images/scan.tif")

    assert hashlib.sha256(exported).digest() == hashlib.sha256(data).digest()
