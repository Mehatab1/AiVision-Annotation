"""
Turn any supported image into something a browser and the AI can use.

Uploads are stored unchanged. Medical scans, microscopy and scanned
documents often arrive as TIFF, 16-bit or greyscale files, which
browsers cannot show and detectors read badly (a 12-bit scan read as
8-bit is almost black). These helpers make an 8-bit RGB copy for
display and AI, with EXIF rotation applied so pixel coordinates match
the stored width and height.

High bit depth images are contrast-stretched between the 0.5th and
99.5th percentile. That is for viewing only; exports keep the
original file.
"""

from io import BytesIO
from pathlib import Path

import numpy as np

from PIL import Image, ImageOps


# Formats a browser can show as they are.
BROWSER_FORMATS = {"JPEG", "MPO", "PNG", "WEBP", "BMP"}

# 8-bit modes a browser shows correctly.
BROWSER_MODES = {"1", "L", "LA", "P", "PA", "RGB", "RGBA"}

HIGH_BIT_MODES = {"I", "F", "I;16", "I;16B", "I;16L", "I;16N"}

STRETCH_PERCENTILES = (0.5, 99.5)

# Transparent areas are shown and analysed on white.
BACKGROUND = (255, 255, 255)


def open_upright(source):
    """Open a path or bytes, first frame only, with EXIF rotation applied."""

    if isinstance(source, (bytes, bytearray)):
        image = Image.open(BytesIO(source))
    else:
        image = Image.open(Path(source))

    image.seek(0)
    image.load()

    return ImageOps.exif_transpose(image)


def frame_count(image):
    return getattr(image, "n_frames", 1)


def _stretch_to_8bit(image):
    values = np.asarray(image, dtype=np.float64)
    finite = values[np.isfinite(values)]

    if finite.size == 0:
        return Image.new("L", image.size, 0)

    low, high = np.percentile(finite, STRETCH_PERCENTILES)

    if high <= low:
        # Flat image: keep it flat rather than dividing by zero.
        high = low + 1.0

    scaled = (np.nan_to_num(values, nan=low) - low) / (high - low) * 255.0
    return Image.fromarray(np.clip(scaled, 0, 255).astype(np.uint8), mode="L")


def has_alpha(image):
    return image.mode in ("RGBA", "LA", "PA") or (
        image.mode == "P" and "transparency" in image.info
    )


def to_rgb8(image):
    """An 8-bit RGB copy of any PIL image."""

    if image.mode in HIGH_BIT_MODES:
        return _stretch_to_8bit(image).convert("RGB")

    if has_alpha(image):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, BACKGROUND + (255,))
        return Image.alpha_composite(background, rgba).convert("RGB")

    if image.mode == "RGB":
        return image

    return image.convert("RGB")


def needs_conversion(image):
    """
    True when the browser or the detector would get a wrong picture
    from the original file: unsupported format, high bit depth, alpha
    or a multi-page file.
    """

    return (
        image.format not in BROWSER_FORMATS
        or image.mode not in BROWSER_MODES
        or has_alpha(image)
        or frame_count(image) > 1
    )


def display_bytes(path, mime_type=None):
    """
    (bytes, mime type) for showing the image in the browser.

    Browser-friendly files are returned unchanged; anything else becomes
    a PNG of the 8-bit RGB copy.
    """

    path = Path(path)

    with Image.open(path) as image:
        convert = needs_conversion(image)
        original_mime = Image.MIME.get(image.format, "image/png")

    if not convert:
        return path.read_bytes(), mime_type or original_mime

    buffer = BytesIO()
    to_rgb8(open_upright(path)).save(buffer, format="PNG")
    return buffer.getvalue(), "image/png"


def detector_input(path):
    """
    What to give the detector: the file path when it can read the file
    as it is, otherwise an 8-bit BGR array (Ultralytics' array format).
    """

    path = Path(path)

    with Image.open(path) as image:
        convert = needs_conversion(image)

    if not convert:
        return str(path)

    rgb = np.asarray(to_rgb8(open_upright(path)))
    return np.ascontiguousarray(rgb[:, :, ::-1])
