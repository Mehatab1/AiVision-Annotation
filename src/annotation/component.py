
from pathlib import Path
import base64

import streamlit.components.v1 as components


COMPONENT_DIR = Path(__file__).parent / "canvas_component"

_annotation_canvas = components.declare_component(
    "ai_image_annotation_canvas",
    path=str(COMPONENT_DIR)
)


def annotation_canvas(
    image_bytes,
    mime_type="image/png",
    boxes=None,
    key=None
):
    """
    Display an image and collect bounding boxes.

    Coordinates returned are relative to the original image.
    """

    image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    image_data = f"data:{mime_type};base64,{image_base64}"

    result = _annotation_canvas(
        image_data=image_data,
        boxes=boxes or [],
        key=key,
        default=boxes or []
    )

    return result
