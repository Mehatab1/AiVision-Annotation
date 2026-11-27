
import streamlit as st
import sys

from pathlib import Path
from PIL import Image, ImageDraw

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

# Project root, wherever the repository is checked out.
PROJECT_DIR = Path(__file__).resolve().parent

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


# --------------------------------------------------
# 2. IMPORT PROJECT MODULES
# --------------------------------------------------

from src.storage import (
    get_all_images,
    get_image_path
)

from src.ai_detection import (
    load_model,
    detect_image
)


# --------------------------------------------------
# 3. STREAMLIT CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Prediction Review",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Object Detection Review")

st.caption(
    "Local YOLO11n — AI-assisted image annotation"
)


# --------------------------------------------------
# 4. LOAD YOLO MODEL ONCE
# --------------------------------------------------

@st.cache_resource
def get_detector():
    return load_model()


# --------------------------------------------------
# 5. LOAD IMAGE GALLERY
# --------------------------------------------------

images = get_all_images()

if not images:
    st.warning("No images found. Upload images in the main application first.")
    st.stop()

image_records = [dict(item) for item in images]

image_lookup = {
    item["image_id"]: item
    for item in image_records
}

image_ids = list(image_lookup.keys())


def image_label(image_id):
    return image_lookup[image_id]["original_name"]


# --------------------------------------------------
# 6. IMAGE SELECTION
# --------------------------------------------------

st.subheader("Select an image")

selected_image_id = st.selectbox(
    "Choose an image from your gallery",
    options=image_ids,
    format_func=image_label,
    key="ai_selected_image"
)

selected_record = image_lookup[selected_image_id]

image_path = get_image_path(
    selected_record["stored_name"]
)

if not image_path.exists():
    st.error(f"Image not found: {image_path}")
    st.stop()

original_image = Image.open(image_path).convert("RGB")

col1, col2 = st.columns(2)

with col1:
    st.metric("Image width", f"{original_image.width} px")

with col2:
    st.metric("Image height", f"{original_image.height} px")


# --------------------------------------------------
# 7. DETECTION SETTINGS
# --------------------------------------------------

st.divider()

st.subheader("Detection settings")

confidence_threshold = st.slider(
    "Minimum confidence",
    min_value=0.05,
    max_value=0.95,
    value=0.25,
    step=0.05
)


# --------------------------------------------------
# 8. RUN AI DETECTION
# --------------------------------------------------

run_detection = st.button(
    "Run AI Detection",
    type="primary",
    use_container_width=True
)

if run_detection:

    try:
        with st.spinner("Running YOLO object detection..."):

            model = get_detector()

            output = detect_image(
                image_path=image_path,
                model=model,
                confidence=confidence_threshold
            )

            st.session_state["ai_review_output"] = output
            st.session_state["ai_review_image_id"] = selected_image_id

    except Exception as error:
        st.error(f"Detection failed: {error}")


# --------------------------------------------------
# 9. DISPLAY PREDICTIONS
# --------------------------------------------------

output = st.session_state.get("ai_review_output")

review_image_id = st.session_state.get(
    "ai_review_image_id"
)

if output is not None and review_image_id == selected_image_id:

    st.divider()
    st.subheader("AI Prediction Results")

    st.metric(
        "Objects detected",
        output["count"]
    )

    # Draw predictions on a copy of the original image.
    annotated_image = original_image.copy()

    draw = ImageDraw.Draw(annotated_image)

    for index, prediction in enumerate(
        output["predictions"],
        start=1
    ):

        x1 = prediction["x_min"]
        y1 = prediction["y_min"]
        x2 = prediction["x_max"]
        y2 = prediction["y_max"]

        class_name = prediction["class_name"]
        confidence = prediction["confidence"]

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="lime",
            width=3
        )

        label = (
            f"{class_name} "
            f"{confidence:.2%}"
        )

        draw.text(
            (x1, max(0, y1 - 15)),
            label,
            fill="lime"
        )

    # Display original and predicted image side by side.
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Original image**")
        st.image(
            original_image,
            use_container_width=True
        )

    with col2:
        st.markdown("**AI predictions**")
        st.image(
            annotated_image,
            use_container_width=True
        )

    # --------------------------------------------------
    # 10. PREDICTION DETAILS
    # --------------------------------------------------

    st.divider()

    st.subheader("Detected objects")

    if output["predictions"]:

        prediction_rows = []

        for index, prediction in enumerate(
            output["predictions"],
            start=1
        ):

            prediction_rows.append({
                "Object": index,
                "Class": prediction["class_name"],
                "Confidence": round(
                    prediction["confidence"], 4
                ),
                "X Min": round(prediction["x_min"], 2),
                "Y Min": round(prediction["y_min"], 2),
                "X Max": round(prediction["x_max"], 2),
                "Y Max": round(prediction["y_max"], 2),
            })

        st.dataframe(
            prediction_rows,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info(
            "No objects detected at this confidence threshold. "
            "Try lowering the threshold."
        )

    st.caption(
        f"Execution device: {output['device']}"
    )

else:
    st.info(
        "Select an image and click Run AI Detection "
        "to generate predictions."
    )
