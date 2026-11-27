import streamlit as st
import hashlib
from datetime import datetime, timezone

from config import ALLOWED_EXTENSIONS

from src.storage import (
    initialize_database,
    save_uploaded_image,
    get_all_images,
    get_image_path,
)

from src.imaging import display_bytes
from src.project_context import current_project

from src.annotation.database import (
    initialize_annotation_tables,
    add_class,
    get_classes,
    create_annotation,
    get_annotations_for_image,
    get_images_for_class,
    update_annotation,
    delete_annotation,
    get_or_create_class,
    get_project_annotations,
    set_image_completed,
)

from src.annotation.component import annotation_canvas

from src.annotation.ai_suggestions import (
    predictions_to_drafts,
    is_ai_draft,
    resolve_source,
)

from src.ai_detection import load_model, detect_image
from src.ai_detection.detector import DEFAULT_MODEL_PATH
from src.ai_detection.prompts import (
    describe_prompts,
    label_prompts,
    select_examples,
    to_label_predictions,
)

from src.effort import (
    MODES,
    add_suggestions_offered,
    cancel_session,
    finish_session,
    get_open_session,
    start_session,
)
from src.effort.report import MODE_LABELS

MODEL_NAME = DEFAULT_MODEL_PATH.stem


@st.cache_resource(show_spinner="Loading YOLO model...")
def get_detector():
    """Load the detector once per server process."""
    return load_model()


@st.cache_resource(show_spinner="Loading the open-vocabulary model...")
def get_open_vocab_detector():
    """YOLOE, loaded once per server process and shared by all sessions."""
    # Imported here so the page still opens if YOLOE cannot be loaded.
    from src.ai_detection.open_vocab import OpenVocabDetector

    return OpenVocabDetector()


@st.cache_data(max_entries=16, show_spinner=False)
def get_display_image(path, mime_type, modified):
    """
    Bytes the browser can show. TIFF, 16-bit and transparent images are
    converted once and cached; 'modified' refreshes the cache if the
    file changes.
    """
    return display_bytes(path, mime_type)


# ==================================================
# 1. INITIALIZATION
# ==================================================

# Page setup lives in app.py. These calls are idempotent.
initialize_database()
initialize_annotation_tables()

project = current_project()
project_id = project["project_id"]

st.title(f"✏️ Annotate · {project['name']}")
st.caption(
    "Draw boxes yourself or let the AI suggest them, "
    "then review, correct and save."
)


# ==================================================
# 2. LABELS OF THIS PROJECT
# ==================================================

st.sidebar.header("Labels")

with st.sidebar.form("add_class_form", clear_on_submit=True):
    new_class_name = st.text_input(
        "New label",
        placeholder="Any name, e.g. Pothole, Platelet, Invoice total"
    )
    add_class_button = st.form_submit_button("Add label")

    if add_class_button:
        try:
            add_class(new_class_name, project_id)
            st.rerun()
        except ValueError as error:
            st.sidebar.error(str(error))

classes = get_classes(project_id)
class_names = {item["class_id"]: item["name"] for item in classes}

if classes:
    st.sidebar.markdown("\n".join(f"- {item['name']}" for item in classes))
    st.sidebar.caption("Rename or remove labels on the Projects page.")
else:
    st.sidebar.info("Add a label to get started.")


# ==================================================
# 3. UPLOAD NEW IMAGE
# ==================================================

st.subheader("Upload New Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=sorted(extension.lstrip(".") for extension in ALLOWED_EXTENSIONS),
    key="gallery_image_uploader"
)

if uploaded_file is not None:

    try:
        uploaded_bytes = uploaded_file.getvalue()

        # Identify this upload so it is processed only once per project.
        upload_hash = (
            project_id, hashlib.sha256(uploaded_bytes).hexdigest()
        )

        last_processed_hash = st.session_state.get(
            "last_processed_upload_hash"
        )

        if upload_hash != last_processed_hash:

            record, created = save_uploaded_image(
                uploaded_file.name,
                uploaded_bytes,
                project_id
            )

            # Remember the upload after successful processing.
            st.session_state["last_processed_upload_hash"] = upload_hash

            # Select the uploaded image only on its first processing.
            st.session_state["selected_image_id"] = record["image_id"]

            if created:
                st.success("Image uploaded and added to this project.")
            else:
                st.info("This image is already in this project.")

    except Exception as error:
        st.error(f"Image upload failed: {error}")
# ==================================================
# 4. IMAGE GALLERY
# ==================================================

st.divider()
st.subheader("🖼️ Image Gallery")

all_images = get_all_images(project_id)

if not all_images:
    st.info("This project has no images yet. Upload one to begin.")
    st.stop()

image_records = [dict(record) for record in all_images]
image_lookup = {record["image_id"]: record for record in image_records}
image_ids = list(image_lookup.keys())

# An image opened from the Dataset page.
opened_image_id = st.session_state.pop("open_image_id", None)

if opened_image_id in image_lookup:
    st.session_state.selected_image_id = opened_image_id

if (
    "selected_image_id" not in st.session_state
    or st.session_state.selected_image_id not in image_lookup
):
    st.session_state.selected_image_id = image_ids[0]

def image_label(image_id):
    record = image_lookup[image_id]
    return (
        f"{record['original_name']} "
        f"({record['width']} × {record['height']})"
    )
# ==================================================
# 4A. CLASS-BASED IMAGE BROWSER
# ==================================================

st.subheader("Browse Images by Label")

if classes:

    class_options = {
        item["class_id"]: item["name"]
        for item in classes
    }

    selected_class_id = st.selectbox(
        "Label",
        options=list(class_options.keys()),
        format_func=lambda cid: class_options[cid],
        key="class_gallery_filter"
    )

    class_images = get_images_for_class(selected_class_id)

    if class_images:

        st.caption(
            f"{len(class_images)} image(s) with "
            f"{class_options[selected_class_id]}"
        )

        class_image_options = {
            item["image_id"]: item["original_name"]
            for item in class_images
        }

        def open_class_image():
            # Jump only when the user acts here. Assigning on every
            # rerun overrode the gallery selection below, so other
            # images (including new uploads) could not be opened.
            st.session_state["selected_image_id"] = (
                st.session_state["class_gallery_image"]
            )

        pick_col, open_col = st.columns([4, 1], vertical_alignment="bottom")

        with pick_col:
            st.selectbox(
                "Image",
                options=list(class_image_options.keys()),
                format_func=lambda image_id: class_image_options[image_id],
                key="class_gallery_image",
                on_change=open_class_image
            )

        with open_col:
            st.button(
                "Open",
                key="open_class_image",
                on_click=open_class_image,
                use_container_width=True
            )

    else:
        st.info(
            f"No saved boxes with "
            f"'{class_options[selected_class_id]}' yet."
        )

st.divider()

selected_image_id = st.selectbox(
    "Select an image from your gallery",
    options=image_ids,
    format_func=image_label,
    key="selected_image_id"
)

selected_record = image_lookup[selected_image_id]


# ==================================================
# 5. LOAD SELECTED IMAGE
# ==================================================

image_path = get_image_path(selected_record["stored_name"])

if not image_path.exists():
    st.error(f"Image file not found: {image_path}")
    st.stop()

# Stored width and height are for the upright image, which is what
# the canvas and the AI work on.
image_width = selected_record["width"]
image_height = selected_record["height"]

image_bytes, display_mime = get_display_image(
    str(image_path),
    selected_record["mime_type"],
    image_path.stat().st_mtime,
)

st.markdown(f"### Currently selected: {selected_record['original_name']}")

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Images in project", len(image_records))
col2.metric("Image width", f"{image_width} px")
col3.metric("Image height", f"{image_height} px")
col4.metric("File size", f"{selected_record['file_size'] / 1024:.1f} KB")
col5.metric("Status", selected_record["annotation_status"])

open_session = get_open_session(selected_image_id)

# Drafts from the previous run that belong to this image.
pending_drafts = (
    st.session_state.get("canvas_boxes", [])
    if st.session_state.get("active_annotation_image") == selected_image_id
    else []
)

if selected_record["annotation_status"] == "Completed":
    if st.button("Reopen image", key=f"reopen_{selected_image_id}"):
        set_image_completed(selected_image_id, False)
        st.rerun()
else:
    if st.button(
        "Mark image as completed",
        key=f"complete_{selected_image_id}",
        help="Use when every object in this image has a box.",
    ):
        if pending_drafts:
            st.warning(
                f"Save or reject the {len(pending_drafts)} unsaved box(es) "
                "below before completing this image."
            )
        else:
            set_image_completed(selected_image_id, True)

            if open_session:
                finished = finish_session(open_session["session_id"])
                st.session_state.session_message = (
                    selected_image_id,
                    f"Timed session recorded: {MODE_LABELS[finished['mode']]}, "
                    f"{finished['duration_seconds']:.0f} s, "
                    f"{finished['boxes_total']} box(es) "
                    f"({finished['boxes_manual']} manual, {finished['boxes_ai']} ai, "
                    f"{finished['boxes_ai_corrected']} ai_corrected).",
                )

            st.rerun()

session_message = st.session_state.pop("session_message", None)

if session_message and session_message[0] == selected_image_id:
    st.success(session_message[1])


# ==================================================
# 5A. TIMED SESSION (manual vs AI-assisted)
# ==================================================

with st.expander("⏱ Timed session (effort study)", expanded=open_session is not None):

    if open_session:
        started = datetime.fromisoformat(open_session["started_at"])
        elapsed = (datetime.now(timezone.utc) - started).total_seconds()

        st.markdown(
            f"**{MODE_LABELS[open_session['mode']]}** session running "
            f"({elapsed:.0f} s when this page was drawn). It stops when you "
            "click **Mark image as completed**."
        )

        if st.button("Cancel session", key=f"cancel_session_{selected_image_id}"):
            cancel_session(open_session["session_id"])
            st.rerun()

    elif selected_record["annotation_status"] != "Pending":
        st.caption(
            "Timed sessions start on images without boxes, so the time covers "
            "the whole job. Open a Pending image to start one."
        )

    else:
        session_mode = st.radio(
            "Mode",
            options=list(MODES),
            format_func=MODE_LABELS.get,
            horizontal=True,
            key=f"session_mode_{selected_image_id}",
        )

        st.caption(
            "Manual switches AI suggestions off. AI-assisted lets you use them. "
            "Results are on the Effort page."
        )

        if st.button("Start timed session", key=f"start_session_{selected_image_id}"):
            start_session(selected_image_id, session_mode)

            # Start from a clean canvas.
            st.session_state.canvas_boxes = []
            st.session_state.canvas_revision = st.session_state.get("canvas_revision", 0) + 1
            st.session_state.pop("ai_message", None)
            st.rerun()

manual_session = bool(open_session and open_session["mode"] == "manual")

st.image(
    image_bytes,
    caption=selected_record["original_name"],
    use_container_width=True
)


# ==================================================
# 6. SESSION STATE FOR CURRENT IMAGE
# ==================================================

if st.session_state.get("active_annotation_image") != selected_image_id:
    st.session_state.active_annotation_image = selected_image_id
    st.session_state.canvas_boxes = []
    st.session_state.canvas_revision = 0

if "canvas_revision" not in st.session_state:
    st.session_state.canvas_revision = 0

if "canvas_boxes" not in st.session_state:
    st.session_state.canvas_boxes = []


# ==================================================
# 7. LOAD SAVED ANNOTATIONS WITH METADATA
# ==================================================

saved_annotations = get_annotations_for_image(selected_image_id)

# Keep IDs and class metadata in the canvas objects.
# The canvas returns these fields unchanged when boxes are edited.
saved_boxes = [
    {
        "annotation_id": item["annotation_id"],
        "class_id": item["class_id"],
        "class_name": item["class_name"],
        "x_min": float(item["x_min"]),
        "y_min": float(item["y_min"]),
        "x_max": float(item["x_max"]),
        "y_max": float(item["y_max"]),
    }
    for item in saved_annotations
]

saved_by_id = {
    item["annotation_id"]: item
    for item in saved_annotations
}


# ==================================================
# 8. ANNOTATION CANVAS
# ==================================================

st.divider()
st.subheader("✏️ Annotation Workspace")

st.markdown(
    """
    - **Draw:** Click and drag on empty space.
    - **Select:** Click inside an existing box.
    - **Move:** Drag the selected box.
    - **Resize:** Drag one of its four corner handles.
    - **Delete:** Select a box and use the canvas delete button
      or the Delete/Backspace key.
    - **AI suggestions:** Dashed amber boxes. Move or resize them
      to correct, then accept or reject each one below. The AI can look
      for your labels by name, or for objects like boxes you already saved.
    """
)


# ==================================================
# 8A. AI SUGGESTIONS
# ==================================================

AI_MODES = {
    "labels": "Your labels",
    "examples": "Your example boxes",
    "coco": "Everyday objects (COCO)",
}

# Starting confidence per mode. The open-vocabulary model gives low
# scores on unfamiliar images: across the five test domains in
# reports/evaluation/generalization the mean F1 was highest at 0.05.
# 0.25 stays for the COCO model, as evaluated on COCO.
DEFAULT_CONFIDENCE = {"labels": 0.05, "examples": 0.05, "coco": 0.25}

ai_mode = st.radio(
    "AI suggests",
    options=list(AI_MODES),
    format_func=AI_MODES.get,
    horizontal=True,
    key="ai_mode",
    help=(
        "Your labels: looks for each label of this project by its name, or by "
        "its AI description set on the Projects page. "
        "Your example boxes: looks for objects similar to boxes already saved "
        "with each label. "
        "Everyday objects: YOLO11n with its 80 fixed COCO classes."
    ),
)

ai_ready = True

if ai_mode == "labels":
    prompt_table = label_prompts(classes)

    if prompt_table:
        st.caption(f"Looking for: {describe_prompts(prompt_table)}")
    else:
        ai_ready = False
        st.caption("Add a label in the sidebar first; the AI looks for your labels.")

elif ai_mode == "examples":
    project_annotations = get_project_annotations(project_id)
    examples, example_counts = select_examples(project_annotations, selected_image_id)
    example_labels = [cid for cid in class_names if example_counts.get(cid)]
    without_examples = [class_names[cid] for cid in class_names if not example_counts.get(cid)]

    if example_labels:
        st.caption(
            "Examples: "
            + ", ".join(f"{class_names[cid]} ({example_counts[cid]})" for cid in example_labels)
            + f" from {len(examples)} image(s)"
            + (f" · no examples yet: {', '.join(without_examples)}" if without_examples else "")
        )
    else:
        ai_ready = False
        st.caption(
            "No saved boxes in this project yet. Draw and save a box of a label "
            "(here or on another image); it is then used as an example."
        )

else:
    st.caption(
        "Finds 80 everyday object types (people, vehicles, animals, furniture, …) "
        "under their COCO names; choose a project label when accepting."
    )


def run_ai_detection(confidence):
    """(output, predictions with project labels where possible, model name)."""

    if ai_mode == "coco":
        output = detect_image(
            image_path=image_path,
            model=get_detector(),
            confidence=confidence,
            # One suggestion per object, even if classes disagree.
            agnostic_nms=True
        )
        return output, output["predictions"], MODEL_NAME

    detector = get_open_vocab_detector()

    if ai_mode == "labels":
        output = detector.detect_text(
            image_path, [text for text, _ in prompt_table], confidence
        )
        return (
            output,
            to_label_predictions(output["predictions"], prompt_table),
            f"{detector.name}/text",
        )

    stored_names = {row["image_id"]: row["stored_name"] for row in project_annotations}
    example_inputs = [
        (
            f"{image_id}:{hashlib.sha1(repr(boxes).encode()).hexdigest()[:12]}",
            get_image_path(stored_names[image_id]),
            boxes,
        )
        for image_id, boxes in examples
    ]
    table = [
        (class_names[cid], {"class_id": cid, "name": class_names[cid]})
        for cid in example_labels
    ]
    output = detector.detect_examples(
        image_path,
        example_inputs,
        example_labels,
        [class_names[cid] for cid in example_labels],
        confidence,
    )
    return (
        output,
        to_label_predictions(output["predictions"], table),
        f"{detector.name}/examples",
    )


ai_col1, ai_col2 = st.columns([3, 1], vertical_alignment="bottom")

with ai_col1:
    ai_confidence = st.slider(
        "AI confidence threshold",
        min_value=0.01,
        max_value=0.95,
        value=DEFAULT_CONFIDENCE[ai_mode],
        step=0.01,
        # One setting per mode: the modes score on different scales.
        key=f"ai_confidence_{ai_mode}",
        help="Lower it if objects are missed, raise it if there are too many wrong boxes.",
    )

with ai_col2:
    run_ai = st.button(
        "🤖 Suggest boxes with AI",
        use_container_width=True,
        disabled=manual_session or not ai_ready,
        help="Switched off during a manual timed session." if manual_session else None,
    )

if run_ai:
    try:
        with st.spinner("Looking for objects..."):
            ai_output, ai_predictions, ai_model_name = run_ai_detection(ai_confidence)

        stored_size = (selected_record["width"], selected_record["height"])
        model_size = (ai_output["image_width"], ai_output["image_height"])

        if model_size != stored_size:
            # Boxes would be misplaced, e.g. EXIF rotation handled differently.
            st.session_state.ai_message = (
                selected_image_id,
                "warning",
                f"Model saw the image as {model_size[0]}×{model_size[1]} "
                f"but it is stored as {stored_size[0]}×{stored_size[1]}. "
                "Suggestions were not added."
            )
        else:
            manual_drafts = [
                box for box in st.session_state.canvas_boxes
                if not is_ai_draft(box)
            ]

            # A new run replaces earlier, unreviewed suggestions.
            new_suggestions, skipped = predictions_to_drafts(
                ai_predictions,
                image_width=stored_size[0],
                image_height=stored_size[1],
                model_name=ai_model_name,
                existing_boxes=saved_boxes + manual_drafts,
            )

            st.session_state.canvas_boxes = manual_drafts + new_suggestions

            if open_session:
                add_suggestions_offered(open_session["session_id"], len(new_suggestions))
            st.session_state.canvas_revision += 1

            message = (
                f"{ai_model_name} found {ai_output['count']} object(s) at "
                f"confidence ≥ {ai_confidence:.2f} on {ai_output['device']}. "
                f"Added {len(new_suggestions)} suggestion(s)."
            )

            if skipped:
                message += (
                    f" Skipped {skipped} that overlap existing boxes "
                    "or were too small."
                )

            st.session_state.ai_message = (selected_image_id, "info", message)

    except Exception as error:
        st.session_state.ai_message = (
            selected_image_id,
            "error",
            f"AI detection failed: {error}"
        )

ai_message = st.session_state.get("ai_message")

if ai_message and ai_message[0] == selected_image_id:
    getattr(st, ai_message[1])(ai_message[2])

signature_source = "|".join(
    f"{item['annotation_id']}:{item['updated_at']}"
    for item in saved_annotations
)
signature = hashlib.sha1(signature_source.encode()).hexdigest()[:10]

canvas_key = (
    f"annotation_canvas_{selected_image_id}_"
    f"{signature}_{st.session_state.canvas_revision}"
)

display_boxes = saved_boxes + st.session_state.canvas_boxes

result = annotation_canvas(
    image_bytes=image_bytes,
    mime_type=display_mime,
    boxes=display_boxes,
    key=canvas_key
)


# ==================================================
# 9. PROCESS CANVAS CHANGES
# ==================================================

if result is not None:
    returned_saved_ids = set()
    new_drafts = []
    changed_saved = False
    deleted_saved = False

    for box in result:
        annotation_id = box.get("annotation_id")

        if annotation_id and annotation_id in saved_by_id:
            returned_saved_ids.add(annotation_id)
            old = saved_by_id[annotation_id]

            new_coords = (
                float(box["x_min"]),
                float(box["y_min"]),
                float(box["x_max"]),
                float(box["y_max"]),
            )
            old_coords = (
                float(old["x_min"]),
                float(old["y_min"]),
                float(old["x_max"]),
                float(old["y_max"]),
            )

            if any(abs(a - b) > 0.01 for a, b in zip(new_coords, old_coords)):
                update_annotation(
                    annotation_id=annotation_id,
                    class_id=old["class_id"],
                    x_min=new_coords[0],
                    y_min=new_coords[1],
                    x_max=new_coords[2],
                    y_max=new_coords[3],
                )
                changed_saved = True

        elif not annotation_id:
            # New boxes have no database annotation_id yet.
            # Keep every field so AI suggestion metadata survives edits.
            draft = dict(box)
            draft.update({
                "x_min": float(box["x_min"]),
                "y_min": float(box["y_min"]),
                "x_max": float(box["x_max"]),
                "y_max": float(box["y_max"]),
            })
            new_drafts.append(draft)

    # A saved box missing from the component's returned list was deleted
    # using the canvas delete control.
    missing_ids = set(saved_by_id.keys()) - returned_saved_ids

    for annotation_id in missing_ids:
        delete_annotation(annotation_id)
        deleted_saved = True

    st.session_state.canvas_boxes = new_drafts

    if changed_saved or deleted_saved:
        st.session_state.canvas_revision += 1
        st.rerun()


# ==================================================
# 10. REVIEW AND SAVE NEW BOXES
# ==================================================

st.divider()
st.subheader("New Annotations")

save_message = st.session_state.pop("save_message", None)

if save_message and save_message[0] == selected_image_id:
    for level, text in save_message[1]:
        getattr(st, level)(text)

draft_boxes = st.session_state.canvas_boxes
ai_draft_count = sum(is_ai_draft(box) for box in draft_boxes)

st.write(
    f"Unsaved boxes: **{len(draft_boxes)}** "
    f"({ai_draft_count} AI suggestion(s))"
)

selected_classes = {}

class_ids = [item["class_id"] for item in classes]
class_id_by_name = {item["name"].lower(): item["class_id"] for item in classes}


def class_options_for(box):
    """Existing classes, plus the AI's class if it does not exist yet."""

    options = list(class_ids)

    if is_ai_draft(box):
        ai_name = box["ai_class_name"]

        if ai_name.lower() not in class_id_by_name:
            # Created only if this suggestion is accepted.
            options.append(f"new:{ai_name}")

    return options


def default_option_index(box, options):
    """Preselect the AI's class for suggestions."""

    if is_ai_draft(box):
        ai_class_id = class_id_by_name.get(box["ai_class_name"].lower())

        if ai_class_id is not None:
            return options.index(ai_class_id)

        return len(options) - 1

    return 0


def option_label(option):
    if isinstance(option, str):
        return f"{option[4:]} (new label)"

    return class_names[option]


def option_class_name(option):
    if isinstance(option, str):
        return option[4:]

    return class_names[option]


def annotation_key(class_id, box):
    return (
        int(class_id),
        round(float(box["x_min"]), 4),
        round(float(box["y_min"]), 4),
        round(float(box["x_max"]), 4),
        round(float(box["y_max"]), 4),
    )


existing_keys = {
    annotation_key(item["class_id"], item)
    for item in saved_annotations
}


def save_draft(box, option):
    """
    Save one draft box. Returns the stored source, or None if an
    identical annotation already exists.
    """

    chosen_name = option_class_name(option)

    if isinstance(option, str):
        class_id = get_or_create_class(chosen_name, project_id)
    else:
        class_id = int(option)

    key = annotation_key(class_id, box)

    if key in existing_keys:
        return None

    source = resolve_source(box, chosen_name)
    from_ai = source != "manual"

    create_annotation(
        image_id=selected_image_id,
        class_id=class_id,
        x_min=box["x_min"],
        y_min=box["y_min"],
        x_max=box["x_max"],
        y_max=box["y_max"],
        source=source,
        confidence=box.get("confidence") if from_ai else None,
        model_name=box.get("model_name") if from_ai else None,
    )

    existing_keys.add(key)
    return source


def draft_widget_key(prefix, box, index):
    # Suggestions have a stable id, so their widgets keep state
    # when other boxes are accepted or rejected.
    if is_ai_draft(box):
        return f"{prefix}_{selected_image_id}_{box['suggestion_id']}"

    return (
        f"{prefix}_{selected_image_id}_"
        f"{st.session_state.canvas_revision}_{index}"
    )


if draft_boxes:
    for index, box in enumerate(draft_boxes):
        from_ai = is_ai_draft(box)

        if from_ai:
            st.markdown(
                f"**New Box {index + 1}** · AI suggestion: "
                f"{box['ai_class_name']} ({box['confidence']:.0%})"
            )
        else:
            st.markdown(f"**New Box {index + 1}**")

        options = class_options_for(box)

        col1, col2, col3 = st.columns([4, 1, 1])

        with col1:
            if options:
                selected_classes[index] = st.selectbox(
                    "Label",
                    options=options,
                    index=default_option_index(box, options),
                    format_func=option_label,
                    key=draft_widget_key("class", box, index)
                )
            else:
                st.warning("Add a label in the sidebar before saving this box.")

            caption = (
                f"X: {box['x_min']:.1f} – {box['x_max']:.1f} | "
                f"Y: {box['y_min']:.1f} – {box['y_max']:.1f}"
            )

            if from_ai and index in selected_classes:
                chosen = option_class_name(selected_classes[index])

                if resolve_source(box, chosen) == "ai_corrected":
                    caption += " · corrected"

            st.caption(caption)

        with col2:
            if st.button(
                "Accept" if from_ai else "Save",
                key=draft_widget_key("draft_save", box, index),
                disabled=index not in selected_classes
            ):
                try:
                    source = save_draft(box, selected_classes[index])

                    if source is None:
                        messages = [("warning", "Skipped a duplicate annotation.")]
                    else:
                        messages = [("success", f"Saved 1 annotation ({source}).")]

                    st.session_state.canvas_boxes.pop(index)
                    st.session_state.canvas_revision += 1
                    st.session_state.save_message = (selected_image_id, messages)
                    st.rerun()

                except ValueError as error:
                    st.error(f"Could not save this box: {error}")

        with col3:
            if st.button(
                "Reject" if from_ai else "Delete",
                key=draft_widget_key("draft_delete", box, index)
            ):
                st.session_state.canvas_boxes.pop(index)
                st.session_state.canvas_revision += 1
                st.rerun()

        st.divider()


if draft_boxes and len(selected_classes) == len(draft_boxes):
    if st.button(
        "Save All New Annotations",
        type="primary",
        use_container_width=True
    ):
        counts = {}
        duplicate_count = 0

        try:
            for index, box in enumerate(draft_boxes):
                source = save_draft(box, selected_classes[index])

                if source is None:
                    duplicate_count += 1
                else:
                    counts[source] = counts.get(source, 0) + 1

            st.session_state.canvas_boxes = []
            st.session_state.canvas_revision += 1

            messages = []

            if counts:
                detail = ", ".join(f"{n} {s}" for s, n in sorted(counts.items()))
                messages.append((
                    "success",
                    f"Saved {sum(counts.values())} annotation(s): {detail}."
                ))
            if duplicate_count:
                messages.append((
                    "warning",
                    f"Skipped {duplicate_count} duplicate annotation(s)."
                ))

            st.session_state.save_message = (selected_image_id, messages)
            st.rerun()

        except Exception as error:
            st.error(f"Could not save annotations: {error}")


# ==================================================
# 11. SAVED ANNOTATIONS AND CLASS EDITING
# ==================================================

st.divider()
st.subheader("📋 Saved Annotations")

saved_annotations = get_annotations_for_image(selected_image_id)

st.metric("Saved annotations for this image", len(saved_annotations))

if saved_annotations:
    st.dataframe(
        [
            {
                "Label": item["class_name"],
                "X Min": item["x_min"],
                "Y Min": item["y_min"],
                "X Max": item["x_max"],
                "Y Max": item["y_max"],
                "Annotation ID": item["annotation_id"],
            }
            for item in saved_annotations
        ],
        use_container_width=True,
        hide_index=True
    )

    # Show the confirmation once, right after the update.
    if st.session_state.pop("last_class_update_debug", None):
        st.success("Label updated.")

    if classes:
        st.markdown("**Change a box's label**")

        for item in saved_annotations:
            st.write(
                f"**{item['class_name']}** — "
                f"{item['annotation_id'][:8]}"
            )

            # A form submits the selected class and the update action
            # together, avoiding separate-widget state ambiguity.
            with st.form(
                key=f"edit_class_form_{item['annotation_id']}"
            ):
                col1, col2 = st.columns([4, 1])

                with col1:
                    class_id_options = list(class_names.keys())

                    current_index = (
                        class_id_options.index(item["class_id"])
                        if item["class_id"] in class_id_options
                        else 0
                    )

                    new_class_id = st.selectbox(
                        "Label",
                        options=class_id_options,
                        index=current_index,
                        format_func=lambda cid: class_names[cid],
                        key=f"edit_class_{item['annotation_id']}"
                    )

                with col2:
                    submitted = st.form_submit_button("Update label")

                if submitted:
                    try:
                        submitted_class_id = int(new_class_id)

                        update_annotation(
                            annotation_id=item["annotation_id"],
                            class_id=submitted_class_id,
                            x_min=item["x_min"],
                            y_min=item["y_min"],
                            x_max=item["x_max"],
                            y_max=item["y_max"],
                        )

                        # Read the record back immediately.
                        verified_rows = get_annotations_for_image(selected_image_id)
                        verified = next(
                            (
                                row for row in verified_rows
                                if row["annotation_id"] == item["annotation_id"]
                            ),
                            None
                        )

                        if verified is None:
                            raise RuntimeError(
                                "Annotation not found after update."
                            )

                        if int(verified["class_id"]) != submitted_class_id:
                            raise RuntimeError(
                                "Read-back mismatch: "
                                f"submitted class_id={submitted_class_id}, "
                                f"stored class_id={verified['class_id']}."
                            )

                        st.session_state["last_class_update_debug"] = (
                            f"Verified {item['annotation_id'][:8]}: "
                            f"class_id={verified['class_id']} "
                            f"({verified['class_name']})"
                        )

                        st.session_state.canvas_revision += 1
                        st.rerun()

                    except Exception as error:
                        st.error(f"Label update failed: {error}")

            if st.button(
                "Delete saved annotation",
                key=f"saved_delete_{item['annotation_id']}"
            ):
                delete_annotation(item["annotation_id"])
                st.session_state.canvas_revision += 1
                st.success("Annotation deleted.")
                st.rerun()


else:
    st.info("No saved annotations for this image yet.")
