import streamlit as st
import hashlib
from datetime import datetime, timezone
from html import escape

from config import AI_DEFAULT_CONFIDENCE, ALLOWED_EXTENSIONS, SAM3_DEFAULT_CONFIDENCE, sam3_available

from src import ui
from src.storage import (
    initialize_database,
    save_uploaded_image,
    get_all_images,
    get_image_path,
)

from src.imaging import display_bytes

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
UPLOAD_TYPES = sorted(extension.lstrip(".") for extension in ALLOWED_EXTENSIONS)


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


@st.cache_resource(show_spinner="Loading SAM 3 (first time can take a minute)...")
def get_sam3_detector():
    """Optional SAM 3, loaded once per server process and shared by all sessions."""
    from src.ai_detection.sam3_detector import Sam3Detector

    return Sam3Detector()


@st.cache_data(max_entries=16, show_spinner=False)
def get_display_image(path, mime_type, modified):
    """
    Bytes the browser can show. TIFF, 16-bit and transparent images are
    converted once and cached; 'modified' refreshes the cache if the
    file changes.
    """
    return display_bytes(path, mime_type)


def flash(level, text):
    """A message for the next run (after st.rerun)."""
    st.session_state.setdefault("annotate_flash", []).append((level, text))


# ==================================================
# 1. INITIALIZATION
# ==================================================

# Page setup lives in app.py. These calls are idempotent.
initialize_database()
initialize_annotation_tables()

project = ui.page_header("Annotate", wide=True)
project_id = project["project_id"]

classes = get_classes(project_id)
class_names = {item["class_id"]: item["name"] for item in classes}


# ==================================================
# 2. UPLOAD A SINGLE IMAGE
# ==================================================

def handle_upload(uploaded_file):
    """Save an uploaded image once and open it."""

    if uploaded_file is None:
        return

    try:
        uploaded_bytes = uploaded_file.getvalue()

        # Identify this upload so it is processed only once per project.
        upload_hash = (project_id, hashlib.sha256(uploaded_bytes).hexdigest())

        if upload_hash != st.session_state.get("last_processed_upload_hash"):
            record, created = save_uploaded_image(uploaded_file.name, uploaded_bytes, project_id)

            # Remember the upload after successful processing.
            st.session_state["last_processed_upload_hash"] = upload_hash

            # Select the uploaded image only on its first processing.
            st.session_state["selected_image_id"] = record["image_id"]

            if created:
                st.toast("Image added to this project.")
            else:
                st.toast("This image is already in this project, so it was opened.")

    except Exception as error:
        st.error(f"Image upload failed: {error}")


def upload_widget(label):
    handle_upload(
        st.file_uploader(label, type=UPLOAD_TYPES, key="gallery_image_uploader")
    )


if not get_all_images(project_id):
    ui.empty(
        "This project has no images yet.",
        "Add one here, or many at once on the Dataset page.",
    )
    ui.spacer(0.8)
    upload_widget("Add an image")

    if not get_all_images(project_id):
        st.stop()

    st.rerun()


# ==================================================
# 3. IMAGE NAVIGATOR
# ==================================================

nav = st.container(key="vl_nav")

with nav:
    # Two groups: moving between images, and acting on this image.
    move_group, act_group = st.columns([1.55, 1], vertical_alignment="center", gap="medium")

with move_group:
    with st.container(key="vl_nav_move"):
        prev_col, pick_col, next_col, where_col = st.columns(
            [0.8, 2.4, 0.8, 1.35], vertical_alignment="center", gap="small"
        )

with act_group:
    with st.container(key="vl_nav_act"):
        find_col, add_col, done_col = st.columns(
            [1.05, 1.0, 1.4], vertical_alignment="center", gap="small"
        )

# The upload runs first: it can switch the selected image.
with add_col:
    with st.popover("Add image", type="tertiary", width="stretch"):
        upload_widget("Add an image to this project")

all_images = get_all_images(project_id)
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


def step_image(offset):
    position = image_ids.index(st.session_state.selected_image_id)
    st.session_state.selected_image_id = image_ids[(position + offset) % len(image_ids)]


# Find images that already have boxes of one label.
with find_col:
    with st.popover("Find by label", type="tertiary", width="stretch"):
        if classes:
            class_options = {item["class_id"]: item["name"] for item in classes}

            selected_class_id = st.selectbox(
                "Label",
                options=list(class_options.keys()),
                format_func=lambda cid: class_options[cid],
                key="class_gallery_filter",
            )

            class_images = get_images_for_class(selected_class_id)

            if class_images:
                ui.note(
                    f"{ui.plural(len(class_images), 'image')} with "
                    f"{class_options[selected_class_id]}"
                )

                class_image_options = {
                    item["image_id"]: item["original_name"] for item in class_images
                }

                def open_class_image():
                    # Jump only when the user acts here. Assigning on every
                    # rerun overrode the image picker, so other images
                    # (including new uploads) could not be opened.
                    st.session_state["selected_image_id"] = st.session_state["class_gallery_image"]

                st.selectbox(
                    "Image",
                    options=list(class_image_options.keys()),
                    format_func=lambda image_id: class_image_options[image_id],
                    key="class_gallery_image",
                    on_change=open_class_image,
                )
                st.button("Open", key="open_class_image", on_click=open_class_image, width="stretch")

            else:
                ui.note(f"No saved boxes with '{class_options[selected_class_id]}' yet.")
        else:
            ui.note("This project has no labels yet.")

with prev_col:
    st.button("Previous", key="previous_image", on_click=step_image, args=(-1,),
              width="stretch", disabled=len(image_ids) < 2)

with next_col:
    st.button("Next", key="next_image", on_click=step_image, args=(1,),
              width="stretch", disabled=len(image_ids) < 2)

with pick_col:
    selected_image_id = st.selectbox(
        "Image",
        options=image_ids,
        format_func=lambda image_id: image_lookup[image_id]["original_name"],
        key="selected_image_id",
        label_visibility="collapsed",
    )

selected_record = image_lookup[selected_image_id]

with where_col:
    position = image_ids.index(selected_image_id) + 1
    st.markdown(
        f'<p class="vl-where">{ui.status_html(selected_record["annotation_status"])}'
        f'<span class="vl-num">{position} of {len(image_ids)}</span></p>',
        unsafe_allow_html=True,
    )


# ==================================================
# 4. LOAD SELECTED IMAGE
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

open_session = get_open_session(selected_image_id)

# Drafts from the previous run that belong to this image.
pending_drafts = (
    st.session_state.get("canvas_boxes", [])
    if st.session_state.get("active_annotation_image") == selected_image_id
    else []
)

with done_col:
    if selected_record["annotation_status"] == "Completed":
        if st.button("Reopen image", key=f"reopen_{selected_image_id}", width="stretch"):
            set_image_completed(selected_image_id, False)
            st.rerun()
    else:
        # The primary button is always the next step: here, only when the
        # image has saved boxes and nothing is waiting for review.
        ready_to_complete = (
            not pending_drafts and selected_record["annotation_status"] != "Pending"
        )
        if st.button(
            "Mark as completed",
            key=f"complete_{selected_image_id}",
            type="primary" if ready_to_complete else "secondary",
            width="stretch",
            help="Use when every object in this image has a box.",
        ):
            if pending_drafts:
                flash(
                    "warning",
                    f"Save or reject the {ui.plural(len(pending_drafts), 'unsaved box', 'unsaved boxes')} "
                    "first, then mark the image as completed.",
                )
                st.rerun()
            else:
                set_image_completed(selected_image_id, True)

                if open_session:
                    finished = finish_session(open_session["session_id"])
                    st.session_state.session_message = (
                        selected_image_id,
                        f"Timed session recorded: {MODE_LABELS[finished['mode']]}, "
                        f"{finished['duration_seconds']:.0f} s, "
                        f"{ui.plural(finished['boxes_total'], 'box', 'boxes')} "
                        f"({finished['boxes_manual']} by hand, {finished['boxes_ai']} from the AI, "
                        f"{finished['boxes_ai_corrected']} corrected).",
                    )

                st.rerun()

for level, text in st.session_state.pop("annotate_flash", []):
    if level == "success":
        st.toast(text)
    else:
        getattr(st, level)(text)

session_message = st.session_state.pop("session_message", None)

if session_message and session_message[0] == selected_image_id:
    st.toast(session_message[1])

manual_session = bool(open_session and open_session["mode"] == "manual")


# ==================================================
# 5. SESSION STATE FOR CURRENT IMAGE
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
# 6. LOAD SAVED ANNOTATIONS WITH METADATA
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

saved_by_id = {item["annotation_id"]: item for item in saved_annotations}


# ==================================================
# 7. WORKSPACE: STAGE (canvas) AND INSPECTOR
# ==================================================

workspace = st.container(key="vl_workspace")

with workspace:
    stage, inspector = st.columns([2.15, 1], gap="large")


# --------------------------------------------------
# 7A. Inspector: running session and AI suggestions
# --------------------------------------------------

AI_MODES = {
    "labels": "Your labels",
    "examples": "Your example boxes",
    "coco": "Everyday objects (COCO)",
}
AI_MODE_CAPTIONS = {
    "labels": "Looks for each label by its name or description.",
    "examples": "Finds objects like the boxes you have saved.",
    "coco": "80 fixed classes such as people, vehicles and animals.",
}

# Starting confidence per mode (see config.py for why).
DEFAULT_CONFIDENCE = AI_DEFAULT_CONFIDENCE

with inspector:
    if open_session:
        started = datetime.fromisoformat(open_session["started_at"])
        elapsed = (datetime.now(timezone.utc) - started).total_seconds()

        st.markdown(
            f'<div class="vl-session"><p><b>{MODE_LABELS[open_session["mode"]]} session running</b></p>'
            f'<p class="vl-note">{elapsed:.0f} s when this page was drawn. It stops when you mark '
            "the image as completed.</p></div>",
            unsafe_allow_html=True,
        )

        if st.button("Cancel session", key=f"cancel_session_{selected_image_id}"):
            cancel_session(open_session["session_id"])
            st.rerun()

    ui.section("AI suggestions", flush=not open_session)

    ai_mode = st.radio(
        "AI suggests",
        options=list(AI_MODES),
        format_func=AI_MODES.get,
        captions=[AI_MODE_CAPTIONS[mode] for mode in AI_MODES],
        key="ai_mode",
        label_visibility="collapsed",
    )

    # Second model for the label and example modes, when its weights exist.
    use_sam3 = False

    if ai_mode in ("labels", "examples") and sam3_available():
        ai_model = st.radio(
            "Model",
            options=["yoloe", "sam3"],
            format_func={"yoloe": "YOLOE-26 (fast)", "sam3": "SAM 3 (precise, slower)"}.get,
            key="ai_model",
            horizontal=True,
            help=(
                "YOLOE answers in about a second, even on a CPU. SAM 3 is a much larger model: "
                "usually more accurate, but it takes seconds to minutes per image without a GPU."
            ),
        )
        use_sam3 = ai_model == "sam3"

    ai_ready = True

    if ai_mode == "labels":
        prompt_table = label_prompts(classes)

        if prompt_table:
            ui.note(f"Looking for {describe_prompts(prompt_table)}.")
        else:
            ai_ready = False
            ui.note("Add a label below first; the AI looks for your labels.")

    elif ai_mode == "examples" and use_sam3:
        # SAM 3 takes example boxes from the image it searches.
        sam3_exemplars = {}

        for item in saved_annotations:
            sam3_exemplars.setdefault(item["class_id"], []).append(
                (item["x_min"], item["y_min"], item["x_max"], item["y_max"])
            )

        if sam3_exemplars:
            ui.note(
                "SAM 3 looks for more objects like the boxes saved on this image: "
                + ", ".join(
                    f"{class_names[cid]} ({len(boxes)})"
                    for cid, boxes in sam3_exemplars.items() if cid in class_names
                )
                + "."
            )
        else:
            ai_ready = False
            ui.note(
                "Draw and save one box of a label on this image; SAM 3 then finds "
                "the other objects like it here."
            )

    elif ai_mode == "examples":
        project_annotations = get_project_annotations(project_id)
        examples, example_counts = select_examples(project_annotations, selected_image_id)
        example_labels = [cid for cid in class_names if example_counts.get(cid)]
        without_examples = [class_names[cid] for cid in class_names if not example_counts.get(cid)]

        if example_labels:
            ui.note(
                "Examples: "
                + ", ".join(f"{class_names[cid]} ({example_counts[cid]})" for cid in example_labels)
                + f" from {ui.plural(len(examples), 'image')}."
                + (f" No examples yet for {', '.join(without_examples)}." if without_examples else "")
            )
        else:
            ai_ready = False
            ui.note(
                "No saved boxes in this project yet. Draw and save a box of a label "
                "(here or on another image); it is then used as an example."
            )

    else:
        ui.note("Choose a project label when you accept a suggestion.")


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

    if use_sam3:
        detector = get_sam3_detector()

        if ai_mode == "labels":
            output = detector.detect_text(
                image_path, [text for text, _ in prompt_table], confidence
            )
            return (
                output,
                to_label_predictions(output["predictions"], prompt_table),
                f"{detector.name}/text",
            )

        prompt_by_id = {}

        for text, label in label_prompts(classes):
            prompt_by_id.setdefault(label["class_id"], text)  # first phrase per label
        exemplar_ids = [cid for cid in sam3_exemplars if cid in class_names]
        output = detector.detect_exemplars(
            image_path,
            [(prompt_by_id.get(cid, class_names[cid]), sam3_exemplars[cid]) for cid in exemplar_ids],
            confidence,
        )
        table = [
            (class_names[cid], {"class_id": cid, "name": class_names[cid]})
            for cid in exemplar_ids
        ]
        return (
            output,
            to_label_predictions(output["predictions"], table),
            f"{detector.name}/exemplars",
        )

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


with inspector:
    ai_confidence = st.slider(
        "Confidence",
        min_value=0.01,
        max_value=0.95,
        value=(SAM3_DEFAULT_CONFIDENCE if use_sam3 else DEFAULT_CONFIDENCE)[ai_mode],
        step=0.01,
        # One setting per mode and model: they score on different scales.
        key=f"ai_confidence_{ai_mode}{'_sam3' if use_sam3 else ''}",
        help="Lower it if objects are missed, raise it if there are too many wrong boxes.",
    )

    run_ai = st.button(
        "Suggest boxes",
        type="primary" if not (saved_boxes or st.session_state.canvas_boxes) else "secondary",
        width="stretch",
        disabled=manual_session or not ai_ready,
        help="Switched off during a manual timed session." if manual_session else None,
    )

    if run_ai:
        try:
            with st.spinner("Looking for objects…"):
                ai_output, ai_predictions, ai_model_name = run_ai_detection(ai_confidence)

            stored_size = (selected_record["width"], selected_record["height"])
            model_size = (ai_output["image_width"], ai_output["image_height"])

            if model_size != stored_size:
                # Boxes would be misplaced, e.g. EXIF rotation handled differently.
                st.session_state.ai_message = (
                    selected_image_id,
                    "warning",
                    f"The model saw the image as {model_size[0]}×{model_size[1]} "
                    f"but it is stored as {stored_size[0]}×{stored_size[1]}, "
                    "so no suggestions were added."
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
                    f"Found {ui.plural(ai_output['count'], 'object')} at confidence "
                    f"{ai_confidence:.2f} or higher and added "
                    f"{ui.plural(len(new_suggestions), 'suggestion')}."
                )

                if skipped:
                    message += (
                        f" Skipped {skipped} that overlap existing boxes "
                        "or were too small."
                    )

                message += f" {ai_model_name} on {ai_output['device']}."

                st.session_state.ai_message = (selected_image_id, "note", message)

                # Redraw from the top so the navigator and the button
                # emphasis see the new suggestions.
                st.rerun()

        except Exception as error:
            st.session_state.ai_message = (
                selected_image_id,
                "error",
                f"AI detection failed: {error}"
            )

    ai_message = st.session_state.get("ai_message")

    if ai_message and ai_message[0] == selected_image_id:
        if ai_message[1] == "note":
            ui.note(ai_message[2])
        else:
            getattr(st, ai_message[1])(ai_message[2])


# --------------------------------------------------
# 7B. Stage: the canvas
# --------------------------------------------------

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

with stage:
    result = annotation_canvas(
        image_bytes=image_bytes,
        mime_type=display_mime,
        boxes=display_boxes,
        key=canvas_key
    )

    ui.facts([
        ("File", selected_record["original_name"]),
        ("Size", f"{image_width} × {image_height} px"),
        ("File size", f"{selected_record['file_size'] / 1024:.1f} KB"),
        ("Format", selected_record["mime_type"].split("/")[-1].upper()),
        ("Images in project", len(image_records)),
    ])


# ==================================================
# 8. PROCESS CANVAS CHANGES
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
# 9. REVIEW AND SAVE NEW BOXES
# ==================================================

draft_boxes = st.session_state.canvas_boxes
ai_draft_count = sum(is_ai_draft(box) for box in draft_boxes)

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


SOURCE_WORDS = {"manual": "drawn by hand", "ai": "from the AI", "ai_corrected": "corrected"}

with inspector:
    ui.section(
        "Review",
        f"{len(draft_boxes)} unsaved" if draft_boxes else None,
    )

    save_message = st.session_state.pop("save_message", None)

    if save_message and save_message[0] == selected_image_id:
        for level, text in save_message[1]:
            if level == "success":
                st.toast(text)
            else:
                getattr(st, level)(text)

    if not draft_boxes:
        ui.note("Draw on the image, or ask the AI for suggestions. New boxes appear here to review.")

    for index, box in enumerate(draft_boxes):
        from_ai = is_ai_draft(box)

        with st.container(key=f"vl_draft_{draft_widget_key('row', box, index)}"):
            if from_ai:
                heading = (
                    f'<span class="vl-key suggested">{escape(box["ai_class_name"])}</span>'
                    f'<span class="vl-num">{box["confidence"]:.0%}</span>'
                )
            else:
                heading = '<span class="vl-key drawn">Drawn box</span>'

            st.markdown(
                f'<p class="vl-draft-head"><span class="vl-num vl-draft-no">{index + 1}</span>{heading}</p>',
                unsafe_allow_html=True,
            )

            options = class_options_for(box)

            pick, accept, reject = st.columns([2.2, 1, 1], vertical_alignment="center", gap="small")

            with pick:
                if options:
                    selected_classes[index] = st.selectbox(
                        "Label",
                        options=options,
                        index=default_option_index(box, options),
                        format_func=option_label,
                        key=draft_widget_key("class", box, index),
                        label_visibility="collapsed",
                    )
                else:
                    ui.note("Add a label below before saving this box.")

            with accept:
                if st.button(
                    "Accept" if from_ai else "Save",
                    key=draft_widget_key("draft_save", box, index),
                    disabled=index not in selected_classes,
                    width="stretch",
                ):
                    try:
                        source = save_draft(box, selected_classes[index])

                        if source is None:
                            messages = [("warning", "Skipped a duplicate box.")]
                        else:
                            messages = [("success", f"Saved 1 box ({SOURCE_WORDS[source]}).")]

                        st.session_state.canvas_boxes.pop(index)
                        st.session_state.canvas_revision += 1
                        st.session_state.save_message = (selected_image_id, messages)
                        st.rerun()

                    except ValueError as error:
                        st.error(f"Could not save this box: {error}")

            with reject:
                if st.button(
                    "Reject" if from_ai else "Delete",
                    key=draft_widget_key("draft_delete", box, index),
                    width="stretch",
                    type="tertiary",
                ):
                    st.session_state.canvas_boxes.pop(index)
                    st.session_state.canvas_revision += 1
                    st.rerun()

            corrected = (
                from_ai and index in selected_classes
                and resolve_source(box, option_class_name(selected_classes[index])) == "ai_corrected"
            )
            ui.note(
                f"x {box['x_min']:.0f}–{box['x_max']:.0f}, y {box['y_min']:.0f}–{box['y_max']:.0f}"
                + ("; saved as corrected" if corrected else "")
            )

    if draft_boxes and len(selected_classes) == len(draft_boxes):
        if st.button(
            "Save box" if len(draft_boxes) == 1 else f"Save all {len(draft_boxes)} boxes",
            key="save_all_drafts",
            type="primary",
            width="stretch",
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
                    detail = ", ".join(f"{n} {SOURCE_WORDS[s]}" for s, n in sorted(counts.items()))
                    messages.append((
                        "success",
                        f"Saved {ui.plural(sum(counts.values()), 'box', 'boxes')}: {detail}."
                    ))
                if duplicate_count:
                    messages.append((
                        "warning",
                        f"Skipped {ui.plural(duplicate_count, 'duplicate box', 'duplicate boxes')}."
                    ))

                st.session_state.save_message = (selected_image_id, messages)
                st.rerun()

            except Exception as error:
                st.error(f"Could not save the boxes: {error}")


# ==================================================
# 10. SAVED BOXES AND LABEL CHANGES
# ==================================================

saved_annotations = get_annotations_for_image(selected_image_id)

with inspector:
    ui.section("Saved boxes", f"{len(saved_annotations)} on this image")

    # Show the confirmation once, right after the update.
    if st.session_state.pop("last_class_update_debug", None):
        st.toast("Label updated.")

    if saved_annotations:
        per_label = {}
        for item in saved_annotations:
            per_label[item["class_name"]] = per_label.get(item["class_name"], 0) + 1

        st.markdown(
            '<p class="vl-saved-summary">'
            + "".join(
                f'<span><b class="vl-num">{count}</b> {escape(name)}</span>'
                for name, count in sorted(per_label.items(), key=lambda pair: -pair[1])
            )
            + "</p>",
            unsafe_allow_html=True,
        )

        with st.expander("Change labels or delete boxes"):
            for number, item in enumerate(saved_annotations, start=1):
                # A form submits the selected class and the update action
                # together, avoiding separate-widget state ambiguity.
                with st.form(key=f"edit_class_form_{item['annotation_id']}", border=False):
                    label_col, update_col = st.columns([2.2, 1], vertical_alignment="bottom", gap="small")

                    with label_col:
                        class_id_options = list(class_names.keys())

                        current_index = (
                            class_id_options.index(item["class_id"])
                            if item["class_id"] in class_id_options
                            else 0
                        )

                        new_class_id = st.selectbox(
                            f"Box {number}: x {item['x_min']:.0f}–{item['x_max']:.0f}, "
                            f"y {item['y_min']:.0f}–{item['y_max']:.0f}",
                            options=class_id_options,
                            index=current_index,
                            format_func=lambda cid: class_names[cid],
                            key=f"edit_class_{item['annotation_id']}",
                        )

                    with update_col:
                        submitted = st.form_submit_button("Update", width="stretch")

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
                                raise RuntimeError("Annotation not found after update.")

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
                    f"Delete box {number}",
                    key=f"saved_delete_{item['annotation_id']}",
                    type="tertiary",
                ):
                    delete_annotation(item["annotation_id"])
                    st.session_state.canvas_revision += 1
                    flash("success", "Box deleted.")
                    st.rerun()
    else:
        ui.note("Accepted and drawn boxes are listed here once saved.")


# ==================================================
# 11. TIMED SESSION (manual vs AI-assisted)
# ==================================================

with inspector:
    if not open_session:
        ui.section("Timed session")

        if selected_record["annotation_status"] != "Pending":
            ui.note(
                "Timed sessions start on images without boxes, so the time covers "
                "the whole job. Open a pending image to start one."
            )

        else:
            session_mode = st.radio(
                "Mode",
                options=list(MODES),
                format_func=MODE_LABELS.get,
                horizontal=True,
                key=f"session_mode_{selected_image_id}",
                label_visibility="collapsed",
            )

            ui.note(
                "Manual switches the AI off. The clock stops when you mark the "
                "image as completed. Results are on the Effort page."
            )

            if st.button("Start timed session", key=f"start_session_{selected_image_id}"):
                start_session(selected_image_id, session_mode)

                # Start from a clean canvas.
                st.session_state.canvas_boxes = []
                st.session_state.canvas_revision = st.session_state.get("canvas_revision", 0) + 1
                st.session_state.pop("ai_message", None)
                st.rerun()


# ==================================================
# 12. LABELS OF THIS PROJECT
# ==================================================

with inspector:
    ui.section("Labels", ui.plural(len(classes), "label"))

    if classes:
        ui.note(", ".join(escape(item["name"]) for item in classes) + ". Rename or remove them on Projects.",
                html=True)

    with st.form("add_class_form", clear_on_submit=True, border=False):
        name_col, add_col = st.columns([2.2, 1], vertical_alignment="bottom", gap="small")

        with name_col:
            new_class_name = st.text_input(
                "New label",
                placeholder="e.g. Pothole, Platelet, Invoice total",
                label_visibility="collapsed",
            )

        with add_col:
            add_class_button = st.form_submit_button("Add label", width="stretch")

        if add_class_button:
            try:
                add_class(new_class_name, project_id)
                st.rerun()
            except ValueError as error:
                st.error(str(error))


st.html(
    """
<style>
/* Navigator */
.stApp .st-key-vl_nav { border-bottom: 1px solid var(--vl-rule); padding-bottom: 0.9rem; margin-bottom: 0.6rem; }
.stApp .vl-where { display: flex; gap: 1rem; align-items: center; margin: 0; font-size: 0.875rem;
                   color: var(--vl-slate); white-space: nowrap; }

/* Inspector */
.stApp .vl-session { border-left: 2px solid var(--vl-ink); padding: 0.1rem 0 0.1rem 0.8rem; margin-bottom: 0.4rem; }
.stApp .vl-session p { margin: 0; }
.stApp .vl-draft-head { display: flex; align-items: center; gap: 0.6rem; margin: 0; font-size: 0.9rem; }
.stApp .vl-draft-head .vl-num { color: var(--vl-slate); }
.stApp .vl-draft-no { min-width: 1.2rem; }
.stApp [class*="st-key-vl_draft_"] { gap: 0.35rem; padding: 0.55rem 0 0.7rem; border-bottom: 1px solid var(--vl-rule); }
.stApp .vl-key.drawn { color: var(--vl-ink); }
.stApp .vl-key.drawn::before { border-color: var(--vl-ink); }
.stApp .vl-saved-summary { display: flex; flex-wrap: wrap; gap: 0.3rem 1.2rem; margin: 0 0 0.6rem; font-size: 0.9rem; }
.stApp .vl-saved-summary span { display: inline-flex; gap: 0.35rem; align-items: center; }
.stApp .vl-saved-summary span::before { content: ""; width: 12px; border-top: 2px solid var(--vl-saved); }
.stApp .vl-saved-summary b { font-weight: 600; }

/* Below 1100 px the inspector moves under the stage. */
@media (max-width: 1100px) {
  .stApp .st-key-vl_workspace [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] iframe) {
    flex-wrap: wrap;
  }
  .stApp .st-key-vl_workspace [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] iframe) > [data-testid="stColumn"] {
    flex: 1 1 100% !important; width: 100% !important; min-width: 100% !important;
  }
  /* The two navigator groups go on separate lines. */
  .stApp .st-key-vl_nav [data-testid="stHorizontalBlock"]:has(.st-key-vl_nav_move) { flex-wrap: wrap; row-gap: 0.6rem; }
  .stApp .st-key-vl_nav [data-testid="stHorizontalBlock"]:has(.st-key-vl_nav_move) > [data-testid="stColumn"] {
    flex: 1 1 100% !important; width: 100% !important; min-width: 100% !important;
  }
}

/* Phones: keep Previous, the picker and Next on one line, and the
   actions side by side, instead of one per line. */
@media (max-width: 640px) {
  .stApp .st-key-vl_nav_move [data-testid="stHorizontalBlock"],
  .stApp .st-key-vl_nav_act [data-testid="stHorizontalBlock"] { flex-wrap: wrap; row-gap: 0.5rem; }
  .stApp .st-key-vl_nav_move [data-testid="stColumn"],
  .stApp .st-key-vl_nav_act [data-testid="stColumn"] {
    min-width: 0 !important; width: auto !important; flex: 0 1 auto !important;
  }
  .stApp .st-key-vl_nav_move [data-testid="stColumn"]:nth-child(2) { flex: 1 1 0 !important; }
  .stApp .st-key-vl_nav_move [data-testid="stColumn"]:nth-child(4),
  .stApp .st-key-vl_nav_act [data-testid="stColumn"]:nth-child(3) { flex: 1 1 100% !important; }
  .stApp .st-key-vl_nav_act [data-testid="stColumn"]:nth-child(1),
  .stApp .st-key-vl_nav_act [data-testid="stColumn"]:nth-child(2) { flex: 1 1 0 !important; }
}
</style>
"""
)
