from src.annotation.database import get_images_for_class

import streamlit as st
import hashlib
from io import BytesIO

from PIL import Image

from src.storage import (
    initialize_database,
    save_uploaded_image,
    get_all_images,
    get_image_path,
)

from src.annotation.database import (
    initialize_annotation_tables,
    add_class,
    get_classes,
    create_annotation,
    get_annotations_for_image,
    get_images_for_class,
    update_annotation,
    delete_annotation,
)

from src.annotation.component import annotation_canvas


# ==================================================
# 1. INITIALIZATION
# ==================================================

st.set_page_config(
    page_title="AI Image Annotation Platform",
    page_icon="🎯",
    layout="wide"
)

initialize_database()
initialize_annotation_tables()

st.title("🎯 AI Image Annotation Platform")
st.caption("Milestone 5 — Editable Bounding Boxes")


# ==================================================
# 2. CLASS MANAGEMENT
# ==================================================

st.sidebar.header("Annotation Classes")

with st.sidebar.form("add_class_form"):
    new_class_name = st.text_input(
        "New class name",
        placeholder="e.g. Person, Car, Dog"
    )
    add_class_button = st.form_submit_button("Add Class")

    if add_class_button:
        try:
            add_class(new_class_name)
            st.sidebar.success("Class added successfully.")
            st.rerun()
        except ValueError as error:
            st.sidebar.error(str(error))

classes = get_classes()
class_names = {item["class_id"]: item["name"] for item in classes}

if classes:
    st.sidebar.subheader("Available Classes")
    for item in classes:
        st.sidebar.write(f"• {item['name']} (ID: {item['class_id']})")
else:
    st.sidebar.info("Add an annotation class to get started.")


# ==================================================
# 3. UPLOAD NEW IMAGE
# ==================================================

st.subheader("Upload New Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "webp"],
    key="gallery_image_uploader"
)

if uploaded_file is not None:

    try:
        uploaded_bytes = uploaded_file.getvalue()

        # Identify this upload so it is processed only once.
        upload_hash = hashlib.sha256(uploaded_bytes).hexdigest()

        last_processed_hash = st.session_state.get(
            "last_processed_upload_hash"
        )

        if upload_hash != last_processed_hash:

            record, created = save_uploaded_image(
                uploaded_file.name,
                uploaded_bytes
            )

            # Remember the upload after successful processing.
            st.session_state["last_processed_upload_hash"] = upload_hash

            # Select the uploaded image only on its first processing.
            st.session_state["selected_image_id"] = record["image_id"]

            if created:
                st.success("Image uploaded and added to the gallery.")
            else:
                st.info("This image already exists in your gallery.")

    except Exception as error:
        st.error(f"Image upload failed: {error}")
# ==================================================
# 4. IMAGE GALLERY
# ==================================================

st.divider()
st.subheader("🖼️ Image Gallery")

all_images = get_all_images()

if not all_images:
    st.info("Your gallery is empty. Upload an image to begin.")
    st.stop()

image_records = [dict(record) for record in all_images]
image_lookup = {record["image_id"]: record for record in image_records}
image_ids = list(image_lookup.keys())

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

st.subheader("Browse Images by Class")

if classes:

    class_options = {
        item["class_id"]: item["name"]
        for item in classes
    }

    selected_class_id = st.selectbox(
        "Select annotation class",
        options=list(class_options.keys()),
        format_func=lambda cid: class_options[cid],
        key="class_gallery_filter"
    )

    class_images = get_images_for_class(selected_class_id)

    if class_images:

        st.caption(
            f"{len(class_images)} image(s) found "
            f"for class: {class_options[selected_class_id]}"
        )

        class_image_options = {
            item["image_id"]: item["original_name"]
            for item in class_images
        }

        selected_class_image_id = st.selectbox(
            "Choose an image from this class",
            options=list(class_image_options.keys()),
            format_func=lambda image_id: class_image_options[image_id],
            key="class_gallery_image"
        )

        # Update the main gallery selection.
        st.session_state["selected_image_id"] = selected_class_image_id

    else:
        st.info(
            f"No images found for class "
            f"'{class_options[selected_class_id]}'."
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

image_bytes = image_path.read_bytes()
image = Image.open(BytesIO(image_bytes))
image_width, image_height = image.size

st.markdown(f"### Currently selected: {selected_record['original_name']}")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Gallery images", len(image_records))
col2.metric("Image width", f"{image_width} px")
col3.metric("Image height", f"{image_height} px")
col4.metric("File size", f"{selected_record['file_size'] / 1024:.1f} KB")

st.image(
    image,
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
    """
)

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
    mime_type=selected_record["mime_type"],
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
            new_drafts.append({
                "x_min": float(box["x_min"]),
                "y_min": float(box["y_min"]),
                "x_max": float(box["x_max"]),
                "y_max": float(box["y_max"]),
            })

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

draft_boxes = st.session_state.canvas_boxes
st.write(f"Unsaved boxes: **{len(draft_boxes)}**")

selected_classes = {}

if draft_boxes:
    if not classes:
        st.warning("Add at least one class before saving annotations.")
    else:
        class_ids = [item["class_id"] for item in classes]

        for index, box in enumerate(draft_boxes):
            st.markdown(f"**New Box {index + 1}**")

            col1, col2 = st.columns([4, 1])

            with col1:
                selected_classes[index] = st.selectbox(
                    "Assign class",
                    options=class_ids,
                    format_func=lambda cid: class_names[cid],
                    key=(
                        f"class_{selected_image_id}_"
                        f"{st.session_state.canvas_revision}_{index}"
                    )
                )

                st.caption(
                    f"X: {box['x_min']:.1f} – {box['x_max']:.1f} | "
                    f"Y: {box['y_min']:.1f} – {box['y_max']:.1f}"
                )

            with col2:
                if st.button(
                    "Delete",
                    key=f"draft_delete_{selected_image_id}_{index}"
                ):
                    st.session_state.canvas_boxes.pop(index)
                    st.session_state.canvas_revision += 1
                    st.rerun()

            st.divider()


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

if draft_boxes and classes:
    if st.button(
        "Save All New Annotations",
        type="primary",
        use_container_width=True
    ):
        saved_count = 0
        duplicate_count = 0

        try:
            for index, box in enumerate(draft_boxes):
                class_id = selected_classes[index]
                key = annotation_key(class_id, box)

                if key in existing_keys:
                    duplicate_count += 1
                    continue

                create_annotation(
                    image_id=selected_image_id,
                    class_id=class_id,
                    x_min=box["x_min"],
                    y_min=box["y_min"],
                    x_max=box["x_max"],
                    y_max=box["y_max"],
                )

                existing_keys.add(key)
                saved_count += 1

            st.session_state.canvas_boxes = []
            st.session_state.canvas_revision += 1

            if saved_count:
                st.success(f"Saved {saved_count} annotation(s).")
            if duplicate_count:
                st.warning(f"Skipped {duplicate_count} duplicate annotation(s).")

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
                "Class": item["class_name"],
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

    if st.session_state.get("last_class_update_debug"):
        st.success("Annotation class updated successfully.")

    if classes:
        st.markdown("**Change an annotation's class**")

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
                        "Class",
                        options=class_id_options,
                        index=current_index,
                        format_func=lambda cid: class_names[cid],
                        key=f"edit_class_{item['annotation_id']}"
                    )

                with col2:
                    submitted = st.form_submit_button("Update class")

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
                        st.error(f"Class update failed: {error}")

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
