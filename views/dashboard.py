
import streamlit as st

from config import ALLOWED_EXTENSIONS, MAX_UPLOAD_MB

from src.project_context import current_project
from src.storage import (
    save_uploaded_image,
    get_all_images,
    delete_image,
    get_thumbnail_path,
)

# Page setup, database initialisation and navigation live in app.py.

UPLOAD_TYPES = sorted(extension.lstrip(".") for extension in ALLOWED_EXTENSIONS)

project = current_project()
project_id = project["project_id"]

# -------------------------------------------------
# Dashboard
# -------------------------------------------------

st.title(f"🖼️ {project['name']}")

st.caption(
    project["description"]
    or "Images in this project. Switch project in the sidebar."
)

images = get_all_images(project_id)

total_images = len(images)

total_size = sum(
    image["file_size"] for image in images
)

pending = sum(
    image["annotation_status"] == "Pending"
    for image in images
)

completed = sum(
    image["annotation_status"] == "Completed"
    for image in images
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Images", total_images)

col2.metric(
    "Storage Used",
    f"{total_size / (1024 * 1024):.2f} MB"
)

col3.metric("Pending", pending)

col4.metric("Completed", completed)

st.divider()

# -------------------------------------------------
# Image upload
# -------------------------------------------------

st.subheader("Upload Images")

uploaded_files = st.file_uploader(
    f"Select images to add to {project['name']}",
    type=UPLOAD_TYPES,
    accept_multiple_files=True,
    help=(
        f"JPEG, PNG, WebP, TIFF or BMP, up to {MAX_UPLOAD_MB} MB each. "
        "Greyscale, 16-bit and transparent images work; multi-page TIFFs "
        "use the first page."
    ),
)

if st.button(
    "Import Images",
    type="primary",
    disabled=not uploaded_files,
):

    successful = 0
    duplicates = 0
    errors = []

    progress = st.progress(0)

    for index, uploaded_file in enumerate(uploaded_files):

        try:

            record, created = save_uploaded_image(
                uploaded_file.name,
                uploaded_file.getvalue(),
                project_id,
            )

            if created:
                successful += 1
            else:
                duplicates += 1

        except Exception as error:

            errors.append(
                f"{uploaded_file.name}: {error}"
            )

        progress.progress(
            (index + 1) / len(uploaded_files)
        )

    # Keep the results visible after the rerun that refreshes the gallery.
    st.session_state.import_messages = (
        [("success", f"Imported {successful} image(s).")] if successful else []
    ) + (
        [("info", f"Skipped {duplicates} image(s) already in this project.")]
        if duplicates else []
    ) + [("error", error) for error in errors]

    st.rerun()

for level, text in st.session_state.pop("import_messages", []):
    getattr(st, level)(text)

# -------------------------------------------------
# Dataset gallery
# -------------------------------------------------

st.divider()

st.subheader("Image Dataset")

search = st.text_input(
    "Search images",
    placeholder="Search by filename...",
)

status_filter = st.selectbox(
    "Annotation status",
    ["All", "Pending", "In Progress", "Completed"],
)

images = get_all_images(project_id)

filtered_images = [
    image for image in images
    if search.lower() in image["original_name"].lower()
    and (
        status_filter == "All"
        or image["annotation_status"] == status_filter
    )
]

st.caption(
    f"Showing {len(filtered_images)} of {len(images)} images"
)

if not filtered_images:

    st.info(
        "No images found. Upload some images to get started."
    )

else:

    gallery_columns = st.columns(3)

    for index, image in enumerate(filtered_images):

        column = gallery_columns[index % 3]

        with column:

            with st.container(border=True):

                thumbnail = get_thumbnail_path(
                    image["image_id"]
                )

                if thumbnail.exists():
                    st.image(
                        str(thumbnail),
                        use_container_width=True,
                    )

                st.markdown(
                    f"**{image['original_name']}**"
                )

                st.caption(
                    f"{image['width']} × {image['height']} px"
                )

                st.caption(
                    f"{image['file_size'] / 1024:.1f} KB"
                )

                status = image["annotation_status"]

                st.write(f"Status: **{status}**")

                with st.expander("Image details"):

                    st.text(
                        f"ID: {image['image_id']}"
                    )

                    st.text(
                        f"Uploaded: {image['created_at']}"
                    )

                    st.text(
                        f"Format: {image['mime_type']}"
                    )

                    st.text(
                        f"SHA-256: {image['file_hash']}"
                    )

                if st.button(
                    "Annotate",
                    key=f"annotate_{image['image_id']}",
                    type="primary",
                ):
                    # Picked up by the Annotate page before its gallery
                    # selector is drawn.
                    st.session_state["open_image_id"] = image["image_id"]
                    st.switch_page("views/annotate.py")

                if st.button(
                    "Delete Image",
                    key=f"delete_{image['image_id']}",
                    type="secondary",
                ):

                    delete_image(image["image_id"])

                    st.success("Image deleted.")

                    st.rerun()

# -------------------------------------------------
# Footer
# -------------------------------------------------

st.divider()

st.caption(
    "VisionLab | AI-Assisted Image Annotation Platform | "
    "Local storage and processing"
)
