
import streamlit as st

from config import (
    APP_TITLE,
    APP_VERSION,
    MAX_UPLOAD_MB,
)

from src.storage import (
    initialize_database,
    save_uploaded_image,
    get_all_images,
    delete_image,
    get_thumbnail_path,
)

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize persistent storage.
initialize_database()

# -------------------------------------------------
# Sidebar
# -------------------------------------------------

with st.sidebar:

    st.title("🖼️ VisionLab")

    st.caption("AI-Assisted Image Annotation Platform")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Image Dataset",
        ],
    )

    st.divider()

    st.caption(f"Version {APP_VERSION}")

# -------------------------------------------------
# Dashboard
# -------------------------------------------------

st.title("AI Image Annotation Platform")

st.caption(
    "Manage image datasets and prepare them for AI-assisted annotation."
)

images = get_all_images()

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
    "Select images to add to your dataset",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
    help=f"Maximum size: {MAX_UPLOAD_MB} MB per image.",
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

    if successful:
        st.success(
            f"Successfully imported {successful} image(s)."
        )

    if duplicates:
        st.info(
            f"Skipped {duplicates} duplicate image(s)."
        )

    for error in errors:
        st.error(error)

    st.rerun()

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

images = get_all_images()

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
