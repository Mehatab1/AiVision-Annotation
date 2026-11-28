
from html import escape

import streamlit as st

from config import ALLOWED_EXTENSIONS, MAX_UPLOAD_MB

from src import ui
from src.storage import (
    save_uploaded_image,
    get_all_images,
    delete_image,
    get_thumbnail_path,
)

# Page setup, database initialisation and navigation live in app.py.

UPLOAD_TYPES = sorted(extension.lstrip(".") for extension in ALLOWED_EXTENSIONS)
STATUSES = ("Pending", "In Progress", "Completed")

project = ui.page_header("Dataset", wide=True)
project_id = project["project_id"]

images = get_all_images(project_id)
counts = {status: sum(image["annotation_status"] == status for image in images) for status in STATUSES}
total_size = sum(image["file_size"] for image in images)


# -------------------------------------------------
# Progress
# -------------------------------------------------

summary_col, upload_col = st.columns([1, 1], gap="large")

with summary_col:
    if images:
        st.markdown(
            f'<p class="vl-count"><span class="vl-num">{len(images):,}</span> '
            f'{"image" if len(images) == 1 else "images"}</p>',
            unsafe_allow_html=True,
        )
        ui.progress(counts["Completed"], counts["In Progress"], counts["Pending"])
        ui.note(f"{total_size / (1024 * 1024):.2f} MB on disk."
                + (f" {project['description']}" if project["description"] else ""))
    else:
        ui.empty(
            "No images in this project yet.",
            "Add some on the right. They stay on this computer.",
        )


# -------------------------------------------------
# Image upload
# -------------------------------------------------

with upload_col:
    uploaded_files = st.file_uploader(
        f"Add images to {project['name']}",
        type=UPLOAD_TYPES,
        accept_multiple_files=True,
        help=(
            f"JPEG, PNG, WebP, TIFF or BMP, up to {MAX_UPLOAD_MB} MB each. "
            "Greyscale, 16-bit and transparent images work; multi-page TIFFs "
            "use the first page."
        ),
    )

    if uploaded_files:
        label = f"Import {ui.plural(len(uploaded_files), 'image')}"
    else:
        label = "Import images"

    if st.button(label, type="primary", disabled=not uploaded_files):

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
                errors.append(f"{uploaded_file.name}: {error}")

            progress.progress((index + 1) / len(uploaded_files))

        # Keep the results visible after the rerun that refreshes the gallery.
        st.session_state.import_messages = (
            [("success", f"Imported {ui.plural(successful, 'image')}.")] if successful else []
        ) + (
            [("info", f"Skipped {ui.plural(duplicates, 'image')} already in this project.")]
            if duplicates else []
        ) + [("error", error) for error in errors]

        st.rerun()

    for level, text in st.session_state.pop("import_messages", []):
        if level == "success":
            st.toast(text)
        else:
            getattr(st, level)(text)


# -------------------------------------------------
# Gallery
# -------------------------------------------------

search_col, filter_col = st.columns([1, 1.4], gap="large", vertical_alignment="bottom")

with search_col:
    search = st.text_input(
        "Search images",
        placeholder="Search by file name",
        label_visibility="collapsed",
    )

with filter_col:
    status_names = {
        "All": f"All {len(images)}",
        "Pending": f"Pending {counts['Pending']}",
        "In Progress": f"In progress {counts['In Progress']}",
        "Completed": f"Completed {counts['Completed']}",
    }
    status_filter = st.segmented_control(
        "Annotation status",
        options=list(status_names),
        format_func=status_names.get,
        default="All",
        key="dataset_status_filter",
        label_visibility="collapsed",
    ) or "All"

filtered_images = [
    image for image in images
    if search.lower() in image["original_name"].lower()
    and (status_filter == "All" or image["annotation_status"] == status_filter)
]

if images:
    ui.section(
        "Images",
        f"Showing {len(filtered_images):,} of {len(images):,}",
    )

if images and not filtered_images:
    ui.empty("No images match.", "Clear the search or pick another status.")

# One CSS grid (see the style below), so the number of columns follows
# the screen width: about six on a wide screen, two on a phone.
with st.container(key="vl_gallery"):
    for image in filtered_images:
        with st.container(key=f"vl_tile_{image['image_id']}"):
            thumbnail = get_thumbnail_path(image["image_id"])

            if thumbnail.exists():
                st.image(str(thumbnail), width="stretch")

            st.markdown(
                f'<p class="vl-file" title="{escape(image["original_name"])}">'
                f'{escape(image["original_name"])}</p>'
                f'<p class="vl-file-meta">{ui.status_html(image["annotation_status"])}'
                f'<span class="vl-num">{image["width"]} × {image["height"]}</span></p>',
                unsafe_allow_html=True,
            )

            if st.button(
                "Annotate",
                key=f"annotate_{image['image_id']}",
                width="stretch",
            ):
                # Picked up by the Annotate page before its image
                # selector is drawn.
                st.session_state["open_image_id"] = image["image_id"]
                st.switch_page("views/annotate.py")

            with st.popover("Details", width="stretch", type="tertiary"):
                ui.facts([
                    ("Size", f"{image['width']} × {image['height']} px"),
                    ("File size", f"{image['file_size'] / 1024:.1f} KB"),
                    ("Format", image["mime_type"]),
                    ("Uploaded", image["created_at"][:16].replace("T", " ")),
                ])
                ui.note(f"Image {image['image_id']}. SHA-256 {image['file_hash'][:16]}…")

                if st.button(
                    "Delete image",
                    key=f"delete_{image['image_id']}",
                    type="secondary",
                ):
                    delete_image(image["image_id"])
                    st.session_state.import_messages = [("success", "Image deleted.")]
                    st.rerun()

st.html(
    """
<style>
.stApp .vl-count { font-size: 1.35rem; font-weight: 600; margin: 0.2rem 0 0.7rem; line-height: 1.1;
                   font-variation-settings: "wdth" 85; }
.stApp .vl-file { margin: 0.45rem 0 0.15rem; font-size: 0.9rem; font-weight: 500;
                  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.stApp .vl-file-meta { display: flex; justify-content: space-between; gap: 0.5rem; margin: 0 0 0.35rem;
                       font-size: 0.8rem; color: var(--vl-slate); }
.stApp .st-key-vl_gallery {
  display: grid !important;
  grid-template-columns: repeat(auto-fill, minmax(190px, 1fr));
  gap: 1.75rem 1.25rem;
}
.stApp [class*="st-key-vl_tile_"] { gap: 0.3rem; }
.stApp [class*="st-key-vl_tile_"] [data-testid="stPopover"] button { min-height: 0; padding-top: 0.2rem; padding-bottom: 0.2rem; }
@media (max-width: 640px) {
  .stApp .st-key-vl_gallery { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1.4rem 0.9rem; }
}
.stApp [data-testid="stImage"] img { border-radius: 4px; background: var(--vl-mist);
                                     aspect-ratio: 4 / 3; object-fit: cover; }
</style>
"""
)
