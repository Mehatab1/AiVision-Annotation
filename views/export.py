
import streamlit as st

from config import EXPORT_DIR

from src.export import EXPORT_SCOPES, count_export, export_dataset


st.title("📦 Export")
st.caption(
    "Download annotations with their images in COCO JSON and YOLO format."
)

scope_labels = {
    "completed": "Completed images only (recommended for a final dataset)",
    "annotated": "All annotated images (Completed and In Progress)",
}

scope = st.radio(
    "Images to include",
    options=list(EXPORT_SCOPES.keys()),
    format_func=lambda key: scope_labels[key],
    key="export_scope",
)

image_count, box_count = count_export(scope)

col1, col2 = st.columns(2)
col1.metric("Images", image_count)
col2.metric("Boxes", box_count)

if image_count == 0:
    st.info(
        "No images match. Mark images as completed on the Annotate page, "
        "or include In Progress images."
    )

st.markdown(
    """
    The zip contains:
    - `images/` with the image files (EXIF rotation applied)
    - `annotations.coco.json` in COCO detection format
    - `labels/`, `data.yaml` and `classes.txt` in YOLO format
    - `README.txt` with counts and the meaning of each field

    Each COCO box keeps its origin in `attributes.source`
    (`manual`, `ai` or `ai_corrected`).
    """
)

if st.button("Create export", type="primary", disabled=image_count == 0):
    try:
        with st.spinner("Writing export..."):
            zip_path, summary = export_dataset(scope=scope)

        st.session_state["last_export"] = (str(zip_path), summary)

    except Exception as error:
        st.error(f"Export failed: {error}")

last_export = st.session_state.get("last_export")

if last_export:
    zip_path, summary = last_export

    st.success(
        f"Exported {summary['images']} image(s) and "
        f"{summary['annotations']} box(es) to {zip_path}"
    )

    st.dataframe(
        [
            {"Class": name, "Boxes": count}
            for name, count in summary["by_class"].items()
        ],
        hide_index=True,
    )

    if summary["by_source"]:
        st.caption(
            "Box sources: " + ", ".join(
                f"{count} {source}"
                for source, count in summary["by_source"].items()
            )
        )

    with open(zip_path, "rb") as file:
        st.download_button(
            "Download zip",
            data=file.read(),
            file_name=zip_path.split("/")[-1],
            mime="application/zip",
        )

st.caption(f"Exports are also saved in {EXPORT_DIR}.")
