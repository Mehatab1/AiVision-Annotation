
from html import escape
from pathlib import Path

import streamlit as st

from config import EXPORT_DIR

from src import ui
from src.export import EXPORT_SCOPES, count_export, export_dataset


project = ui.page_header(
    "Export",
    "Download the images with their boxes, as COCO JSON and YOLO labels.",
)
project_id = project["project_id"]

SCOPES = {
    "completed": ("Completed images", "Recommended for a final dataset."),
    "annotated": ("Completed and in progress", "Every image that has boxes."),
}
FILES = (
    ("images/", "The original files, as uploaded. TIFF and 16-bit images stay unchanged."),
    ("annotations.coco.json", "COCO detection format. Each box records whether it was drawn, "
                              "accepted from the AI or corrected."),
    ("labels/", "One YOLO text file per image."),
    ("data.yaml, classes.txt", "Every label of this project, in a fixed order."),
    ("README.txt", "Counts and what each field means."),
)
SOURCES = (
    ("manual", "drawn by hand", ""),
    ("ai", "accepted from the AI", "suggested"),
    ("ai_corrected", "corrected after the AI", "suggested"),
)

main, side = st.columns([1.15, 1], gap="large")

with main:
    ui.section("What to include", flush=True)

    scope = st.radio(
        "Images to include",
        options=list(EXPORT_SCOPES.keys()),
        format_func=lambda key: SCOPES[key][0],
        captions=[SCOPES[key][1] for key in EXPORT_SCOPES],
        key="export_scope",
        label_visibility="collapsed",
    )

    image_count, box_count = count_export(scope, project_id)

    if image_count:
        st.markdown(
            f'<p class="vl-export-count"><span class="vl-num">{image_count:,}</span> '
            f'{"image" if image_count == 1 else "images"} and '
            f'<span class="vl-num">{box_count:,}</span> {"box" if box_count == 1 else "boxes"}</p>',
            unsafe_allow_html=True,
        )
    else:
        ui.empty(
            "No images to export yet.",
            "Mark images as completed on the Annotate page, or include images in progress.",
        )

    clicked = st.button("Create export", type="primary", disabled=image_count == 0)

    if clicked:
        try:
            with st.spinner("Writing the zip…"):
                zip_path, summary = export_dataset(scope=scope, project_id=project_id)

            st.session_state["last_export"] = (project_id, str(zip_path), summary)

        except Exception as error:
            st.error(f"Export failed: {error}")

with side:
    ui.section("What the zip contains", flush=True)
    rows = "".join(
        f'<li><code>{escape(name)}</code><span>{escape(text)}</span></li>' for name, text in FILES
    )
    st.markdown(f'<ul class="vl-tree">{rows}</ul>', unsafe_allow_html=True)

last_export = st.session_state.get("last_export")

# Only show the download for the project it was made from.
if last_export and last_export[0] == project_id:
    _, zip_path, summary = last_export
    zip_name = Path(zip_path).name

    ui.section(
        "Ready to download",
        f"{ui.plural(summary['images'], 'image')}, {ui.plural(summary['annotations'], 'box', 'boxes')}",
    )

    left, right = st.columns([1.15, 1], gap="large")

    with left:
        with open(zip_path, "rb") as file:
            st.download_button(
                "Download zip",
                data=file.read(),
                file_name=zip_name,
                mime="application/zip",
                type="primary",
            )
        ui.note(f"Saved as {zip_name} in {EXPORT_DIR}.")

        if summary["by_source"]:
            parts = []
            for source, words, key in SOURCES:
                count = summary["by_source"].get(source, 0)
                if count:
                    css = f"vl-key {key}" if key else "vl-key"
                    parts.append(f'<span class="{css}"><b class="vl-num">{count:,}</b>&nbsp;{words}</span>')
            st.markdown(f'<p class="vl-sources">{"".join(parts)}</p>', unsafe_allow_html=True)

    with right:
        ui.table(
            ["Label", "Boxes"],
            [[name, f"{count:,}"] for name, count in summary["by_class"].items()],
            numeric={1},
        )

st.html(
    """
<style>
.stApp .vl-export-count { font-size: 1.35rem; margin: 1.1rem 0 1rem; font-variation-settings: "wdth" 85; }
.stApp .vl-export-count .vl-num { font-weight: 600; }
.stApp .stMarkdown ul.vl-tree { list-style: none; margin: 0.5rem 0 0; padding: 0; }
.stApp .stMarkdown ul.vl-tree li { display: grid; grid-template-columns: 12.5rem 1fr; gap: 1rem; margin: 0;
              padding: 0.6rem 0; border-bottom: 1px solid var(--vl-rule); font-size: 0.9rem; }
.stApp .stMarkdown ul.vl-tree li:last-child { border-bottom: 0; }
.stApp .vl-tree code { background: none; padding: 0; color: var(--vl-ink); font-size: 0.85rem; white-space: normal; }
.stApp .vl-tree span { color: var(--vl-slate); line-height: 1.45; }
.stApp .vl-sources { display: flex; flex-direction: column; gap: 0.35rem; margin-top: 1.2rem; font-size: 0.925rem; }
.stApp .vl-sources .vl-key:not(.saved):not(.suggested)::before { border-color: var(--vl-ink); }
.stApp .vl-sources .vl-key { color: var(--vl-ink); }
.stApp .vl-sources b { font-weight: 600; }
@media (max-width: 640px) { .stApp .stMarkdown ul.vl-tree li { grid-template-columns: 1fr; gap: 0.2rem; } }
</style>
"""
)
