
from html import escape

import streamlit as st

from config import APP_VERSION

from src import ui
from src.annotation.database import (
    add_class,
    count_class_usage,
    delete_class,
    get_classes,
    update_class,
)
from src.project_context import current_project, open_project
from src.projects import (
    create_project,
    delete_project,
    list_projects,
    parse_label_lines,
    update_project,
)


def _flash(level, text):
    st.session_state.setdefault("projects_flash", []).append((level, text))


# --------------------------------------------------
# Header, with "New project" where other pages have the switcher
# --------------------------------------------------

ui.apply_theme()

title_col, action_col = st.columns([3, 1], vertical_alignment="bottom", gap="large")

with title_col:
    st.title("Projects", anchor=False)
    ui.note("One project per dataset, with its own images, labels and exports.")

with action_col:
    with st.popover("New project", type="primary", width="stretch"):
        with st.form("create_project_form", clear_on_submit=True, border=False):
            name = st.text_input(
                "Name", placeholder="e.g. Blood cell counts", key="new_project_name"
            )
            description = st.text_input(
                "Description (optional)",
                placeholder="What is annotated and why",
                key="new_project_description",
            )
            labels_text = st.text_area(
                "Labels",
                placeholder=(
                    "One label per line, e.g.\nRBC: red blood cell\n"
                    "WBC: white blood cell\nPlatelet"
                ),
                help=(
                    "After a colon you can say what the AI should look for, if the "
                    "label name alone is unclear (an abbreviation, a code). "
                    "You can add, rename and remove labels later."
                ),
                key="new_project_labels",
            )

            if st.form_submit_button("Create project", type="primary"):
                try:
                    project_id = create_project(
                        name, description, parse_label_lines(labels_text)
                    )
                    open_project(project_id)
                    _flash("success", f"Created project '{' '.join(name.split())}'.")
                    st.rerun()

                except ValueError as error:
                    _flash("error", str(error))
                    st.rerun()

# Messages from the previous run, shown once.
for level, text in st.session_state.pop("projects_flash", []):
    if level == "success":
        st.toast(text)
    else:
        getattr(st, level)(text)


# --------------------------------------------------
# All projects
# --------------------------------------------------

current = current_project()
projects = list_projects()

ui.section("All projects", ui.plural(len(projects), "project"))

for row, project in enumerate(reversed(projects)):  # newest first
    is_current = project["project_id"] == current["project_id"]
    images, completed = project["images"], project["completed"]

    name_col, progress_col, action_col = st.columns(
        [2.2, 2, 0.75], vertical_alignment="center", gap="medium"
    )

    with name_col:
        description = (
            f'<p class="vl-note">{escape(project["description"])}</p>'
            if project["description"] else ""
        )
        tag = '<span class="vl-current">Current</span>' if is_current else ""
        st.markdown(
            f'<p class="vl-project-name">{escape(project["name"])}{tag}</p>{description}',
            unsafe_allow_html=True,
        )

    with progress_col:
        share = completed / images if images else 0
        bar = (
            f'<div class="vl-progress vl-mini" role="img" '
            f'aria-label="{completed} of {images} images completed">'
            f'<span class="done" style="flex:{share}"></span>'
            f'<span style="flex:{1 - share}"></span></div>'
            if images else ""
        )
        counts = (
            f"{completed:,} of {ui.plural(images, 'image')} completed"
            if images else "No images yet"
        )
        st.markdown(
            f'{bar}<p class="vl-note vl-num">{counts}<br>'
            f'{ui.plural(project["labels"], "label")}, {ui.plural(project["boxes"], "box", "boxes")}</p>',
            unsafe_allow_html=True,
        )

    with action_col:
        if not is_current:
            st.button(
                "Open",
                key=f"open_project_{project['project_id']}",
                on_click=open_project,
                args=(project["project_id"],),
                width="stretch",
            )

    if row < len(projects) - 1:
        st.markdown('<hr class="vl-row-rule">', unsafe_allow_html=True)


# --------------------------------------------------
# Labels of the current project
# --------------------------------------------------

project_id = current["project_id"]
labels = get_classes(project_id)
usage = count_class_usage(project_id)

ui.section(f"Labels in {current['name']}", ui.plural(len(labels), "label"))

if labels:
    ui.table(
        ["Label", "AI looks for", "Boxes"],
        [
            [label["name"], label["prompt"] or label["name"], f"{usage.get(label['class_id'], 0):,}"]
            for label in labels
        ],
        numeric={2},
    )
else:
    ui.empty("This project has no labels yet.", "Add the first ones below, one per line.")

ui.spacer(1.2)
add_col, edit_col = st.columns(2, gap="large")

with add_col:
    st.markdown('<p class="vl-subhead">Add labels</p>', unsafe_allow_html=True)
    with st.form("add_label_form", clear_on_submit=True, border=False):
        new_labels = st.text_area(
            "Add labels",
            placeholder="One per line. Optionally Name: what the AI looks for",
            height=110,
            key="add_labels_text",
            label_visibility="collapsed",
        )

        if st.form_submit_button("Add labels"):
            parsed = parse_label_lines(new_labels)

            if not parsed:
                st.warning("Type at least one label.")
            else:
                added = 0

                for label_name, prompt in parsed:
                    try:
                        add_class(label_name, project_id, prompt)
                        added += 1
                    except ValueError as error:
                        _flash("warning", str(error))

                if added:
                    _flash("success", f"Added {ui.plural(added, 'label')}.")

                st.rerun()

with edit_col:
    st.markdown('<p class="vl-subhead">Edit a label</p>', unsafe_allow_html=True)
    if labels:
        label_by_id = {label["class_id"]: label for label in labels}

        chosen = st.selectbox(
            "Edit label",
            options=list(label_by_id),
            format_func=lambda class_id: label_by_id[class_id]["name"],
            key="edit_label_choice",
            label_visibility="collapsed",
        )
        label = label_by_id[chosen]

        # Keyed by label, so the fields show the chosen label's values.
        with st.form(f"edit_label_form_{chosen}", border=False):
            new_label_name = st.text_input(
                "Name", value=label["name"], key=f"label_name_{chosen}"
            )
            new_label_prompt = st.text_input(
                "What the AI looks for (optional)",
                value=label["prompt"] or "",
                key=f"label_prompt_{chosen}",
                placeholder=f"e.g. a plain-English name for {label['name']}",
                help=(
                    "What the AI should look for when the name alone is unclear. "
                    "Separate alternatives with ';', e.g. 'red blood cell; erythrocyte'. "
                    "Leave empty to use the name."
                ),
            )

            save_col, delete_col, _ = st.columns([1, 1, 1.4], gap="small")
            save = save_col.form_submit_button("Save label", width="stretch")
            remove = delete_col.form_submit_button("Delete label", width="stretch")

            if save:
                try:
                    update_class(chosen, name=new_label_name, prompt=new_label_prompt)
                    _flash("success", f"Saved label '{new_label_name.strip()}'. Saved boxes keep it.")
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))

            if remove:
                try:
                    delete_class(chosen)
                    _flash("success", f"Deleted label '{label['name']}'.")
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))
    else:
        ui.note("Labels you add appear here for renaming and deleting.")


# --------------------------------------------------
# Project settings
# --------------------------------------------------

ui.section("Project settings")
settings_col, delete_col = st.columns(2, gap="large")

with settings_col:
    with st.form("project_settings_form", border=False):
        new_name = st.text_input(
            "Name", value=current["name"], key=f"settings_name_{project_id}"
        )
        new_description = st.text_input(
            "Description", value=current["description"],
            key=f"settings_description_{project_id}",
        )

        if st.form_submit_button("Save project"):
            try:
                update_project(project_id, name=new_name, description=new_description)
                _flash("success", "Project saved.")
                st.rerun()
            except ValueError as error:
                st.error(str(error))

with delete_col:
    st.markdown('<p class="vl-subhead">Delete project</p>', unsafe_allow_html=True)
    ui.note(
        "Only empty projects can be deleted, so no annotation work is lost. "
        "Delete its images on the Dataset page first."
    )

    confirm = st.checkbox(
        f"Yes, delete '{current['name']}' and its labels",
        key=f"confirm_delete_project_{project_id}",
    )

    if st.button("Delete project", disabled=not confirm):
        try:
            delete_project(project_id)
            remaining = [p for p in projects if p["project_id"] != project_id]
            open_project(remaining[-1]["project_id"])
            _flash("success", f"Deleted project '{current['name']}'.")
            st.rerun()
        except ValueError as error:
            st.error(str(error))

ui.spacer(2.5)
ui.note(f"VisionLab {APP_VERSION}")

st.html(
    """
<style>
.stApp .vl-project-name { font-size: 1.12rem; font-weight: 600; margin: 0 0 0.15rem;
                   font-variation-settings: "wdth" 85; }
.stApp .vl-current { margin-left: 0.6rem; padding: 0.05rem 0.45rem; font-size: 0.78rem; font-weight: 500;
                     border: 1px solid var(--vl-ink); border-radius: 4px; vertical-align: 0.12rem;
                     font-variation-settings: normal; }
.stApp .vl-mini { height: 4px; margin: 0.25rem 0 0.5rem; max-width: 260px; }
.stApp hr.vl-row-rule { margin: 0.35rem 0 0.2rem; border: 0; border-top: 1px solid var(--vl-rule); }
.stApp .vl-subhead { font-weight: 600; margin: 0 0 0.4rem; }
</style>
"""
)
