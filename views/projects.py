
import streamlit as st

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


st.title("📁 Projects")
st.caption(
    "One project per dataset or task, with its own images and labels: "
    "street scenes, blood cells, products, documents, animals."
)

# Messages from the previous run, shown once.
for level, text in st.session_state.pop("projects_flash", []):
    getattr(st, level)(text)


def _flash(level, text):
    st.session_state.setdefault("projects_flash", []).append((level, text))


# --------------------------------------------------
# Create
# --------------------------------------------------

with st.expander("➕ New project", expanded=False):
    with st.form("create_project_form", clear_on_submit=True):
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
                st.error(str(error))


# --------------------------------------------------
# List
# --------------------------------------------------

current = current_project()
projects = list_projects()

columns = st.columns(3)

for index, project in enumerate(projects):
    is_current = project["project_id"] == current["project_id"]

    with columns[index % 3]:
        with st.container(border=True):
            st.markdown(
                f"**{project['name']}**" + ("  ·  _current_" if is_current else "")
            )

            if project["description"]:
                st.caption(project["description"])

            st.caption(
                f"{project['images']} image(s) · {project['completed']} completed · "
                f"{project['labels']} label(s) · {project['boxes']} box(es)"
            )

            if not is_current:
                st.button(
                    "Open",
                    key=f"open_project_{project['project_id']}",
                    on_click=open_project,
                    args=(project["project_id"],),
                    use_container_width=True,
                )

st.divider()


# --------------------------------------------------
# Labels of the current project
# --------------------------------------------------

project_id = current["project_id"]

st.subheader(f"Labels in {current['name']}")

labels = get_classes(project_id)
usage = count_class_usage(project_id)

if labels:
    st.dataframe(
        [
            {
                "Label": label["name"],
                "AI looks for": label["prompt"] or label["name"],
                "Boxes": usage.get(label["class_id"], 0),
            }
            for label in labels
        ],
        hide_index=True,
        use_container_width=True,
    )
else:
    st.info("This project has no labels yet. Add the first one below.")

add_col, edit_col = st.columns(2)

with add_col:
    with st.form("add_label_form", clear_on_submit=True):
        new_labels = st.text_area(
            "Add labels",
            placeholder="One per line, optionally Name: what the AI looks for",
            height=100,
            key="add_labels_text",
        )

        if st.form_submit_button("Add"):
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
                    _flash("success", f"Added {added} label(s).")

                st.rerun()

with edit_col:
    if labels:
        label_by_id = {label["class_id"]: label for label in labels}

        chosen = st.selectbox(
            "Edit label",
            options=list(label_by_id),
            format_func=lambda class_id: label_by_id[class_id]["name"],
            key="edit_label_choice",
        )
        label = label_by_id[chosen]

        # Keyed by label, so the fields show the chosen label's values.
        with st.form(f"edit_label_form_{chosen}"):
            new_label_name = st.text_input(
                "Name", value=label["name"], key=f"label_name_{chosen}"
            )
            new_label_prompt = st.text_input(
                "AI description (optional)",
                value=label["prompt"] or "",
                key=f"label_prompt_{chosen}",
                placeholder=f"e.g. a plain-English name for {label['name']}",
                help=(
                    "What the AI should look for when the name alone is unclear. "
                    "Separate alternatives with ';', e.g. 'red blood cell; erythrocyte'. "
                    "Leave empty to use the name."
                ),
            )

            save_col, delete_col = st.columns(2)
            save = save_col.form_submit_button("Save")
            remove = delete_col.form_submit_button("Delete label")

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

st.divider()


# --------------------------------------------------
# Project settings
# --------------------------------------------------

with st.expander(f"⚙️ Settings for {current['name']}"):
    with st.form("project_settings_form"):
        new_name = st.text_input(
            "Name", value=current["name"], key=f"settings_name_{project_id}"
        )
        new_description = st.text_input(
            "Description", value=current["description"],
            key=f"settings_description_{project_id}",
        )

        if st.form_submit_button("Save"):
            try:
                update_project(project_id, name=new_name, description=new_description)
                _flash("success", "Project saved.")
                st.rerun()
            except ValueError as error:
                st.error(str(error))

    st.markdown("**Delete project**")
    st.caption(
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
