"""
The project the user is working in, shared by every page.

app.py draws the picker in the sidebar once per run. Pages read the
choice with current_project() and switch with open_project().
"""

import streamlit as st

from src.projects import get_project, list_projects


PROJECT_KEY = "current_project_id"

# A widget's value cannot be changed after it is drawn, so pages ask
# for a switch here and the picker applies it on the next run.
PENDING_KEY = "pending_project_id"


def open_project(project_id):
    """Switch project from a page or a button callback."""
    st.session_state[PENDING_KEY] = project_id


def project_picker():
    """Sidebar project selector. Returns the current project."""

    projects = list_projects()
    by_id = {project["project_id"]: project for project in projects}

    pending = st.session_state.pop(PENDING_KEY, None)

    if pending in by_id:
        st.session_state[PROJECT_KEY] = pending

    if st.session_state.get(PROJECT_KEY) not in by_id:
        # Start in the newest project.
        st.session_state[PROJECT_KEY] = projects[-1]["project_id"]

    st.sidebar.selectbox(
        "Project",
        options=list(by_id),
        format_func=lambda project_id: by_id[project_id]["name"],
        key=PROJECT_KEY,
        help="Images, labels, exports and timed sessions belong to one project.",
    )

    return by_id[st.session_state[PROJECT_KEY]]


def current_project():
    """The selected project as a dict, read fresh from the database."""

    project_id = st.session_state.get(PROJECT_KEY)
    project = get_project(project_id) if project_id is not None else None

    if project is None:
        st.warning("Pick or create a project first.")
        st.stop()

    return project
