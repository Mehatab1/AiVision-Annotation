"""
The project the user is working in, shared by every page.

app.py resolves the current project once per run (resolve_project), and
each page header draws the switcher (project_switcher). Pages read the
choice with current_project() and switch with open_project().
"""

import streamlit as st

from src.projects import get_project, list_projects


PROJECT_KEY = "current_project_id"

# A switch requested by a page (e.g. an "Open" button) is applied at the
# start of the next run, before any widget is drawn.
PENDING_KEY = "pending_project_id"

# The switcher widget has its own key. The choice itself lives in
# PROJECT_KEY, so it survives runs in which no switcher is drawn.
SWITCHER_KEY = "project_switcher"


def open_project(project_id):
    """Switch project from a page or a button callback."""
    st.session_state[PENDING_KEY] = project_id


def resolve_project():
    """Apply a pending switch and make sure a valid project is chosen."""

    projects = list_projects()
    by_id = {project["project_id"]: project for project in projects}

    pending = st.session_state.pop(PENDING_KEY, None)

    if pending in by_id:
        st.session_state[PROJECT_KEY] = pending

    if st.session_state.get(PROJECT_KEY) not in by_id:
        # Start in the newest project.
        st.session_state[PROJECT_KEY] = projects[-1]["project_id"]

    return by_id[st.session_state[PROJECT_KEY]]


def _switched():
    st.session_state[PROJECT_KEY] = st.session_state[SWITCHER_KEY]


def project_switcher(label_visibility="visible"):
    """Project selector for page headers. Returns the current project."""

    current = resolve_project()
    projects = list_projects()
    names = {project["project_id"]: project["name"] for project in projects}

    st.session_state[SWITCHER_KEY] = current["project_id"]

    st.selectbox(
        "Project",
        options=list(names),
        format_func=names.get,
        key=SWITCHER_KEY,
        on_change=_switched,
        label_visibility=label_visibility,
        help="Images, labels, exports and timed sessions belong to one project.",
    )

    return current


def current_project():
    """The selected project as a dict, read fresh from the database."""

    project_id = st.session_state.get(PROJECT_KEY)
    project = get_project(project_id) if project_id is not None else None

    if project is None:
        st.warning("Pick or create a project first.")
        st.stop()

    return project
