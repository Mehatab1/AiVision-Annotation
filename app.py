"""
VisionLab: AI-assisted image annotation.

Start the whole application with:
    streamlit run app.py

The look (colours, type, layout) is described in docs/design.md and
implemented in .streamlit/config.toml and src/ui.py.
"""

import streamlit as st

from config import APP_TITLE

from src.storage import initialize_database
from src.annotation.database import (
    initialize_annotation_tables,
    sync_all_annotation_statuses,
)
from src.effort import initialize_session_table
from src.project_context import resolve_project


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="static/brand/mark.svg",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.logo("static/brand/logo.svg", size="medium")

# Every page can rely on the tables existing and statuses being current.
initialize_database()
initialize_annotation_tables()
initialize_session_table()
sync_all_annotation_statuses()

pages = [
    st.Page("views/projects.py", title="Projects", default=True),
    st.Page("views/dashboard.py", title="Dataset"),
    st.Page("views/annotate.py", title="Annotate"),
    st.Page("views/export.py", title="Export"),
    st.Page("views/effort.py", title="Effort"),
]

navigation = st.navigation(pages, position="top")

resolve_project()

navigation.run()
