"""
VisionLab: AI-assisted image annotation.

Start the whole application with:
    streamlit run app.py
"""

import streamlit as st

from config import APP_TITLE, APP_VERSION

from src.storage import initialize_database
from src.annotation.database import (
    initialize_annotation_tables,
    sync_all_annotation_statuses,
)
from src.effort import initialize_session_table
from src.project_context import project_picker


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Every page can rely on the tables existing and statuses being current.
initialize_database()
initialize_annotation_tables()
initialize_session_table()
sync_all_annotation_statuses()

pages = [
    st.Page("views/projects.py", title="Projects", icon="📁", default=True),
    st.Page("views/dashboard.py", title="Dataset", icon="🖼️"),
    st.Page("views/annotate.py", title="Annotate", icon="✏️"),
    st.Page("views/export.py", title="Export", icon="📦"),
    st.Page("views/effort.py", title="Effort", icon="⏱"),
]

navigation = st.navigation(pages)

project_picker()

with st.sidebar:
    st.caption(f"VisionLab · AI-assisted annotation · v{APP_VERSION}")

navigation.run()
