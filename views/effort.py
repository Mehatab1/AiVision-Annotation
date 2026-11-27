
import streamlit as st

from src.effort import list_sessions, summarize_sessions
from src.effort.report import MODE_LABELS, SESSION_FIELDS, headline, write_effort_report
from src.project_context import current_project
from src.projects import project_slug


project = current_project()
project_id = project["project_id"]

st.title(f"⏱ Effort · {project['name']}")
st.caption(
    "How much time AI suggestions save on this project's images, "
    "measured with timed annotation sessions."
)

with st.expander("How to run the comparison", expanded=False):
    st.markdown(
        """
        1. Upload a set of images with similar content, for example 20.
        2. On **Annotate**, open a *Pending* image, choose **Manual** or
           **AI-assisted** under *Timed session*, and click **Start timed session**.
        3. Annotate every object, then click **Mark image as completed**.
           That stops the clock.
        4. Alternate the modes (manual, AI-assisted, manual, …) so practice
           helps both equally. Aim for at least 5 images per mode.
        5. Come back here and click **Write report**.

        Manual sessions switch the AI button off. In AI-assisted sessions,
        accept, correct or reject suggestions, and draw anything the AI missed.
        """
    )

sessions = list_sessions(project_id=project_id)

if not sessions:
    st.info(
        "No finished timed sessions in this project yet. "
        "Start one on the Annotate page."
    )
    st.stop()

summary = summarize_sessions(sessions)
modes = summary["modes"]

st.subheader(headline(summary))

if not summary["comparison"]["enough_data"]:
    st.warning("Fewer than 5 sessions per mode. Treat the numbers as indicative only.")

col1, col2 = st.columns(2)

for column, mode in zip((col1, col2), ("manual", "ai_assisted")):
    data = modes[mode]

    with column:
        st.markdown(f"**{MODE_LABELS[mode]}**")
        st.metric("Seconds per box", "n/a" if data["seconds_per_box"] is None else f"{data['seconds_per_box']:.1f}")
        st.caption(
            f"{data['sessions']} image(s), {data['boxes']} box(es), "
            f"{data['total_seconds']:.0f} s in total"
        )

rates = [
    {"Mode": MODE_LABELS[mode], "Seconds per box": modes[mode]["seconds_per_box"]}
    for mode in modes
    if modes[mode]["seconds_per_box"] is not None
]

if rates:
    st.bar_chart(rates, x="Mode", y="Seconds per box", horizontal=True)

assisted = modes["ai_assisted"]

if assisted["sessions"]:
    st.markdown("**AI suggestions in AI-assisted sessions**")
    st.dataframe(
        [
            {"": "Offered", "Count": assisted["suggestions_offered"]},
            {"": "Accepted unchanged", "Count": assisted["accepted_unchanged"]},
            {"": "Accepted after correction", "Count": assisted["accepted_after_correction"]},
            {"": "Not used", "Count": assisted["not_used"]},
            {"": "Drawn by hand", "Count": assisted["drawn_manually"]},
        ],
        hide_index=True,
    )

st.markdown("**Sessions**")
st.dataframe(
    [{field: session.get(field) for field in SESSION_FIELDS[1:]} for session in sessions],
    hide_index=True,
)

if st.button("Write report", type="primary"):
    report_path, _ = write_effort_report(
        f"reports/effort/{project_slug(project['name'])}",
        project_id=project_id,
        project_name=project["name"],
    )
    st.success(f"Wrote {report_path} and sessions.csv")
