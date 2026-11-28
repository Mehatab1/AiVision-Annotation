
from datetime import datetime

import streamlit as st

from src import ui
from src.effort import list_sessions, summarize_sessions
from src.effort.report import MODE_LABELS, write_effort_report
from src.projects import project_slug


HOW_TO = """
1. Upload a set of images with similar content, for example 20.
2. On **Annotate**, open a *Pending* image, choose **Manual** or
   **AI-assisted** under *Timed session*, and click **Start timed session**.
3. Annotate every object, then click **Mark as completed**.
   That stops the clock.
4. Alternate the modes (manual, AI-assisted, manual, …) so practice
   helps both equally. Aim for at least 5 images per mode.
5. Come back here and click **Write report**.

Manual sessions switch the AI off. In AI-assisted sessions, accept,
correct or reject suggestions, and draw anything the AI missed.
"""


def percent_change(change):
    """-0.42 -> ("42%", "less"); 0.1 -> ("10%", "more")."""
    return f"{abs(change) * 100:.0f}%", "less" if change < 0 else "more"


def interval_text(low, high):
    if high < 0:
        return f"between {abs(high) * 100:.0f}% and {abs(low) * 100:.0f}% less"
    if low > 0:
        return f"between {low * 100:.0f}% and {high * 100:.0f}% more"
    return f"from {abs(low) * 100:.0f}% less to {high * 100:.0f}% more"


def duration(seconds):
    seconds = float(seconds or 0)
    if seconds < 60:
        return f"{seconds:.0f} s"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest:02d} s"


def when(timestamp):
    try:
        moment = datetime.fromisoformat(str(timestamp))
    except ValueError:
        return str(timestamp)
    return moment.strftime("%d %b, %H:%M")


project = ui.page_header(
    "Effort",
    "How much time AI suggestions save, measured with timed sessions on this project's images.",
)
project_id = project["project_id"]

sessions = list_sessions(project_id=project_id)

if not sessions:
    ui.empty(
        "No finished timed sessions in this project yet.",
        "Start one on the Annotate page. The steps are below.",
    )
    ui.section("How to run a comparison")
    st.markdown(HOW_TO)
    st.stop()

summary = summarize_sessions(sessions)
modes = summary["modes"]
comparison = summary["comparison"]
manual, assisted = modes["manual"], modes["ai_assisted"]


# --------------------------------------------------
# The result
# --------------------------------------------------

result_col, bars_col = st.columns([1, 1.15], gap="large")

with result_col:
    change = comparison["change_in_seconds_per_box"]

    if change is None:
        ui.empty(
            "Not enough to compare yet.",
            "Record at least one manual and one AI-assisted session.",
        )
    else:
        amount, direction = percent_change(change)
        interval = comparison["ci95_change_in_seconds_per_box"]
        detail = (
            f"AI-assisted annotation took {amount} {direction} time per box than manual. "
            + (f"The 95% bootstrap interval is {interval_text(*interval)}." if interval else "")
        )
        st.markdown(
            f'<p class="vl-result"><span class="vl-num">{amount}</span> {direction} time per box</p>'
            f'<p class="vl-lede">{detail}</p>',
            unsafe_allow_html=True,
        )

    if not comparison["enough_data"]:
        st.warning("Fewer than 5 sessions per mode, so treat these numbers as indicative only.")

with bars_col:
    rates = {mode: modes[mode]["seconds_per_box"] for mode in ("manual", "ai_assisted")}
    longest = max([rate for rate in rates.values() if rate] or [1])
    rows = []

    for mode, css in (("manual", "manual"), ("ai_assisted", "ai")):
        data = modes[mode]
        rate = data["seconds_per_box"]
        width = 0 if rate is None else rate / longest * 100
        value = "no sessions" if rate is None else f"{rate:.1f} s per box"
        rows.append(
            f'<div class="vl-bar-row">'
            f'<div class="vl-bar-label">{MODE_LABELS[mode]}</div>'
            f'<div class="vl-bar-track"><span class="vl-bar {css}" style="width:{width:.1f}%"></span></div>'
            f'<div class="vl-bar-value vl-num">{value}</div>'
            f'<div class="vl-bar-note">{ui.plural(data["sessions"], "image")}, '
            f'{ui.plural(data["boxes"], "box", "boxes")}, {duration(data["total_seconds"])} in total</div>'
            f"</div>"
        )

    st.markdown(
        f'<div class="vl-bars" role="img" aria-label="Seconds per box by mode">{"".join(rows)}</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# What happened to the suggestions
# --------------------------------------------------

if assisted["sessions"]:
    offered = assisted["suggestions_offered"]
    parts = (
        ("accepted", assisted["accepted_unchanged"], "accepted as suggested"),
        ("corrected", assisted["accepted_after_correction"], "accepted after a correction"),
        ("unused", assisted["not_used"], "not used"),
    )

    ui.section(
        "What happened to the AI suggestions",
        f"{ui.plural(offered, 'suggestion')} in AI-assisted sessions",
    )

    if offered:
        segments = "".join(
            f'<span class="{css}" style="flex:{count}"></span>' for css, count, _ in parts if count
        )
        legend = "".join(
            f'<span><i class="{css}"></i><b class="vl-num">{count:,}</b> {words}</span>'
            for css, count, words in parts
        )
        st.markdown(
            f'<div class="vl-split">{segments}</div><div class="vl-split-legend">{legend}</div>',
            unsafe_allow_html=True,
        )

    ui.note(
        f"{ui.plural(assisted['drawn_manually'], 'box', 'boxes')} drawn by hand in these sessions, "
        "for objects the AI missed."
    )


# --------------------------------------------------
# Sessions
# --------------------------------------------------

ui.section("Sessions", ui.plural(len(sessions), "finished session"))

mode_html = {
    "manual": '<span class="vl-key manual">Manual</span>',
    "ai_assisted": '<span class="vl-key suggested">AI-assisted</span>',
}

ui.table(
    ["Image", "Mode", "Started", "Time", "Boxes", "By hand", "From AI", "Corrected", "Offered"],
    [
        [
            session.get("original_name"),
            mode_html.get(session.get("mode"), session.get("mode")),
            when(session.get("started_at")),
            duration(session.get("duration_seconds")),
            session.get("boxes_total") or 0,
            session.get("boxes_manual") or 0,
            session.get("boxes_ai") or 0,
            session.get("boxes_ai_corrected") or 0,
            session.get("suggestions_offered") or 0,
        ]
        for session in sessions
    ],
    numeric={3, 4, 5, 6, 7, 8},
    quiet={2},
    markup={1},
    wide=True,
)

ui.spacer(1.2)
report_col, howto_col = st.columns([1, 1.15], gap="large")

with report_col:
    if st.button("Write report", type="primary"):
        report_path, _ = write_effort_report(
            f"reports/effort/{project_slug(project['name'])}",
            project_id=project_id,
            project_name=project["name"],
        )
        st.toast("Report written.")
        ui.note(f"Wrote {report_path} and sessions.csv.")
    else:
        ui.note(f"Writes report.md and sessions.csv to reports/effort/{project_slug(project['name'])}.")

with howto_col:
    with st.expander("How to run a comparison"):
        st.markdown(HOW_TO)

st.html(
    """
<style>
.stApp .vl-result { font-size: 2.6rem; line-height: 1.05; font-weight: 600; margin: 0.2rem 0 0.6rem;
                    font-variation-settings: "wdth" 85; letter-spacing: -0.015em; max-width: 18ch; }
.stApp .vl-result .vl-num { font-weight: 660; }
.stApp .vl-bars { display: flex; flex-direction: column; gap: 1.25rem; padding-top: 0.4rem; }
.stApp .vl-bar-row { display: grid; grid-template-columns: 6.5rem 1fr auto; grid-template-rows: auto auto;
                     column-gap: 1rem; row-gap: 0.25rem; align-items: center; }
.stApp .vl-bar-label { font-weight: 600; font-size: 0.95rem; }
.stApp .vl-bar-track { height: 14px; background: var(--vl-mist); border-radius: 2px; }
.stApp .vl-bar { display: block; height: 100%; border-radius: 2px; }
.stApp .vl-bar.manual { background: var(--vl-ink); }
.stApp .vl-bar.ai { background: var(--vl-ai); }
.stApp .vl-bar-value { font-size: 0.95rem; min-width: 7.5rem; text-align: right; }
.stApp .vl-bar-note { grid-column: 2 / 4; font-size: 0.825rem; color: var(--vl-slate); }
.stApp .vl-split { display: flex; gap: 2px; height: 12px; border-radius: 2px; overflow: hidden; margin-top: 0.2rem; }
.stApp .vl-split span.accepted, .stApp .vl-split-legend i.accepted { background: var(--vl-ai); }
.stApp .vl-split span.corrected, .stApp .vl-split-legend i.corrected { background: #F49ACD; }
.stApp .vl-split span.unused, .stApp .vl-split-legend i.unused { background: #D9D9D9; }
.stApp .vl-split-legend { display: flex; flex-wrap: wrap; gap: 0.4rem 1.6rem; margin: 0.7rem 0 0.8rem; font-size: 0.9rem; }
.stApp .vl-split-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 0.45rem; }
.stApp .vl-split-legend b { font-weight: 600; margin-right: 0.25rem; }
.stApp .vl-key.manual::before { border-color: var(--vl-ink); }
.stApp .vl-key.manual { color: var(--vl-ink); }
@media (max-width: 640px) {
  .stApp .vl-result { font-size: 2.1rem; }
  .stApp .vl-bar-row { grid-template-columns: 1fr auto; }
  .stApp .vl-bar-track { grid-column: 1 / 3; grid-row: 2; }
  .stApp .vl-bar-note { grid-column: 1 / 3; }
}
</style>
"""
)
