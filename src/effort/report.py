"""
Write the effort comparison (manual vs AI-assisted) to reports/effort/.
"""

import csv

from datetime import datetime, timezone
from pathlib import Path

from src.effort.sessions import list_sessions, summarize_sessions


MODE_LABELS = {"manual": "Manual", "ai_assisted": "AI-assisted"}

SESSION_FIELDS = [
    "session_id", "original_name", "mode", "started_at", "ended_at", "duration_seconds",
    "boxes_total", "boxes_manual", "boxes_ai", "boxes_ai_corrected", "suggestions_offered",
]


def _num(value, digits=1, suffix=""):
    return "n/a" if value is None else f"{value:.{digits}f}{suffix}"


def _change(value):
    if value is None:
        return "n/a"

    direction = "less" if value < 0 else "more"
    return f"{abs(value) * 100:.0f}% {direction}"


def headline(summary):
    """One sentence for the UI and the report."""

    comparison = summary["comparison"]
    change = comparison["change_in_seconds_per_box"]

    if change is None:
        return "Record at least one manual and one AI-assisted session to compare."

    text = f"AI-assisted annotation took {_change(change)} time per box than manual annotation"

    interval = comparison["ci95_change_in_seconds_per_box"]

    if interval:
        low, high = interval
        text += f" (95% bootstrap interval {low * 100:+.0f}% to {high * 100:+.0f}%)"

    return text + "."


def render_report(sessions, summary, created=None, project_name=None):
    created = created or datetime.now(timezone.utc)
    modes = summary["modes"]
    comparison = summary["comparison"]
    assisted = modes["ai_assisted"]

    lines = [
        "# Effort: manual vs AI-assisted annotation",
        "",
        f"Project: **{project_name}**" if project_name else "Project: all projects",
        "",
        f"Generated {created.isoformat()[:19]} UTC from {len(sessions)} timed session(s).",
        "",
        f"**{headline(summary)}**",
        "",
    ]

    if not comparison["enough_data"]:
        lines += [
            "> Fewer than 5 sessions per mode: treat these numbers as indicative only.",
            "",
        ]

    lines += [
        "| | Manual | AI-assisted |",
        "|---|---|---|",
        f"| Sessions (images) | {modes['manual']['sessions']} | {assisted['sessions']} |",
        f"| Boxes | {modes['manual']['boxes']} | {assisted['boxes']} |",
        f"| Seconds per box | {_num(modes['manual']['seconds_per_box'])} | {_num(assisted['seconds_per_box'])} |",
        f"| Median seconds per box | {_num(modes['manual']['median_seconds_per_box'])} | "
        f"{_num(assisted['median_seconds_per_box'])} |",
        f"| Mean seconds per image | {_num(modes['manual']['mean_seconds_per_image'])} | "
        f"{_num(assisted['mean_seconds_per_image'])} |",
        f"| Boxes per image | {_num(modes['manual']['boxes_per_image'])} | {_num(assisted['boxes_per_image'])} |",
        "",
        "Seconds per box is the main measure, because images differ in how many objects they contain. "
        "It is total time divided by total boxes in each mode.",
        "",
        "## How the AI suggestions were used",
        "",
        "| | Count |",
        "|---|---|",
        f"| Suggestions offered | {assisted.get('suggestions_offered', 0)} |",
        f"| Accepted unchanged (`ai`) | {assisted.get('accepted_unchanged', 0)} |",
        f"| Accepted after correction (`ai_corrected`) | {assisted.get('accepted_after_correction', 0)} |",
        f"| Not used (rejected or replaced) | {assisted.get('not_used', 0)} |",
        f"| Boxes still drawn by hand | {assisted.get('drawn_manually', 0)} |",
        "",
    ]

    share = assisted.get("share_of_boxes_from_ai")

    if share is not None:
        lines += [f"{share * 100:.0f}% of the boxes in AI-assisted sessions came from AI suggestions.", ""]

    lines += [
        "## Method",
        "",
        "- Each session times one image that had no boxes, from **Start timed session** to "
        "**Mark image as completed** (server clock).",
        "- Manual sessions have the AI button switched off. AI-assisted sessions use suggestions, "
        "corrected or rejected as needed, plus hand-drawn boxes for anything missed.",
        "- The 95% interval resamples sessions within each mode (bootstrap, 5000 draws, seed 0).",
        "",
        "## Limitations",
        "",
        "- Different images are used in each mode; object count and difficulty vary.",
        "- Wall-clock time includes reading the image and deciding, not just drawing.",
        "- A single annotator gets faster with practice; alternate the modes to balance this out.",
        "- Box quality is not part of this measure; see the model evaluation for accuracy.",
        "",
        "## Sessions",
        "",
        "| Image | Mode | Seconds | Boxes | manual / ai / ai_corrected | Offered |",
        "|---|---|---|---|---|---|",
    ]

    for session in sessions:
        lines.append(
            f"| {session['original_name']} | {MODE_LABELS[session['mode']]} | "
            f"{_num(session['duration_seconds'])} | {session['boxes_total']} | "
            f"{session['boxes_manual']} / {session['boxes_ai']} / {session['boxes_ai_corrected']} | "
            f"{session['suggestions_offered']} |"
        )

    lines.append("")
    return "\n".join(lines)


def write_effort_report(out_dir, project_id=None, project_name=None):
    """Write effort_report.md and sessions.csv. project_id None uses every project."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sessions = list_sessions(project_id=project_id)
    summary = summarize_sessions(sessions)

    with open(out_dir / "sessions.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SESSION_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sessions)

    report_path = out_dir / "effort_report.md"
    report_path.write_text(render_report(sessions, summary, project_name=project_name))

    return report_path, summary
