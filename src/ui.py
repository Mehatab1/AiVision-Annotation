"""
Shared interface pieces for every page.

Colours, type and layout follow docs/design.md. Streamlit's own widgets
take their colours and fonts from .streamlit/config.toml; this module
adds the few things a theme cannot express (title width, the top bar,
page width) and small HTML helpers for read-only content.

Any text that comes from the user (project, label and file names) is
escaped before it goes into HTML.
"""

from html import escape

import streamlit as st

from src.project_context import project_switcher


PAPER = "#FFFFFF"
MIST = "#F4F4F4"
RULE = "#E4E4E4"
GRAPHITE = "#222222"
SLATE = "#6B6B6B"
STAGE = "#2A2A2A"
SAVED = "#17B6D1"           # saved boxes on images
SAVED_TEXT = "#087C90"      # the same meaning as text on white
SUGGESTED = "#E8179E"       # AI suggestions on images
SUGGESTED_TEXT = "#B3127A"  # the same meaning as text on white

READING_WIDTH = "1080px"
WIDE_WIDTH = "1560px"


_CSS = f"""
<style>
:root {{
  --vl-paper: {PAPER}; --vl-mist: {MIST}; --vl-rule: {RULE};
  --vl-ink: {GRAPHITE}; --vl-slate: {SLATE}; --vl-stage: {STAGE};
  --vl-saved: {SAVED}; --vl-saved-text: {SAVED_TEXT};
  --vl-ai: {SUGGESTED}; --vl-ai-text: {SUGGESTED_TEXT};
}}

/* Type: titles are Archivo at 85% width; numbers line up in columns. */
h1, h2, h3, .stApp .vl-title {{
  font-variation-settings: "wdth" 85;
  letter-spacing: -0.012em;
}}
h1 {{ line-height: 1.05 !important; }}
[data-testid="stMetricValue"], .stApp .vl-table, .stApp .vl-num, .stApp .vl-legend, .stApp .vl-facts {{
  font-variant-numeric: tabular-nums;
}}

/* Top bar: a hairline instead of a shaded band; the current page is
   marked by weight and a rule, not by a filled pill. */
[data-testid="stHeader"] {{
  border-bottom: 1px solid var(--vl-rule);
  background: var(--vl-paper);
}}
[data-testid="stHeaderLogo"] {{ height: 22px; margin-right: 1.25rem; }}
[data-testid="stTopNavLink"] {{
  background: transparent !important;
  border-radius: 0;
  color: var(--vl-slate);
  box-shadow: inset 0 -2px 0 transparent;
  padding-left: 0.15rem; padding-right: 0.15rem;
  margin-right: 1.1rem;
}}
[data-testid="stTopNavLink"]:hover {{ color: var(--vl-ink); }}
[data-testid="stTopNavLink"][aria-current="page"] {{
  color: var(--vl-ink);
  box-shadow: inset 0 -2px 0 var(--vl-ink);
}}
[data-testid="stTopNavLink"][aria-current="page"] p {{ font-weight: 600; }}

/* Page body. */
[data-testid="stMainBlockContainer"] {{
  padding-top: calc(3.5rem + 2.4rem);  /* fixed top bar + breathing room */
  padding-bottom: 5rem;
}}

/* Text fields: white with a hairline, not a grey fill. */
.stApp [data-testid="stTextInputRootElement"], .stApp [data-testid="stTextAreaRootElement"],
.stApp [data-testid="stNumberInputContainer"],
.stApp [data-testid="stSelectbox"] [role="group"][data-rac] {{ background-color: var(--vl-paper); }}

/* File drop zones: white with a dashed edge, like empty states. */
.stApp [data-testid="stFileUploaderDropzone"] {{
  background: var(--vl-paper); border: 1px dashed #BDBDBD; border-radius: 8px;
}}

/* Segmented controls wrap on narrow screens instead of running off. */
.stApp [data-testid="stButtonGroup"] [role="radiogroup"] {{ flex-wrap: wrap; row-gap: 0.4rem; }}

/* Visible keyboard focus everywhere. */
a:focus-visible, button:focus-visible, [role="tab"]:focus-visible,
input:focus-visible, textarea:focus-visible {{
  outline: 2px solid var(--vl-ink) !important;
  outline-offset: 2px;
}}

/* Streamlit pulls each markdown block up by 1rem to cancel a paragraph's
   bottom margin. Our helper blocks have none, so undo the pull for them. */
.stApp [data-testid="stMarkdownContainer"]:has(> [class*="vl-"]:last-child) {{ margin-bottom: 0; }}

/* Secondary text. */
.stApp .vl-lede {{ color: var(--vl-slate); max-width: 62ch; margin: 0.35rem 0 0; font-size: 1rem; line-height: 1.5; }}
.stApp .vl-note {{ color: var(--vl-slate); font-size: 0.875rem; line-height: 1.45; margin: 0; }}
.stApp .vl-note strong {{ color: var(--vl-ink); font-weight: 600; }}

/* Section heading with an optional count or remark on the right. */
.stApp .vl-section {{
  display: flex; align-items: baseline; justify-content: space-between; gap: 1rem;
  border-top: 1px solid var(--vl-rule);
  padding-top: 1.1rem; margin-top: 1.6rem; margin-bottom: 0.25rem;
}}
.stApp .vl-section.vl-flush {{ border-top: 0; margin-top: 0; padding-top: 0; }}
.stApp .vl-section h2 {{ font-size: 1.35rem; font-weight: 600; margin: 0; padding: 0; line-height: 1.2; }}
.stApp .vl-section .vl-aside {{ color: var(--vl-slate); font-size: 0.875rem; white-space: nowrap; }}
.stApp .vl-section:has(+ .vl-note) {{ margin-bottom: 0.1rem; }}
.stApp .vl-section + .vl-note {{ margin-bottom: 0.9rem; }}

/* Progress bar: completed, in progress, pending. Graphite tones only. */
.stApp .vl-progress {{ display: flex; height: 6px; background: var(--vl-mist); border-radius: 3px; overflow: hidden; gap: 2px; }}
.stApp .vl-progress span {{ display: block; height: 100%; }}
.stApp .vl-progress .done {{ background: var(--vl-ink); }}
.stApp .vl-progress .doing {{ background: #9A9A9A; }}
.stApp .vl-legend {{ display: flex; flex-wrap: wrap; gap: 0.4rem 1.4rem; margin-top: 0.6rem; font-size: 0.875rem; color: var(--vl-slate); }}
.stApp .vl-legend b {{ color: var(--vl-ink); font-weight: 600; }}

/* Status marks: filled, half, empty. */
.stApp .vl-status {{ display: inline-flex; align-items: center; gap: 0.4rem; font-size: 0.85rem; color: var(--vl-slate); white-space: nowrap; }}
.stApp .vl-status::before {{
  content: ""; width: 8px; height: 8px; border-radius: 50%;
  border: 1.5px solid var(--vl-ink); box-sizing: border-box; flex: none;
}}
.stApp .vl-status.completed {{ color: var(--vl-ink); }}
.stApp .vl-status.completed::before {{ background: var(--vl-ink); }}
.stApp .vl-status.in-progress::before {{ background: linear-gradient(90deg, var(--vl-ink) 50%, transparent 50%); }}
.stApp .vl-status.pending::before {{ border-color: #A8A8A8; }}

/* Colour keys for saved boxes and AI suggestions. */
.stApp .vl-key {{ display: inline-flex; align-items: center; gap: 0.45rem; }}
.stApp .vl-key::before {{ content: ""; width: 14px; height: 0; border-top: 2px solid currentColor; flex: none; }}
.stApp .vl-key.saved {{ color: var(--vl-saved-text); }}
.stApp .vl-key.saved::before {{ border-color: var(--vl-saved); }}
.stApp .vl-key.suggested {{ color: var(--vl-ai-text); }}
.stApp .vl-key.suggested::before {{ border-top-style: dashed; border-color: var(--vl-ai); }}

/* Inline facts: label above value, side by side. */
.stApp .vl-facts {{ display: flex; flex-wrap: wrap; gap: 0.6rem 2rem; margin: 0; }}
.stApp .vl-facts div {{ display: flex; flex-direction: column; gap: 0.1rem; }}
.stApp .vl-facts dt {{ font-size: 0.8rem; color: var(--vl-slate); }}
.stApp .vl-facts dd {{ margin: 0; font-size: 0.95rem; color: var(--vl-ink); }}

/* Read-only tables (overrides Streamlit's markdown table borders). */
.stApp .vl-table {{ width: 100%; border-collapse: collapse; font-size: 0.925rem; border: 0 !important; margin: 0; }}
.stApp .vl-table th, .stApp .vl-table td {{ border-left: 0 !important; border-right: 0 !important; border-top: 0 !important; background: none !important; }}
.stApp .vl-table th {{
  text-align: left; font-weight: 500; color: var(--vl-slate); font-size: 0.825rem;
  padding: 0.45rem 0.75rem 0.45rem 0; border-bottom: 1px solid var(--vl-rule);
}}
.stApp .vl-table td {{ padding: 0.6rem 0.75rem 0.6rem 0; border-bottom: 1px solid var(--vl-rule); vertical-align: top; }}
.stApp .vl-table tr:last-child td {{ border-bottom: 0; }}
.stApp .vl-table .num {{ text-align: right; padding-right: 0; }}
.stApp .vl-table .quiet {{ color: var(--vl-slate); }}
.stApp .vl-scroll {{ overflow-x: auto; }}
.stApp .vl-table-wide th, .stApp .vl-table-wide td {{ white-space: nowrap; }}

/* Empty states. */
.stApp .vl-empty {{ border: 1px dashed #CFCFCF; border-radius: 8px; padding: 1.6rem 1.4rem; }}
.stApp .vl-empty p {{ margin: 0; }}
.stApp .vl-empty p + p {{ margin-top: 0.3rem; color: var(--vl-slate); font-size: 0.925rem; }}

/* Small screens: tighter page margins. */
@media (max-width: 640px) {{
  [data-testid="stMainBlockContainer"] {{ padding-top: calc(3.5rem + 1.4rem); padding-left: 1.1rem; padding-right: 1.1rem; }}
  .stApp .vl-section {{ flex-direction: column; gap: 0.2rem; }}
}}

@media (prefers-reduced-motion: reduce) {{
  * {{ transition: none !important; animation: none !important; }}
}}
</style>
"""


def _width_css(wide):
    width = WIDE_WIDTH if wide else READING_WIDTH
    return f'<style>[data-testid="stMainBlockContainer"] {{ max-width: {width}; }}</style>'


def apply_theme(wide=False):
    """Add the shared CSS for this run. Called by page_header."""
    st.html(_CSS + _width_css(wide))


def page_header(title, description=None, *, wide=False, switcher=True):
    """Title, one-line description and the project switcher.

    Returns the current project (dict).
    """

    apply_theme(wide)

    if not switcher:
        st.title(title, anchor=False)
        if description:
            st.markdown(f'<p class="vl-lede">{escape(description)}</p>', unsafe_allow_html=True)
        return None

    left, right = st.columns([3, 1], vertical_alignment="bottom", gap="large")

    with left:
        st.title(title, anchor=False)
        if description:
            st.markdown(f'<p class="vl-lede">{escape(description)}</p>', unsafe_allow_html=True)

    with right:
        project = project_switcher()

    st.markdown('<div style="height:0.6rem"></div>', unsafe_allow_html=True)
    return project


def section(title, aside=None, *, note=None, flush=False):
    """A section heading with a rule above it, an optional count or
    remark on the right, and an optional note below."""

    aside_html = f'<span class="vl-aside">{escape(str(aside))}</span>' if aside else ""
    note_html = f'<p class="vl-note">{escape(note)}</p>' if note else ""
    css = "vl-section vl-flush" if flush else "vl-section"
    st.markdown(
        f'<div class="{css}"><h2>{escape(title)}</h2>{aside_html}</div>{note_html}',
        unsafe_allow_html=True,
    )


def note(text, *, html=False):
    """Secondary text. Pass html=True only for markup built here."""
    body = text if html else escape(text)
    st.markdown(f'<p class="vl-note">{body}</p>', unsafe_allow_html=True)


def plural(count, word, plural_word=None):
    return f"{count:,} {word if count == 1 else (plural_word or word + 's')}"


STATUS_CLASS = {"Completed": "completed", "In Progress": "in-progress", "Pending": "pending"}
STATUS_TEXT = {"Completed": "Completed", "In Progress": "In progress", "Pending": "Pending"}


def status_html(status):
    css = STATUS_CLASS.get(status, "pending")
    return f'<span class="vl-status {css}">{escape(STATUS_TEXT.get(status, status))}</span>'


def progress(completed, in_progress, pending):
    """Dataset progress as one bar with a legend underneath."""

    total = completed + in_progress + pending
    label = f"{completed} of {total} images completed, {in_progress} in progress, {pending} pending"
    parts = "".join(
        f'<span class="{css}" style="flex:{count}"></span>'
        for css, count in (("done", completed), ("doing", in_progress), ("todo", pending))
        if count
    )
    legend = (
        f'<span><b>{completed:,}</b> completed</span>'
        f'<span><b>{in_progress:,}</b> in progress</span>'
        f'<span><b>{pending:,}</b> pending</span>'
    )
    st.markdown(
        f'<div class="vl-progress" role="img" aria-label="{escape(label)}">{parts}</div>'
        f'<div class="vl-legend">{legend}</div>',
        unsafe_allow_html=True,
    )


def facts(pairs):
    """Small label/value pairs side by side. Values are escaped."""
    items = "".join(
        f"<div><dt>{escape(str(label))}</dt><dd>{escape(str(value))}</dd></div>" for label, value in pairs
    )
    st.markdown(f'<dl class="vl-facts">{items}</dl>', unsafe_allow_html=True)


def table(columns, rows, *, numeric=(), quiet=(), markup=(), wide=False):
    """A read-only table. columns: header strings; rows: lists of values.
    numeric: column indexes to right-align; quiet: indexes in slate;
    markup: indexes whose values are HTML built by this module (not escaped);
    wide: keep cells on one line and scroll sideways on narrow screens."""

    def cell_class(index):
        classes = []
        if index in numeric:
            classes.append("num")
        if index in quiet:
            classes.append("quiet")
        return f' class="{" ".join(classes)}"' if classes else ""

    head = "".join(f"<th{cell_class(i)}>{escape(str(c))}</th>" for i, c in enumerate(columns))
    body = "".join(
        "<tr>" + "".join(
            f"<td{cell_class(i)}>{v if i in markup else escape(str(v))}</td>" for i, v in enumerate(row)
        ) + "</tr>"
        for row in rows
    )
    st.markdown(
        f'<div class="vl-scroll"><table class="vl-table{" vl-table-wide" if wide else ""}"><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def empty(title, body=None):
    """An empty state that says what to do next."""
    second = f"<p>{escape(body)}</p>" if body else ""
    st.markdown(f'<div class="vl-empty"><p>{escape(title)}</p>{second}</div>', unsafe_allow_html=True)


def spacer(rem=1.0):
    st.markdown(f'<div style="height:{rem}rem"></div>', unsafe_allow_html=True)
