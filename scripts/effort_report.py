"""
Write the manual vs AI-assisted effort report from recorded sessions.

    python scripts/effort_report.py                       # all projects, reports/effort/
    python scripts/effort_report.py --project "Blood cells"   # reports/effort/blood-cells/
    python scripts/effort_report.py --out somewhere/
"""

import argparse
import json
import sys

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.annotation.database import initialize_annotation_tables  # noqa: E402
from src.effort import initialize_session_table  # noqa: E402
from src.effort.report import headline, write_effort_report  # noqa: E402
from src.projects import find_project, project_slug  # noqa: E402
from src.storage import initialize_database  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Write the effort report.")
    parser.add_argument("--out", default=None, help="output folder")
    parser.add_argument("--project", default=None, help="one project (default: all)")
    args = parser.parse_args()

    initialize_database()
    initialize_annotation_tables()
    initialize_session_table()

    out = Path(args.out) if args.out else PROJECT_DIR / "reports" / "effort"
    project_id = project_name = None

    if args.project:
        project = find_project(args.project)

        if project is None:
            sys.exit(f"No project called {args.project!r}.")

        project_id, project_name = project["project_id"], project["name"]

        if not args.out:
            out = out / project_slug(project_name)

    report_path, summary = write_effort_report(
        out, project_id=project_id, project_name=project_name
    )

    print(headline(summary))
    print(json.dumps(summary, indent=2))
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
