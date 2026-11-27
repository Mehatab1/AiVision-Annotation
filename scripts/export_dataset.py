"""
Export one project's annotated dataset from the command line.

    python scripts/export_dataset.py --project "Blood cells"
    python scripts/export_dataset.py --project "Blood cells" --scope annotated
    python scripts/export_dataset.py --list            # show projects

--project can be left out when there is only one project.
"""

import argparse
import json
import sys

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.annotation.database import (  # noqa: E402
    initialize_annotation_tables,
    sync_all_annotation_statuses,
)
from src.export import EXPORT_SCOPES, export_dataset  # noqa: E402
from src.projects import find_project, list_projects  # noqa: E402
from src.storage import initialize_database  # noqa: E402


def pick_project(name):
    projects = list_projects()

    if name:
        project = find_project(name)

        if project is None:
            names = ", ".join(repr(p["name"]) for p in projects)
            sys.exit(f"No project called {name!r}. Projects: {names}")

        return project

    if len(projects) == 1:
        return projects[0]

    names = ", ".join(repr(p["name"]) for p in projects)
    sys.exit(f"Several projects exist; choose one with --project. Projects: {names}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--scope",
        choices=list(EXPORT_SCOPES),
        default="completed",
        help="completed: only images marked completed (default); "
             "annotated: completed and in-progress images",
    )
    parser.add_argument("--out", default=None, help="output folder (default data/exports)")
    parser.add_argument("--project", default=None, help="project name (case-insensitive)")
    parser.add_argument("--list", action="store_true", help="list projects and exit")
    args = parser.parse_args()

    initialize_database()
    initialize_annotation_tables()
    sync_all_annotation_statuses()

    if args.list:
        for project in list_projects():
            print(
                f"{project['name']}: {project['images']} image(s), "
                f"{project['completed']} completed, {project['labels']} label(s)"
            )
        return

    project = pick_project(args.project)

    try:
        zip_path, summary = export_dataset(
            scope=args.scope, out_dir=args.out, project_id=project["project_id"]
        )
    except ValueError as error:
        sys.exit(f"Export failed: {error}")

    print(f"Wrote {zip_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
