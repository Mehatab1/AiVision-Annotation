"""
Export the annotated dataset from the command line.

    python scripts/export_dataset.py                 # completed images
    python scripts/export_dataset.py --scope annotated
    python scripts/export_dataset.py --out data/exports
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
from src.storage import initialize_database  # noqa: E402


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
    args = parser.parse_args()

    initialize_database()
    initialize_annotation_tables()
    sync_all_annotation_statuses()

    try:
        zip_path, summary = export_dataset(scope=args.scope, out_dir=args.out)
    except ValueError as error:
        sys.exit(f"Export failed: {error}")

    print(f"Wrote {zip_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
