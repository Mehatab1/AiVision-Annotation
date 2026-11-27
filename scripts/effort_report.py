"""
Write the manual vs AI-assisted effort report from recorded sessions.

    python scripts/effort_report.py            # reports/effort/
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
from src.storage import initialize_database  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Write the effort report.")
    parser.add_argument("--out", default=str(PROJECT_DIR / "reports" / "effort"))
    args = parser.parse_args()

    initialize_database()
    initialize_annotation_tables()
    initialize_session_table()

    report_path, summary = write_effort_report(args.out)

    print(headline(summary))
    print(json.dumps(summary, indent=2))
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
