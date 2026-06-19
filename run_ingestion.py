"""CLI entry point for PDF ingestion."""

import argparse
import json
import sys
from pathlib import Path

from ingestion import IngestionConfig, ingest_all, ingest_pdf


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ingest horological PDFs: extract text, images, and metadata."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        help="Path to a single PDF. Defaults to ingesting all PDFs in data/.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Project root directory (defaults to this repository).",
    )
    args = parser.parse_args()

    config = IngestionConfig.from_project_root(args.project_root)

    try:
        if args.pdf:
            result = ingest_pdf(args.pdf, config)
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            results = ingest_all(config)
            if not results:
                print(f"No PDF files found in {config.data_dir}", file=sys.stderr)
                return 1
            print(json.dumps(results, indent=2, ensure_ascii=False))
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
