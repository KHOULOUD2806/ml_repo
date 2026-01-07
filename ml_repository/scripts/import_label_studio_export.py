#!/usr/bin/env python3
"""
Import Label Studio exports to S3
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.label_studio.importer import import_to_s3
from utils.logging_utils import setup_logger

logger = setup_logger("import_label_studio", level="INFO")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Import Label Studio export to S3"
    )
    
    parser.add_argument(
        "export_file",
        type=str,
        help="Path to Label Studio export file (JSON or JSONL)"
    )
    
    parser.add_argument(
        "--project-type",
        type=str,
        choices=["full_edit", "diff_review"],
        default="full_edit",
        help="Type of Label Studio project (default: full_edit)"
    )
    
    parser.add_argument(
        "--schema-version",
        type=str,
        default=None,
        help="Schema version to use (default: auto-detect or v1)"
    )
    
    parser.add_argument(
        "--timestamp",
        type=str,
        default=None,
        help="Timestamp for S3 folder (default: current time)"
    )
    
    parser.add_argument(
        "--s3-prefix",
        type=str,
        default="deduplication/label_studio/exports",
        help="S3 prefix for exports (default: deduplication/label_studio/exports)"
    )
    
    args = parser.parse_args()
    
    try:
        s3_path = import_to_s3(
            args.export_file,
            args.project_type,
            args.schema_version,
            args.timestamp,
            args.s3_prefix
        )
        
        logger.info(f"\n[SUCCESS] Import completed!")
        logger.info(f"S3 Path: {s3_path}")
        
    except Exception as e:
        logger.error(f"[ERROR] Import failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

