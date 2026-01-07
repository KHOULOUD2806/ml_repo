#!/usr/bin/env python3
"""
Clean old and empty log files
"""
import sys
from pathlib import Path
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.logging_utils import setup_logger

logger = setup_logger("clean_logs", level="INFO")


def clean_logs(keep_days: int = 7, remove_empty: bool = True):
    """Clean log files"""
    logs_dir = Path("logs")
    if not logs_dir.exists():
        logger.warning("logs/ directory does not exist")
        return
    
    logger.info("=" * 60)
    logger.info("CLEANING LOG FILES")
    logger.info("=" * 60)
    
    cutoff_date = datetime.now() - timedelta(days=keep_days)
    removed_count = 0
    total_size = 0
    
    for log_file in logs_dir.glob("*.log"):
        if log_file.name == ".gitkeep":
            continue
        
        should_remove = False
        reason = ""
        
        # Remove empty files
        if remove_empty and log_file.stat().st_size == 0:
            should_remove = True
            reason = "empty"
        
        # Remove old files
        mtime = datetime.fromtimestamp(log_file.stat().st_mtime)
        if mtime < cutoff_date:
            should_remove = True
            reason = f"older than {keep_days} days"
        
        if should_remove:
            size = log_file.stat().st_size
            total_size += size
            log_file.unlink()
            removed_count += 1
            logger.info(f"  [REMOVED] {log_file.name} ({reason})")
    
    logger.info("")
    logger.info(f"Removed: {removed_count} files")
    logger.info(f"Freed: {total_size / 1024:.2f} KB")
    logger.info("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Clean log files")
    parser.add_argument(
        "--keep-days",
        type=int,
        default=7,
        help="Keep logs from last N days (default: 7)"
    )
    parser.add_argument(
        "--keep-empty",
        action="store_true",
        help="Keep empty log files"
    )
    
    args = parser.parse_args()
    
    clean_logs(keep_days=args.keep_days, remove_empty=not args.keep_empty)

