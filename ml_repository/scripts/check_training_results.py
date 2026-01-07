#!/usr/bin/env python3
"""
Check training results on S3
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("check_results", level="INFO")


def check_run_results(run_id: str = None):
    """
    Check training results for a specific run or list all runs
    
    Args:
        run_id: Specific run ID (e.g., 'run_20251223T143851Z') or None to list all runs
    """
    s3_client = S3Client()
    runs_prefix = "deduplication/runs/"
    
    if run_id:
        # Check specific run
        run_path = f"{runs_prefix}{run_id}"
        logger.info(f"Checking results for run: {run_id}")
        
        if not s3_client.exists(run_path):
            logger.error(f"Run not found: {run_path}")
            return
        
        files = s3_client.list_files(run_path)
        
        logger.info("=" * 60)
        logger.info(f"Results for {run_id}")
        logger.info("=" * 60)
        
        if not files:
            logger.warning("No files found in this run")
            return
        
        # Group files by type
        models = []
        metrics = []
        configs = []
        others = []
        
        for f in sorted(files):
            if "/models/" in f:
                models.append(f)
            elif "/metrics/" in f:
                metrics.append(f)
            elif "/configs/" in f or f.endswith(".json"):
                configs.append(f)
            else:
                others.append(f)
        
        if models:
            logger.info("\n[Models]")
            for f in models:
                logger.info(f"  {f}")
        
        if metrics:
            logger.info("\n[Metrics]")
            for f in metrics:
                logger.info(f"  {f}")
        
        if configs:
            logger.info("\n[Configs]")
            for f in configs:
                logger.info(f"  {f}")
        
        if others:
            logger.info("\n[Other files]")
            for f in others:
                logger.info(f"  {f}")
        
        logger.info(f"\nTotal files: {len(files)}")
        
    else:
        # List all runs
        logger.info("Listing all training runs...")
        all_files = s3_client.list_files(runs_prefix)
        
        # Extract unique run IDs
        run_ids = set()
        for f in all_files:
            # Format: deduplication/runs/run_XXX/...
            parts = f.split("/")
            if len(parts) >= 3 and parts[2].startswith("run_"):
                run_ids.add(parts[2])
        
        if not run_ids:
            logger.warning("No training runs found")
            return
        
        logger.info("=" * 60)
        logger.info("Available Training Runs")
        logger.info("=" * 60)
        
        for run_id in sorted(run_ids, reverse=True):
            logger.info(f"  {run_id}")
        
        logger.info(f"\nTotal runs: {len(run_ids)}")
        logger.info("\nTo check a specific run:")
        logger.info("  python scripts/check_training_results.py <run_id>")


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Check training results on S3"
    )
    
    parser.add_argument(
        "run_id",
        nargs="?",
        default=None,
        help="Run ID to check (e.g., 'run_20251223T143851Z'). If not provided, lists all runs."
    )
    
    args = parser.parse_args()
    
    try:
        check_run_results(args.run_id)
    except Exception as e:
        logger.error(f"Error checking results: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

