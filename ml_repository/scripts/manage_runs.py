#!/usr/bin/env python3
"""
Script to manage and compare training runs stored in iDrive S3
"""
import sys
import argparse
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime

# Add root directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("manage_runs", level="INFO")


def list_runs(s3_client: S3Client, s3_prefix: str = "deduplication/runs") -> List[str]:
    """List all training runs in S3"""
    logger.info(f"Listing runs from: {s3_prefix}")
    
    files = s3_client.list_files(s3_prefix)
    
    # Extract unique run IDs
    run_ids = set()
    for file_path in files:
        # Format: deduplication/runs/run_<timestamp>/...
        parts = file_path.split("/")
        if len(parts) >= 3 and parts[2].startswith("run_"):
            run_ids.add(parts[2])
    
    run_ids = sorted(run_ids, reverse=True)  # Most recent first
    logger.info(f"  Found {len(run_ids)} runs")
    
    return list(run_ids)


def get_run_info(s3_client: S3Client, run_id: str, s3_prefix: str = "deduplication/runs") -> Optional[Dict]:
    """Get information about a specific run"""
    config_path = f"{s3_prefix}/{run_id}/config.json"
    metrics_path = f"{s3_prefix}/{run_id}/outputs/metrics.json"
    
    config = s3_client.download_json(config_path)
    metrics = s3_client.download_json(metrics_path)
    
    if not config:
        return None
    
    info = {
        "run_id": run_id,
        "config": config,
        "metrics": metrics,
        "created_at": config.get("created_at", "unknown")
    }
    
    return info


def compare_runs(s3_client: S3Client, run_ids: List[str], s3_prefix: str = "deduplication/runs"):
    """Compare multiple runs"""
    logger.info("=" * 60)
    logger.info("Comparing Runs")
    logger.info("=" * 60)
    
    runs_info = []
    for run_id in run_ids:
        info = get_run_info(s3_client, run_id, s3_prefix)
        if info:
            runs_info.append(info)
        else:
            logger.warning(f"  [WARN] Could not load run: {run_id}")
    
    if not runs_info:
        logger.error("No runs found to compare")
        return
    
    # Display comparison
    logger.info("\nRun Comparison:")
    logger.info("-" * 60)
    
    # Headers
    logger.info(f"{'Run ID':<25} {'Accuracy':<12} {'Created At':<20}")
    logger.info("-" * 60)
    
    for info in runs_info:
        run_id = info["run_id"]
        metrics = info.get("metrics", {})
        
        # Get best accuracy
        accuracy = 0.0
        if "ensemble" in metrics and "accuracy" in metrics["ensemble"]:
            accuracy = metrics["ensemble"]["accuracy"]
        elif "catboost" in metrics and "accuracy" in metrics["catboost"]:
            accuracy = metrics["catboost"]["accuracy"]
        elif "xgboost" in metrics and "accuracy" in metrics["xgboost"]:
            accuracy = metrics["xgboost"]["accuracy"]
        
        created_at = info.get("created_at", "unknown")
        if len(created_at) > 20:
            created_at = created_at[:19]
        
        logger.info(f"{run_id:<25} {accuracy*100:>10.2f}%  {created_at:<20}")
    
    # Best run
    best_run = max(runs_info, key=lambda x: (
        x.get("metrics", {}).get("ensemble", {}).get("accuracy", 0) or
        x.get("metrics", {}).get("catboost", {}).get("accuracy", 0) or
        x.get("metrics", {}).get("xgboost", {}).get("accuracy", 0)
    ))
    
    logger.info("\n" + "=" * 60)
    logger.info(f"Best Run: {best_run['run_id']}")
    logger.info("=" * 60)
    
    metrics = best_run.get("metrics", {})
    if "ensemble" in metrics:
        logger.info("\nEnsemble Metrics:")
        logger.info(f"  Accuracy: {metrics['ensemble'].get('accuracy', 0)*100:.2f}%")
        logger.info(f"  Precision: {metrics['ensemble'].get('precision', [])}")
        logger.info(f"  Recall: {metrics['ensemble'].get('recall', [])}")
        logger.info(f"  F1-Score: {metrics['ensemble'].get('f1_score', [])}")


def download_run(s3_client: S3Client, run_id: str, output_dir: str, s3_prefix: str = "deduplication/runs"):
    """Download a run from S3 to local directory"""
    logger.info(f"Downloading run: {run_id}")
    
    run_path = f"{s3_prefix}/{run_id}"
    output_path = Path(output_dir) / run_id
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Download config
    config_path = f"{run_path}/config.json"
    local_config = output_path / "config.json"
    if s3_client.download_file(config_path, str(local_config)):
        logger.info(f"  [OK] Config downloaded")
    
    # Download metrics
    metrics_path = f"{run_path}/outputs/metrics.json"
    local_metrics = output_path / "outputs" / "metrics.json"
    local_metrics.parent.mkdir(parents=True, exist_ok=True)
    if s3_client.download_file(metrics_path, str(local_metrics)):
        logger.info(f"  [OK] Metrics downloaded")
    
    # Download models
    for model_type in ["catboost", "xgboost"]:
        model_path = f"{run_path}/model/{model_type}.cbm" if model_type == "catboost" else f"{run_path}/model/{model_type}.json"
        local_model = output_path / "model" / f"{model_type}.{'cbm' if model_type == 'catboost' else 'json'}"
        local_model.parent.mkdir(parents=True, exist_ok=True)
        if s3_client.download_file(model_path, str(local_model)):
            logger.info(f"  [OK] {model_type} model downloaded")
    
    logger.info(f"\n[OK] Run downloaded to: {output_path}")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Manage and compare training runs in iDrive S3"
    )
    
    parser.add_argument(
        "action",
        type=str,
        choices=["list", "compare", "download", "info"],
        help="Action to perform"
    )
    
    parser.add_argument(
        "--run-ids",
        type=str,
        nargs="+",
        help="Run IDs (for compare, download, info)"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/runs",
        help="Output directory for download (default: artifacts/runs)"
    )
    
    parser.add_argument(
        "--s3-prefix",
        type=str,
        default="deduplication/runs",
        help="S3 prefix for runs (default: deduplication/runs)"
    )
    
    args = parser.parse_args()
    
    s3_client = S3Client()
    
    if args.action == "list":
        run_ids = list_runs(s3_client, args.s3_prefix)
        logger.info("\nRuns:")
        for run_id in run_ids:
            logger.info(f"  - {run_id}")
    
    elif args.action == "compare":
        if not args.run_ids:
            # Compare all runs
            run_ids = list_runs(s3_client, args.s3_prefix)
        else:
            run_ids = args.run_ids
        
        compare_runs(s3_client, run_ids, args.s3_prefix)
    
    elif args.action == "download":
        if not args.run_ids:
            logger.error("--run-ids required for download")
            return
        
        for run_id in args.run_ids:
            download_run(s3_client, run_id, args.output_dir, args.s3_prefix)
    
    elif args.action == "info":
        if not args.run_ids:
            logger.error("--run-ids required for info")
            return
        
        for run_id in args.run_ids:
            info = get_run_info(s3_client, run_id, args.s3_prefix)
            if info:
                logger.info(f"\nRun: {run_id}")
                logger.info(f"  Created: {info.get('created_at', 'unknown')}")
                logger.info(f"  Config: {info.get('config', {})}")
                if info.get('metrics'):
                    logger.info(f"  Metrics: {info['metrics']}")


if __name__ == "__main__":
    main()

