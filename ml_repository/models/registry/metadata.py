"""
Metadata operations for model registry
"""
from typing import Dict, Optional
from datetime import datetime
from pathlib import Path
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger
from utils.git_utils import get_git_commit_hash, get_git_branch

logger = setup_logger("registry_metadata", level="INFO")


def save_metrics(s3_client: S3Client, registry_path: str, metrics: Dict,
                model_type: str, registry_version: str, run_id: str, deploy: bool,
                repo_path: Optional[Path] = None):
    """Save model metrics with Git commit hash for reproducibility"""
    metrics_path = f"{registry_path}/metrics.json"
    
    # Get Git information for reproducibility
    git_commit = get_git_commit_hash(repo_path)
    git_branch = get_git_branch(repo_path)
    
    metrics_data = {
        **metrics,
        "model_type": model_type,
        "version": registry_version,
        "run_id": run_id,
        "registered_at": datetime.now().isoformat(),
        "deployed": deploy,
        "git_commit": git_commit,
        "git_branch": git_branch
    }
    
    if not s3_client.upload_json(metrics_data, metrics_path):
        raise RuntimeError(f"Failed to save metrics to {metrics_path}")


def save_metadata(s3_client: S3Client, registry_path: str, registry_model_path: str,
                 model_type: str, registry_version: str, run_id: str, deploy: bool,
                 repo_path: Optional[Path] = None):
    """Save model metadata with Git commit hash for reproducibility"""
    metadata_path = f"{registry_path}/metadata.json"
    
    # Get Git information for reproducibility
    git_commit = get_git_commit_hash(repo_path)
    git_branch = get_git_branch(repo_path)
    
    metadata = {
        "model_type": model_type,
        "version": registry_version,
        "run_id": run_id,
        "model_path": registry_model_path,
        "metrics_path": f"{registry_path}/metrics.json",
        "registered_at": datetime.now().isoformat(),
        "deployed": deploy,
        "tags": [],  # Tags for model lifecycle (e.g., ["production"])
        "git_commit": git_commit,
        "git_branch": git_branch
    }
    
    if not s3_client.upload_json(metadata, metadata_path):
        raise RuntimeError(f"Failed to save metadata to {metadata_path}")

