"""
Git utilities for tracking code versions
"""
from typing import Optional
from pathlib import Path
import subprocess
from utils.logging_utils import setup_logger

logger = setup_logger("git_utils", level="INFO")


def get_git_commit_hash(repo_path: Optional[Path] = None) -> Optional[str]:
    """
    Get current Git commit hash
    
    Args:
        repo_path: Path to repository root. If None, uses current directory
    
    Returns:
        Git commit hash or None if not in a Git repo
    """
    if repo_path is None:
        repo_path = Path.cwd()
    
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True,
            timeout=5
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        logger.warning("Not in a Git repository or git not available")
        return None


def get_git_branch(repo_path: Optional[Path] = None) -> Optional[str]:
    """
    Get current Git branch name
    
    Args:
        repo_path: Path to repository root. If None, uses current directory
    
    Returns:
        Git branch name or None if not in a Git repo
    """
    if repo_path is None:
        repo_path = Path.cwd()
    
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True,
            timeout=5
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        logger.warning("Not in a Git repository or git not available")
        return None

