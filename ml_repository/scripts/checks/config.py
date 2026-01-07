"""
Configuration files verification
"""
from pathlib import Path
from utils.logging_utils import setup_logger

logger = setup_logger("check_repo", level="INFO")


def check_config_files():
    """Check configuration files"""
    logger.info("\n" + "=" * 60)
    logger.info("2. CONFIGURATION FILES VERIFICATION")
    logger.info("=" * 60)
    
    required_files = [
        "setup.py",
        "pyproject.toml",
        "requirements.txt",
        ".gitignore",
        "configs/default.yaml"
    ]
    
    missing = []
    existing = []
    
    for file_path in required_files:
        if Path(file_path).exists():
            existing.append(file_path)
            logger.info(f"  [OK] {file_path}")
        else:
            missing.append(file_path)
            logger.warning(f"  [MISSING] {file_path}")
    
    return {
        "existing": existing,
        "missing": missing,
        "complete": len(missing) == 0
    }

