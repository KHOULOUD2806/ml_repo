"""
Structure verification
"""
from pathlib import Path
from utils.logging_utils import setup_logger

logger = setup_logger("check_repo", level="INFO")


def check_structure():
    """Check repository structure"""
    logger.info("\n" + "=" * 60)
    logger.info("1. STRUCTURE VERIFICATION")
    logger.info("=" * 60)
    
    required_dirs = [
        "data/raw",
        "data/processed",
        "artifacts/models",
        "artifacts/features",
        "scripts",
        "tests",
        "utils",
        "configs",
        "logs"
    ]
    
    missing = []
    existing = []
    
    for dir_path in required_dirs:
        if Path(dir_path).exists():
            existing.append(dir_path)
            logger.info(f"  [OK] {dir_path}")
        else:
            missing.append(dir_path)
            logger.warning(f"  [MISSING] {dir_path}")
    
    return {
        "existing": existing,
        "missing": missing,
        "complete": len(missing) == 0
    }

