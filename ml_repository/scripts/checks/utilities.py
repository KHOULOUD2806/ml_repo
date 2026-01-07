"""
Utilities verification
"""
from pathlib import Path
from utils.logging_utils import setup_logger

logger = setup_logger("check_repo", level="INFO")


def check_utilities():
    """Check utilities"""
    logger.info("\n" + "=" * 60)
    logger.info("3. UTILITIES VERIFICATION")
    logger.info("=" * 60)
    
    required_utils = [
        "utils/s3_utils",
        "utils/logging_utils.py",
        "utils/validators",
        "utils/__init__.py"
    ]
    
    missing = []
    existing = []
    
    for util_path in required_utils:
        if Path(util_path).exists() or Path(f"{util_path}.py").exists():
            existing.append(util_path)
            logger.info(f"  [OK] {util_path}")
        else:
            missing.append(util_path)
            logger.warning(f"  [MISSING] {util_path}")
    
    return {
        "existing": existing,
        "missing": missing,
        "complete": len(missing) == 0
    }

