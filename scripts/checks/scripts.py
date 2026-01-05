"""
Scripts verification
"""
from pathlib import Path
from utils.logging_utils import setup_logger

logger = setup_logger("check_repo", level="INFO")


def check_scripts():
    """Check scripts"""
    logger.info("\n" + "=" * 60)
    logger.info("4. SCRIPTS VERIFICATION")
    logger.info("=" * 60)
    
    required_scripts = [
        "scripts/test_s3_connection.py",
        "scripts/migrate_dataset_to_s3.py",
        "scripts/train_with_s3.py"
    ]
    
    missing = []
    existing = []
    
    for script_path in required_scripts:
        if Path(script_path).exists():
            existing.append(script_path)
            logger.info(f"  [OK] {script_path}")
        else:
            missing.append(script_path)
            logger.warning(f"  [MISSING] {script_path}")
    
    return {
        "existing": existing,
        "missing": missing,
        "complete": len(missing) == 0
    }

