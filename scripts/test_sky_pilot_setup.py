#!/usr/bin/env python3
"""
Test Sky Pilot setup before launching on cloud
This script verifies everything is ready for Sky Pilot
"""
import sys
import os
from pathlib import Path

# Add root directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("test_sky_setup", level="INFO")


def check_sky_pilot_installed():
    """Check if Sky Pilot is installed"""
    logger.info("[1] Checking Sky Pilot installation...")
    try:
        import subprocess
        result = subprocess.run(["sky", "--version"], capture_output=True, text=True)
        if result.returncode == 0:
            logger.info(f"  Sky Pilot installed: {result.stdout.strip()}")
            return True
        else:
            logger.error("  Sky Pilot not found. Install with: pip install skypilot")
            return False
    except FileNotFoundError:
        logger.error("  Sky Pilot not found. Install with: pip install skypilot")
        return False


def check_env_variables():
    """Check if required environment variables are set"""
    logger.info("[2] Checking environment variables...")
    
    # Try to load from .env file first
    try:
        from dotenv import load_dotenv
        env_path = Path(__file__).parent.parent / ".env"
        if env_path.exists():
            load_dotenv(env_path)
            logger.info(f"  Loaded .env file: {env_path}")
    except ImportError:
        pass
    except Exception as e:
        logger.warning(f"  Could not load .env: {e}")
    
    required_vars = ["ENDPOINT_URL", "ACCESS_KEY_ID", "SECRET_ACCESS_KEY", "S3_BUCKET"]
    missing = []
    
    for var in required_vars:
        if os.getenv(var):
            logger.info(f"  {var}: set")
        else:
            logger.error(f"  {var}: NOT SET")
            missing.append(var)
    
    if missing:
        logger.warning(f"  Variables not in environment: {', '.join(missing)}")
        logger.info("  Note: S3 connection test will verify if credentials work")
        # Don't fail here - S3 connection test will verify if it works
        return None  # Return None to indicate "check later"
    
    return True


def check_s3_connection():
    """Check S3 connection"""
    logger.info("[3] Testing S3 connection...")
    try:
        s3_client = S3Client()
        test_files = s3_client.list_files("deduplication/")
        logger.info(f"  S3 connection OK ({len(test_files)} files found)")
        return True
    except Exception as e:
        logger.error(f"  S3 connection failed: {e}")
        return False


def check_sky_config_file():
    """Check if sky_train_sample.yaml exists"""
    logger.info("[4] Checking Sky Pilot config file...")
    config_path = Path(__file__).parent.parent / "sky_train_sample.yaml"
    if config_path.exists():
        logger.info(f"  Config file found: {config_path}")
        return True
    else:
        logger.error(f"  Config file not found: {config_path}")
        return False


def check_sample_dataset(features_path: str = None):
    """Check if sample dataset exists or can be created"""
    logger.info("[5] Checking sample dataset...")
    
    if features_path:
        s3_client = S3Client()
        if s3_client.exists(features_path):
            logger.info(f"  Sample dataset found: {features_path}")
            from data.loader import load_features_from_s3
            features = load_features_from_s3(s3_client, features_path)
            logger.info(f"  Dataset size: {len(features)} samples")
            return True
        else:
            logger.warning(f"  Sample dataset not found: {features_path}")
            logger.info("  Create one with: python scripts/create_sample_dataset.py <source_path>")
            return False
    else:
        logger.info("  No sample path provided (will need to set FEATURES_S3_PATH)")
        return True


def main():
    """Main test function"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Test Sky Pilot setup before launching"
    )
    
    parser.add_argument(
        "--sample-path",
        type=str,
        default=None,
        help="S3 path to sample dataset (optional)"
    )
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("Sky Pilot Setup Test")
    logger.info("=" * 60)
    
    results = {
        "sky_pilot": check_sky_pilot_installed(),
        "env_vars": check_env_variables(),
        "s3_connection": check_s3_connection(),
        "config_file": check_sky_config_file(),
        "sample_dataset": check_sample_dataset(args.sample_path)
    }
    
    # If env_vars is None but S3 works, consider it OK
    if results["env_vars"] is None and results["s3_connection"]:
        results["env_vars"] = True
        logger.info("\n  Note: Environment variables not in system env, but S3 works (using defaults or .env)")
    
    logger.info("\n" + "=" * 60)
    logger.info("Test Summary")
    logger.info("=" * 60)
    
    # Only require sky_pilot and s3_connection to be True
    critical_checks = ["sky_pilot", "s3_connection", "config_file"]
    all_critical_passed = all(results.get(k, False) for k in critical_checks)
    
    for test_name, result in results.items():
        if result is None:
            status = "SKIP"
        elif result:
            status = "PASS"
        else:
            status = "FAIL"
        logger.info(f"  {test_name}: {status}")
    
    if all_critical_passed:
        logger.info("\nCritical checks passed! Ready to launch Sky Pilot.")
        if not results["sky_pilot"]:
            logger.info("\nNote: Install Sky Pilot first:")
            logger.info("  pip install skypilot")
        logger.info("\nNext steps:")
        logger.info("  1. Install Sky Pilot: pip install skypilot")
        logger.info("  2. Create sample: python scripts/create_sample_dataset.py <source_path> --sample-size 100")
        logger.info("  3. Set FEATURES_S3_PATH: export FEATURES_S3_PATH=<sample_path>")
        logger.info("  4. Launch: sky launch sky_train_sample.yaml")
    else:
        logger.error("\nSome critical checks failed. Fix issues before launching.")
        if not results["s3_connection"]:
            logger.error("  - S3 connection failed. Check credentials.")
        if not results["config_file"]:
            logger.error("  - Config file missing. Check sky_train_sample.yaml exists.")
        sys.exit(1)


if __name__ == "__main__":
    main()

