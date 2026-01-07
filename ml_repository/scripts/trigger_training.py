#!/usr/bin/env python3
"""
Trigger training script - Automatically triggers training when new data is available
Can be used as a manual trigger or integrated into a pipeline
"""
import sys
import argparse
from pathlib import Path

# Add root directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.logging_utils import setup_logger
from scripts.trigger_utils import trigger_training_from_dataset_version, trigger_training_from_latest_dataset


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Trigger training (manual trigger for training pipeline)"
    )
    
    parser.add_argument(
        "--dataset-version",
        type=str,
        default=None,
        help="Dataset version to use (if not provided, uses latest)"
    )
    
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set size (default: 0.2)"
    )
    
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.15,
        help="Validation set size (default: 0.15)"
    )
    
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random state (default: 42)"
    )
    
    args = parser.parse_args()
    
    # Initialize logger after argparse
    logger = setup_logger("trigger_training", level="INFO")
    
    try:
        if args.dataset_version:
            results = trigger_training_from_dataset_version(
                args.dataset_version,
                args.test_size,
                args.val_size,
                args.random_state,
                logger
            )
        else:
            results = trigger_training_from_latest_dataset(
                args.test_size,
                args.val_size,
                args.random_state,
                logger
            )
        
        logger.info(f"\n[SUCCESS] Training triggered!")
        logger.info(f"Run ID: {results['run_id']}")
        
    except Exception as e:
        logger.error(f"[ERROR] Failed to trigger training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

