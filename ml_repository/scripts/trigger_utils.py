"""
Training trigger utilities - extracted from trigger_training.py
"""
from typing import Dict
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger
from training.pipeline import TrainingPipeline


def trigger_training_from_dataset_version(
    dataset_version: str,
    test_size: float = 0.2,
    val_size: float = 0.15,
    random_state: int = 42,
    logger=None
) -> Dict:
    """
    Trigger training from a dataset version
    
    Args:
        dataset_version: Dataset version (e.g., "version_20250115T103000Z")
        test_size: Test set size
        val_size: Validation set size (unused, kept for compatibility)
        random_state: Random state
        logger: Logger instance (optional)
    
    Returns:
        Training results
    """
    if logger is None:
        logger = setup_logger("trigger_training", level="INFO")
    logger.info("=" * 60)
    logger.info("Triggering Training from Dataset Version")
    logger.info("=" * 60)
    
    s3_client = S3Client()
    
    # Find features file for this dataset version
    features_path = f"deduplication/datasets/{dataset_version}/features.jsonl"
    
    # Check if features exist
    if not s3_client.exists(features_path):
        logger.error(f"Features file not found: {features_path}")
        raise FileNotFoundError(f"Features file not found: {features_path}")
    
    logger.info(f"Dataset version: {dataset_version}")
    logger.info(f"Features path: {features_path}")
    
    # Trigger training
    pipeline = TrainingPipeline(s3_client)
    results = pipeline.train(
        features_path,
        models=None,  # Use default models
        test_size=test_size,
        random_state=random_state
    )
    
    logger.info("\n" + "=" * 60)
    logger.info("Training triggered successfully!")
    logger.info("=" * 60)
    logger.info(f"Run ID: {results['run_id']}")
    
    return results


def trigger_training_from_latest_dataset(
    test_size: float = 0.2,
    val_size: float = 0.15,
    random_state: int = 42,
    logger=None
) -> Dict:
    """
    Trigger training from the latest dataset version
    
    Args:
        test_size: Test set size
        val_size: Validation set size (unused, kept for compatibility)
        random_state: Random state
        logger: Logger instance (optional)
    
    Returns:
        Training results
    """
    if logger is None:
        logger = setup_logger("trigger_training", level="INFO")
    logger.info("=" * 60)
    logger.info("Triggering Training from Latest Dataset")
    logger.info("=" * 60)
    
    s3_client = S3Client()
    
    # List all dataset versions
    datasets_prefix = "deduplication/datasets/"
    files = s3_client.list_files(datasets_prefix)
    
    # Extract versions
    versions = set()
    for file_path in files:
        # Format: deduplication/datasets/version_XXX/...
        parts = file_path.split("/")
        if len(parts) >= 3 and parts[2].startswith("version_"):
            versions.add(parts[2])
    
    if not versions:
        raise ValueError("No dataset versions found in S3")
    
    # Get latest version
    latest_version = sorted(versions, reverse=True)[0]
    logger.info(f"Latest dataset version: {latest_version}")
    
    # Trigger training
    return trigger_training_from_dataset_version(
        latest_version,
        test_size,
        val_size,
        random_state,
        logger
    )

