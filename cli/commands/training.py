"""
Training commands
"""
from utils.logging_utils import setup_logger

logger = setup_logger("cli", level="INFO")


def cmd_train(args):
    """Train model loading from S3 and saving to S3"""
    from training.pipeline import TrainingPipeline
    from utils.s3_utils import S3Client
    
    s3_client = S3Client()
    pipeline = TrainingPipeline(s3_client)
    results = pipeline.train(
        args.features_s3_path,
        models=args.models,  # Use specified models or None for default
        test_size=args.test_size,
        random_state=args.random_state
    )
    logger.info(f"\nTraining completed! Run ID: {results['run_id']}")


def cmd_trigger_training(args):
    """Trigger training (manual trigger)"""
    from scripts.trigger_utils import trigger_training_from_dataset_version, trigger_training_from_latest_dataset
    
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
    
    logger.info(f"\nTraining triggered! Run ID: {results['run_id']}")


def cmd_process_data(args):
    """Process data for training"""
    from scripts.process_data_for_training import process_features_for_training
    
    results = process_features_for_training(
        args.features_s3_path,
        args.output_path,
        args.test_size,
        args.val_size,
        args.random_state,
        logger
    )
    
    logger.info(f"\nData processing completed! Output: {results['output_path']}")

