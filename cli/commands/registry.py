"""
Model Registry commands
"""
from utils.logging_utils import setup_logger
from utils.s3_utils import S3Client
from models import ModelRegistry

logger = setup_logger("cli", level="INFO")


def cmd_list_models(args):
    """List all registered models"""
    s3_client = S3Client()
    registry = ModelRegistry(s3_client)
    
    models = registry.list_models(model_type=args.model_type)
    
    if not models:
        logger.info("No models found in registry")
        return
    
    logger.info("=" * 60)
    logger.info("Registered Models")
    logger.info("=" * 60)
    
    for model in models:
        logger.info(f"\n{model.get('model_type', 'unknown')} - {model.get('version', 'unknown')}")
        logger.info(f"  Run ID: {model.get('run_id', 'unknown')}")
        logger.info(f"  Registered: {model.get('registered_at', 'unknown')}")
        tags = model.get('tags', [])
        if tags:
            logger.info(f"  Tags: {', '.join(tags)}")
        else:
            logger.info(f"  Tags: []")
        if 'metrics' in model:
            metrics = model['metrics']
            if 'accuracy' in metrics:
                logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")


def cmd_promote_model(args):
    """Promote a model to deployment"""
    s3_client = S3Client()
    registry = ModelRegistry(s3_client)
    
    success = registry.promote_to_deploy(args.model_type, args.version)
    
    if success:
        logger.info(f"Model {args.model_type}/{args.version} promoted to production")
        logger.info("Tag 'production' added to metadata")
    else:
        logger.error(f"Failed to promote model {args.model_type}/{args.version}")


def cmd_get_latest_model(args):
    """Get the latest model of a given type"""
    s3_client = S3Client()
    registry = ModelRegistry(s3_client)
    
    model = registry.get_latest_model(args.model_type, deployed_only=args.deployed_only)
    
    if not model:
        logger.info(f"No model found for type: {args.model_type}")
        return
    
    logger.info("=" * 60)
    logger.info(f"Latest Model: {args.model_type}")
    logger.info("=" * 60)
    logger.info(f"Version: {model.get('version', 'unknown')}")
    logger.info(f"Run ID: {model.get('run_id', 'unknown')}")
    logger.info(f"Model Path: {model.get('model_path', 'unknown')}")
    logger.info(f"Deployed: {model.get('deployed', False)}")
    logger.info(f"Git Commit: {model.get('git_commit', 'unknown')}")
    logger.info(f"Git Branch: {model.get('git_branch', 'unknown')}")


def cmd_get_production_model(args):
    """Get the latest production model"""
    s3_client = S3Client()
    registry = ModelRegistry(s3_client)
    
    model = registry.get_latest_production_model(args.model_type)
    
    if not model:
        logger.info(f"No production model found for type: {args.model_type}")
        logger.info("Promote a model first: python -m cli promote-model <type> <version>")
        return
    
    logger.info("=" * 60)
    logger.info(f"Production Model: {args.model_type}")
    logger.info("=" * 60)
    logger.info(f"Version: {model.get('version', 'unknown')}")
    logger.info(f"Run ID: {model.get('run_id', 'unknown')}")
    logger.info(f"Model Path: {model.get('model_path', 'unknown')}")
    logger.info(f"Git Commit: {model.get('git_commit', 'unknown')}")
    logger.info(f"Git Branch: {model.get('git_branch', 'unknown')}")
    tags = model.get('tags', [])
    logger.info(f"Tags: {', '.join(tags) if tags else '[]'}")
    logger.info(f"Deployed At: {model.get('deployed_at', 'unknown')}")

