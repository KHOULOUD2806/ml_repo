"""
Run management commands
"""
from utils.logging_utils import setup_logger
from utils.s3_utils import S3Client

logger = setup_logger("cli", level="INFO")


def cmd_list_runs(args):
    """List training runs"""
    from scripts.manage_runs import list_runs
    
    s3_client = S3Client()
    run_ids = list_runs(s3_client, args.s3_prefix)
    
    logger.info("\nTraining Runs:")
    for run_id in run_ids:
        logger.info(f"  - {run_id}")


def cmd_compare_runs(args):
    """Compare training runs"""
    from scripts.manage_runs import compare_runs
    
    s3_client = S3Client()
    
    if args.run_ids:
        run_ids = args.run_ids
    else:
        from scripts.manage_runs import list_runs
        run_ids = list_runs(s3_client, args.s3_prefix)
    
    compare_runs(s3_client, run_ids, args.s3_prefix)

