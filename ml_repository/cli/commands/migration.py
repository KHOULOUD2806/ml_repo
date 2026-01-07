"""
Migration commands
"""
from utils.logging_utils import setup_logger

logger = setup_logger("cli", level="INFO")


def cmd_migrate_dataset(args):
    """Migrate dataset to S3"""
    from scripts.migrate_dataset_to_s3 import migrate_dataset
    migrate_dataset(
        args.dataset_file,
        args.s3_prefix,
        create_version=not args.no_version
    )


def cmd_migrate_features(args):
    """Migrate features with embeddings to S3"""
    from scripts.migrate_features_with_embeddings_to_s3 import migrate_features_to_s3
    migrate_features_to_s3(
        args.features_file,
        args.s3_prefix,
        create_version=True
    )


def cmd_check_migration(args):
    """Check migration status"""
    from scripts.check_migration_status import main as check_main
    import sys
    sys.argv = ["check_migration_status", args.features_file]
    check_main()

