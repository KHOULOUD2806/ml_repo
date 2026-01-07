"""
Migration command parsers
"""
import argparse
from cli.commands import cmd_migrate_dataset, cmd_migrate_features, cmd_check_migration


def create_migration_parsers(subparsers):
    """Create migration-related parsers"""
    # Migrate dataset
    parser_migrate_ds = subparsers.add_parser('migrate-dataset', help='Migrate dataset to S3')
    parser_migrate_ds.add_argument('dataset_file', help='Local dataset JSON file')
    parser_migrate_ds.add_argument('--s3-prefix', default='deduplication/datasets', help='S3 prefix')
    parser_migrate_ds.add_argument('--no-version', action='store_true', help='Do not create new version')
    parser_migrate_ds.set_defaults(func=cmd_migrate_dataset)
    
    # Migrate features
    parser_migrate_feat = subparsers.add_parser('migrate-features', help='Migrate features with embeddings to S3')
    parser_migrate_feat.add_argument('features_file', help='Local features JSON file')
    parser_migrate_feat.add_argument('--s3-prefix', default='deduplication', help='S3 prefix')
    parser_migrate_feat.set_defaults(func=cmd_migrate_features)
    
    # Check migration
    parser_check_mig = subparsers.add_parser('check-migration', help='Check migration status')
    parser_check_mig.add_argument('features_file', help='Features file to check')
    parser_check_mig.add_argument('--s3-prefix', default='deduplication/listings', help='S3 prefix for listings')
    parser_check_mig.set_defaults(func=cmd_check_migration)

