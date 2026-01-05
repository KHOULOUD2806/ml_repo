"""
CLI parsers - organized by category
"""
from cli.parsers.migration import create_migration_parsers
from cli.parsers.training import create_training_parsers
from cli.parsers.runs import create_runs_parsers
from cli.parsers.utils import create_utils_parsers
from cli.parsers.label_studio import create_label_studio_parsers
from cli.parsers.registry import create_registry_parsers
from cli.parsers.labeling import create_labeling_parsers


def create_parsers(subparsers):
    """Create all command parsers"""
    create_migration_parsers(subparsers)
    create_training_parsers(subparsers)
    create_runs_parsers(subparsers)
    create_utils_parsers(subparsers)
    create_label_studio_parsers(subparsers)
    create_registry_parsers(subparsers)
    create_labeling_parsers(subparsers)

