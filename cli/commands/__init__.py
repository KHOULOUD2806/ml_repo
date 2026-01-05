"""
CLI commands - all command handlers
"""
from cli.commands.migration import cmd_migrate_dataset, cmd_migrate_features, cmd_check_migration
from cli.commands.training import cmd_train, cmd_trigger_training, cmd_process_data
from cli.commands.runs import cmd_list_runs, cmd_compare_runs
from cli.commands.utils import cmd_test_s3, cmd_check_repo, cmd_identify_embeddings
from cli.commands.label_studio import cmd_import_label_studio, cmd_merge_label_studio

__all__ = [
    'cmd_migrate_dataset', 'cmd_migrate_features', 'cmd_check_migration',
    'cmd_train', 'cmd_trigger_training', 'cmd_process_data',
    'cmd_list_runs', 'cmd_compare_runs',
    'cmd_test_s3', 'cmd_check_repo', 'cmd_identify_embeddings',
    'cmd_import_label_studio', 'cmd_merge_label_studio',
]

