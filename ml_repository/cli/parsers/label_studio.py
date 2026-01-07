"""
Label Studio command parsers - Using Label Studio SDK
"""
import argparse
from cli.commands.label_studio import (
    cmd_create_project, cmd_import_tasks, cmd_export_annotations,
    cmd_list_projects, cmd_get_project,
    cmd_import_label_studio, cmd_merge_label_studio
)


def create_label_studio_parsers(subparsers):
    """Create Label Studio-related parsers"""
    # Create project
    parser_create = subparsers.add_parser('create-project', help='Create a new Label Studio project')
    parser_create.add_argument('title', help='Project title')
    parser_create.add_argument('--template', choices=['duplicate_detection'], default='duplicate_detection', 
                               help='Template to use: duplicate_detection (with Repeater and CSS styling for duplicate detection)')
    parser_create.add_argument('--xml-file', help='Path to custom XML configuration file')
    parser_create.add_argument('--description', help='Project description')
    parser_create.set_defaults(func=cmd_create_project)
    
    # Import tasks
    parser_import = subparsers.add_parser('import-tasks', help='Import tasks into Label Studio project')
    parser_import.add_argument('project_id', type=int, help='Label Studio project ID')
    parser_import.add_argument('tasks_file', help='Path to tasks file (JSON or JSONL)')
    parser_import.set_defaults(func=cmd_import_tasks)
    
    # Export annotations
    parser_export = subparsers.add_parser('export-annotations', help='Export annotations from Label Studio project')
    parser_export.add_argument('project_id', type=int, help='Label Studio project ID')
    parser_export.add_argument('--format', default='JSON', choices=['JSON', 'JSON_MIN', 'CSV'],
                               help='Export format (default: JSON)')
    parser_export.add_argument('--all-tasks', action='store_true', 
                               help='Export all tasks, not just annotated ones')
    parser_export.add_argument('--output', help='Output file path (optional)')
    parser_export.set_defaults(func=cmd_export_annotations)
    
    # List projects
    parser_list = subparsers.add_parser('list-projects', help='List all Label Studio projects')
    parser_list.set_defaults(func=cmd_list_projects)
    
    # Get project
    parser_get = subparsers.add_parser('get-project', help='Get information about a project')
    parser_get.add_argument('project_id', type=int, help='Label Studio project ID')
    parser_get.set_defaults(func=cmd_get_project)
    
    # Legacy: Import Label Studio export file
    parser_import_ls = subparsers.add_parser('import-label-studio', help='[Legacy] Import Label Studio export file to S3')
    parser_import_ls.add_argument('export_file', help='Path to Label Studio export file (JSON or JSONL)')
    parser_import_ls.add_argument('--project-type', choices=['full_edit', 'diff_review'], default='full_edit', help='Project type (default: full_edit)')
    parser_import_ls.add_argument('--schema-version', help='Schema version (default: auto-detect)')
    parser_import_ls.add_argument('--timestamp', help='Timestamp for S3 folder (default: current time)')
    parser_import_ls.add_argument('--s3-prefix', default='deduplication/label_studio/exports', help='S3 prefix (default: deduplication/label_studio/exports)')
    parser_import_ls.set_defaults(func=cmd_import_label_studio)
    
    # Legacy: Merge Label Studio
    parser_merge_ls = subparsers.add_parser('merge-label-studio', help='[Legacy] Merge Label Studio export with dataset')
    parser_merge_ls.add_argument('label_studio_export', help='S3 path to Label Studio export')
    parser_merge_ls.add_argument('dataset_version', help='Dataset version to merge with')
    parser_merge_ls.add_argument('--output-version', help='Output version (default: auto-generated)')
    parser_merge_ls.add_argument('--merge-strategy', choices=['update', 'append'], default='update', help='Merge strategy (default: update)')
    parser_merge_ls.add_argument('--s3-prefix', default='deduplication', help='S3 prefix (default: deduplication)')
    parser_merge_ls.set_defaults(func=cmd_merge_label_studio)

