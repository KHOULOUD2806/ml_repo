"""
Labeling command parsers
"""
import argparse
from cli.commands.labeling import cmd_upload_labels, cmd_list_labels, cmd_download_labels


def create_labeling_parsers(subparsers):
    """Create parsers for labeling commands"""
    # Upload labels
    parser_upload = subparsers.add_parser('upload-labels', help='Upload labeled pairs to S3')
    parser_upload.add_argument('labels_file', help='Path to labels file (JSON, JSONL, or CSV)')
    parser_upload.add_argument('--version', help='Version string (default: auto-generated from date)')
    parser_upload.add_argument('--format', choices=['jsonl', 'csv'], default='jsonl', help='Output format')
    parser_upload.add_argument('--merge-with', help='Merge with existing Gold dataset version (e.g., "v1" creates "v1.1")')
    parser_upload.set_defaults(func=cmd_upload_labels)
    
    # List labels
    parser_list = subparsers.add_parser('list-labels', help='List all label versions')
    parser_list.set_defaults(func=cmd_list_labels)
    
    # Download labels
    parser_download = subparsers.add_parser('download-labels', help='Download labeled pairs from S3')
    parser_download.add_argument('--version', help='Specific version to download')
    parser_download.add_argument('--latest', action='store_true', default=True, help='Get latest version (default)')
    parser_download.add_argument('--output', help='Output file path (optional)')
    parser_download.set_defaults(func=cmd_download_labels)

