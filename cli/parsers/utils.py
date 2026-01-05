"""
Utility command parsers
"""
import argparse
from cli.commands import cmd_test_s3, cmd_check_repo, cmd_identify_embeddings


def create_utils_parsers(subparsers):
    """Create utility parsers"""
    # Test S3
    parser_test = subparsers.add_parser('test-s3', help='Test iDrive S3 connection')
    parser_test.set_defaults(func=cmd_test_s3)
    
    # Check repo
    parser_check_repo = subparsers.add_parser('check-repo', help='Check repository status')
    parser_check_repo.set_defaults(func=cmd_check_repo)
    
    # Identify embeddings
    parser_identify = subparsers.add_parser('identify-embeddings', help='Identify files containing embeddings')
    parser_identify.add_argument('--file', help='Specific file to analyze')
    parser_identify.add_argument('--search', action='store_true', help='Search automatically')
    parser_identify.add_argument('--directory', default='.', help='Directory to search')
    parser_identify.set_defaults(func=cmd_identify_embeddings)

