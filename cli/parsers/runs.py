"""
Runs command parsers
"""
import argparse
from cli.commands import cmd_list_runs, cmd_compare_runs


def create_runs_parsers(subparsers):
    """Create runs-related parsers"""
    # List runs
    parser_list = subparsers.add_parser('list-runs', help='List training runs')
    parser_list.add_argument('--s3-prefix', default='deduplication/runs', help='S3 prefix for runs')
    parser_list.set_defaults(func=cmd_list_runs)
    
    # Compare runs
    parser_compare = subparsers.add_parser('compare-runs', help='Compare training runs')
    parser_compare.add_argument('--run-ids', nargs='+', help='Run IDs to compare (if not provided, compares all)')
    parser_compare.add_argument('--s3-prefix', default='deduplication/runs', help='S3 prefix for runs')
    parser_compare.set_defaults(func=cmd_compare_runs)

