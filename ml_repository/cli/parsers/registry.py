"""
Registry command parsers
"""
import argparse
from cli.commands.registry import cmd_list_models, cmd_promote_model, cmd_get_latest_model, cmd_get_production_model


def create_registry_parsers(subparsers):
    """Create parsers for registry commands"""
    # List models
    parser_list = subparsers.add_parser('list-models', help='List registered models')
    parser_list.add_argument('--model-type', help='Filter by model type')
    parser_list.set_defaults(func=cmd_list_models)
    
    # Promote model
    parser_promote = subparsers.add_parser('promote-model', help='Promote model to deployment')
    parser_promote.add_argument('model_type', help='Model type')
    parser_promote.add_argument('version', help='Model version (e.g., v1-20251223)')
    parser_promote.set_defaults(func=cmd_promote_model)
    
    # Get latest model
    parser_latest = subparsers.add_parser('get-latest-model', help='Get latest model')
    parser_latest.add_argument('model_type', help='Model type')
    parser_latest.add_argument('--deployed-only', action='store_true', help='Only get deployed models')
    parser_latest.set_defaults(func=cmd_get_latest_model)
    
    # Get production model
    parser_prod = subparsers.add_parser('get-production-model', help='Get latest production model')
    parser_prod.add_argument('model_type', help='Model type')
    parser_prod.set_defaults(func=cmd_get_production_model)

