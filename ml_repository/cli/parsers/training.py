"""
Training command parsers
"""
import argparse
from cli.commands import cmd_train, cmd_trigger_training, cmd_process_data


def create_training_parsers(subparsers):
    """Create training-related parsers"""
    # Train
    parser_train = subparsers.add_parser('train', help='Train model (loads from S3, saves to S3)')
    parser_train.add_argument('features_s3_path', help='S3 path to features file')
    parser_train.add_argument('--dataset-version', help='Dataset version (optional)')
    parser_train.add_argument('--test-size', type=float, default=0.2, help='Test set size (default: 0.2)')
    parser_train.add_argument('--val-size', type=float, default=0.15, help='Validation set size (default: 0.15)')
    parser_train.add_argument('--random-state', type=int, default=42, help='Random state (default: 42)')
    parser_train.add_argument('--models', nargs='+', help='Models to train (default: all)')
    parser_train.set_defaults(func=cmd_train)
    
    # Trigger training
    parser_trigger = subparsers.add_parser('trigger-training', help='Trigger training (manual trigger)')
    parser_trigger.add_argument('--dataset-version', help='Dataset version (if not provided, uses latest)')
    parser_trigger.add_argument('--test-size', type=float, default=0.2, help='Test set size (default: 0.2)')
    parser_trigger.add_argument('--val-size', type=float, default=0.15, help='Validation set size (default: 0.15)')
    parser_trigger.add_argument('--random-state', type=int, default=42, help='Random state (default: 42)')
    parser_trigger.set_defaults(func=cmd_trigger_training)
    
    # Process data
    parser_process = subparsers.add_parser('process-data', help='Process data for training')
    parser_process.add_argument('features_s3_path', help='S3 path to features file')
    parser_process.add_argument('--output-path', help='S3 output path (default: auto-generated)')
    parser_process.add_argument('--test-size', type=float, default=0.2, help='Test set size (default: 0.2)')
    parser_process.add_argument('--val-size', type=float, default=0.15, help='Validation set size (default: 0.15)')
    parser_process.add_argument('--random-state', type=int, default=42, help='Random state (default: 42)')
    parser_process.set_defaults(func=cmd_process_data)

