"""
CLI main - argument parsing and orchestration
"""
import sys
import argparse
from cli.parsers import create_parsers
from utils.logging_utils import setup_logger

logger = setup_logger("cli", level="INFO")


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="Real Estate Deduplication ML Pipeline CLI"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    create_parsers(subparsers)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    try:
        args.func(args)
    except Exception as e:
        logger.error(f"Error executing command: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

