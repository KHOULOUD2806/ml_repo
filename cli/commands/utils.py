"""
Utility commands
"""
from utils.logging_utils import setup_logger

logger = setup_logger("cli", level="INFO")


def cmd_test_s3(args):
    """Test iDrive S3 connection"""
    from scripts.test_s3_connection import main as test_main
    test_main()


def cmd_check_repo(args):
    """Check repository status"""
    from scripts.validate_repository import main as check_main
    check_main()


def cmd_identify_embeddings(args):
    """Identify JSON files containing embeddings"""
    from scripts.identify_embeddings_file import main as identify_main
    import sys
    
    sys_argv = ["identify_embeddings_file"]
    if args.file:
        sys_argv.extend(["--file", args.file])
    if args.search:
        sys_argv.append("--search")
    if args.directory:
        sys_argv.extend(["--directory", args.directory])
    
    sys.argv = sys_argv
    identify_main()

