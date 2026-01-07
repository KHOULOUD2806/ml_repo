"""
Structure validation tests
"""
import ast
from pathlib import Path
from utils.logging_utils import setup_logger

logger = setup_logger("validate_repo", level="INFO")


def test_file_structure():
    """Test repository file structure"""
    logger.info("=" * 60)
    logger.info("Testing file structure...")
    logger.info("=" * 60)
    
    repo_root = Path(__file__).parent.parent.parent
    required_dirs = [
        "models", "features", "data", "training", "evaluation", "utils", "scripts"
    ]
    
    missing = []
    for dir_name in required_dirs:
        dir_path = repo_root / dir_name
        if not dir_path.exists():
            missing.append(dir_name)
            logger.error(f"❌ Missing directory: {dir_name}")
        else:
            logger.info(f"✅ Directory exists: {dir_name}")
    
    required_init = [
        "models/__init__.py",
        "features/__init__.py",
        "data/__init__.py",
        "training/__init__.py",
        "evaluation/__init__.py",
        "utils/__init__.py"
    ]
    
    for init_file in required_init:
        init_path = repo_root / init_file
        if not init_path.exists():
            missing.append(init_file)
            logger.error(f"❌ Missing __init__.py: {init_file}")
        else:
            logger.info(f"✅ __init__.py exists: {init_file}")
    
    return len(missing) == 0, missing


def test_syntax_errors():
    """Test for syntax errors in Python files"""
    logger.info("=" * 60)
    logger.info("Testing syntax errors...")
    logger.info("=" * 60)
    
    repo_root = Path(__file__).parent.parent.parent
    
    errors = []
    for py_file in repo_root.rglob("*.py"):
        if "__pycache__" in str(py_file) or "scripts" in str(py_file):
            continue
        try:
            with open(py_file, 'r', encoding='utf-8') as f:
                ast.parse(f.read(), filename=str(py_file))
        except SyntaxError as e:
            errors.append(f"{py_file}: {e}")
            logger.error(f"❌ Syntax error in {py_file}: {e}")
        except Exception as e:
            errors.append(f"{py_file}: {e}")
            logger.error(f"❌ Error reading {py_file}: {e}")
    
    if len(errors) == 0:
        logger.info("✅ No syntax errors found")
    
    return len(errors) == 0, errors

