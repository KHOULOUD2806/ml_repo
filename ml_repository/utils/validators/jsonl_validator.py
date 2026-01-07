"""
JSONL file validation utilities
"""
import json
from typing import Optional, Tuple


def validate_jsonl_file(file_path: str) -> Tuple[bool, Optional[str]]:
    """Validate JSONL file format"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    json.loads(line)
                except json.JSONDecodeError as e:
                    return False, f"Invalid JSON on line {line_num}: {e}"
        return True, None
    except FileNotFoundError:
        return False, f"File not found: {file_path}"
    except Exception as e:
        return False, f"Error reading file: {e}"

