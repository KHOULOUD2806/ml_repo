"""
Logging utilities - consolidated
"""
import logging
import sys
import io
import os
from pathlib import Path
from datetime import datetime
from typing import Optional


def fix_windows_encoding():
    """Fix encoding for console on Windows"""
    if sys.platform == 'win32':
        try:
            if sys.stdout and not sys.stdout.closed:
                sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        except (AttributeError, ValueError):
            pass
        try:
            if sys.stderr and not sys.stderr.closed:
                sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
        except (AttributeError, ValueError):
            pass


def create_console_handler(level: str, formatter: logging.Formatter) -> logging.StreamHandler:
    """Create console handler"""
    handler = logging.StreamHandler()
    handler.setLevel(getattr(logging, level.upper()))
    handler.setFormatter(formatter)
    return handler


def create_file_handler(name: str, log_dir: str, level: str, formatter: logging.Formatter) -> Optional[logging.FileHandler]:
    """Create file handler (only if log_dir is specified)"""
    if not log_dir:
        return None
    
    log_dir_path = Path(log_dir)
    log_dir_path.mkdir(parents=True, exist_ok=True)
    log_file = log_dir_path / f"{name}_{datetime.now().strftime('%Y%m%d')}.log"
    handler = logging.FileHandler(log_file, encoding='utf-8')
    handler.setLevel(getattr(logging, level.upper()))
    handler.setFormatter(formatter)
    return handler


def setup_logger(
    name: str,
    log_dir: str = "logs",
    level: str = "INFO",
    format_string: Optional[str] = None
) -> logging.Logger:
    """
    Setup a logger with file and console handlers
    
    Args:
        name: Logger name
        log_dir: Directory for log files
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        format_string: Custom format string
    
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Avoid duplicate handlers
    if logger.handlers:
        return logger
    
    # Format
    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    formatter = logging.Formatter(format_string)
    
    # Add handlers
    logger.addHandler(create_console_handler(level, formatter))
    file_handler = create_file_handler(name, log_dir, level, formatter)
    if file_handler:
        logger.addHandler(file_handler)
    
    # Fix encoding for console on Windows
    fix_windows_encoding()
    
    return logger

