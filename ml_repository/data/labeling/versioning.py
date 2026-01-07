"""
Version management for labeling system
"""
from typing import Optional
from datetime import datetime
from utils.logging_utils import setup_logger

logger = setup_logger("labeling_versioning", level="INFO")


def generate_version(base_version: Optional[str] = None, increment_minor: bool = False) -> str:
    """
    Generate a new version string
    
    Args:
        base_version: Base version (e.g., "v1", "v1.2"). If None, uses date
        increment_minor: If True and base_version provided, increments minor version (v1 -> v1.1, v1.1 -> v1.2)
    
    Returns:
        Version string (e.g., "v1.2", "2025_12_24")
    """
    if base_version is None:
        # Use date format for new versions
        return datetime.now().strftime("%Y_%m_%d")
    
    if increment_minor:
        # Increment minor version: v1 -> v1.1, v1.1 -> v1.2
        if "." in base_version:
            parts = base_version.split(".")
            try:
                major = parts[0]
                minor = int(parts[1]) if len(parts) > 1 else 0
                return f"{major}.{minor + 1}"
            except ValueError:
                # If parsing fails, append .1
                return f"{base_version}.1"
        else:
            # v1 -> v1.1
            return f"{base_version}.1"
    
    return base_version


def parse_version(version: str) -> tuple:
    """
    Parse version string into components
    
    Args:
        version: Version string (e.g., "v1.2", "2025_12_24")
    
    Returns:
        Tuple of (major, minor) or (year, month, day) for date versions
    """
    if version.startswith("v"):
        # Semantic version: v1.2
        version_clean = version[1:]  # Remove 'v'
        if "." in version_clean:
            parts = version_clean.split(".")
            try:
                return (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
            except ValueError:
                return (version_clean, 0)
        else:
            try:
                return (int(version_clean), 0)
            except ValueError:
                return (version_clean, 0)
    else:
        # Date version: 2025_12_24
        parts = version.split("_")
        if len(parts) == 3:
            try:
                return (int(parts[0]), int(parts[1]), int(parts[2]))
            except ValueError:
                return (version, 0, 0)
        return (version, 0, 0)

