"""
Labeling system - Manage labeled training pairs with versioning
"""
from data.labeling.manager import LabelManager
from data.labeling.constants import (
    DEFAULT_DUPLICATE_DETECTION_PROJECT_ID,
    DUPLICATE_DETECTION_PROJECT_NAME
)

__all__ = [
    "LabelManager",
    "DEFAULT_DUPLICATE_DETECTION_PROJECT_ID",
    "DUPLICATE_DETECTION_PROJECT_NAME"
]

