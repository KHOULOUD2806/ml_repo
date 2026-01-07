"""
Label merging operations - combines new labels with Gold dataset
"""
from typing import List, Dict, Set, Tuple, Optional
from data.labeling.versioning import generate_version
from utils.logging_utils import setup_logger

logger = setup_logger("labeling_merge", level="INFO")


def merge_labels(existing_labels: List[Dict], new_labels: List[Dict],
                base_version: Optional[str] = None) -> tuple[List[Dict], str]:
    """
    Merge new labels with existing Gold dataset, creating new version
    
    Args:
        existing_labels: Existing Gold dataset labels
        new_labels: New labeled pairs to add
        base_version: Base version to increment (e.g., "v1" -> "v1.1", "v1.1" -> "v1.2")
    
    Returns:
        Tuple of (merged_labels, new_version)
    """
    # Create set of existing pairs (id_a, id_b) to avoid duplicates
    existing_pairs: Set[Tuple] = {
        (l.get("id_a"), l.get("id_b")) for l in existing_labels
    }
    
    # Count new labels being added
    new_count = 0
    merged_labels = existing_labels.copy()
    
    for label in new_labels:
        pair_key = (label.get("id_a"), label.get("id_b"))
        if pair_key not in existing_pairs:
            merged_labels.append(label)
            existing_pairs.add(pair_key)
            new_count += 1
    
    # Generate new version (increment minor version)
    new_version = generate_version(base_version, increment_minor=True)
    
    logger.info(f"Merged {new_count} new labels into {len(existing_labels)} existing labels")
    logger.info(f"Total labels: {len(merged_labels)}, New version: {new_version}")
    
    return merged_labels, new_version

