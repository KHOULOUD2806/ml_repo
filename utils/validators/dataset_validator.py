"""
Dataset validation utilities
"""
from typing import Dict, Optional, Tuple


def validate_dataset(dataset: Dict) -> Tuple[bool, Optional[str]]:
    """Validate dataset structure"""
    if not isinstance(dataset, dict):
        return False, "Dataset must be a dictionary"
    if "pairs" not in dataset:
        return False, "Dataset must contain 'pairs' key"
    if not isinstance(dataset["pairs"], list):
        return False, "'pairs' must be a list"
    if len(dataset["pairs"]) == 0:
        return False, "Dataset must contain at least one pair"
    
    required_keys = ["listing_a", "listing_b", "label"]
    for i, pair in enumerate(dataset["pairs"]):
        if not isinstance(pair, dict):
            return False, f"Pair {i} must be a dictionary"
        for key in required_keys:
            if key not in pair:
                return False, f"Pair {i} missing required key: {key}"
        if pair["label"] not in ["duplicate", "same_house", "none"]:
            return False, f"Pair {i} has invalid label: {pair['label']}"
    return True, None

