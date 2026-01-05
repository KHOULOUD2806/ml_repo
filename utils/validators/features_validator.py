"""
Features validation utilities
"""
from typing import List, Dict, Optional, Tuple


def validate_features(features: List[Dict]) -> Tuple[bool, Optional[str]]:
    """Validate features structure"""
    if not isinstance(features, list):
        return False, "Features must be a list"
    if len(features) == 0:
        return False, "Features must contain at least one entry"
    
    required_keys = ["pair_id", "listing_a_id", "listing_b_id", "label"]
    for i, feat in enumerate(features):
        if not isinstance(feat, dict):
            return False, f"Feature {i} must be a dictionary"
        for key in required_keys:
            if key not in feat:
                return False, f"Feature {i} missing required key: {key}"
    return True, None

