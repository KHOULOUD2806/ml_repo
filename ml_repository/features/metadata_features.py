"""
Metadata feature extraction
"""
from typing import Dict


def extract_metadata_features(listing_a: Dict, listing_b: Dict) -> Dict:
    """Extract 17 metadata features"""
    features = {}
    
    # Price features
    price_a, price_b = listing_a.get('price'), listing_b.get('price')
    if price_a and price_b:
        features['price_diff'] = abs(price_a - price_b)
        features['price_ratio'] = min(price_a, price_b) / max(price_a, price_b) if max(price_a, price_b) > 0 else 0.0
    else:
        features['price_diff'] = features['price_ratio'] = -1.0
    
    # SQM features
    sqm_a, sqm_b = listing_a.get('sqm'), listing_b.get('sqm')
    if sqm_a and sqm_b:
        features['sqm_diff'] = abs(sqm_a - sqm_b)
        features['sqm_ratio'] = min(sqm_a, sqm_b) / max(sqm_a, sqm_b) if max(sqm_a, sqm_b) > 0 else 0.0
    else:
        features['sqm_diff'] = features['sqm_ratio'] = -1.0
    
    # Rooms features
    rooms_a, rooms_b = listing_a.get('rooms'), listing_b.get('rooms')
    features['rooms_diff'] = abs(rooms_a - rooms_b) if (rooms_a and rooms_b) else -1.0
    
    # Location features
    features['same_postal_code'] = 1 if listing_a.get('postal_code') == listing_b.get('postal_code') and listing_a.get('postal_code') else 0
    features['same_city'] = 1 if listing_a.get('city') == listing_b.get('city') and listing_a.get('city') else 0
    features['same_region'] = 1 if features['same_city'] else 0
    features['same_source'] = 1 if listing_a.get('source') == listing_b.get('source') else 0
    features['same_address'] = 1 if listing_a.get('address_hash') == listing_b.get('address_hash') and listing_a.get('address_hash') else 0
    features['same_agency'] = listing_a.get('same_agency', -1.0)  # From feature dict
    
    # Individual values
    features['price_a'] = price_a if price_a else -1.0
    features['price_b'] = price_b if price_b else -1.0
    features['sqm_a'] = sqm_a if sqm_a else -1.0
    features['sqm_b'] = sqm_b if sqm_b else -1.0
    features['rooms_a'] = rooms_a if rooms_a else -1.0
    features['rooms_b'] = rooms_b if rooms_b else -1.0
    
    return features

