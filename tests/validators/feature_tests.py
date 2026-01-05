"""
Feature extraction validation tests
"""
import traceback
import numpy as np
from utils.logging_utils import setup_logger
from features.metadata_features import extract_metadata_features
from features.clip_features import calculate_clip_similarities_hungarian

logger = setup_logger("validate_repo", level="INFO")


def test_feature_extraction():
    """Test feature extraction functions"""
    logger.info("=" * 60)
    logger.info("Testing feature extraction...")
    logger.info("=" * 60)
    
    try:
        listing_a = {
            'price': 200000, 'sqm': 100, 'rooms': 3,
            'postal_code': '75001', 'city': 'Paris', 'source': 'leboncoin',
            'address_hash': 'abc123'
        }
        listing_b = {
            'price': 210000, 'sqm': 105, 'rooms': 3,
            'postal_code': '75001', 'city': 'Paris', 'source': 'leboncoin',
            'address_hash': 'abc123'
        }
        
        features = extract_metadata_features(listing_a, listing_b)
        assert len(features) == 17
        logger.info("✅ Metadata features extraction")
        
        embeddings_a = [np.random.randn(512) for _ in range(5)]
        embeddings_b = [np.random.randn(512) for _ in range(5)]
        
        highest_sim, hungarian_top_k, max_pooling_top_k = calculate_clip_similarities_hungarian(
            embeddings_a, embeddings_b, top_k=5
        )
        assert isinstance(highest_sim, float)
        assert len(hungarian_top_k) == 5
        logger.info("✅ CLIP features extraction")
        
        return True, []
    except Exception as e:
        logger.error(f"❌ Feature extraction test failed: {e}")
        logger.error(traceback.format_exc())
        return False, [str(e)]

